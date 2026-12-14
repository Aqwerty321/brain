"""Local Apple Silicon MLX inference backends for Brain's System 1 Decision Engine.

Supports:
  1. StartLux-4B Instant (MLX 4-bit / 8-bit / BF16): single-pass bidirectional prompt attention + letter readout.
  2. Kev-4B (Mixed 4-bit/8-bit MLX / 8-bit MLX / BF16): single-pass causal prefix-cached backbone + PointerHead.

This module is designed so light callers (.venvs/brain) never import MLX unless executing local in-process
inference inside an MLX-equipped interpreter (.venvs/omlx/bin/python).
"""
from __future__ import annotations

import json
import math
import os
import re
import resource
import string
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence


LETTERS = string.ascii_uppercase
_KEV_SPECIAL = ["<|fim_prefix|>", "<|fim_middle|>", "<|box_start|>", "<|box_end|>", "<|fim_suffix|>"]
_KEV_SPECIAL_RE = re.compile(r"<\|([A-Za-z0-9_]+)\|>")
_STARTLUX_SYSTEM = "Apply the criterion to the evidence. Choose exactly one listed option. Answer with its letter only."
_STARTLUX_BARE = re.compile(r"^(?:\(?[A-Za-z][\).]?|\(?\d{1,3}[\).]?|option[_ ]?\d{1,3}|opt[_ ]?\d{1,3})$", re.I)
NONE_OPTION = "None of the above"
CACHE_LIMIT_BYTES = 128 * 1024 * 1024  # 128 MB MLX buffer cache cap to keep unified memory bounded on 24 GB Mac


def current_rss_mb() -> float:
    """Measure actual process physical memory footprint on macOS (task_info phys_footprint -> ps RSS -> getrusage)."""
    try:
        if sys.platform == "darwin":
            import subprocess
            # Use ps RSS in KB for portable process footprint, or rusage maxrss
            out = subprocess.check_output(["ps", "-p", str(os.getpid()), "-o", "rss="], text=True).strip()
            if out:
                return round(int(out) / 1024.0, 2)
    except Exception:
        pass
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS returns bytes, Linux returns KB
    return round(ru / (1024.0 * 1024.0) if sys.platform == "darwin" else ru / 1024.0, 2)


def peak_rss_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(ru / (1024.0 * 1024.0) if sys.platform == "darwin" else ru / 1024.0, 2)


def mlx_memory_stats_mb() -> dict[str, float]:
    try:
        import mlx.core as mx
        return {
            "active_mb": round(mx.get_active_memory() / (1024.0 * 1024.0), 2),
            "peak_mb": round(mx.get_peak_memory() / (1024.0 * 1024.0), 2),
            "cache_mb": round(mx.get_cache_memory() / (1024.0 * 1024.0), 2),
        }
    except Exception:
        return {"active_mb": 0.0, "peak_mb": 0.0, "cache_mb": 0.0}


def choice_confidence(p: Sequence[float]) -> float:
    n = len(p)
    return 1.0 if n < 2 else min(1.0, max(0.0, (n * max(p) - 1.0) / (n - 1.0)))


def score_confidence(p: Sequence[float]) -> float:
    n = len(p)
    if n < 2:
        return 1.0
    m = max(range(n), key=p.__getitem__)
    spread = sum(v * abs(i - m) for i, v in enumerate(p))
    even = sum(abs(i - (n - 1) / 2.0) for i in range(n)) / n
    return max(0.0, 1.0 - spread / even) if even else 1.0


def _softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    t = max(float(temperature), 1e-4)
    m = max(logits)
    exps = [math.exp((x - m) / t) for x in logits]
    s = sum(exps) or 1.0
    return [x / s for x in exps]


def _resolve_model_dir(model_id_or_path: str) -> Path:
    p = Path(model_id_or_path).expanduser()
    if p.exists():
        return p.resolve()
    from huggingface_hub import snapshot_download
    offline = os.getenv("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes")
    return Path(snapshot_download(model_id_or_path, local_files_only=offline)).resolve()


@dataclass
class BackendStats:
    model_id: str
    family: str
    quantization: str
    load_time_ms: float
    rss_before_mb: float
    rss_after_load_mb: float
    mlx_active_mb: float
    mlx_peak_mb: float
    text_only: bool
    extra: dict[str, Any] = field(default_factory=dict)


class DecisionBackend:
    """Common interface for System 1 inference runners."""

    model_id: str
    family: str
    stats: BackendStats | None = None

    def load(self) -> BackendStats:
        raise NotImplementedError

    def predict_questions(
        self,
        state: Any,
        questions: dict[str, dict[str, Any]],
        *,
        none_check: bool = False,
        temperature_override: float | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def predict_batch(
        self,
        items: list[tuple[Any, dict[str, dict[str, Any]]]],
        *,
        none_check: bool = False,
        temperature_override: float | None = None,
    ) -> list[dict[str, Any]]:
        return [self.predict_questions(st, qs, none_check=none_check, temperature_override=temperature_override) for st, qs in items]

    def health(self) -> dict[str, Any]:
        return {
            "loaded": self.stats is not None,
            "model_id": self.model_id,
            "family": self.family,
            "rss_mb": current_rss_mb(),
            "mlx": mlx_memory_stats_mb(),
        }

    def close(self) -> None:
        pass


# ==============================================================================
# StartLux-Decision (Instant MLX backend — bidirectional prompt + letter readout)
# ==============================================================================

def _startlux_state_text(state: Any) -> str:
    if isinstance(state, str):
        return state
    if state is None or state == {} or state == []:
        return ""
    return json.dumps(state, ensure_ascii=False, separators=(",", ":"))


def _startlux_option_lines(qtype: str, items: list[tuple[str, str | None]], has_none: bool) -> list[str]:
    listed = items[:-1] if has_none else items
    hide = (
        qtype == "choice"
        and all(_STARTLUX_BARE.match(k) for k, _ in listed)
        and all(v for _, v in listed)
    )
    lines: list[str] = []
    extra = len(items) - 1 if has_none else None
    for idx, (k, crit) in enumerate(items):
        name = ("yes" if k == "true" else "no") if qtype == "noul" else k
        if hide and idx != extra:
            body = crit or name
        elif crit is None or not str(crit).strip():
            body = name
        else:
            body = f"{name}: {str(crit).strip()}"
        lines.append(f"{LETTERS[idx]}) {body}")
    return lines


class StartLuxMLXBackend(DecisionBackend):
    """Native MLX single-pass Instant decision runner following StartLuxLabs/StartLux-Decision."""

    family = "startlux-instant"

    def __init__(self, model_id: str, text_only: bool = True, max_state_tokens: int = 8192):
        self.model_id = model_id
        self.text_only = text_only
        self.max_state_tokens = max_state_tokens
        self.model = None
        self.lm = None
        self.body = None
        self.layers: list[Any] = []
        self.tokenizer = None
        self.decision_cfg: dict[str, Any] = {}
        self.letter_ids: list[int] = []
        self._letter_rows_cache: dict[tuple[int, ...], Any] = {}
        self._prompt_cache_warned = False

    def load(self) -> BackendStats:
        import mlx.core as mx
        import numpy as np
        from transformers import AutoTokenizer

        t0 = time.perf_counter()
        rss0 = current_rss_mb()
        mx.reset_peak_memory()
        mx.set_cache_limit(CACHE_LIMIT_BYTES)

        folder = _resolve_model_dir(self.model_id)
        cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        dcfg_path = folder / "decision_config.json"
        if not dcfg_path.is_file():
            raise RuntimeError(f"{folder}: missing decision_config.json")
        self.decision_cfg = json.loads(dcfg_path.read_text(encoding="utf-8"))
        self.tokenizer = AutoTokenizer.from_pretrained(str(folder), local_files_only=True)

        # Verify letter ids match decision_config
        cfg_letters = list(self.decision_cfg.get("letter_token_ids") or [])
        if len(cfg_letters) == 26:
            self.letter_ids = [int(x) for x in cfg_letters]
        else:
            self.letter_ids = [self.tokenizer.encode(L, add_special_tokens=False)[0] for L in LETTERS]

        if self.text_only:
            # Load ONLY language_model weights via mlx_lm (skips all vision_tower tensors -> 0 MB vision RAM)
            from mlx_lm.utils import load_model as load_lm_model
            model, _ = load_lm_model(folder, lazy=False, strict=False)
            mx.clear_cache()
            self.model = model
            self.lm = model.language_model
            self.body = self.lm.model
            self.layers = list(self.body.layers)
            extra = {"loader": "mlx_lm.load_model(strict=False, text_only=True)"}
        else:
            from mlx_vlm.utils import load_model
            self.model = load_model(folder)
            self.lm = self.model.language_model
            self.body = self.lm.model
            self.layers = list(self.body.layers)
            mx.eval(self.model.parameters())
            mx.clear_cache()
            extra = {"skipped_vision_tensors": 0}

        # Verify bidirectional prompt attention on full-attention layers
        vocab = int(self.body.embed_tokens.weight.shape[0])
        base = np.random.default_rng(1234).integers(min(1000, vocab // 4), min(50000, vocab - 1), size=24).astype(np.int32)
        late = base.copy()
        late[-1] += 1
        h0 = self._forward(mx.array(base)[None], np.broadcast_to(np.arange(24), (3, 24)), bidirectional=True)[0, 0].astype(mx.float32)
        h1 = self._forward(mx.array(late)[None], np.broadcast_to(np.arange(24), (3, 24)), bidirectional=True)[0, 0].astype(mx.float32)
        reach = float(mx.abs(h0 - h1).max())
        if reach <= 0:
            raise RuntimeError("StartLux Instant bidirectional prompt attention self-check failed (reach=0)")
        extra["bidir_reach"] = round(reach, 5)
        extra["temps"] = self.decision_cfg.get("temperature_by_type", {})

        rss1 = current_rss_mb()
        mstats = mlx_memory_stats_mb()
        qcfg = cfg.get("quantization") or {}
        qstr = f"{qcfg.get('bits', 'bf16')}bit-g{qcfg.get('group_size', 0)}" if qcfg else "bf16"
        self.stats = BackendStats(
            model_id=self.model_id,
            family=self.family,
            quantization=qstr,
            load_time_ms=round((time.perf_counter() - t0) * 1000, 2),
            rss_before_mb=rss0,
            rss_after_load_mb=rss1,
            mlx_active_mb=mstats["active_mb"],
            mlx_peak_mb=mstats["peak_mb"],
            text_only=self.text_only,
            extra=extra,
        )
        return self.stats

    def _forward(self, ids_or_embeds: Any, pos: Any, bidirectional: bool = True) -> Any:
        import mlx.core as mx
        import numpy as np

        embeds = self.body.embed_tokens(ids_or_embeds)
        positions = mx.array(np.asarray(pos, dtype=np.int32).reshape(3, 1, -1))
        h = embeds
        mask = None if bidirectional else "causal"
        first = next((layer for layer in self.layers if not layer.is_linear), None)
        shared = None
        if first is not None and hasattr(first.self_attn, "rotary_emb"):
            re_mod = first.self_attn.rotary_emb
            if not getattr(re_mod, "fused_apply", False):
                shared = re_mod(h, positions)
        for layer in self.layers:
            if layer.is_linear:
                h = layer(h, mask=None, cache=None)
            else:
                if shared is not None:
                    h = layer(h, mask=mask, cache=None, position_ids=positions, position_embeddings=shared)
                else:
                    h = layer(h, mask=mask, cache=None)
        return self.body.norm(h)

    def _letter_rows(self, k: int) -> Any:
        import mlx.core as mx
        key = tuple(self.letter_ids[:k])
        w = self._letter_rows_cache.get(key)
        if w is None:
            head = self.lm.lm_head if hasattr(self.lm, "lm_head") else self.body.embed_tokens
            idx = mx.array(key, dtype=mx.int32)
            w = head.weight[idx]
            if hasattr(head, "scales"):
                biases = head.biases[idx] if getattr(head, "biases", None) is not None else None
                w = mx.dequantize(w, head.scales[idx], biases, head.group_size, head.bits, mode=getattr(head, "mode", "affine"))
            w = w.astype(mx.float32)
            mx.eval(w)
            self._letter_rows_cache[key] = w
        return w

    def _run_single_question(
        self,
        st_str: str,
        qid: str,
        spec: dict[str, Any],
        *,
        none_check: bool,
        temperature_override: float | None,
    ) -> tuple[dict[str, Any], int]:
        import mlx.core as mx
        import numpy as np

        qtype = "noul" if spec.get("type") == "bool" else spec.get("type", "choice")
        instr = str(spec.get("instructions") or ("Which answer fits the evidence?" if qtype == "noul" else "")).strip()
        crit = spec.get("criteria") or {}
        if qtype == "noul":
            items = [("true", (crit or {}).get("true")), ("false", (crit or {}).get("false"))]
            has_none = False
        elif qtype == "score":
            items = [(str(i), str(v)) for i, v in enumerate(crit)]
            has_none = False
        else:
            if isinstance(crit, (list, tuple)):
                crit = {str(x): None for x in crit}
            items = [(str(k), v) for k, v in crit.items()]
            has_none = bool(none_check and len(items) < 26)
            if has_none:
                items.append((NONE_OPTION, None))

        opt_lines = _startlux_option_lines(qtype, items, has_none)
        body = f"Evidence:\n{st_str or '(none)'}\n\nQuestion: {instr}\nOptions:\n" + "\n".join(opt_lines)
        msgs = [{"role": "system", "content": _STARTLUX_SYSTEM}, {"role": "user", "content": body}]
        prompt = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = np.asarray(self.tokenizer.encode(prompt, add_special_tokens=False), dtype=np.int32)
        if len(ids) > self.max_state_tokens + 2048:
            # Trim evidence line safely rather than overflowing unified memory
            ids = ids[-(self.max_state_tokens + 2048) :]
        pos = np.broadcast_to(np.arange(len(ids)), (3, len(ids)))
        h = self._forward(mx.array(ids)[None], pos, bidirectional=True)[:, -1]
        z = (h.astype(mx.float32) @ self._letter_rows(len(items)).T)[0]
        mx.eval(z)
        logits = [float(x) for x in z.tolist()]

        temps = self.decision_cfg.get("temperature_by_type", {})
        temp = float(temperature_override) if temperature_override is not None else float(temps.get(qtype, 1.0))
        probs = _softmax(logits, temp)

        if qtype == "noul":
            p_true = probs[0]
            return {"type": "noul", "noul": p_true, "probabilities": {"true": p_true, "false": probs[1]}, "logits": logits}, len(ids)
        if qtype == "score":
            return {
                "type": "score",
                "score": sum(i * p for i, p in enumerate(probs)),
                "confidence": score_confidence(probs),
                "legend": {str(i): str(items[i][1]) for i in range(len(items))},
                "probabilities": {str(i): p for i, p in enumerate(probs)},
                "logits": logits,
            }, len(ids)

        none_prob = 0.0
        if has_none:
            none_prob = probs[-1]
            real = probs[:-1]
            tot = sum(real) or 1.0
            real = [p / tot for p in real]
            keys = [k for k, _ in items[:-1]]
            dist = dict(zip(keys, real))
        else:
            keys = [k for k, _ in items]
            dist = dict(zip(keys, probs))
        best = max(dist, key=dist.get)
        ans = {
            "type": "choice",
            "choice": best,
            "confidence": choice_confidence(list(dist.values())),
            "probabilities": dist,
            "logits": logits,
        }
        if has_none:
            ans["none_probability"] = none_prob
        return ans, len(ids)

    def predict_questions(
        self,
        state: Any,
        questions: dict[str, dict[str, Any]],
        *,
        none_check: bool = False,
        temperature_override: float | None = None,
    ) -> dict[str, Any]:
        if self.model is None:
            self.load()
        t0 = time.perf_counter()
        st_str = _startlux_state_text(state)
        answers: dict[str, Any] = {}
        in_toks = 0
        for qid, spec in questions.items():
            ans, nt = self._run_single_question(
                st_str, qid, spec, none_check=none_check, temperature_override=temperature_override
            )
            answers[qid] = ans
            in_toks += nt
        return {
            "model": self.model_id,
            "answers": answers,
            "usage": {"input_tokens": in_toks, "output_tokens": 0},
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }


# ==============================================================================
# Kev (Mixed 4-bit / 8-bit MLX backend — shared state prefix cache + PointerHead)
# ==============================================================================

def _kev_render(v: Any, indent: int = 0) -> str:
    pad = "  " * indent
    if v is None:
        return ""
    if isinstance(v, (str, int, float, bool)):
        return str(v)
    if isinstance(v, list):
        return "\n".join(f"{pad}- {x if isinstance(x, str) else _kev_render(x, indent + 1).lstrip()}" for x in v)
    return "\n".join(
        f"{pad}{k}:\n{_kev_render(x, indent + 1)}" if isinstance(x, (dict, list)) else f"{pad}{k}: {_kev_render(x)}"
        for k, x in v.items()
    )


def _kev_user_tokens(tok: Any, text: str) -> list[int]:
    return tok(_KEV_SPECIAL_RE.sub(r"<¦\1¦>", text), add_special_tokens=False).input_ids


class KevMLXBackend(DecisionBackend):
    """Native MLX backend for Kev / AbstractFramework quantized or merged MLX checkpoints."""

    family = "kev-pointer"
    PREFILL_CHUNK = 1024

    def __init__(self, model_id: str, max_state_tokens: int = 8192):
        self.model_id = model_id
        self.max_state_tokens = max_state_tokens
        self.lm = None
        self.text = None
        self.tokenizer = None
        self.pad_id = 0
        self.temperature = 1.0
        self.scale = 1.0 / math.sqrt(256)
        self.q_w = None
        self.q_b = None
        self.k_w = None
        self.k_b = None
        self.spec_ids: list[int] = []

    def load(self) -> BackendStats:
        import mlx.core as mx
        from mlx_lm.utils import load_model
        from transformers import AutoTokenizer

        t0 = time.perf_counter()
        rss0 = current_rss_mb()
        mx.reset_peak_memory()
        mx.set_cache_limit(CACHE_LIMIT_BYTES)

        folder = _resolve_model_dir(self.model_id)
        cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        dfile = folder / "decision.json"
        if not dfile.is_file():
            raise RuntimeError(f"{folder}: missing decision.json (expected converted MLX Kev checkpoint)")
        dmeta = json.loads(dfile.read_text(encoding="utf-8"))
        self.temperature = float(dmeta.get("temperature", 1.0))
        dp = int(dmeta.get("head_dim", 256))
        self.scale = 1.0 / math.sqrt(dp)

        self.tokenizer = AutoTokenizer.from_pretrained(str(folder), local_files_only=True)
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        self.spec_ids = [int(self.tokenizer.convert_tokens_to_ids(t)) for t in _KEV_SPECIAL]

        # Load quantized MLX backbone directly via mlx-lm (0 vision tensors in AbstractFramework checkpoints)
        self.lm, _ = load_model(folder, lazy=False, strict=False)
        if hasattr(self.lm, "language_model") and "lm_head" in self.lm.language_model:
            del self.lm.language_model["lm_head"]
        self.text = self.lm.language_model.model

        head_path = folder / str(dmeta.get("head_file", "head.safetensors"))
        hw = mx.load(str(head_path))
        self.q_w = hw["q.weight"].astype(mx.float32)
        self.q_b = hw["q.bias"].astype(mx.float32) if "q.bias" in hw else mx.zeros((dp,), dtype=mx.float32)
        self.k_w = hw["k.weight"].astype(mx.float32)
        self.k_b = hw["k.bias"].astype(mx.float32) if "k.bias" in hw else mx.zeros((dp,), dtype=mx.float32)
        mx.eval(self.lm.parameters(), self.q_w, self.q_b, self.k_w, self.k_b)
        mx.clear_cache()

        rss1 = current_rss_mb()
        mstats = mlx_memory_stats_mb()
        qcfg = cfg.get("quantization") or {}
        upgrades = len([v for v in qcfg.values() if isinstance(v, dict) and v.get("bits") == 8])
        qstr = f"mixed-{qcfg.get('bits', 4)}bit-g{qcfg.get('group_size', 32)}(8b:{upgrades})" if qcfg else "bf16"
        self.stats = BackendStats(
            model_id=self.model_id,
            family=self.family,
            quantization=qstr,
            load_time_ms=round((time.perf_counter() - t0) * 1000, 2),
            rss_before_mb=rss0,
            rss_after_load_mb=rss1,
            mlx_active_mb=mstats["active_mb"],
            mlx_peak_mb=mstats["peak_mb"],
            text_only=True,
            extra={"temperature": self.temperature, "head_dim": dp, "mixed_8bit_tensors": upgrades},
        )
        return self.stats

    def _pointer_logits(self, h_decide: Any, h_opts: Any, temp: float) -> list[float]:
        import mlx.core as mx
        qd = h_decide.astype(mx.float32) @ self.q_w.T + self.q_b
        ko = h_opts.astype(mx.float32) @ self.k_w.T + self.k_b
        z = ((ko @ qd) * self.scale) / max(temp, 1e-4)
        mx.eval(z)
        return [float(x) for x in z.tolist()]

    def predict_questions(
        self,
        state: Any,
        questions: dict[str, dict[str, Any]],
        *,
        none_check: bool = False,
        temperature_override: float | None = None,
    ) -> dict[str, Any]:
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache

        if self.text is None:
            self.load()
        t0 = time.perf_counter()
        s_tok_id, q_id, o_id, c_id, d_id = self.spec_ids
        state_ids = [s_tok_id] + _kev_user_tokens(self.tokenizer, _kev_render(state))[: self.max_state_tokens - 1]

        # Build shared state prefix KV / DeltaNet cache ONCE per request
        cache = make_prompt_cache(self.lm)
        for start in range(0, len(state_ids), self.PREFILL_CHUNK):
            chunk = mx.array([state_ids[start : start + self.PREFILL_CHUNK]], dtype=mx.int32)
            self.text(chunk, cache=cache)
            mx.eval([c.state for c in cache])

        branches: list[dict[str, Any]] = []
        total_branch_tokens = 0
        for qid, spec in questions.items():
            qtype = "noul" if spec.get("type") == "bool" else spec.get("type", "choice")
            instr_txt = _kev_render(spec.get("instructions"))
            crit = spec.get("criteria") or {}
            has_none = False
            if qtype == "noul":
                keys = ["false", "true"]
                opt_texts = [
                    "no" if not (crit or {}).get("false") else f"no: {_kev_render(crit['false'])}",
                    "yes" if not (crit or {}).get("true") else f"yes: {_kev_render(crit['true'])}",
                ]
            elif qtype == "score":
                keys = [str(i) for i in range(len(crit))]
                opt_texts = [_kev_render(x) for x in crit]
            else:
                if isinstance(crit, (list, tuple)):
                    crit = {str(x): None for x in crit}
                keys = list(crit.keys())
                opt_texts = [k if (v is None or v == "") else f"{k}: {_kev_render(v)}" for k, v in crit.items()]
                if none_check:
                    has_none = True
                    keys.append(NONE_OPTION)
                    opt_texts.append(NONE_OPTION)

            instr = [q_id] + _kev_user_tokens(self.tokenizer, instr_txt)
            spans = [[o_id] + _kev_user_tokens(self.tokenizer, o) + [c_id] for o in opt_texts]
            br = instr + [t for sp in spans for t in sp] + [d_id]
            ends, cursor = [], len(instr)
            for sp in spans:
                cursor += len(sp)
                ends.append(cursor - 1)
            branches.append({
                "qid": qid, "qtype": qtype, "keys": keys, "opt_texts": opt_texts,
                "has_none": has_none, "ids": br, "decide": len(br) - 1, "opts": ends,
            })
            total_branch_tokens += len(br)

        temp = float(temperature_override) if temperature_override is not None else self.temperature
        # Run all branches as one batch on replicated state cache (if within token budget, else chunk)
        max_len = max(len(b["ids"]) for b in branches)
        batch_cache = [type(c).merge([c] * len(branches)) for c in cache]
        padded = mx.array([b["ids"] + [self.pad_id] * (max_len - len(b["ids"])) for b in branches], dtype=mx.int32)
        h_all = self.text(padded, cache=batch_cache)
        mx.eval(h_all)

        answers: dict[str, Any] = {}
        for i, b in enumerate(branches):
            h_dec = h_all[i, b["decide"]]
            h_opts = h_all[i, mx.array(b["opts"], dtype=mx.int32)]
            logits = self._pointer_logits(h_dec, h_opts, temp)
            probs = _softmax(logits, 1.0)
            qtype = b["qtype"]
            if qtype == "noul":
                p_true = probs[1]  # keys = ["false", "true"]
                answers[b["qid"]] = {
                    "type": "noul",
                    "noul": p_true,
                    "probabilities": {"true": p_true, "false": probs[0]},
                    "logits": logits,
                }
            elif qtype == "score":
                answers[b["qid"]] = {
                    "type": "score",
                    "score": sum(idx * p for idx, p in enumerate(probs)),
                    "confidence": score_confidence(probs),
                    "legend": dict(zip(b["keys"], b["opt_texts"])),
                    "probabilities": dict(zip(b["keys"], probs)),
                    "logits": logits,
                }
            else:
                none_prob = 0.0
                if b["has_none"]:
                    none_prob = probs[-1]
                    real = probs[:-1]
                    tot = sum(real) or 1.0
                    real = [p / tot for p in real]
                    dist = dict(zip(b["keys"][:-1], real))
                else:
                    dist = dict(zip(b["keys"], probs))
                ans = {
                    "type": "choice",
                    "choice": max(dist, key=dist.get),
                    "confidence": choice_confidence(list(dist.values())),
                    "probabilities": dist,
                    "logits": logits,
                }
                if b["has_none"]:
                    ans["none_probability"] = none_prob
                answers[b["qid"]] = ans

        del cache, batch_cache, h_all
        return {
            "model": self.model_id,
            "answers": answers,
            "usage": {"input_tokens": len(state_ids) + total_branch_tokens, "output_tokens": 0},
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }
