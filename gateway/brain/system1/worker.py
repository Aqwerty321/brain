"""Persistent local MLX worker HTTP server for Brain's System 1 Decision Engine.

Runs under .venvs/omlx/bin/python (where mlx / mlx-lm / transformers live) so the lightweight
gateway/CLI environment (.venvs/brain) stays fast and avoids importing MLX/PyTorch in short-lived hooks.

Endpoints (127.0.0.1:8011 by default):
  GET  /health      -> loaded model, RSS/MLX unified memory footprint, warm state
  POST /v1/predict  -> single or batched SystemOne questions inference (deterministic, single Metal thread)
  POST /v1/reload   -> reload model from config/system1.json without restarting brain-gateway
  POST /v1/unload   -> unload model weights and release MLX unified memory buffers
"""
from __future__ import annotations

import argparse
import asyncio
import gc
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
import uvicorn

from .backends import (
    DecisionBackend,
    KevMLXBackend,
    StartLuxMLXBackend,
    current_rss_mb,
    mlx_memory_stats_mb,
    peak_rss_mb,
)

log = logging.getLogger("brain.system1.worker")
CONFIG_PATH = Path.home() / "brain" / "config" / "system1.json"
TOKEN_PATH = Path.home() / ".brain" / "token"


def load_system1_config() -> dict[str, Any]:
    if CONFIG_PATH.is_file():
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return {
        "enabled": False,
        "family": "startlux",
        "model_id": "startlux-models/StartLux-Decision-v1.1-4B-Instant-MLX-4bit",
        "text_only": True,
        "worker_url": "http://127.0.0.1:8011",
    }


def _expected_token() -> str | None:
    if os.getenv("BRAIN_TOKEN"):
        return os.getenv("BRAIN_TOKEN")
    if TOKEN_PATH.is_file():
        return TOKEN_PATH.read_text(encoding="utf-8").strip()
    sec = Path.home() / "brain" / "config" / "secrets.env"   # the gateway's per-install token (rotate-token updates it)
    if sec.is_file():
        for line in sec.read_text(encoding="utf-8").splitlines():
            if line.startswith("BRAIN_TOKEN="):
                return line.split("=", 1)[1].strip().strip("'\"")
    return None


def _build_backend(cfg: dict[str, Any]) -> DecisionBackend:
    fam = str(cfg.get("family") or "startlux").lower()
    model_id = str(cfg.get("model_id") or "")
    max_state = int(cfg.get("max_state_tokens") or 8192)
    if fam.startswith("kev"):
        return KevMLXBackend(model_id=model_id, max_state_tokens=max_state)
    return StartLuxMLXBackend(
        model_id=model_id,
        text_only=bool(cfg.get("text_only", True)),
        max_state_tokens=max_state,
    )


class WorkerState:
    def __init__(self):
        # Single dedicated thread owns MLX command buffers/streams safely
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="brain-sys1-mlx")
        self.backend: DecisionBackend | None = None
        self.config: dict[str, Any] = {}
        self.started_at = time.time()
        self.requests_served = 0
        self.lock = asyncio.Lock()
        self.last_used = time.time()
        self.busy = 0

    def _load_sync(self, cfg: dict[str, Any]) -> dict[str, Any]:
        self._unload_sync()
        be = _build_backend(cfg)
        stats = be.load()
        # Run 1 tiny warm-up pass so MLX kernels compile immediately
        be.predict_questions(
            {"user_request": "warmup", "available_context": ""},
            {"warm": {"type": "noul", "instructions": "Ready?"}},
            none_check=False,
        )
        self.backend = be
        self.config = cfg
        return stats.__dict__

    def _unload_sync(self) -> None:
        if self.backend is not None:
            try:
                self.backend.close()
            except Exception:
                pass
            self.backend = None
        gc.collect()
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass

    async def ensure_loaded(self) -> DecisionBackend:
        if self.backend is not None:
            return self.backend
        async with self.lock:
            if self.backend is None:
                cfg = load_system1_config()
                await asyncio.get_running_loop().run_in_executor(self.executor, self._load_sync, cfg)
            return self.backend  # type: ignore[return-value]

    async def reload(self, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
        async with self.lock:
            target = cfg or load_system1_config()
            return await asyncio.get_running_loop().run_in_executor(self.executor, self._load_sync, target)

    async def unload(self) -> None:
        async with self.lock:
            await asyncio.get_running_loop().run_in_executor(self.executor, self._unload_sync)

    async def idle_unloader(self) -> None:
        """On demand (the user, 2026-12-14): the model loads on the first request and unloads after `idle_unload_s`
        (config/system1.json, default 600) without one, like the embedder and reranker in oMLX."""
        while True:
            await asyncio.sleep(30)
            ttl = float(load_system1_config().get("idle_unload_s", 600) or 0)
            if ttl and self.backend is not None and not self.busy and time.time() - self.last_used > ttl:
                await self.unload()
                log.info("System 1 unloaded after %.0f s idle (rss=%.1f MB)", time.time() - self.last_used, current_rss_mb())

    async def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.busy += 1
        try:
            return await self._predict(payload)
        finally:
            self.busy -= 1
            self.last_used = time.time()

    async def _predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        be = await self.ensure_loaded()
        loop = asyncio.get_running_loop()
        items = payload.get("items")
        none_check = bool(payload.get("none_check", True))
        temp_ov = payload.get("temperature_override")
        if items is not None:
            pairs = [(it.get("state", ""), it.get("questions", {})) for it in items]
            res = await loop.run_in_executor(
                self.executor,
                lambda: be.predict_batch(pairs, none_check=none_check, temperature_override=temp_ov),
            )
            self.requests_served += len(pairs)
            return {"results": res}
        state = payload.get("state", "")
        questions = payload.get("questions") or {}
        res = await loop.run_in_executor(
            self.executor,
            lambda: be.predict_questions(state, questions, none_check=none_check, temperature_override=temp_ov),
        )
        self.requests_served += 1
        return res


STATE = WorkerState()
app = FastAPI(title="Brain System 1 Decision Worker")


def _check_auth(x_brain_token: str | None) -> None:
    exp = _expected_token()
    if exp and x_brain_token != exp:
        raise HTTPException(status_code=401, detail="invalid X-Brain-Token")


@app.on_event("startup")
async def _startup() -> None:
    cfg = load_system1_config()
    asyncio.get_running_loop().create_task(STATE.idle_unloader())
    if cfg.get("preload", False) and cfg.get("model_id"):
        try:
            await STATE.ensure_loaded()
            log.info("System 1 preloaded model %s (rss=%.1f MB)", cfg.get("model_id"), current_rss_mb())
        except Exception as e:
            log.warning("System 1 startup preload failed (lazy load will retry): %s", e)


@app.get("/health")
async def health() -> JSONResponse:
    be = STATE.backend
    return JSONResponse({
        "ok": True,
        "loaded": be is not None,
        "model_id": be.model_id if be else STATE.config.get("model_id"),
        "family": be.family if be else STATE.config.get("family"),
        "quantization": be.stats.quantization if (be and be.stats) else None,
        "text_only": be.stats.text_only if (be and be.stats) else None,
        "rss_mb": current_rss_mb(),
        "peak_rss_mb": peak_rss_mb(),
        "mlx": mlx_memory_stats_mb(),
        "requests_served": STATE.requests_served,
        "uptime_s": round(time.time() - STATE.started_at, 1),
    })


@app.post("/v1/predict")
async def predict(request: Request, x_brain_token: str | None = Header(default=None)) -> JSONResponse:
    _check_auth(x_brain_token)
    body = await request.json()
    return JSONResponse(await STATE.predict(body))


@app.post("/v1/reload")
async def reload_model(request: Request, x_brain_token: str | None = Header(default=None)) -> JSONResponse:
    _check_auth(x_brain_token)
    raw = await request.body()
    cfg = json.loads(raw) if raw else None
    stats = await STATE.reload(cfg)
    return JSONResponse({"reloaded": True, "stats": stats})


@app.post("/v1/unload")
async def unload_model(x_brain_token: str | None = Header(default=None)) -> JSONResponse:
    _check_auth(x_brain_token)
    await STATE.unload()
    return JSONResponse({"unloaded": True, "rss_mb": current_rss_mb(), "mlx": mlx_memory_stats_mb()})


def main() -> None:
    ap = argparse.ArgumentParser(description="Brain System 1 MLX Decision Worker")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.getenv("BRAIN_SYS1_PORT", "8011")))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
