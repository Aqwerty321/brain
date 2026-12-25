# brain

**Local memory, code navigation and guardrails for AI coding agents, running on one 24 GB Mac.**

Coding agents forget what was decided yesterday, grep their way around a codebase they have already read, and will say "done" without running the tests. brain is the layer I run underneath mine to fix that. It is a single MCP server, plus a set of hooks, that gives Claude Code, Codex and other MCP clients the same long-term memory, the same precise code graph and the same safety rules.

Every model it uses runs locally on Apple silicon, and every service binds to `127.0.0.1`. It currently serves five repositories, including its own.

| | Measured result |
|---|---|
| **Code search** | nDCG@10 **0.852**, recall@10 **0.935** on 153 questions; p50 140 ms, p95 527 ms |
| **Memory recall** | right answer in the top 3 for **89%** of questions on two of three repos (58% on the third); p50 about 400–450 ms |
| **Updated facts** | newest value ranked first in 6 of 8 LongMemEval questions, up from 3 of 8 with reranking alone |
| **Memory use** | 1.9 GB idle, 8.0 GB with the search models loaded, 10.6 GB with the decision model too; the steady budget is 12 GB |
| **Tests** | 226 passing |

Unless a line says otherwise, the numbers here come from [EVAL.md](EVAL.md), [docs/system1.md](docs/system1.md) and `brain doctor`. EVAL.md records the method, the date and the result of each experiment, including the ones that failed.

**Contents:** [What it does](#what-it-does) · [Architecture](#architecture) · [What I learned about models](#what-i-learned-about-models) · [What I learned about coding agents](#what-i-learned-about-coding-agents) · [How it was built](#how-it-was-built) · [Results in full](#results-in-full) · [Limitations](#limitations) · [Running it](#running-it)

## What it does

**Finds code without grep loops.** `code_context` takes a symbol, a stack trace, "what calls X", "what breaks if I change X" or a plain question. It answers with exact line ranges that have been checked against the file on disk, so the agent knows whether a span is `fresh`, `stale` or `moved`. The graph comes from real language indexers (SCIP for Python, C/C++ and Rust), with tree-sitter definitions for other languages.

**Names the tests that matter.** A coverage map links each executed line to the tests that ran it: 1,772 tests and 32,560 lines for one repo, built in 68 seconds. Asking what a change could break returns the pytest IDs to run.

**Remembers decisions.** `recall` searches memories, code and docs in parallel, then reranks them once. Memories have a status: anything an agent stores is *provisional* until it is approved or has gone a week without objection, and a replaced decision is kept but ranked lower.

**Survives context compaction.** Before the conversation is compacted, a hook saves the plan, the files touched and the failing commands. The next context starts with them.

**Holds the agent to its work.** If an agent edits code and tries to stop without running tests, it is stopped once and asked to run them or say that it didn't. A commit with a secret in the staged diff is refused. Deploys, migrations and force-pushes bring up the repo's own rules first.

**Resists memory poisoning.** A session that read untrusted content, such as a web page, has its memories quarantined until a person reviews them. This works by tracking where content came from, not by asking a model whether text looks malicious.

## Architecture

```mermaid
flowchart TB
    agents["Claude Code, Codex, other MCP clients"]
    gateway["brain gateway :7777<br/>14 MCP tools, 8 hook events, event worker"]
    memory["Hindsight :8888<br/>memory banks: global and per repo"]
    s1["System 1 worker :8011<br/>4B decision model"]
    pg[("Postgres 18 + pgvector<br/>code graph, chunks, vectors, docs, memory")]
    omlx["oMLX :8000<br/>embedder, reranker, extraction LLM"]

    agents -->|"MCP and hooks"| gateway
    gateway --> memory
    gateway --> s1
    gateway --> pg
    gateway --> omlx
    memory --> pg
    memory --> omlx
```

A search goes through these steps:

1. **Route.** Deterministic rules decide whether this is a symbol lookup, a caller query, a stack trace or an open question. Exact lookups go straight to the graph.
2. **Search in parallel.** Open questions run through BM25, symbol matching and dense vectors, and the results are combined with reciprocal rank fusion.
3. **Rerank only when needed.** If two independent searches already agree on the top result, the reranker is skipped. That took the p50 from 416 ms to 147 ms with no loss of quality.
4. **Check against disk.** Returned spans are compared with the current file before the agent sees them.

| Layer | Built with |
|---|---|
| Gateway, CLI and hooks | Python 3.13, MCP, asyncio |
| Storage | Postgres 18, pgvector (HNSW, half precision), 14 SQL migrations |
| Code graph | SCIP (scip-python, scip-clang, rust-analyzer), tree-sitter, my [GraphKV engine](https://github.com/Aqwerty321/GraphKV-Engine) |
| Models | MLX through [oMLX](https://github.com/jundot/omlx), all loaded on demand and unloaded when idle |
| Memory extraction | [Hindsight](https://github.com/vectorize-io/hindsight), running on a local LLM |
| Operations | launchd services, nightly reindex and backup, weekly restore test, `brain doctor` |

## What I learned about models

Each model was chosen by testing it inside the real pipeline, on this machine. Standalone rankings didn't always hold up there.

| Job | Chosen | Rejected, and why |
|---|---|---|
| Embeddings | Qwen3-Embedding-4B, 8-bit | **Qwen3-Embedding-8B** won the standalone test (nDCG 0.625 against 0.572) but lost in the full pipeline (0.842 against 0.852) |
| Reranking | Qwen3-Reranker-0.6B | **The 4B version** gained 0.017 nDCG for 7× the latency. **zerank-2** tied the 0.6B at 3× the memory |
| Fact extraction | Qwen3.5-9B, 4-bit | **Qwen3-14B** peaked at 18 GB and finished 7 of 10 documents, against 9 of 10. **Gemma-4-12B** didn't fit in memory |
| Fast routing decisions | StartLux-4B, 4-bit | **Kev-4B** scored lower on intent (0.77 against 0.85) and agent decisions (0.39 against 0.78) |

- **Test the pipeline, not the model.** Fusion and reranking hide much of the difference between embedders: from the 0.6B to the 8B, the full pipeline's nDCG moved by only 0.02.
- **Relevance is not recency.** A reranker scored an outdated fact 0.9993 and its correction 0.9957. Adding a small preference for newer memories raised first-place accuracy from 0.38 to 0.75, on a small set of 8 questions.
- **Don't trust a small model's score on synthetic data.** The decision model got 85% of intents right on a generated test set. On 81 queries that agents had really sent, it wanted to skip retrieval for 26 of them, and all 26 needed it. It is now used only as advice unless its confidence is high, which brought wrong skips on those queries to zero.
- **A timeout can look like a bad model.** The 9B's only failure was a 120-second limit designed for cloud APIs. All 36 of its completions had finished normally.

## What I learned about coding agents

**More subagents can mean more waste.** One session launched 196 subagents and used up a whole plan window. The transcripts showed 13,485 tool calls and 113 million characters of output, with one file read by 79 different agents. Every subagent now starts with a short brief that lists what its siblings have already read, and the orchestrator is told the running cost before it launches more.

**Passing tests are not a review.** A second coding agent added the decision model and the index-sync code, and 198 tests passed. A follow-up review with Claude Code, plus fresh measurements, found:
- every open-ended code search crashed on a missing import, which the tests and evals both bypassed;
- the new model server accepted requests without a token;
- the new routing step added 770 ms per search and changed the outcome of 0 of 8 queries;
- a benchmark claiming large token savings was simulated, so I don't count it as evidence.

The first two were fixed, and the routing step is off by default.

**Vague prompts were not the expensive ones.** The theory was that loosely written briefs make subagents read more. Across 247 real subagents, both ways of predicting that did worse than chance (AUROC 0.32 and 0.35): detailed briefs usually came with the biggest tasks. The warning built on that idea is switched off.

**Ideas that didn't survive measurement**

| Idea | Result |
|---|---|
| Add graph neighbours (PageRank) to code search | MRR fell from 0.825 to 0.810; off |
| Batch the reranker | 1.1–1.2× faster, but the top 10 changed on 18 of 40 queries; reverted |
| Replace pgvector with a compressed index | Faster search, but recall fell 2.4% and search was already under 5 ms; not adopted |
| Give doc summaries the same weight as titles | Helped the docs test but cut recall on another repo from 0.811 to 0.671; weight lowered |

**A bug worth describing.** The model server unloaded a 9B model while other requests were running and never gave back about 7.7 GB. The Mac began to swap, a test run hung for 16 minutes, and database transactions stayed open for 47. A [watchdog](gateway/brain/omlx_guard.py) now compares the server's real memory footprint with what its loaded models need, and restarts it only when it is idle, over the limit twice in a row, and no heavy job is running.

## How it was built

I wrote the [original brief](brain-master-prompt.md), set the memory and latency budgets, and made the calls where quality traded against speed. Claude Code wrote most of the code: almost every commit names it as co-author. A second agent contributed the decision-model work, reviewed as described above.

The rules that kept that workable:

- **Every change needs an eval result, or it is reverted.** A weekly job reruns the evals and appends the results to EVAL.md, whether they went up or down.
- **Benchmark last, on an idle machine.** `brain pause` stops the services and `brain quiet-check` confirms that the machine is quiet before anything is timed.
- **Record where reality differed from the plan.** [NOTES.md](NOTES.md) covers that, and [PATCHES.md](PATCHES.md) lists every change to a forked project with its measured effect.

## Results in full

From the weekly self-evaluation of 2026-12-23:

| Suite | Questions | Result | p50 / p95 |
|---|---|---|---|
| Code search | 153 | recall@10 0.935 · nDCG@10 0.852 · MRR 0.825 | 140 / 527 ms |
| Recall, stratakinesis | 27 | hit@1 0.74 · hit@3 0.89 · MRR 0.82 | 427 / 446 ms |
| Recall, GraphKV | 26 | hit@1 0.77 · hit@3 0.89 · MRR 0.82 | 399 / 415 ms |
| Recall, brain | 26 | hit@1 0.39 · hit@3 0.58 · MRR 0.52 | 446 / 460 ms |
| Docs search | 41 | hit@1 0.54 · hit@3 0.63 · MRR 0.63 | 3 ms p50 |

How code search improved on the same 153 questions:

| Pipeline | nDCG@10 | recall@10 | p50 |
|---|---|---|---|
| Keyword and symbol search only | 0.725 | 0.843 | 7 ms |
| Plus 4B embeddings | 0.826 | 0.915 | 129 ms |
| Plus reranking every query | 0.852 | 0.935 | 416 ms |
| **Plus skipping the reranker when searches agree** | **0.852** | **0.935** | **147 ms** |

## Limitations

- **The test sets are small, and partly machine-written.** They hold 26 to 153 questions each. A local LLM wrote the open-ended code questions and the docs questions, and templates produced the rest of the code set.
- **Real use scores lower than the test sets.** In the week to 2026-12-15, agents went on to open or edit one of the returned results in 55% of the 40 searches that could be judged.
- **brain is worst at recalling itself.** Its own recall set has slipped from 0.65 to 0.58 hit@3 since November, and I haven't fixed that yet.
- **Peak memory is over budget on paper.** On 2026-12-25 `brain doctor` put the sum of the services' lifetime peaks at 19.3 GB, against an 18 GB budget. That is an upper bound, because the peaks need not coincide.
- **The first search after an idle spell is slow,** at about 1.9 seconds, while the models load.
- **The full offline test is still to be run.** A rehearsal with the network on passed every step and found no external connections, but the run with Wi-Fi off hasn't been done.

## Running it

This is my working setup, not a packaged product. A fresh clone won't run as it stands: paths assume `~/brain` on an Apple silicon Mac, and the forked projects in `vendor/`, the model weights and the virtual environments aren't in this repository. [NOTES.md](NOTES.md) lists the pinned upstream commits, and [PATCHES.md](PATCHES.md) describes the patches on top of them.

On a machine that is set up:

```bash
brain install          # services, MCP entries, hooks and skills
brain add-repo PATH    # index a repository and create its memory bank
brain doctor           # health, memory budget, network exposure, index and backup age
brain eval all         # rerun the evaluations
```

To run the tests, which need the local Postgres database:

```bash
cd gateway && python -m pytest -q
```

| Where to look | What's there |
|---|---|
| [docs/reference.md](docs/reference.md) | Every tool, hook and command |
| [EVAL.md](EVAL.md) | Every experiment and its result |
| [docs/code-layer.md](docs/code-layer.md) | How the code graph and search work |
| [docs/system1.md](docs/system1.md) | The decision model and its benchmark |
| [ROADMAP.md](ROADMAP.md) | What's done, what's next and what was ruled out |
| [gateway/](gateway/) and [eval/](eval/) | The code, and the evaluation harness with its datasets |

## License

[MIT](LICENSE). It covers the code in this repository; the forked projects, models and tools it runs on keep their own licenses.
