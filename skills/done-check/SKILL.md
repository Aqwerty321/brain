---
name: done-check
description: Self-review before declaring a coding task done. Lists what changed and its blast radius, runs the affected tests and the repo's checks, checks recorded decisions and constraints, and reports verified vs unverified honestly. Use before saying a code change is complete, before committing, or when the user asks "are we done?" / "is it ready?".
---

# /done-check

Do every step and report each one. Skipping a step is allowed only if you say so.

1. **What changed:** `code_context("what changed since HEAD", repo=…)` (or since the branch base). List the changed files and symbols.
2. **Blast radius:** for each changed public symbol, `code_context("what breaks if I change <symbol>")`. Collect the dependents and the test list.
3. **Run checks:**
   - the affected tests first;
   - then the repo's lint, typecheck and test commands from the session brief / repo profile.

   Show the failing output if anything fails, and fix it or report it.
4. **Decisions and constraints:** `recall("decisions and constraints about <changed areas>")`. Flag anything the change contradicts.
5. **Hygiene:**
   - no debug prints or TODOs left behind unintentionally;
   - no secrets in the diff;
   - docs and CHANGELOG updated if the repo expects it.
6. **Remember:** `retain` any new decision, constraint or gotcha discovered, with the why.
7. **Report:** a short table of what was verified (ran, passed) vs not verified (and why). Never claim more than was run.
