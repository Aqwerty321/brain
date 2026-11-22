---
name: bootstrap
description: Bring the current repository into brain (Claude's local memory and code navigator). Index code and docs, build the repo profile, backfill ADR decisions, repo rules and past sessions, then summarise what is now known. Use when starting work in a repo brain hasn't seen, when the session-start brief says the repo isn't indexed, or when the user asks to bootstrap or set up brain for a repo.
---

# /bootstrap

1. Run `~/brain/bin/brain bootstrap --dry-run .` and read the plan: languages, build/test/lint commands, CI steps, and what will be backfilled (ADR decisions, AGENTS/CONTRIBUTING rules, past sessions).
2. If the plan looks right, run `~/brain/bin/brain bootstrap .`. Indexing a few hundred files takes under a minute. Backfilled memories are retained in the background as *provisional*.
3. Verify with the brain tools, passing the slug the command printed as `repo=`:
   - `code_context("outline of <a central file>")`
   - `recall("decisions and constraints for this repo")`
4. Report to the user, concisely:
   - what was indexed (files, symbols, docs);
   - the repo commands found;
   - how many decisions, rules and sessions were backfilled;
   - anything that failed or looked wrong (e.g. no test command found, indexer errors).
5. Do not modify the repository itself. Bootstrap only reads it.
