---
name: release-check
description: Safety checklist before any deploy, publish, release, tag, migration or other outward-facing or hard-to-reverse operation. Gathers the repo's runbook and constraints from brain, verifies the tree and tests, and requires explicit user confirmation. Use whenever about to deploy, publish a package, create a release or tag, run database migrations, or push to protected branches.
---

# /release-check

1. **Runbook:** `recall("release / deploy / publish procedure and past incidents", repo=…)`. Follow the recorded procedure. If none exists, say so and propose one; don't improvise silently.
2. **Tree:** `git status` (clean?), the current branch, how far it is ahead of or behind the remote, and that the release commit is the intended one.
3. **Verification:** run the full test suite plus lint/typecheck from the repo profile. All must pass, or the user must explicitly accept a failure.
4. **Version and notes:** the version is bumped where the repo keeps it, the CHANGELOG/release notes are updated, and the tag name is correct.
5. **Secrets and config:** no credentials in the diff; environment-specific config is correct for the target.
6. **Reversibility:** state how to roll back (previous tag/version, down-migration, redeploy command). If it can't be rolled back, say so clearly.
7. **Confirm:** present the exact commands to be run and wait for the user's explicit "yes". Then run them, and report the outcome faithfully.
8. **Remember:** `retain` the procedure (kind=fact) and any incident or gotcha (kind=observation), so the next release is faster and safer.
