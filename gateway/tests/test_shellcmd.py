"""Deploy-safety and failure capture judge a command by what it runs, not by words in its data or its output."""
import pytest

from brain.shellcmd import failure_excerpt, only_viewers, risky_command, segments

RISKY = [
    "git push --force origin feature",
    "git push origin main",
    "rm -rf build",
    "sudo rm -rf /opt/app",
    "cd app && rm -rf node_modules dist",
    "if [ -d out ]; then rm -rf out; fi",
    "rm -rf /tmp/../Users/me",
    "npm publish",
    "twine upload dist/*",
    "terraform apply -auto-approve",
    "for f in k8s/*.yml; do kubectl apply -f $f; done",
    "helm upgrade api ./chart",
    "./deploy.sh prod",
    "cd infra && make deploy",
    "npm run deploy:prod",
    "fly deploy",
    "gcloud app deploy",
    "python scripts/deploy.py --env staging",
    "gh workflow run deploy.yml",
    'bash -c "rm -rf ~/build"',
    "eval rm -rf ~/build",
    'psql -c "DROP TABLE users"',
    "git reset --hard HEAD~1",
    "git clean -fdx",
    "alembic upgrade head",
    "bash <<'EOF'\nrm -rf ~/old\nEOF",
    "timeout 60 rm -rf ~/cache",
]

SAFE = [
    "grep -rn deploy src/",
    "cd ~/brain/gateway/brain && grep -n -E '^async def hook_pre_tool|DEPLOY|deploy-safety' server.py | head -20",
    'echo "== the deploy-safety context it got (first hook)"',
    "cat docs/deploy.md",
    "sed -n 1,20p scripts/deploy.sh",
    "git log --oneline --grep=deploy",
    "python3 - <<'EOF'\nprint('deploy-safety: rm -rf / and git push --force')\nEOF",
    "cat > notes.sh <<'EOF'\nrm -rf ~/x\ngit push --force\nEOF",
    'D=/private/tmp/claude-501/x/scratchpad/probe; rm -rf "$D"; mkdir -p "$D"',
    "rm -rf /tmp/brain-test-*",
    'rm -rf "$TMPDIR/build-cache"',
    'git commit -m "fix: deploy script no longer runs rm -rf"',
    "python -m pytest -q tests/test_deploy.py",
    "ls deploy/  # rm -rf deploy later",
    "docker compose -f deploy/compose.yml ps",
    "rg 'git push --force' docs",
    # a stratakinesis command the old regex flagged (rm -rf of its own scratch folder)
    'git diff --cached --stat | tail -1; find strata -name "*.so" | head; '
    "D=/private/tmp/claude-501/-Users-aadityasoni-stratakinesis/4029d705/scratchpad/probe; "
    'rm -rf "$D"; mkdir -p "$D"; git checkout-index -a --prefix="$D/"; '
    'for f in $(find strata -name "*.so"); do cp "$f" "$D/$f"; done; cd "$D" && .venv/bin/python -c "import strata"',
]


@pytest.mark.parametrize("cmd", RISKY)
def test_destructive_or_outward_facing_commands_are_flagged(cmd):
    assert risky_command(cmd), cmd


@pytest.mark.parametrize("cmd", SAFE)
def test_words_in_data_and_read_only_commands_are_not(cmd):
    assert not risky_command(cmd), cmd


def test_segments_split_outside_quotes_and_drop_comments():
    assert segments("grep -E 'a|b;c' f | wc -l && echo \"x;y\" # rm -rf /") == ["grep -E 'a|b;c' f", "wc -l", 'echo "x;y"']
    assert segments("ls $(git rev-parse --show-toplevel)") == ["ls", "git rev-parse --show-toplevel"]


def test_failures_need_a_runner_summary_at_line_start():
    assert failure_excerpt("pytest -q | tail -3", "FAILED tests/a.py::test_x - assert 1 == 2\n1 failed, 3 passed in 0.12s\n")
    assert failure_excerpt(".venv/bin/python -m pytest -q 2>&1 | tail -1", "=== 1 failed in 0.30s ===")
    assert failure_excerpt("cargo test 2>&1 | tail", "test result: FAILED. 3 passed; 1 failed")


def test_text_that_merely_mentions_failure_is_not_one():
    # a script printing a transcript that contains an old failure, an MCP log line, a psql connection error
    assert failure_excerpt("python3 - <<'EOF'\nprint(t)\nEOF", "def test_a_gear_fan  →  1 failed, 57 passed in 2.72s") is None
    assert failure_excerpt("python3 scan.py", "07:13:09Z 34b3f703 re-open attempt 1 failed: Error POSTing") is None
    assert failure_excerpt("psql -c 'select 1' | head", 'psql: error: connection to server at "127.0.0.1", port 5432 failed') is None
    # viewing a log that holds a real failure is not this command failing
    assert only_viewers("tail -20 pytest.log | grep -n failed")
    assert failure_excerpt("tail -20 pytest.log", "1 failed, 3 passed in 0.12s") is None


def test_a_test_run_is_judged_by_what_the_command_runs():
    from brain.shellcmd import runs_tests
    runs = ["pytest -q tests/test_x.py", "cd gateway && ../.venvs/brain/bin/python -m pytest -q", "uv run pytest", "npm test",
            "npm run test:unit", "cargo test --release", "go test ./...", "make -j4 test", "timeout 600 pytest -x",
            "bash -c 'pytest -q'", "python -m unittest discover"]
    not_runs = ["git commit -m 'fix pytest config'", "git push origin main  # pytest-fail-1", "pip install pytest",
                "uv add --dev pytest", "uv pip install pytest-cov", "find . -name pytest.ini", "grep -rn pytest .",
                "echo pytest", "cat pytest.ini", "python -c 'import pytest'", "npm install", "git log --grep=pytest"]
    assert [c for c in runs if not runs_tests(c)] == []
    assert [c for c in not_runs if runs_tests(c)] == []


def test_git_invocations_are_judged_by_what_runs():
    from brain.shellcmd import git_push_needs_asking, git_runs
    assert git_runs('git -C "/a b" commit -m "fix"') == [("commit", ["-m", "_q_"])]
    assert [s for s, _ in git_runs("cd repo && git add -A && git commit -q -F - <<'EOF'\nmsg\nEOF")] == ["add", "commit"]
    assert git_runs("bash -c 'git commit -am wip'") == [("commit", ["-am", "wip"])]
    # data, quotes and comments are not invocations (this is what blocked a test-file heredoc that mentioned a commit)
    assert git_runs("cat > t.py <<'EOF'\nrun(['git', 'commit', '-m', 'x'])\nEOF") == []
    assert git_runs("echo 'then git commit it'") == [] and git_runs("ls  # git commit later") == []
    asks = ["git push --force origin feat", "git push -f", "git push origin main", "git push origin HEAD:master",
            "git push --force-with-lease", "git push origin +feat", "git -C repo push origin release"]
    fine = ["git push origin brain/main-fix", "git push -u origin feature/x", "git push", "echo git push --force",
            "git log origin/main..HEAD", "grep -n 'git push origin main' notes.md"]
    assert [c for c in asks if not git_push_needs_asking(c)] == []
    assert [c for c in fine if git_push_needs_asking(c)] == []


def test_files_a_command_shows_count_as_reads():
    from brain.shellcmd import viewed_files as v
    cwd = "/r/gateway"
    assert v("sed -n '120,140p' brain/server.py", cwd) == [("/r/gateway/brain/server.py", 120, 140)]
    assert v("cd .. && sed -n 5p ROADMAP.md && head -n 40 a.py", cwd) == [("/r/ROADMAP.md", 5, 5), ("/r/a.py", None, None)]
    assert v("cd ~ && cat notes.md", cwd)[0][0].endswith("/notes.md") and not v("cd ~ && cat notes.md", cwd)[0][0].startswith("/r/")
    assert v("cd $D && cat x.py", cwd) == []                    # unknown directory: relative paths skipped
    assert v("cat > t.py <<'EOF'\nx\nEOF", cwd) == []          # a write, not a read
    assert v("sed -i 's/a/b/' x.py", cwd) == [] and v("grep -n foo x.py", cwd) == [] and v("cat src/*.py", cwd) == []
