"""Shell-command classification for brain's hooks.

Two questions about a Bash command a session is about to run, or just ran:
  risky_command(cmd)          is it destructive or outward-facing? (PreToolUse deploy-safety context)
  failure_excerpt(cmd, out)   did its own output report a failing test run? (PostToolUse -> code.failures)

Both used to match words anywhere, so `grep -n deploy`, `echo "deploy-safety"` and a script that printed a
transcript containing "1 failed" all counted: the warning fired on read-only work, and "recent failures" listed
commands that had succeeded. Here a command is judged by what it would execute:
  - heredoc bodies fed to an interpreter (python3 -, cat > file) are data; fed to a shell or SQL client they run;
  - quoted arguments of ordinary commands are data (grep patterns, echo text, commit messages);
  - read-only viewers (cat, grep, sed, ls, ...) never count, and comments are dropped;
  - `rm -rf` of a temp path (/tmp, /private/tmp, /var/folders, or a variable set to one) is routine;
  - a failure must be a test runner's own summary line, at the start of a line.
"""
from __future__ import annotations

import os
import re

# Commands that only read, print or navigate. A simple command run by one of these is never risky, and output from
# a command line made only of these (cat a log, grep a transcript) is not a failure of that command.
VIEWERS = frozenset(
    "cat bat less more head tail grep egrep fgrep rg ag ack sed awk cut sort uniq wc tr jq yq ls tree file stat "
    "echo printf print diff cmp which type whence man column nl od xxd hexdump strings true false test [ [[ cd "
    "pushd popd pwd export set unset source . read sleep date basename dirname realpath readlink md5 shasum "
    "sha256sum du df ps pgrep lsof history alias for case vim nvim nano emacs code subl open".split())
# Prefixes that run the word after them as the command (shell keywords included: `then rm -rf x`).
WRAPPERS = frozenset("sudo env time nohup exec command builtin nice caffeinate xargs timeout gtimeout do then else "
                     "elif if while until ! { local readonly".split())
WRAPPER_FLAGS_WITH_VALUE = frozenset({"-u", "-g", "-n", "-s", "-k", "-I", "-L", "-P"})
# Their quoted arguments are commands they execute: sh -c "...", ssh host '...', eval "...".
SHELLS = frozenset("sh bash zsh dash ksh fish ssh eval".split())
# Their quoted arguments are statements they run: psql -c "DROP TABLE ...".
SQL_CLIENTS = frozenset("psql mysql sqlite3 duckdb".split())
# A heredoc fed to these is executed; fed to anything else (python3 -, cat > file, tee) it is data.
HEREDOC_EXEC = re.compile(r"(?:^|[\s/|])(?:ba|z|da|k)?sh\b|\b(?:ssh|psql|mysql|sqlite3|duckdb)\b")
HEREDOC = re.compile(r"<<-?[ \t]*(['\"]?)([A-Za-z_][\w.-]*)\1([^\n]*)\n(.*?)^[ \t]*\2[ \t]*$", re.S | re.M)
QUOTED = re.compile(r"'[^']*'|\"(?:[^\"\\]|\\.)*\"")
ASSIGN = re.compile(r"^[A-Za-z_]\w*=")
ASSIGNMENT = re.compile(r"([A-Za-z_]\w*)=(['\"]?)([^'\"\s]*)\2")
VAR = re.compile(r"\$\{?([A-Za-z_]\w*)\}?")
RISKY = re.compile(
    r"\bgit\s+push\b.*(--force|-f\b|--mirror)|\bgit\s+push\b.*\b(main|master|release)\b|"
    r"\b(npm|pnpm|yarn)\s+publish\b|\btwine\s+upload\b|\bcargo\s+publish\b|\bgh\s+release\s+create\b|"
    r"\b(terraform|tofu)\s+(apply|destroy)\b|\bkubectl\s+(apply|delete|rollout)\b|\bhelm\s+(upgrade|install|uninstall)\b|"
    r"\b(alembic|prisma|flyway|liquibase)\b.*\b(upgrade|downgrade|migrate|deploy)\b|\bDROP\s+(TABLE|DATABASE|SCHEMA)\b|"
    r"\bgit\s+reset\s+--hard\b|\bgit\s+clean\s+-[a-z]*f", re.I)
# Tools whose subcommand or target can be a deploy: make deploy, npm run deploy:prod, fly deploy, gcloud app deploy,
# gh workflow run deploy.yml, uv run scripts/deploy.py, bash deploy.sh.
DEPLOY_CLIS = frozenset(
    "make just task rake mix npm pnpm yarn bun npx uv poetry pipenv hatch tox nox fly flyctl vercel netlify firebase "
    "serverless sls gcloud eb cap dokku heroku kamal wrangler cdk sam pulumi ansible-playbook docker az aws gh "
    "skaffold railway doctl python python3 node deno ruby perl bash sh zsh".split())
DEPLOY_WORD = re.compile(r"deploy(?:$|[-_:.])", re.I)  # deploy, deploy.sh, deploy-prod, deploy:prod (not test_deploy)
TEMP_ROOTS = ("/tmp/", "/private/tmp/", "/var/folders/", "/private/var/folders/")
FAILURE_LINE = re.compile(
    r"^(?:=+ )?\d+ (?:failed|errors?)\b|^(?:FAILED|ERROR) \S+::|^Traceback \(most recent call last\):|"
    r"^Tests:\s+\d+ failed|^test result: FAILED|^--- FAIL: |^FAIL\t", re.M)
FAILURE_DETAIL = re.compile(r"failed|FAILED|Error|^E ")


def segments(cmd: str) -> list[str]:
    """The simple commands of a command line: split at ; | & && || newlines ( ) ` $( outside quotes, comments dropped."""
    out: list[str] = []
    buf: list[str] = []
    quote = ""
    i, n = 0, len(cmd)
    while i < n:
        ch = cmd[i]
        if quote:
            buf.append(ch)
            if ch == "\\" and quote == '"' and i + 1 < n:
                buf.append(cmd[i + 1])
                i += 1
            elif ch == quote:
                quote = ""
        elif ch == "\\" and i + 1 < n:
            buf.append(cmd[i:i + 2])
            i += 1
        elif ch in "'\"":
            quote = ch
            buf.append(ch)
        elif ch == "#" and (not buf or buf[-1][-1:].isspace()):
            while i < n and cmd[i] != "\n":
                i += 1
            continue
        elif ch in ";|&\n()`" or (ch == "$" and cmd[i + 1:i + 2] == "("):
            out.append("".join(buf))
            buf = []
            if ch == "$":
                i += 1
        else:
            buf.append(ch)
        i += 1
    out.append("".join(buf))
    return [s.strip() for s in out if s.strip()]


def _strip_data_heredocs(cmd: str) -> str:
    """Drop the bodies of heredocs that are data (python3 - <<EOF, cat > f <<EOF); keep ones a shell/SQL client runs."""
    def repl(m: re.Match) -> str:
        line = cmd[cmd.rfind("\n", 0, m.start()) + 1:m.start()]
        feeder = re.split(r"&&|\|\||[;|]", line)[-1]
        if HEREDOC_EXEC.search(feeder) or HEREDOC_EXEC.search(m.group(3)):
            return m.group(0)
        return f"<<{m.group(2)}{m.group(3)}\n"
    return HEREDOC.sub(repl, cmd)


def _words(seg: str) -> tuple[str, list[str]]:
    """(command name, its arguments) of a simple command, past assignments, wrappers (sudo, timeout 30, ...) and
    shell keywords (then, do, ...)."""
    words = seg.split()
    i = 0
    while i < len(words):
        w = words[i]
        if ASSIGN.match(w):
            i += 1
        elif os.path.basename(w.strip("'\"")) in WRAPPERS:
            i += 1
            while i < len(words) and (words[i].startswith("-") or re.fullmatch(r"\d+[smhd]?", words[i])):
                i += 2 if words[i] in WRAPPER_FLAGS_WITH_VALUE else 1
        else:
            break
    if i >= len(words):
        return "", []
    return os.path.basename(words[i].strip("'\"")), words[i + 1:]


def _resolve(word: str, assigns: dict[str, str]) -> str:
    return VAR.sub(lambda m: assigns.get(m.group(1), m.group(0)), word.strip("'\""))


def _assignments(text: str) -> dict[str, str]:
    """NAME=value set by plain assignments in this command line, to resolve rm targets like "$D"."""
    out = {"TMPDIR": "/tmp"}
    for seg in segments(text):
        for w in seg.split():
            if w in ("export", "local", "readonly"):
                continue
            m = ASSIGNMENT.fullmatch(w)
            if not m:
                break
            out[m.group(1)] = _resolve(m.group(3), out)
    return out


def _rm_rf_outside_temp(name: str, args: list[str], assigns: dict[str, str]) -> bool:
    if name != "rm":
        return False
    short = "".join(a[1:] for a in args if a.startswith("-") and not a.startswith("--"))
    if not (("r" in short.lower() or "--recursive" in args) and ("f" in short or "--force" in args)):
        return False
    targets = [_resolve(a, assigns) for a in args if not a.startswith("-")]
    return bool(targets) and not all(t.startswith(TEMP_ROOTS) and ".." not in t and "$" not in t for t in targets)


def _deploys(name: str, args: list[str]) -> bool:
    if "deploy" in name.lower() and not name.lower().startswith("test"):
        return True  # ./deploy.sh, deploy-prod, kamal-deploy
    if name in DEPLOY_CLIS:
        plain = [a for a in args if not a.startswith("-")][:4]
        return any(DEPLOY_WORD.match(os.path.basename(a)) for a in plain)
    return False


def risky_command(cmd: str, _depth: int = 0) -> bool:
    """Would this command line delete, publish, deploy, migrate or rewrite shared history?"""
    text = _strip_data_heredocs(cmd or "")
    assigns = _assignments(text)
    for seg in segments(text):
        name, args = _words(seg)
        if not name or name in VIEWERS:
            continue
        if name in SHELLS and _depth < 2:
            inner = [q[1:-1] for q in QUOTED.findall(seg)]
            if name == "eval":
                inner.append(QUOTED.sub(" ", " ".join(args)))
            if any(risky_command(t, _depth + 1) for t in inner):
                return True
        bare = seg if name in SQL_CLIENTS else QUOTED.sub(" ", seg)
        if RISKY.search(bare) or _rm_rf_outside_temp(name, args, assigns):
            return True
        if _deploys(name, QUOTED.sub(" ", " ".join(args)).split()):
            return True
    return False


# A test run, matched against what a simple command executes (its name and unquoted arguments), so a commit message,
# a comment, `pip install pytest` or `find . -name pytest.ini` is not one.
TEST_CMD = re.compile(r"\b(pytest|py\.test|unittest|tox|nox|npm (run )?test|pnpm (run )?test|yarn test|vitest|jest|cargo test|go test|"
                      r"make (test|check)|ctest|mvn test|gradle test|rspec|phpunit|swift test|bazel test|mix test)\b")
NOT_RUNNERS = frozenset("pip pip3 pipx brew apt apt-get conda mamba port find fd locate mdfind touch mkdir cp mv rm chmod "
                        "ln install".split())
INSTALL_VERBS = frozenset("add install i remove uninstall pip sync lock update upgrade get mod".split())


def runs_tests(cmd: str, _depth: int = 0) -> bool:
    """Does this command line run a test suite? (The verification gate counts these as test runs.)"""
    for seg in segments(_strip_data_heredocs(cmd or "")):
        name, args = _words(seg)
        if not name or name in VIEWERS or name in NOT_RUNNERS:
            continue
        if name in SHELLS and _depth < 2:
            if any(runs_tests(q[1:-1], _depth + 1) for q in QUOTED.findall(seg)):
                return True
            continue
        plain = QUOTED.sub(" ", " ".join(args)).split()
        verb = next((a for a in plain if not a.startswith("-")), "")
        if verb in INSTALL_VERBS or (name == "git" and verb != "bisect"):
            continue
        if TEST_CMD.search(" ".join([name, *(a for a in plain if not a.startswith("-"))])):   # make -j4 test
            return True
    return False


GIT_OPTS_WITH_VALUE = frozenset({"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--exec-path", "--config-env"})


def git_runs(cmd: str, _depth: int = 0) -> list[tuple[str, list[str]]]:
    """(subcommand, its arguments) for every git invocation this command line executes, e.g. `git -C repo commit -m "x"`
    gives ("commit", ["-m", "_q_"]) (quoted arguments become "_q_"). git named in heredoc data, a quoted string or a
    comment is not an invocation."""
    out: list[tuple[str, list[str]]] = []
    for seg in segments(_strip_data_heredocs(cmd or "")):
        name, args = _words(seg)
        if name in SHELLS and _depth < 2:
            for q in QUOTED.findall(seg):
                out += git_runs(q[1:-1], _depth + 1)
            continue
        if name != "git":
            continue
        plain = QUOTED.sub(" _q_ ", " ".join(args)).split()
        i = 0
        while i < len(plain) and plain[i].startswith("-"):
            i += 2 if plain[i] in GIT_OPTS_WITH_VALUE else 1
        if i < len(plain):
            out.append((plain[i], plain[i + 1:]))
    return out


PROTECTED_REF = re.compile(r"(^|[:+/])(main|master|release|production|prod)$")


def git_push_needs_asking(cmd: str) -> bool:
    """A push that force-updates (--force, -f, --force-with-lease, --mirror, a +refspec) or targets a protected branch."""
    for sub, args in git_runs(cmd):
        if sub != "push":
            continue
        if any(a in ("-f", "--mirror") or a.startswith("--force") or (a.startswith("+") and len(a) > 1) for a in args):
            return True
        if any(PROTECTED_REF.search(a) for a in args if not a.startswith("-")):
            return True
    return False


VIEW_READERS = frozenset("cat bat less more head tail sed nl".split())
SED_PRINT = re.compile(r"^(\d+)(?:,(\d+))?p$")


def viewed_files(cmd: str, cwd: str) -> list[tuple[str, int | None, int | None]]:
    """Files this command line shows (cat, head, tail, nl, bat, less, `sed -n 'A,Bp'`): [(absolute path, start, end)],
    following `cd` within the line. Read evidence for Bash, the way Read calls are. Globs, variables and redirections
    are skipped; `sed -i` edits rather than shows."""
    return [(p, s, e) for p, s, e, _ in viewed_ranges(cmd, cwd)]


def viewed_ranges(cmd: str, cwd: str) -> list[tuple[str, int | None, int | None, str]]:
    """viewed_files plus the reader (cat, sed, head, ...): head/tail show a part whose lines the parser doesn't know."""
    out: list[tuple[str, int | None, int | None, str]] = []
    here: str | None = cwd
    for seg in segments(_strip_data_heredocs(cmd or "")):
        name, args = _words(seg)
        words = [a.strip("'\"") for a in args]
        if name == "cd" and words:
            target = os.path.expanduser(words[0])
            # an unresolvable target ($VAR, a glob) leaves the directory unknown: relative paths are then skipped
            here = None if here is None or any(ch in target for ch in "$*?") else os.path.normpath(os.path.join(here, target))
            continue
        if name not in VIEW_READERS:
            continue
        start = end = None
        files: list[str] = []
        script_seen = name != "sed"
        skip_next = False
        for w in words:
            if skip_next:
                skip_next = False
                continue
            if name == "sed" and (w in ("-i", "--in-place") or w.startswith("-i")):
                files = []
                break
            if w in (">", ">>", "<", "2>", "&>", "2>>"):   # the next word is a redirection target, not a file shown
                skip_next = True
                continue
            if (w in ("-n", "-c") and name in ("head", "tail")) or (w == "-e" and name == "sed"):
                skip_next = name != "sed"
                if name == "sed":
                    script_seen = False
                continue
            if w.startswith("-") or w.isdigit() or w.startswith(("<", ">", "2>", "&")):
                continue
            if not script_seen:
                script_seen = True
                m = SED_PRINT.match(w)
                if m:
                    start = int(m.group(1))
                    end = int(m.group(2) or m.group(1))
                continue
            if any(ch in w for ch in "*?$|<>{}"):
                continue
            files.append(w)
        for f in files[:5]:
            f = os.path.expanduser(f)
            if os.path.isabs(f) or here is not None:
                out.append((os.path.normpath(os.path.join(here or "/", f)), start, end, name))
    return out


def only_viewers(cmd: str) -> bool:
    """Is every simple command in this line a read-only viewer (cat/grep/tail/...)?"""
    names = [n for n, _ in map(_words, segments(_strip_data_heredocs(cmd or ""))) if n]
    return bool(names) and all(n in VIEWERS for n in names)


def failure_excerpt(cmd: str, out: str) -> str | None:
    """The failure lines when this command's own output reports a failing test run (pytest/jest/cargo/go summary at
    the start of a line, or a traceback), else None. A command that only views files (tail a log, grep a
    transcript) never counts, and text that merely contains "1 failed" mid-line (a log, a transcript, a hook's
    own notes) is not a failure of the command that printed it."""
    if not out or only_viewers(cmd) or not FAILURE_LINE.search(out):
        return None
    return "\n".join(line for line in out.splitlines() if FAILURE_DETAIL.search(line))[-600:] or None


SEARCHERS = frozenset("grep egrep fgrep rg ag ack find fd".split())


def searches_code(cmd: str) -> bool:
    """A text or file-name search over a tree: grep -r/-R, rg, ag, ack, find, fd, git grep. A grep over one named file
    or over piped input is not a search of the codebase."""
    for seg in segments(_strip_data_heredocs(cmd or "")):
        name, args = _words(seg)
        if name == "git" and args[:1] == ["grep"]:
            return True
        if name not in SEARCHERS:
            continue
        if name in ("grep", "egrep", "fgrep"):
            flags = "".join(a[1:] for a in args if a.startswith("-") and not a.startswith("--"))
            if "r" in flags or "R" in flags or any(a in ("--recursive", "--dereference-recursive") for a in args):
                return True
            continue
        return True
    return False
