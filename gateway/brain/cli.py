"""brain CLI. Subcommands are added phase by phase."""
from __future__ import annotations
import argparse, sys


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="brain", description="local brain: memory + code + docs retrieval")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="health of every service, ports, RAM, offline check")
    sub.add_parser("status", help="short status")
    for planned in ["add-repo", "remove-repo", "index-doc", "review", "eval", "backup", "rebuild"]:
        sub.add_parser(planned, help="(not implemented yet)")
    a = p.parse_args(argv)
    if a.cmd in ("doctor", "status"):
        from . import doctor
        return doctor.run(verbose=a.cmd == "doctor")
    print(f"brain {a.cmd}: not implemented yet", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
