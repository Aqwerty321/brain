"""Every `brain` subcommand has a handler: a rewrite of one handler once dropped two others (coverage-map,
docs-summarize), which then fell through to "not implemented yet"."""
import inspect
import re

from brain import cli


def test_every_subcommand_is_dispatched():
    src = inspect.getsource(cli.main)
    names = set(re.findall(r'sub\.add_parser\("([a-z-]+)"', src))
    handled = set(re.findall(r'a\.cmd == "([a-z-]+)"', src))
    table = re.search(r"handlers = \{(.*?)\}", src, re.S).group(1)
    handled |= set(re.findall(r'"([a-z-]+)":', table))
    assert names and names - handled == set()
