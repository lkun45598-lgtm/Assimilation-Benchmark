"""Command line for the benchmark."""

import argparse
import sys

from . import check, report, run, suite_report
from .examples import make_demo


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    commands = {
        "demo": make_demo.main,
        "check": check.main,
        "run": run.main,
        "report": report.main,
        "suite-report": suite_report.main,
    }
    parser = argparse.ArgumentParser(
        prog="assimilation-benchmark",
        description="Create a demo, check plugins, run experiments or compare results.",
        epilog="Use COMMAND --help for options.",
    )
    parser.add_argument("command", choices=commands)
    command = parser.parse_args(argv[:1]).command
    args = argv[1:]
    if command in ("check", "run"):
        options = argparse.ArgumentParser(
            prog=f"{parser.prog} {command}", description=commands[command].__doc__
        )
        options.add_argument(
            "overrides",
            metavar="key=value",
            nargs="*",
            help="Hydra overrides, e.g. method=etkf inputs=inputs/rbc01",
        )
        args = options.parse_args(args).overrides
    if command == "check":
        try:
            return check.main(args)
        except Exception as exc:
            raise SystemExit(f"FAIL {exc}") from exc
    return commands[command](args)
