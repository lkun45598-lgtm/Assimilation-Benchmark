"""Compatibility entry point for assimilation-benchmark report."""

import sys

from assimilation_benchmark.cli import main
from assimilation_benchmark.report import collect, summary

__all__ = ["collect", "summary"]

if __name__ == "__main__":
    main(["report", *sys.argv[1:]])
