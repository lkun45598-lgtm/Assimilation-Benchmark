"""Compatibility entry point for assimilation-benchmark suite-report."""

import sys

from assimilation_benchmark.cli import main

if __name__ == "__main__":
    main(["suite-report", *sys.argv[1:]])
