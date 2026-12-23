"""Compatibility entry point for assimilation-benchmark check."""

import sys

from assimilation_benchmark.cli import main

if __name__ == "__main__":
    main(["check", *sys.argv[1:]])
