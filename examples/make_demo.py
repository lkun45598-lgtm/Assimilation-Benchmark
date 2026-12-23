"""Compatibility entry point for assimilation-benchmark demo."""

import sys

from assimilation_benchmark.cli import main

if __name__ == "__main__":
    main(["demo", *sys.argv[1:]])
