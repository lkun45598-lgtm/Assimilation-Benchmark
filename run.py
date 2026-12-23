"""Compatibility entry point for assimilation-benchmark run."""

import sys

from assimilation_benchmark.cli import main

if __name__ == "__main__":
    main(["run", *sys.argv[1:]])
