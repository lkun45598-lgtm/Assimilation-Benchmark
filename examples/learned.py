"""Compatibility entry point for regenerating the example weights."""

import json

from assimilation_benchmark.examples.learned import train

if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
