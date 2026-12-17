"""Module entrypoint for `python3 -m comfy_eval_bench`."""

import sys

from comfy_eval_bench.cli import main

if __name__ == "__main__":
    sys.exit(main())
