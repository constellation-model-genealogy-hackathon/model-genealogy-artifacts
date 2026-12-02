"""Run a distill command and time actual CuTeDSL compilation calls."""

import json
import os
from time import perf_counter
from unittest.mock import patch

from flash_attn.cute.interface import cute

from genealogy_artifacts.distill import main


def run():
    compile_kernel = cute.compile
    calls = []

    def timed_compile(kernel, *args, **kwargs):
        start = perf_counter()
        result = compile_kernel(kernel, *args, **kwargs)
        calls.append(
            {
                "kernel": getattr(kernel, "__qualname__", type(kernel).__name__),
                "seconds": perf_counter() - start,
            }
        )
        return result

    try:
        with patch.object(cute, "compile", timed_compile):
            main()
    finally:
        report = {"rank": int(os.environ.get("RANK", "0")), "calls": calls}
        print("distill.cute_compile " + json.dumps(report), flush=True)


if __name__ == "__main__":
    run()
