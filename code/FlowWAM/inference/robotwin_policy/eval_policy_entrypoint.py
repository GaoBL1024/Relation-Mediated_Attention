#!/usr/bin/env python3
"""Run RoboTwin's evaluator and skip unsafe native-library teardown.

RoboTwin writes its result file and closes the episode video before its main
function returns.  On the pinned SAPIEN/cuRobo stack, normal CPython shutdown
can then segfault while destructing native Vulkan/CUDA objects.  Running the
unmodified evaluator through this entrypoint preserves all evaluation work and
uses ``os._exit`` only after the evaluator has returned successfully.
"""

from __future__ import annotations

import os
import pathlib
import runpy
import sys
import traceback


def _exit_without_native_teardown(code: int) -> None:
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        os._exit(code)


def main() -> None:
    if len(sys.argv) < 2:
        print(f"usage: {sys.argv[0]} EVAL_POLICY.py [args ...]", file=sys.stderr)
        _exit_without_native_teardown(2)

    target = pathlib.Path(sys.argv[1]).resolve()
    if not target.is_file():
        print(f"evaluator not found: {target}", file=sys.stderr)
        _exit_without_native_teardown(2)

    # Match ``python path/to/eval_policy.py`` semantics.  runpy sets __file__
    # and sys.argv[0], but it does not prepend the target script directory to
    # sys.path; RoboTwin imports sibling modules such as script/test_render.py.
    sys.path.insert(0, str(target.parent))
    sys.argv = [str(target), *sys.argv[2:]]
    try:
        runpy.run_path(str(target), run_name="__main__")
    except SystemExit as exc:
        if exc.code is None:
            code = 0
        elif isinstance(exc.code, int):
            code = exc.code
        else:
            print(exc.code, file=sys.stderr)
            code = 1
        _exit_without_native_teardown(code)
    except BaseException:
        traceback.print_exc()
        _exit_without_native_teardown(1)

    print("[FlowWAM] RoboTwin evaluator returned; bypassing native teardown")
    _exit_without_native_teardown(0)


if __name__ == "__main__":
    main()

