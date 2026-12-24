# Copyright © 2026 ZandrixLabs

"""Shared tool-argument value decoding for the tool parsers.

Model output is untrusted text. A value that is neither JSON nor a
Python literal is returned as the raw string, which is what the
parsers have always done; only the expected parse failures are
caught, so real bugs (and KeyboardInterrupt) are not swallowed.
"""

import ast
import json
from typing import Any


def deserialize_value(value: str) -> Any:
    try:
        return json.loads(value)
    except (json.JSONDecodeError, RecursionError):
        pass
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return value
