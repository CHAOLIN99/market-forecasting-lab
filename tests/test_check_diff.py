"""scripts/check_diff.py blocks commits that add slop or secrets, and lets ordinary code through."""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("check_diff", Path(__file__).resolve().parent.parent / "scripts" / "check_diff.py")
check_diff = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_diff)


def findings(path: str, *lines: str) -> list:
    return check_diff.check({path: list(enumerate(lines, 1))}, [])


@pytest.mark.parametrize(
    ("path", "lines"),
    [
        ("a.py", ["f = lambda x: x  # noqa: E731"]),
        ("a.py", ["x = None  # type: ignore"]),
        ("a.tsx", ["}, [a]) // eslint-disable-line react-hooks/exhaustive-deps"]),
        ("a.ts", ["console.log(x)"]),
        ("a.py", ["breakpoint()"]),
        ("a.py", ["# TODO: handle this later"]),
        ("a.py", ["try:", "    f()", "except ValueError:", "    pass"]),
        ("a.py", ["x = 1  # now uses the cached frame"]),
        ("a.ts", ["// fixed the off-by-one here"]),
        ("a.py", ["x = 1  # new helper for the cache"]),
        ("a.py", ["# return compute(x)"]),
        ("a.ts", ["// const old = compute(x)"]),
        ("a.py", ['API_KEY = "abcd1234efgh5678ijkl"']),
        ("a.md", ["-----BEGIN RSA PRIVATE KEY-----"]),
    ],
)
def test_flags_slop_and_secrets(path, lines):
    assert findings(path, *lines), lines


@pytest.mark.parametrize(
    ("path", "lines"),
    [
        ("a.py", ["import torch  # noqa: F401 (load before lightgbm or torch segfaults on macOS)"]),
        ("a.tsx", ["}, [a]) // eslint-disable-line react-hooks/exhaustive-deps -- theme: re-read CSS colours after a switch"]),
        ("a.py", ["try:", "    f()", "except ValueError as exc:", "    log.warning('f failed: %s', exc)"]),
        ("a.py", ["# VIX enters with a one-day lag because FRED publishes late."]),
        ("a.ts", ["const url = 'https://example.com/a'  // the API origin when hosted separately"]),
        ("a.ts", ["const d = new Date(iso)"]),
        ("a.py", ["key = os.environ['TIINGO_API_KEY']"]),
    ],
)
def test_lets_ordinary_code_through(path, lines):
    assert findings(path, *lines) == []


def test_blocks_secret_and_model_files():
    for path in (".env", "api/.env.local", "certs/site.pem", "saved_models/kline/model.pt",
                 "saved_models/kline_trial/model.onnx", "web/saved_models/kline/model.onnx", "saved_models/x.pkl"):
        assert check_diff.check({}, [path]), path
    assert check_diff.check({}, ["api/main.py", "web/src/env.ts", "saved_models/kline/model.onnx"]) == []
