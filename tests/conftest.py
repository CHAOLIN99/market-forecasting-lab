"""Shared pytest setup."""

# Load torch before anything imports lightgbm. On macOS, lightgbm's bundled OpenMP loaded first makes
# torch's conv layers segfault later in the same process (two OpenMP runtimes). run_experiment.py
# already imports torch first; this keeps a full `pytest tests` run in the same order.
try:
    import torch  # noqa: F401
except ImportError:  # torch-free environments (e.g. API-only installs) don't run the model tests
    pass
