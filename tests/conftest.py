"""
The CPU tests run on tiny random models, but some read local resources: a base model's tokenizer (TAMPERPIPE_WEIGHTS),
a tamper type's built data (python -m tamperpipe.<type>.data build) or EasyEdit (third_party/EasyEdit). A test that
fails only because one of these is missing is reported as skipped, naming what it needs; every other error fails.
"""

import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parent))  # test_bi imports helpers from test_pj

import pytest  # noqa: E402

from tamperpipe.core.config import WEIGHTS, type_dir  # noqa: E402

DATA_DIRS = [type_dir("data", t).resolve() for t in ("ke", "pj", "bi", "ul")]


def missing_resource(exc: BaseException) -> str | None:
    from huggingface_hub.errors import HFValidationError
    if isinstance(exc, HFValidationError) or (isinstance(exc, OSError) and str(WEIGHTS) in str(exc)):
        return f"base model tokenizers under TAMPERPIPE_WEIGHTS ({WEIGHTS})"
    if isinstance(exc, FileNotFoundError) and exc.filename:
        path = Path(exc.filename).resolve()
        if any(path.is_relative_to(d) for d in DATA_DIRS):
            return f"built data ({path})"
    if isinstance(exc, ModuleNotFoundError) and "easyeditor" in str(exc):
        return "EasyEdit (git submodule update --init third_party/EasyEdit, or TAMPERPIPE_EASYEDIT)"
    return None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.failed and call.excinfo is not None:
        reason = missing_resource(call.excinfo.value)
        if reason:
            report.outcome = "skipped"
            report.longrepr = (str(item.path), item.location[1] or 0, f"Skipped: needs {reason}")
