import os, subprocess, sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# The commit that produced results.json, plots/ and REPORT.md (original Fashion-MNIST code).
LEGACY_COMMIT = "1e54d99"


def have_git_commit(commit=LEGACY_COMMIT):
    try:
        subprocess.check_output(["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=ROOT, stderr=subprocess.DEVNULL)
        return True
    except Exception:
        return False


def git_blob(path, commit=LEGACY_COMMIT):
    return subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=ROOT)


@pytest.fixture(scope="session")
def root():
    return ROOT
