import os

import pytest

from warden.data.splits import CONFIRM_ENV, TestSetGuard, check_disjoint, make_splits, split_hash


def _toy():
    ids = [f"tr{i:05d}" for i in range(1000)]
    labels = [i % 10 for i in range(1000)]
    test = [f"te{i:05d}" for i in range(250)]
    return ids, labels, test


def test_disjoint_and_sizes():
    s = make_splits(*_toy(), seed=0)
    check_disjoint(s)
    assert len(s["train"]) == 800 and len(s["val"]) == 100 and len(s["calib"]) == 100
    assert len(s["test"]) == 250


def test_stratified():
    ids, labels, test = _toy()
    s = make_splits(ids, labels, test)
    lab = dict(zip(ids, labels))
    for part in ("val", "calib"):
        counts = [sum(lab[i] == c for i in s[part]) for c in range(10)]
        assert counts == [10] * 10


def test_hash_stable():
    a = make_splits(*_toy(), seed=0); b = make_splits(*_toy(), seed=0); c = make_splits(*_toy(), seed=1)
    assert split_hash(a) == split_hash(b) != split_hash(c)


def test_overlap_detected():
    with pytest.raises(ValueError):
        check_disjoint({"train": ["x"], "test": ["x"]})


def test_test_guard(monkeypatch):
    s = make_splits(*_toy())
    g = TestSetGuard(s)
    g.check(s["train"][:5])
    with pytest.raises(PermissionError):
        g.check([s["test"][0]])
    monkeypatch.setenv(CONFIRM_ENV, "1")
    g.check([s["test"][0]])
