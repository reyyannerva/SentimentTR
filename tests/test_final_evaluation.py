import sqlite3

import numpy as np
import pytest

from sentimenttr import final_evaluation as fe
from tests.test_training import _make_db


def test_test_partition_requires_frozen_registry(tmp_path):
    db = tmp_path / "r.db"
    _make_db(db)
    with sqlite3.connect(db) as connection:
        with pytest.raises(fe.FrozenProtocolError):
            fe.load_test_partition(connection, {"selected_model_id": "", "test_partition_accessed_before_freeze": False})
        with pytest.raises(fe.FrozenProtocolError):
            fe.load_test_partition(connection, {"selected_model_id": "X", "test_partition_accessed_before_freeze": True})
        with pytest.raises(fe.FrozenProtocolError, match="sayısı"):
            fe.load_test_partition(connection, {"selected_model_id": "X", "test_partition_accessed_before_freeze": False,
                                                "split": {"test": 1}})
        frame = fe.load_test_partition(connection, {"selected_model_id": "X", "test_partition_accessed_before_freeze": False,
                                                    "split": {"test": 18}})
        assert len(frame) == 18


def test_calibration_error_and_bootstrap_are_well_defined():
    confidence = np.array([0.9, 0.9, 0.6, 0.6])
    correct = np.array([1.0, 1.0, 1.0, 0.0])
    ece, table = fe.expected_calibration_error(confidence, correct)
    assert ece == pytest.approx(0.5 * 0.1 + 0.5 * 0.1)
    assert sum(b["n"] for b in table) == 4
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 300)
    p = np.where(rng.random(300) < 0.8, y, (y + 1) % 3)
    a = fe.group_bootstrap_intervals(y, p, np.arange(300) // 3, reps=100)
    assert a == fe.group_bootstrap_intervals(y, p, np.arange(300) // 3, reps=100)
    assert a["macro_f1"][0] < a["macro_f1"][1]
