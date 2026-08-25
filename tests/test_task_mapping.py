import pytest

from transfer_sink.tasks import task_name_at, validate_task_mapping


def test_required_mt50_mapping():
    assert task_name_at(46) == "sweep-into-v2"
    assert task_name_at(39) == "push-wall-v2"
    validate_task_mapping(
        {"task_name": "sweep-into-v2", "task_index": 46},
        {"task_name": "push-wall-v2", "task_index": 39},
    )


def test_mapping_mismatch_aborts():
    with pytest.raises(RuntimeError, match="mapping mismatch"):
        validate_task_mapping(
            {"task_name": "sweep-into-v2", "task_index": 45},
            {"task_name": "push-wall-v2", "task_index": 39},
        )
