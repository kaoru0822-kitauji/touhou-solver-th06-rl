from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import pytest

import scripts.audit_l2r_h12_temporal_lifecycle as runner


REPOSITORY = Path(__file__).resolve().parents[1]
PREREGISTRATION = (
    REPOSITORY / "experiments/l2r-h12-temporal-lifecycle-audit-v1.json"
)


def test_l2r_preregistration_freezes_a_read_only_descriptive_audit() -> None:
    prereg = json.loads(PREREGISTRATION.read_text(encoding="utf-8"))

    runner.validate_preregistration(prereg)
    assert prereg["data"]["reuses_previously_evaluated_development"] is True
    assert prereg["data"]["independent_confirmation"] is False
    assert prereg["gate"]["descriptive_only"] is True
    assert prereg["gate"]["new_estimator_admitted"] is False
    assert prereg["gate"]["online_wine_admitted"] is False
    assert prereg["gate"]["value_learning_admitted"] is False
    assert prereg["online_wine"] is False
    assert prereg["fits_model"] is False


def test_l2r_preregistration_requires_every_bound_sha256(monkeypatch) -> None:
    monkeypatch.setattr(runner, "_sha256", lambda _path: "0" * 64)

    with pytest.raises(ValueError, match="preregistered L2r input differs"):
        runner.load_preregistration(PREREGISTRATION)


def test_l2r_available_bound_inputs_match_the_preregistration() -> None:
    prereg = json.loads(PREREGISTRATION.read_text(encoding="utf-8"))

    checked = []
    for key, expected in prereg["sha256_bindings"].items():
        path = REPOSITORY / prereg["paths"][key]
        if not path.is_file():
            continue
        checked.append(key)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected

    assert {
        "source_l2l_preregistration",
        "source_l2m_preregistration",
        "source_l2n_preregistration",
        "source_l2q_preregistration",
        "corpus_module",
        "episode_dataset_module",
        "frozen_target_module",
        "temporal_projection_module",
        "audit_module",
        "audit_runner",
    } <= set(checked)


def test_l2r_inventory_comparison_reports_counts_without_relabeling() -> None:
    audit = {
        "episode_ids": ["episode-a"],
        "by_episode": {
            "episode-a": {
                "group_starts": 10,
                "frozen_eligible": 8,
                "positive": 2,
            }
        },
    }
    inventory = [{
        "episode_id": "episode-a",
        "group_starts": 10,
        "accepted_rows": 8,
        "positives": 1,
    }]

    issues = runner._inventory_inconsistencies(audit, inventory)

    assert issues == [{
        "episode_id": "episode-a",
        "condition": "inventory:positives",
        "frozen": 1,
        "observed": 2,
    }]


def test_l2r_runner_writes_plan_before_loading_bound_outcomes() -> None:
    source = (REPOSITORY / "scripts/audit_l2r_h12_temporal_lifecycle.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    imports = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }

    assert source.index('_atomic_json(plan_path, plan)') < source.index(
        'source = _object(_repository_path(paths["source_l2m_result"]))'
    )
    assert "torch" not in imports
    assert "xgboost" not in imports
