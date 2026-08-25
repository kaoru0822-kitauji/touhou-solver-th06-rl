#!/usr/bin/env python3
"""Run the frozen read-only L2r h12 temporal lifecycle audit once."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


REPOSITORY = Path(__file__).resolve().parents[1]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))
if str(REPOSITORY / "src") not in sys.path:
    sys.path.insert(0, str(REPOSITORY / "src"))

from scripts.gate_parallel_wine import (  # noqa: E402
    _atomic_json,
    _object,
    _repository_commit,
    _sha256,
)
from scripts.run_l1_stage4 import (  # noqa: E402
    _relative,
    _repository_path,
    _require_clean_worktree,
    _work_event,
)
from th06_rl.action_intention_lifecycle_audit import (  # noqa: E402
    EVENT_NAMES,
    LIFECYCLE_AUDIT_SCHEMA,
    audit_action_intention_lifecycle_split,
)
from th06_rl.action_intention_temporal_targets import (  # noqa: E402
    TEMPORAL_TARGET_SCHEMA,
)


PREREG_SCHEMA = "th06-rl-l2r-h12-temporal-lifecycle-prereg-v1"
PLAN_SCHEMA = "th06-rl-l2r-h12-temporal-lifecycle-plan-v1"
RESULT_SCHEMA = "th06-rl-l2r-h12-temporal-lifecycle-result-v1"
EXPERIMENT_ID = "l2r-h12-temporal-lifecycle-audit-v1"
BOUND_INPUTS = (
    "source_l2l_preregistration",
    "source_l2l_result",
    "source_l2l_collection_ledger",
    "source_l2m_preregistration",
    "source_l2m_result",
    "source_l2m_collection_ledger",
    "source_l2n_preregistration",
    "source_l2n_result",
    "source_l2q_preregistration",
    "source_l2q_result",
    "corpus_module",
    "episode_dataset_module",
    "frozen_target_module",
    "temporal_projection_module",
    "audit_module",
    "audit_runner",
)


def validate_preregistration(prereg: dict[str, Any]) -> None:
    """Validate the frozen design without requiring external artifacts."""
    if prereg.get("schema") != PREREG_SCHEMA:
        raise ValueError("L2r preregistration schema mismatch")
    if prereg.get("experiment_id") != EXPERIMENT_ID:
        raise ValueError("L2r experiment identity mismatch")
    for key in ("data", "audit", "decision", "gate", "paths", "sha256_bindings"):
        if not isinstance(prereg.get(key), dict):
            raise ValueError(f"L2r preregistration lacks {key}")
    if prereg["data"] != {
        "source_experiment_id": "l2m-stage4-intention-hazard-v1",
        "pilot_experiment_id": "l2l-stage4-action-exposure-v1",
        "prior_diagnosis_id": "l2n-intention-boundary-diagnosis-v1",
        "latest_development_checkpoint_id": (
            "l2q-history-object-centered-hazard-v2"
        ),
        "reuse_without_mutation": True,
        "reuses_previously_evaluated_development": True,
        "independent_confirmation": False,
        "split_unit": "complete-physical-episode",
        "train_episode_count": 12,
        "development_episode_count": 6,
        "train_inventory_field": "train_inventory",
        "development_inventory_field": "validation_inventory",
    }:
        raise ValueError("L2r data scope changed")
    if prereg["audit"] != {
        "exposure_roots": 12,
        "dataset_workers": 4,
        "frozen_target_schema": "th06-rl-h12-action-intention-dataset-v1",
        "temporal_target_schema": TEMPORAL_TARGET_SCHEMA,
        "output_schema": LIFECYCLE_AUDIT_SCHEMA,
        "reconstruction_fields": [
            "status",
            "label",
            "hit_offset",
            "any_override",
            "control_dead_end_before_outcome",
        ],
        "event_pattern_order": list(EVENT_NAMES),
        "eligibility_views": {
            "frozen_eligible": "frozen-label-is-not-null",
            "transition_learning_eligible": "recorded-transition-learning-eligible",
            "at_risk": "temporal-projection-at-risk",
        },
        "retention_length": (
            "leading-offset-count-with-cumulative-physical-retention-true"
        ),
        "hit_path_timing": (
            "strict-before-and-same-offset-reported-separately"
        ),
        "tables": [
            "reconstruction",
            "per_offset",
            "event_patterns",
            "retention_length_distribution",
            "retention_length_by_episode_action",
            "by_episode",
            "by_action",
            "by_lifecycle_path",
            "inconsistencies",
        ],
    }:
        raise ValueError("L2r audit design changed")
    if prereg["decision"] != {
        "pass": "descriptive-lifecycle-audit-complete-no-promotion",
        "fail": "stop-lifecycle-audit-inconsistency",
        "pass_requires": [
            "all-source-sha256-bindings-exact",
            "exact-12-train-6-development-episode-identities",
            "complete-episode-splits-disjoint",
            "all-frozen-target-fields-reconstructed",
            "zero-unsupported-schema-conditions",
            "all-count-conservation-checks-pass",
        ],
        "lifecycle_counts_are_thresholds": False,
    }:
        raise ValueError("L2r decision rule changed")
    if prereg["gate"] != {
        "descriptive_only": True,
        "new_estimator_admitted": False,
        "fresh_confirmation": False,
        "online_wine_admitted": False,
        "new_collection_admitted": False,
        "actor_feature_change_admitted": False,
        "reward_change_admitted": False,
        "value_learning_admitted": False,
    }:
        raise ValueError("L2r gate changed")
    if prereg.get("online_wine") is not False or prereg.get("fits_model") is not False:
        raise ValueError("L2r may not run Wine or fit a model")
    paths = prereg["paths"]
    bindings = prereg["sha256_bindings"]
    for key in (
        "artifact_root",
        "experiment_plan",
        "experiment_result",
        "work_log_root",
        *BOUND_INPUTS,
    ):
        if key not in paths:
            raise ValueError(f"L2r preregistration lacks path {key}")
        _repository_path(paths[key])
    if set(bindings) != set(BOUND_INPUTS) or any(
        not isinstance(bindings[key], str) or len(bindings[key]) != 64
        for key in BOUND_INPUTS
    ):
        raise ValueError("L2r SHA-256 binding set changed")


def load_preregistration(
    path: Path,
    *,
    verify_bound_inputs: bool = True,
) -> dict[str, Any]:
    prereg = _object(path.resolve())
    validate_preregistration(prereg)
    if verify_bound_inputs:
        for key in BOUND_INPUTS:
            source = _repository_path(prereg["paths"][key])
            if not source.is_file() or _sha256(source) != prereg["sha256_bindings"][key]:
                raise ValueError(f"preregistered L2r input differs: {key}")
    return prereg


def _evidence_by_episode(prereg: dict[str, Any]) -> dict[str, dict[str, object]]:
    paths = prereg["paths"]
    ledgers = (
        _object(_repository_path(paths["source_l2l_collection_ledger"])),
        _object(_repository_path(paths["source_l2m_collection_ledger"])),
    )
    evidence: dict[str, dict[str, object]] = {}
    for ledger in ledgers:
        if ledger.get("complete") is not True:
            raise ValueError("L2r source collection ledger is incomplete")
        episodes = ledger.get("episodes")
        if not isinstance(episodes, list):
            raise ValueError("L2r source collection ledger lacks episodes")
        for row in episodes:
            episode_id = str(row["run_id"])
            if episode_id in evidence:
                raise ValueError("L2r source ledgers duplicate an episode")
            evidence[episode_id] = row
    return evidence


def _run_dirs(
    inventory: list[dict[str, object]],
    evidence: dict[str, dict[str, object]],
) -> list[Path]:
    paths = []
    for expected in inventory:
        episode_id = str(expected["episode_id"])
        row = evidence.get(episode_id)
        if row is None:
            raise ValueError(f"L2r source episode is absent: {episode_id}")
        if (
            row.get("run_sha256") != expected.get("run_sha256")
            or row.get("manifest_sha256") != expected.get("manifest_sha256")
        ):
            raise ValueError(f"L2r source episode identity differs: {episode_id}")
        run_dir = _repository_path(row["run_dir"])
        if not run_dir.is_dir():
            raise ValueError(f"L2r source episode directory is absent: {episode_id}")
        paths.append(run_dir)
    return paths


def _canonical_sha256(value: object) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _inventory_inconsistencies(
    audit: dict[str, object],
    inventory: list[dict[str, object]],
) -> list[dict[str, object]]:
    observed = audit["by_episode"]
    assert isinstance(observed, dict)
    issues = []
    expected_ids = [str(row["episode_id"]) for row in inventory]
    if list(audit["episode_ids"]) != expected_ids:
        issues.append({
            "episode_id": None,
            "condition": "inventory:episode-order-or-identity",
        })
    for row in inventory:
        episode_id = str(row["episode_id"])
        counts = observed.get(episode_id)
        if not isinstance(counts, dict):
            issues.append({
                "episode_id": episode_id,
                "condition": "inventory:missing-episode-audit",
            })
            continue
        comparisons = {
            "group_starts": "group_starts",
            "accepted_rows": "frozen_eligible",
            "positives": "positive",
        }
        for expected_key, observed_key in comparisons.items():
            if int(counts.get(observed_key, -1)) != int(row.get(expected_key, -2)):
                issues.append({
                    "episode_id": episode_id,
                    "condition": f"inventory:{expected_key}",
                    "frozen": row.get(expected_key),
                    "observed": counts.get(observed_key),
                })
    return issues


def run(preregistration_path: Path) -> dict[str, object]:
    _require_clean_worktree()
    preregistration_path = preregistration_path.resolve()
    prereg = load_preregistration(preregistration_path)
    paths = prereg["paths"]
    artifact_root = _repository_path(paths["artifact_root"])
    plan_path = _repository_path(paths["experiment_plan"])
    result_path = _repository_path(paths["experiment_result"])
    if result_path.is_file():
        result = _object(result_path)
        if (
            result.get("schema") != RESULT_SCHEMA
            or result.get("preregistration_sha256") != _sha256(preregistration_path)
        ):
            raise ValueError("completed L2r result differs")
        return result

    commit = _repository_commit()
    if plan_path.is_file():
        plan = _object(plan_path)
        work_log = _repository_path(plan.get("work_log_path"))
    else:
        if artifact_root.exists() and any(artifact_root.iterdir()):
            raise ValueError("L2r artifact root lacks its immutable plan")
        started = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        work_log = _repository_path(paths["work_log_root"]) / (
            f"{started}-{prereg['experiment_id']}"
        )
        if work_log.exists():
            raise ValueError(f"work log already exists: {work_log}")
        _atomic_json(work_log / "session.json", {
            "schema": "th06-rl-work-log-session-v1",
            "experiment_id": prereg["experiment_id"],
            "repository_commit": commit,
            "preregistration_path": _relative(preregistration_path),
            "preregistration_sha256": _sha256(preregistration_path),
        })
        plan = {
            "schema": PLAN_SCHEMA,
            "experiment_id": prereg["experiment_id"],
            "repository_commit": commit,
            "preregistration_path": _relative(preregistration_path),
            "preregistration_sha256": _sha256(preregistration_path),
            "source_l2m_result_sha256": prereg["sha256_bindings"][
                "source_l2m_result"
            ],
            "output_schema": LIFECYCLE_AUDIT_SCHEMA,
            "work_log_path": _relative(work_log),
            "online_wine": False,
            "fits_model": False,
            "independent_confirmation": False,
        }
        _atomic_json(plan_path, plan)
    expected_plan = {
        "schema": PLAN_SCHEMA,
        "experiment_id": prereg["experiment_id"],
        "repository_commit": commit,
        "preregistration_path": _relative(preregistration_path),
        "preregistration_sha256": _sha256(preregistration_path),
        "source_l2m_result_sha256": prereg["sha256_bindings"][
            "source_l2m_result"
        ],
        "output_schema": LIFECYCLE_AUDIT_SCHEMA,
        "work_log_path": _relative(work_log),
        "online_wine": False,
        "fits_model": False,
        "independent_confirmation": False,
    }
    if plan != expected_plan:
        raise ValueError("L2r immutable plan differs")

    source = _object(_repository_path(paths["source_l2m_result"]))
    if (
        source.get("complete") is not True
        or source.get("decision") != "reject-h12-action-intention-hazard"
        or source.get("collection_admitted") is not True
        or source.get("runs_learned_policy") is not False
    ):
        raise ValueError("L2r source is not the frozen completed L2m result")
    train_inventory = source.get("train_inventory")
    development_inventory = source.get("validation_inventory")
    if (
        not isinstance(train_inventory, list)
        or len(train_inventory) != 12
        or not isinstance(development_inventory, list)
        or len(development_inventory) != 6
    ):
        raise ValueError("L2r source inventories differ from the frozen split")
    train_ids = {str(row["episode_id"]) for row in train_inventory}
    development_ids = {str(row["episode_id"]) for row in development_inventory}
    if train_ids & development_ids:
        raise ValueError("L2r complete-episode splits overlap")

    evidence = _evidence_by_episode(prereg)
    workers = int(prereg["audit"]["dataset_workers"])
    _work_event(work_log, "read-only-h12-lifecycle-audit-started")
    train = audit_action_intention_lifecycle_split(
        _run_dirs(train_inventory, evidence),
        split="train",
        workers=workers,
    )
    development = audit_action_intention_lifecycle_split(
        _run_dirs(development_inventory, evidence),
        split="development",
        workers=workers,
    )
    inconsistencies = [
        {"split": "train", **row} for row in train["inconsistencies"]
    ] + [
        {"split": "development", **row}
        for row in development["inconsistencies"]
    ]
    inconsistencies.extend(
        {"split": "train", **row}
        for row in _inventory_inconsistencies(train, train_inventory)
    )
    inconsistencies.extend(
        {"split": "development", **row}
        for row in _inventory_inconsistencies(development, development_inventory)
    )
    decision = (
        prereg["decision"]["pass"]
        if not inconsistencies
        else prereg["decision"]["fail"]
    )
    result = {
        "schema": RESULT_SCHEMA,
        "audit_schema": LIFECYCLE_AUDIT_SCHEMA,
        "experiment_id": prereg["experiment_id"],
        "repository_commit": commit,
        "preregistration_path": _relative(preregistration_path),
        "preregistration_sha256": _sha256(preregistration_path),
        "plan_path": _relative(plan_path),
        "plan_sha256": _sha256(plan_path),
        "source_bindings": dict(sorted(prereg["sha256_bindings"].items())),
        "inventory_sha256": {
            "train": _canonical_sha256(train_inventory),
            "development": _canonical_sha256(development_inventory),
        },
        "train": train,
        "development": development,
        "inconsistencies": inconsistencies,
        "decision": decision,
        "online_wine": False,
        "fits_model": False,
        "independent_confirmation": False,
        "complete": True,
    }
    _atomic_json(result_path, result)
    _work_event(
        work_log,
        "h12-lifecycle-audit-completed",
        result_path=_relative(result_path),
        result_sha256=_sha256(result_path),
        decision=decision,
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preregistration",
        type=Path,
        default=(
            REPOSITORY
            / "experiments/l2r-h12-temporal-lifecycle-audit-v1.json"
        ),
    )
    return parser.parse_args()


def main() -> int:
    result = run(parse_args().preregistration)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
