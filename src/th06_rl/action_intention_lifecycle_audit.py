"""Read-only descriptive audit of factual randomized h12 lifecycle targets.

The audit compares the independent temporal projection with the frozen L2l/L2m
target implementation.  It aggregates factual target and diagnostic labels
only; it does not construct actor features, rewards, successors, or estimates.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from typing import Iterable

from .action_intention_dataset import action_exposure_target_rows
from .action_intention_temporal_targets import (
    H12_EXPOSURE_ROOTS,
    TEMPORAL_TARGET_SCHEMA,
    ActionIntentionTemporalTargetRow,
    project_action_intention_temporal_targets,
)
from .corpus import FRAME_SCHEMA, TRANSITION_SCHEMA
from .policy_api import ACTION_EXPOSURE_SCHEMA


LIFECYCLE_AUDIT_SCHEMA = "th06-rl-h12-temporal-lifecycle-audit-v1"
EVENT_NAMES = (
    "action_end",
    "override",
    "control_dead_end",
    "hit",
    "observation_gap",
    "next_assignment",
    "episode_truncation",
)
RECONSTRUCTION_FIELDS = (
    "status",
    "label",
    "hit_offset",
    "any_override",
    "control_dead_end_before_outcome",
)


def _increment(counter: dict[str, int], key: str, amount: int = 1) -> None:
    counter[key] = counter.get(key, 0) + amount


def _merge_counts(target: dict[str, int], source: dict[str, int]) -> None:
    for key, value in source.items():
        _increment(target, key, int(value))


def _event_pattern(offset: object) -> str:
    names = [name for name in EVENT_NAMES if bool(getattr(offset, name))]
    return "+".join(names) if names else "none"


def _row_counts(
    row: ActionIntentionTemporalTargetRow,
    *,
    eligible: bool,
    positive: bool,
    factual_hit: bool,
) -> dict[str, int]:
    return {
        "group_starts": 1,
        "frozen_eligible": int(eligible),
        "frozen_censored": int(not eligible),
        "positive": int(positive),
        "witnessed_first_hit": int(factual_hit),
        "transition_learning_eligible_offsets": sum(
            item.learning_eligible is True for item in row.offsets
        ),
        "transition_learning_ineligible_offsets": sum(
            item.learning_eligible is False for item in row.offsets
        ),
        "transition_learning_unknown_offsets": sum(
            item.learning_eligible is None for item in row.offsets
        ),
        "at_risk_offsets": sum(item.at_risk for item in row.offsets),
        "frozen_eligible_at_risk_offsets": sum(
            eligible and item.at_risk for item in row.offsets
        ),
    }


def _retention_summary(row: ActionIntentionTemporalTargetRow) -> tuple[int, str]:
    length = 0
    for item in row.offsets:
        if item.action_retained is not True:
            break
        length += 1
    if length == H12_EXPOSURE_ROOTS:
        return length, "complete-physical-retention"
    item = row.offsets[length]
    if item.action_end:
        state = "action-ended"
    elif length == 0 and item.intended_action_executed is False:
        state = "initial-assignment-not-executed"
    elif item.observation_gap:
        state = "observation-gap"
    elif item.episode_truncation or not item.transition_observed:
        state = "episode-truncation"
    elif item.next_assignment:
        state = "next-assignment"
    elif item.action_retained is False:
        state = "not-retained-without-witnessed-action-end"
    else:
        state = "retention-unknown"
    return length, state


def _hit_path(row: ActionIntentionTemporalTargetRow) -> str:
    hit_offset = row.factual_first_hit_offset
    if hit_offset is None:
        return "no-factual-hit"
    hit = row.offsets[hit_offset]
    action_ends = [item.offset for item in row.offsets if item.action_end]
    dead_ends = [item.offset for item in row.offsets if item.control_dead_end]
    overrides = [item.offset for item in row.offsets if item.override]
    parts = ["hit"]
    if hit.action_retained is True:
        parts.append("retained-through-hit")
    elif hit.action_retained is None:
        parts.append("retention-unknown-at-hit")
    elif action_ends and action_ends[0] < hit_offset:
        parts.append("after-action-end")
    elif action_ends and action_ends[0] == hit_offset:
        parts.append("action-end-same-offset")
    else:
        parts.append("not-retained-without-action-end")
    if any(offset < hit_offset for offset in dead_ends):
        parts.append("after-control-dead-end")
    if hit_offset in dead_ends:
        parts.append("control-dead-end-same-offset")
    if any(offset < hit_offset for offset in overrides):
        parts.append("after-override")
    if hit_offset in overrides:
        parts.append("override-same-offset")
    return "+".join(parts)


def _offset_counts() -> dict[str, object]:
    return {
        "windows": 0,
        "transition_observed": 0,
        "intended_action_executed_true": 0,
        "intended_action_executed_false": 0,
        "intended_action_executed_unknown": 0,
        "action_retained_true": 0,
        "action_retained_false": 0,
        "action_retained_unknown": 0,
        "action_end": 0,
        "override": 0,
        "control_dead_end": 0,
        "hit": 0,
        "factual_first_hit": 0,
        "at_risk": 0,
        "observation_gap": 0,
        "next_assignment": 0,
        "episode_truncation": 0,
        "transition_learning_eligible_true": 0,
        "transition_learning_eligible_false": 0,
        "transition_learning_eligible_unknown": 0,
        "frozen_eligible_windows": 0,
        "frozen_positive_first_hit": 0,
        "frozen_eligible_at_risk": 0,
        "learning_exclusion_reasons": {},
        "event_patterns": {},
    }


def _count_offset(
    counts: dict[str, object],
    item: object,
    *,
    factual_first_hit: int | None,
    frozen_eligible: bool,
    frozen_positive: bool,
    frozen_hit_offset: int | None,
) -> None:
    for key in (
        "windows",
        "transition_observed",
        "action_end",
        "override",
        "control_dead_end",
        "hit",
        "at_risk",
        "observation_gap",
        "next_assignment",
        "episode_truncation",
    ):
        value = True if key == "windows" else bool(getattr(item, key))
        counts[key] = int(counts[key]) + int(value)
    for field in ("intended_action_executed", "action_retained"):
        value = getattr(item, field)
        suffix = "true" if value is True else "false" if value is False else "unknown"
        key = f"{field}_{suffix}"
        counts[key] = int(counts[key]) + 1
    eligible = getattr(item, "learning_eligible")
    suffix = "true" if eligible is True else "false" if eligible is False else "unknown"
    key = f"transition_learning_eligible_{suffix}"
    counts[key] = int(counts[key]) + 1
    offset = int(getattr(item, "offset"))
    counts["factual_first_hit"] = int(counts["factual_first_hit"]) + int(
        factual_first_hit == offset
    )
    counts["frozen_eligible_windows"] = int(counts["frozen_eligible_windows"]) + int(
        frozen_eligible
    )
    counts["frozen_positive_first_hit"] = int(
        counts["frozen_positive_first_hit"]
    ) + int(frozen_positive and frozen_hit_offset == offset)
    counts["frozen_eligible_at_risk"] = int(
        counts["frozen_eligible_at_risk"]
    ) + int(frozen_eligible and bool(getattr(item, "at_risk")))
    patterns = counts["event_patterns"]
    assert isinstance(patterns, dict)
    _increment(patterns, _event_pattern(item))
    exclusions = counts["learning_exclusion_reasons"]
    assert isinstance(exclusions, dict)
    for reason in getattr(item, "learning_exclusion_reasons"):
        _increment(exclusions, str(reason))


def _row_inconsistencies(row: ActionIntentionTemporalTargetRow) -> list[str]:
    key = f"group-{row.group_id}:sequence-{row.start_sequence}"
    issues = []
    if row.schema != TEMPORAL_TARGET_SCHEMA:
        issues.append(f"{key}:temporal-schema")
    if len(row.offsets) != H12_EXPOSURE_ROOTS:
        return [f"{key}:offset-count"]
    if [item.offset for item in row.offsets] != list(range(H12_EXPOSURE_ROOTS)):
        issues.append(f"{key}:offset-order")
    first_hit = next((item.offset for item in row.offsets if item.hit), None)
    if first_hit != row.factual_first_hit_offset:
        issues.append(f"{key}:factual-first-hit")
    action_ends = [item.offset for item in row.offsets if item.action_end]
    if len(action_ends) > 1:
        issues.append(f"{key}:multiple-action-ends")
    risk_closed = False
    retention_false = False
    retention_unknown = False
    for item in row.offsets:
        prefix = f"{key}:offset-{item.offset}"
        if item.at_risk and risk_closed:
            issues.append(f"{prefix}:at-risk-reopened")
        risk_closed = risk_closed or not item.at_risk
        if retention_false and item.action_retained is not False:
            issues.append(f"{prefix}:retention-after-false")
        if retention_unknown and item.action_retained is True:
            issues.append(f"{prefix}:retention-after-unknown")
        retention_false = retention_false or item.action_retained is False
        retention_unknown = retention_unknown or item.action_retained is None
        if item.action_end and (
            item.intended_action_executed is not False
            or item.action_retained is not False
            or item.offset == 0
        ):
            issues.append(f"{prefix}:invalid-action-end")
        if not item.transition_observed and any(
            bool(getattr(item, name))
            for name in EVENT_NAMES
            if name != "episode_truncation"
        ):
            issues.append(f"{prefix}:event-without-transition")
    return issues


def audit_action_intention_lifecycle_episode(run_dir: Path) -> dict[str, object]:
    """Audit every randomized h12 group start in one complete episode."""
    run_dir = Path(run_dir).resolve()
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    schemas = run.get("schemas") if isinstance(run, dict) else None
    schema_issues = []
    if not isinstance(schemas, dict):
        schema_issues.append("run:missing-schemas")
        schemas = {}
    if schemas.get("frame") != FRAME_SCHEMA:
        schema_issues.append(f"run:unsupported-frame-schema:{schemas.get('frame')}")
    if schemas.get("transition") != TRANSITION_SCHEMA:
        schema_issues.append(
            f"run:unsupported-transition-schema:{schemas.get('transition')}"
        )

    temporal_rows = project_action_intention_temporal_targets(run_dir)
    frozen_rows = action_exposure_target_rows(
        run_dir, exposure_roots=H12_EXPOSURE_ROOTS
    )
    episode_ids = {
        row.episode_id for row in (*temporal_rows, *frozen_rows)
    }
    episode_id = next(iter(episode_ids), run_dir.name)
    inconsistencies = list(schema_issues)
    if len(episode_ids) != 1:
        inconsistencies.append("episode:identity-count")

    temporal_keys = [(row.group_id, row.start_sequence) for row in temporal_rows]
    frozen_keys = [(row.group_id, row.start_sequence) for row in frozen_rows]
    if len(set(temporal_keys)) != len(temporal_keys):
        inconsistencies.append("episode:duplicate-temporal-key")
    if len(set(frozen_keys)) != len(frozen_keys):
        inconsistencies.append("episode:duplicate-frozen-key")
    temporal = dict(zip(temporal_keys, temporal_rows, strict=True))
    frozen = dict(zip(frozen_keys, frozen_rows, strict=True))
    for key in sorted(set(temporal) - set(frozen)):
        inconsistencies.append(f"group-{key[0]}:sequence-{key[1]}:missing-frozen-row")
    for key in sorted(set(frozen) - set(temporal)):
        inconsistencies.append(f"group-{key[0]}:sequence-{key[1]}:missing-temporal-row")

    per_offset = [_offset_counts() for _ in range(H12_EXPOSURE_ROOTS)]
    event_patterns: dict[str, int] = {}
    status_counts: Counter[str] = Counter()
    by_action: dict[str, dict[str, int]] = {}
    hit_paths: dict[str, dict[str, int]] = {}
    retention: dict[str, int] = {}
    retention_by_action: dict[str, dict[str, int]] = {}
    mismatch_rows = []
    field_agreement = {field: 0 for field in RECONSTRUCTION_FIELDS}
    exact_rows = 0
    episode_offset_counts: dict[str, int] = {}

    for key in sorted(set(temporal) & set(frozen)):
        row = temporal[key]
        expected = frozen[key]
        inconsistencies.extend(_row_inconsistencies(row))
        reconstructed = row.reconstruction
        mismatches = {}
        for field in RECONSTRUCTION_FIELDS:
            observed_value = getattr(reconstructed, field)
            expected_value = getattr(expected, field)
            if observed_value == expected_value:
                field_agreement[field] += 1
            else:
                mismatches[field] = {
                    "frozen": expected_value,
                    "temporal": observed_value,
                }
        if mismatches:
            mismatch_rows.append({
                "episode_id": episode_id,
                "group_id": row.group_id,
                "start_sequence": row.start_sequence,
                "fields": mismatches,
            })
            fields = "+".join(sorted(mismatches))
            inconsistencies.append(
                f"group-{row.group_id}:sequence-{row.start_sequence}:"
                f"reconstruction:{fields}"
            )
        else:
            exact_rows += 1

        eligible = expected.label is not None
        positive = expected.label is True
        factual_hit = row.factual_first_hit_offset is not None
        counts = _row_counts(
            row,
            eligible=eligible,
            positive=positive,
            factual_hit=factual_hit,
        )
        _merge_counts(episode_offset_counts, counts)
        action_counts = by_action.setdefault(row.intended_action, {})
        _merge_counts(action_counts, counts)
        path = _hit_path(row)
        path_counts = hit_paths.setdefault(path, {})
        _merge_counts(path_counts, counts)
        status_counts[expected.status] += 1

        length, retention_state = _retention_summary(row)
        retention_key = f"{length}:{retention_state}"
        _increment(retention, retention_key)
        action_retention = retention_by_action.setdefault(row.intended_action, {})
        _increment(action_retention, retention_key)

        for item in row.offsets:
            _count_offset(
                per_offset[item.offset],
                item,
                factual_first_hit=row.factual_first_hit_offset,
                frozen_eligible=eligible,
                frozen_positive=positive,
                frozen_hit_offset=expected.hit_offset,
            )
            _increment(event_patterns, _event_pattern(item))

    group_starts = len(frozen_rows)
    frozen_eligible = sum(row.label is not None for row in frozen_rows)
    positives = sum(row.label is True for row in frozen_rows)
    factual_hits = sum(
        row.factual_first_hit_offset is not None for row in temporal_rows
    )
    if sum(status_counts.values()) != len(set(temporal) & set(frozen)):
        inconsistencies.append("episode:status-conservation")
    if frozen_eligible != (
        status_counts["accepted-label-0"] + status_counts["accepted-label-1"]
    ):
        inconsistencies.append("episode:eligibility-conservation")
    if positives != status_counts["accepted-label-1"]:
        inconsistencies.append("episode:positive-conservation")

    episode_counts = {
        "group_starts": group_starts,
        "frozen_eligible": frozen_eligible,
        "frozen_censored": group_starts - frozen_eligible,
        "positive": positives,
        "witnessed_first_hit": factual_hits,
        **{
            key: value
            for key, value in episode_offset_counts.items()
            if key not in (
                "group_starts",
                "frozen_eligible",
                "frozen_censored",
                "positive",
                "witnessed_first_hit",
            )
        },
    }
    return {
        "schema": LIFECYCLE_AUDIT_SCHEMA,
        "episode_id": episode_id,
        "source_schemas": {
            "frame": schemas.get("frame"),
            "transition": schemas.get("transition"),
            "action_exposure": ACTION_EXPOSURE_SCHEMA,
            "temporal_target": TEMPORAL_TARGET_SCHEMA,
        },
        "counts": episode_counts,
        "frozen_status": dict(sorted(status_counts.items())),
        "reconstruction": {
            "compared_rows": len(set(temporal) & set(frozen)),
            "exact_rows": exact_rows,
            "field_agreement": field_agreement,
            "mismatches": mismatch_rows,
        },
        "per_offset": [
            {"offset": offset, **counts}
            for offset, counts in enumerate(per_offset)
        ],
        "event_patterns": dict(sorted(event_patterns.items())),
        "retention_length_distribution": dict(sorted(retention.items())),
        "retention_length_by_action": {
            action: dict(sorted(counts.items()))
            for action, counts in sorted(retention_by_action.items())
        },
        "by_action": {
            action: dict(sorted(counts.items()))
            for action, counts in sorted(by_action.items())
        },
        "by_lifecycle_path": {
            path: dict(sorted(counts.items()))
            for path, counts in sorted(hit_paths.items())
        },
        "inconsistencies": sorted(inconsistencies),
    }


def _audit_episode(path: Path) -> dict[str, object]:
    return audit_action_intention_lifecycle_episode(path)


def audit_action_intention_lifecycle_split(
    run_dirs: Iterable[Path],
    *,
    split: str,
    workers: int,
) -> dict[str, object]:
    """Aggregate one ordered complete-episode split without crossing episodes."""
    paths = tuple(Path(path).resolve() for path in run_dirs)
    if (
        not paths
        or split not in ("train", "development")
        or workers <= 0
        or workers > len(paths)
    ):
        raise ValueError("lifecycle audit split settings are invalid")
    if workers == 1:
        episodes = [_audit_episode(path) for path in paths]
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
        ) as executor:
            episodes = list(executor.map(_audit_episode, paths))
    episode_ids = [str(episode["episode_id"]) for episode in episodes]
    inconsistencies = [
        {"episode_id": episode["episode_id"], "condition": issue}
        for episode in episodes
        for issue in episode["inconsistencies"]
    ]
    if len(set(episode_ids)) != len(episode_ids):
        inconsistencies.append({
            "episode_id": None,
            "condition": "split:duplicate-episode-identity",
        })

    counts: dict[str, int] = {}
    status: dict[str, int] = {}
    events: dict[str, int] = {}
    retention: dict[str, int] = {}
    by_action: dict[str, dict[str, int]] = {}
    by_path: dict[str, dict[str, int]] = {}
    per_offset = [_offset_counts() for _ in range(H12_EXPOSURE_ROOTS)]
    reconstruction = {
        "compared_rows": 0,
        "exact_rows": 0,
        "field_agreement": {field: 0 for field in RECONSTRUCTION_FIELDS},
        "mismatches": [],
    }
    by_episode = {}
    retention_by_episode_action = []

    for episode in episodes:
        _merge_counts(counts, episode["counts"])
        _merge_counts(status, episode["frozen_status"])
        _merge_counts(events, episode["event_patterns"])
        _merge_counts(retention, episode["retention_length_distribution"])
        episode_id = str(episode["episode_id"])
        by_episode[episode_id] = dict(episode["counts"])
        for action, values in episode["retention_length_by_action"].items():
            retention_by_episode_action.append({
                "episode_id": episode_id,
                "assigned_action": action,
                "distribution": dict(values),
            })
        for group_name, destination in (
            ("by_action", by_action),
            ("by_lifecycle_path", by_path),
        ):
            for name, values in episode[group_name].items():
                _merge_counts(destination.setdefault(name, {}), values)
        episode_reconstruction = episode["reconstruction"]
        reconstruction["compared_rows"] += int(
            episode_reconstruction["compared_rows"]
        )
        reconstruction["exact_rows"] += int(episode_reconstruction["exact_rows"])
        reconstruction["mismatches"].extend(episode_reconstruction["mismatches"])
        for field, value in episode_reconstruction["field_agreement"].items():
            reconstruction["field_agreement"][field] += int(value)
        for offset, source in enumerate(episode["per_offset"]):
            target = per_offset[offset]
            for key, value in source.items():
                if key == "offset":
                    continue
                if key in ("event_patterns", "learning_exclusion_reasons"):
                    _merge_counts(target[key], value)
                else:
                    target[key] = int(target[key]) + int(value)

    if counts.get("group_starts", 0) != sum(
        by_episode[row]["group_starts"] for row in by_episode
    ):
        inconsistencies.append({
            "episode_id": None,
            "condition": "split:episode-count-conservation",
        })
    if counts.get("frozen_eligible", 0) != (
        status.get("accepted-label-0", 0) + status.get("accepted-label-1", 0)
    ):
        inconsistencies.append({
            "episode_id": None,
            "condition": "split:eligibility-conservation",
        })
    if counts.get("positive", 0) != status.get("accepted-label-1", 0):
        inconsistencies.append({
            "episode_id": None,
            "condition": "split:positive-conservation",
        })

    return {
        "schema": LIFECYCLE_AUDIT_SCHEMA,
        "split": split,
        "episode_ids": episode_ids,
        "counts": dict(sorted(counts.items())),
        "frozen_status": dict(sorted(status.items())),
        "reconstruction": reconstruction,
        "per_offset": [
            {"offset": offset, **values}
            for offset, values in enumerate(per_offset)
        ],
        "event_patterns": dict(sorted(events.items())),
        "retention_length_distribution": dict(sorted(retention.items())),
        "retention_length_by_episode_action": retention_by_episode_action,
        "by_episode": dict(sorted(by_episode.items())),
        "by_action": {
            name: dict(sorted(values.items()))
            for name, values in sorted(by_action.items())
        },
        "by_lifecycle_path": {
            name: dict(sorted(values.items()))
            for name, values in sorted(by_path.items())
        },
        "inconsistencies": inconsistencies,
        "episodes": episodes,
    }
