from __future__ import annotations

from dataclasses import replace

import th06_rl.action_intention_lifecycle_audit as lifecycle_audit
from tests.test_action_intention_temporal_targets import (
    _decision,
    _exposure,
    _policy_decision,
    _snapshot,
    _write_episode,
)
from th06_rl.action_intention_lifecycle_audit import (
    audit_action_intention_lifecycle_episode,
    audit_action_intention_lifecycle_split,
)
from th06_rl.action_intention_temporal_targets import (
    H12_EXPOSURE_ROOTS,
    project_action_intention_temporal_targets,
)


def _complete_negative(tmp_path):
    rows = [
        (_snapshot(step), _policy_decision(step))
        for step in range(H12_EXPOSURE_ROOTS)
    ]
    rows.append((
        replace(_snapshot(H12_EXPOSURE_ROOTS), in_menu=True),
        _decision("passive", current="left"),
    ))
    return _write_episode(tmp_path, rows, physical_hits=0)


def test_complete_negative_reconstructs_and_conserves_all_eligibility_views(
    tmp_path,
) -> None:
    run_dir = _complete_negative(tmp_path)

    audit = audit_action_intention_lifecycle_episode(run_dir)
    split = audit_action_intention_lifecycle_split(
        [run_dir], split="train", workers=1
    )

    assert audit["reconstruction"]["compared_rows"] == 1
    assert audit["reconstruction"]["exact_rows"] == 1
    assert audit["reconstruction"]["mismatches"] == []
    assert audit["inconsistencies"] == []
    assert audit["frozen_status"] == {"accepted-label-0": 1}
    assert audit["counts"] == {
        "group_starts": 1,
        "frozen_eligible": 1,
        "frozen_censored": 0,
        "positive": 0,
        "witnessed_first_hit": 0,
        "transition_learning_eligible_offsets": 12,
        "transition_learning_ineligible_offsets": 0,
        "transition_learning_unknown_offsets": 0,
        "at_risk_offsets": 12,
        "frozen_eligible_at_risk_offsets": 12,
    }
    assert audit["retention_length_distribution"] == {
        "12:complete-physical-retention": 1
    }
    assert audit["by_lifecycle_path"]["no-factual-hit"]["frozen_eligible"] == 1
    assert all(row["at_risk"] == 1 for row in audit["per_offset"])
    assert all(
        row["transition_learning_eligible_true"] == 1
        for row in audit["per_offset"]
    )
    assert all(row["frozen_eligible_windows"] == 1 for row in audit["per_offset"])
    assert split["counts"] == audit["counts"]
    assert split["by_episode"] == {audit["episode_id"]: audit["counts"]}
    assert split["inconsistencies"] == []


def test_action_end_override_dead_end_and_hit_remain_one_event_pattern(
    tmp_path,
) -> None:
    rows = [(_snapshot(step), _policy_decision(step)) for step in range(3)]
    rows.append((
        _snapshot(3),
        _policy_decision(
            3,
            published="right",
            override_reason="intended-action-no-longer-shield-admissible",
        ),
    ))
    rows.append((
        _snapshot(4, player_state=2, lives=1),
        _decision(
            "control-dead-end:observed shield set empty",
            current="right",
            exposure=_exposure(
                3,
                override_reason="intended-action-no-longer-shield-admissible",
            ),
        ),
    ))
    for frame in range(5, H12_EXPOSURE_ROOTS + 1):
        rows.append((
            replace(
                _snapshot(frame, player_state=2, lives=1),
                in_menu=frame == H12_EXPOSURE_ROOTS,
            ),
            _decision(
                "passive" if frame == H12_EXPOSURE_ROOTS else "player-not-active",
                current="right",
            ),
        ))
    run_dir = _write_episode(tmp_path, rows, physical_hits=1)

    audit = audit_action_intention_lifecycle_episode(run_dir)
    offset = audit["per_offset"][3]

    assert offset["action_end"] == 1
    assert offset["override"] == 1
    assert offset["control_dead_end"] == 1
    assert offset["hit"] == 1
    assert offset["at_risk"] == 1
    assert offset["event_patterns"] == {
        "action_end+override+control_dead_end+hit": 1
    }
    path = (
        "hit+action-end-same-offset+control-dead-end-same-offset"
        "+override-same-offset"
    )
    assert audit["by_lifecycle_path"][path]["positive"] == 1
    assert audit["retention_length_distribution"] == {"3:action-ended": 1}
    assert audit["reconstruction"]["exact_rows"] == 1
    assert audit["inconsistencies"] == []


def test_initial_nonexecution_and_strictly_later_hit_paths_are_distinct(
    tmp_path,
) -> None:
    initial_rows = [(_snapshot(0), _policy_decision(0))]
    for step in range(1, H12_EXPOSURE_ROOTS):
        initial_rows.append((
            _snapshot(step),
            _policy_decision(step, current="right", published="right"),
        ))
    initial_rows.append((
        replace(_snapshot(H12_EXPOSURE_ROOTS), in_menu=True),
        _decision("passive", current="right"),
    ))
    initial_run = _write_episode(
        tmp_path / "initial",
        initial_rows,
        physical_hits=0,
    )

    delayed_rows = [(_snapshot(step), _policy_decision(step)) for step in range(2)]
    delayed_rows.append((
        _snapshot(2),
        _policy_decision(2, published="right"),
    ))
    delayed_rows.append((
        _snapshot(3),
        _decision(
            "control-dead-end:observed shield set empty",
            current="right",
            exposure=_exposure(2),
        ),
    ))
    delayed_rows.append((
        _snapshot(4),
        _decision("player-not-active", current="right"),
    ))
    delayed_rows.append((
        _snapshot(5, player_state=2, lives=1),
        _decision("physical-hit", current="right"),
    ))
    for frame in range(6, H12_EXPOSURE_ROOTS + 1):
        delayed_rows.append((
            replace(
                _snapshot(frame, player_state=2, lives=1),
                in_menu=frame == H12_EXPOSURE_ROOTS,
            ),
            _decision(
                "passive" if frame == H12_EXPOSURE_ROOTS else "player-not-active",
                current="right",
            ),
        ))
    delayed_run = _write_episode(
        tmp_path / "delayed",
        delayed_rows,
        physical_hits=1,
    )

    initial = audit_action_intention_lifecycle_episode(initial_run)
    delayed = audit_action_intention_lifecycle_episode(delayed_run)

    assert initial["retention_length_distribution"] == {
        "0:initial-assignment-not-executed": 1
    }
    assert initial["frozen_status"] == {"censored-assignment-not-executed": 1}
    assert all(row["at_risk"] == 0 for row in initial["per_offset"])
    path = "hit+after-action-end+after-control-dead-end"
    assert delayed["by_lifecycle_path"][path]["positive"] == 1
    assert delayed["per_offset"][2]["action_end"] == 1
    assert delayed["per_offset"][2]["control_dead_end"] == 1
    assert delayed["per_offset"][4]["frozen_positive_first_hit"] == 1


def test_gap_hit_reassignment_and_truncation_are_not_competing_events(
    tmp_path,
) -> None:
    gap_rows = [(_snapshot(step), _policy_decision(step)) for step in range(4)]
    gap_rows.append((_snapshot(4), _policy_decision(4)))
    gap_rows.append((
        _snapshot(6, player_state=2, lives=1),
        _decision(
            "physical-hit",
            current="left",
            exposure=_exposure(4),
            observation_gap=2,
        ),
    ))
    for sequence in range(6, H12_EXPOSURE_ROOTS + 1):
        frame = sequence + 1
        gap_rows.append((
            replace(
                _snapshot(frame, player_state=2, lives=1),
                in_menu=sequence == H12_EXPOSURE_ROOTS,
            ),
            _decision(
                "passive" if sequence == H12_EXPOSURE_ROOTS else "player-not-active",
                current="left",
            ),
        ))
    gap_run = _write_episode(tmp_path / "gap", gap_rows, physical_hits=1)

    reassignment_rows = [
        (_snapshot(step), _policy_decision(step)) for step in range(4)
    ]
    reassignment_rows.append((
        _snapshot(4),
        _policy_decision(0, group_id=1, intended="right", current="right"),
    ))
    reassignment_rows.append((
        _snapshot(5, player_state=2, lives=1),
        _decision(
            "physical-hit",
            current="right",
            exposure=_exposure(0, group_id=1, intended="right"),
        ),
    ))
    for frame in range(6, 17):
        reassignment_rows.append((
            replace(
                _snapshot(frame, player_state=2, lives=1),
                in_menu=frame == 16,
            ),
            _decision(
                "passive" if frame == 16 else "player-not-active",
                current="right",
            ),
        ))
    reassignment_run = _write_episode(
        tmp_path / "reassignment",
        reassignment_rows,
        physical_hits=1,
    )

    truncated_rows = [
        (_snapshot(step), _policy_decision(step)) for step in range(4)
    ]
    truncated_rows.append((
        replace(_snapshot(4), in_menu=True),
        _decision("passive", current="left"),
    ))
    truncated_run = _write_episode(
        tmp_path / "truncated",
        truncated_rows,
        physical_hits=0,
    )

    gap = audit_action_intention_lifecycle_episode(gap_run)
    reassignment = audit_action_intention_lifecycle_episode(reassignment_run)
    truncated = audit_action_intention_lifecycle_episode(truncated_run)

    assert gap["per_offset"][4]["event_patterns"] == {
        "hit+observation_gap": 1
    }
    assert gap["per_offset"][4]["at_risk"] == 0
    assert gap["per_offset"][4]["learning_exclusion_reasons"] == {
        "observation-gap": 1
    }
    assert gap["frozen_status"] == {"censored-observation-gap": 1}
    assert gap["counts"]["witnessed_first_hit"] == 1
    assert gap["counts"]["positive"] == 0
    assert reassignment["per_offset"][4]["event_patterns"][
        "hit+next_assignment"
    ] == 1
    assert reassignment["frozen_status"]["censored-next-assignment"] == 1
    assert truncated["per_offset"][4]["episode_truncation"] == 1
    assert truncated["frozen_status"] == {"unsupported-end": 1}
    assert gap["reconstruction"]["exact_rows"] == 1
    assert reassignment["reconstruction"]["exact_rows"] == 2
    assert truncated["reconstruction"]["exact_rows"] == 1


def test_reconstruction_mismatch_and_unsupported_schema_are_reported(
    tmp_path,
    monkeypatch,
) -> None:
    run_dir = _complete_negative(tmp_path)
    original = project_action_intention_temporal_targets(run_dir)[0]
    offsets = list(original.offsets)
    offsets[0] = replace(offsets[0], hit=True)
    altered = replace(
        original,
        offsets=tuple(offsets),
        factual_first_hit_offset=0,
    )
    monkeypatch.setattr(
        lifecycle_audit,
        "project_action_intention_temporal_targets",
        lambda _run_dir: (altered,),
    )
    monkeypatch.setattr(lifecycle_audit, "FRAME_SCHEMA", "unsupported-fixture")

    audit = audit_action_intention_lifecycle_episode(run_dir)

    mismatch = audit["reconstruction"]["mismatches"][0]
    assert set(mismatch["fields"]) == {"status", "label", "hit_offset"}
    assert audit["reconstruction"]["exact_rows"] == 0
    assert any(
        "reconstruction:hit_offset+label+status" in row
        for row in audit["inconsistencies"]
    )
    assert any("unsupported-frame-schema" in row for row in audit["inconsistencies"])
