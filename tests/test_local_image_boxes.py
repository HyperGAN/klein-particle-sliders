"""Audit complete paired workloads, including reconstruction of the saved slider."""

import hashlib
import json
from pathlib import Path

import pytest


DATA = json.loads((Path(__file__).parents[1] / "docs/local-image-boxes.json").read_text())


def test_identity_and_scenes():
    assert DATA["model"] == "flux-2-klein"
    assert DATA["revision"] == "a3b4f4849157f664bdbc776fd7453c2783562f4d"
    assert DATA["precision"] == "bfloat16"
    assert DATA["schema"] == "particle-slider-local-image-v1"
    assert DATA["panels"] and DATA["trials"]
    for digest, panel in DATA["panels"].items():
        payload = json.dumps(panel, sort_keys=True, separators=(",", ":")).encode()
        assert hashlib.sha256(payload).hexdigest() == digest
        train = {v for row in panel["training"] for v in row.values()}
        held = {prompt for prompt, seed in panel["held"]}
        assert len(train) == 8 and len(held) == 3 and not train & held


@pytest.mark.parametrize("t", DATA["trials"], ids=lambda t: t["run"])
def test_paired_trial(t):
    panel = DATA["panels"][t["panel"]]
    limits, peaks, times = t["limits"], t["peaks"], t["times"]
    assert limits["swap_bytes"] == 0
    assert limits["physical_device"] == "NVIDIA RTX A6000"
    assert 0 < peaks["scope_peak_mib"] <= limits["scope_limit_gib"] * 1024
    assert 0 < peaks["fit_reserved_mib"] <= limits["torch_cap_mib"]
    assert 0 < peaks["replay_reserved_mib"] <= limits["torch_cap_mib"]
    assert peaks["gpu_sampled_mib"] > 0
    assert 0 < times["ready_s"] <= times["prep_s"] < times["first_s"]
    assert times["first_s"] < times["prep_s"] + times["fit_and_export_s"]
    assert all(times[k] > 0 for k in ("reopen_s", "control_s", "active_s"))
    assert sum(times[k] for k in ("reopen_s", "control_s", "active_s")) <= times["replay_s"] + 0.002
    total = sum(times[k] for k in ("prep_s", "fit_and_export_s", "replay_s"))
    assert times["active_worker_s"] == pytest.approx(total, abs=0.002)
    assert len(bytes.fromhex(t["raw_sha256"])) == 32
    assert t["formulation"] == "particle-joint2-r16-v1"
    assert [row["seed"] for row in t["held"]] == [s for p, s in panel["held"]]
    for row in t["held"]:
        control, active = row["control"], row["active"]
        assert control["strength"] == 0 and active["strength"] == t.get("active_strength", 1)
        assert row["unloaded_sha256"] == control["pixels_sha256"]
        assert active["pixels_sha256"] != control["pixels_sha256"]
        assert control["relative_drop_pct"] == 0
    if "external_replay" in t:
        replay = t["external_replay"]
        assert replay["raw_sha256"] == t["raw_sha256"] and replay["elapsed_s"] > 0
        assert replay["pairs"] == [
            {key: row[key]["pixels_sha256"] for key in ("control", "active")}
            for row in t["held"]
        ]


def test_same_panel_dose_comparison_after_clean_reload():
    from statistics import mean

    trials = [t for t in DATA["trials"] if "external_replay" in t]
    assert trials
    for trial in trials:
        assert trial["active_strength"] == 0.5
        full = trial["external_replay"]["full"]
        assert len(full) == len(trial["held"]) == 3
        assert all(a["strength"] == 1 and len(bytes.fromhex(a["pixels_sha256"])) == 32 for a in full)
        assert all(r["active"]["relative_drop_pct"] > 0 for r in trial["held"])
        assert mean(r["active"]["relative_drop_pct"] for r in trial["held"]) >= 5
        for name in ("active", "control"):
            assert mean(r[name]["subject_clip"] for r in trial["held"]) >= 0.28
        assert mean(r["active"]["image_cosine"] for r in trial["held"]) >= 0.90
        assert mean(r["image_cosine"] for r in full) < 0.90
