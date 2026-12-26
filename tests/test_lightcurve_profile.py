import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from conjecture_lab.discovery.prescreen import run_prescreen
from conjecture_lab.discovery.explorer import _heuristic_lead

ROOT = Path(__file__).parents[1]
PROFILE = yaml.safe_load((ROOT / "configs/profiles/tess_periodic_dips.yaml").read_text())


def test_public_tess_positive_and_scrambled_control():
    candidates = run_prescreen(ROOT / "data/samples/tess_pimen.jsonl", PROFILE)
    assert [c.candidate_id for c in candidates] == ["TIC261136679"]
    c = candidates[0]
    assert abs(c.features["period_days"] - 6.27) < 0.04
    assert c.features["observed_events"] >= 3
    lead = _heuristic_lead(c, "synthetic-run", "tess")
    assert lead.anomaly_type == "periodic_photometric_dip"
    assert "Not confirmation" in lead.hypothesis


def test_irregular_cadence_quality_and_constant_controls(tmp_path):
    rng = np.random.default_rng(123)
    t = np.sort(rng.uniform(0, 18, 1200))
    t = t[(t < 6) | (t > 8)]
    period = 2.85
    y = 1 + rng.normal(0, 0.001, len(t))
    y[np.mod(t - .4, period) < .14] -= .012
    quality = np.zeros(len(t), int)
    quality[::23] = 1
    y[quality != 0] = 15.0
    const = np.ones(len(t))
    single = 1 + rng.normal(0, 0.001, len(t))
    single[np.abs(t - 9.2) < 0.07] -= .08
    p = tmp_path / "lc.jsonl"
    rows = [dict(id="synthetic", time=t.tolist(), flux=y.tolist(), quality=quality.tolist()),
            dict(id="flat", time=t.tolist(), flux=const.tolist()),
            dict(id="single_event", time=t.tolist(), flux=single.tolist()),
            dict(id="permuted", time=t.tolist(), flux=rng.permutation(y[quality == 0]).tolist())]
    rows[-1]["time"] = t[quality == 0].tolist()
    p.write_text("\n".join(json.dumps(r) for r in rows))
    result = run_prescreen(p, PROFILE)
    assert result[0].candidate_id == "synthetic"
    assert abs(result[0].features["period_days"] - period) < .05
    assert result[0].features["sample_count"] == int(np.sum(quality == 0))
    assert not {"flat", "single_event"} & {c.candidate_id for c in result}
    # An uncalibrated ranking screen may still retain shuffled aliases.
    assert all(c.score < result[0].score for c in result[1:])


def test_invalid_shape_and_duplicate_ids(tmp_path):
    p = tmp_path / "lc.jsonl"
    p.write_text(json.dumps(dict(id="a", time=[1, 2], flux=[1])))
    with pytest.raises(ValueError, match="equal-length"):
        run_prescreen(p, PROFILE)
    row = json.dumps(dict(id="a", time=[1], flux=[1]))
    p.write_text(row + "\n" + row)
    with pytest.raises(ValueError, match="duplicate"):
        run_prescreen(p, PROFILE)
