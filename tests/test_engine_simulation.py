from __future__ import annotations

from app.contracts import SUCCESS_BAND_HIGH, SUCCESS_BAND_LOW
from app.engine.simulation import run_simulation


def _cohort_mean(xs):
    return sum(xs) / len(xs)


def test_new_material_success_converges_into_band():
    m = run_simulation(n_learners=6, n_steps=400, seed=0)
    final = m["final_new_material_success"]
    mean = _cohort_mean(final)
    assert SUCCESS_BAND_LOW <= mean <= SUCCESS_BAND_HIGH
    # ideally near the target ~0.85
    assert abs(mean - 0.85) < 0.10


def test_new_material_success_in_band_across_seeds():
    for seed in (0, 1, 2):
        m = run_simulation(n_learners=6, n_steps=400, seed=seed)
        mean = _cohort_mean(m["final_new_material_success"])
        assert SUCCESS_BAND_LOW <= mean <= SUCCESS_BAND_HIGH, (seed, mean)


def test_rolling_new_success_last_window_in_band():
    m = run_simulation(n_learners=6, n_steps=400, seed=0)
    last = m["rolling_new_success"][-1]
    assert last is not None
    assert SUCCESS_BAND_LOW <= last <= SUCCESS_BAND_HIGH


def test_mastered_count_monotonic_non_decreasing():
    m = run_simulation(n_learners=6, n_steps=400, seed=0)
    assert m["mastered_monotonic"] is True
    traj = m["mastered_over_time"]
    for a, b in zip(traj, traj[1:]):
        assert b >= a - 1e-9  # cohort-mean cumulative count never drops


def test_no_kc_mastered_before_prereqs():
    for seed in (0, 1, 2):
        m = run_simulation(n_learners=6, n_steps=300, seed=seed)
        assert m["prereq_violation"] is False, seed


def test_determinism_same_seed_same_result():
    a = run_simulation(n_learners=4, n_steps=200, seed=3)
    b = run_simulation(n_learners=4, n_steps=200, seed=3)
    assert a["final_new_material_success"] == b["final_new_material_success"]
    assert a["mastered_over_time"] == b["mastered_over_time"]
