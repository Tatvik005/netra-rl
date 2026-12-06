"""
tests/test_reward.py: Unit tests for NETRA-RL fusion, confusion-matrix reward, and LoRa cost logic.

Verifies:
1. TP (label=1, alert=1) -> +9.0 (+10 base - 1 LoRa cost), outcome="TP"
2. FP (label=0, alert=1) -> -6.0 (-5 base - 1 LoRa cost), outcome="FP"
3. FN (label=1, alert=0) -> -20.0 (no LoRa cost), outcome="FN"
4. TN (label=0, alert=0) -> 0.0 (no LoRa cost), outcome="TN"
5. compute_p_dist boundary checks (d=0.5, 5.0, 2.75, and clipping outside [0.5, 5.0])
6. evaluate_sensor_step end-to-end check on intruder reading (pir=1, d=1.4, label=1, tau=0.65)
"""

import pytest
import numpy as np

from env.fusion_reward import (
    compute_p_dist,
    compute_fusion_score,
    compute_alert,
    compute_reward,
    evaluate_sensor_step,
    REWARD_TP,
    REWARD_FP,
    REWARD_FN,
    REWARD_TN,
    LORA_ALERT_COST,
)


def test_true_positive_reward():
    """1. TP (label=1, alert=1) returns +9.0 (+10 base - 1 LoRa alert cost) and outcome 'TP'."""
    reward, outcome = compute_reward(label=1, alert=1)
    assert reward == 9.0
    assert outcome == "TP"
    assert reward == REWARD_TP
    assert reward == (10.0 - LORA_ALERT_COST)


def test_false_positive_reward():
    """2. FP (label=0, alert=1) returns -6.0 (-5 base - 1 LoRa alert cost) and outcome 'FP'."""
    reward, outcome = compute_reward(label=0, alert=1)
    assert reward == -6.0
    assert outcome == "FP"
    assert reward == REWARD_FP
    assert reward == (-5.0 - LORA_ALERT_COST)


def test_false_negative_reward():
    """3. FN (label=1, alert=0) returns -20.0 and outcome 'FN' (no LoRa alert sent)."""
    reward, outcome = compute_reward(label=1, alert=0)
    assert reward == -20.0
    assert outcome == "FN"
    assert reward == REWARD_FN


def test_true_negative_reward():
    """4. TN (label=0, alert=0) returns 0.0 and outcome 'TN' (no LoRa alert sent)."""
    reward, outcome = compute_reward(label=0, alert=0)
    assert reward == 0.0
    assert outcome == "TN"
    assert reward == REWARD_TN


def test_compute_p_dist_boundaries_and_clipping():
    """5. compute_p_dist boundary checks: d=0.5 -> 1.0, d=5.0 -> 0.0, d=2.75 -> 0.5, and clipping."""
    # Exact boundary checks
    assert pytest.approx(compute_p_dist(0.5), rel=1e-6) == 1.0
    assert pytest.approx(compute_p_dist(5.0), rel=1e-6) == 0.0
    assert pytest.approx(compute_p_dist(2.75), rel=1e-6) == 0.5

    # Linear proportionality check at 1.4m: (5.0 - 1.4) / 4.5 = 3.6 / 4.5 = 0.8
    assert pytest.approx(compute_p_dist(1.4), rel=1e-6) == 0.8

    # Clipping below minimum distance (d < 0.5m)
    assert compute_p_dist(0.0) == 1.0
    assert compute_p_dist(-1.5) == 1.0

    # Clipping above maximum distance (d > 5.0m)
    assert compute_p_dist(5.5) == 0.0
    assert compute_p_dist(10.0) == 0.0


def test_evaluate_sensor_step_end_to_end():
    """6. evaluate_sensor_step end-to-end check on intruder reading:
    pir=1, distance=1.4, label=1, tau=0.65 -> p_dist=0.8, S=0.88, alert=1, reward=9.0, outcome='TP'.
    """
    res = evaluate_sensor_step(pir=1, distance=1.4, label=1, tau=0.65)

    assert pytest.approx(res["p_dist"], rel=1e-6) == 0.8
    assert pytest.approx(res["score"], rel=1e-6) == 0.88
    assert res["alert"] == 1
    assert res["reward"] == 9.0
    assert res["outcome"] == "TP"


def test_array_vectorized_processing():
    """Vectorized NumPy array inputs for batch and offline dataset evaluation."""
    labels = np.array([1, 0, 1, 0])
    alerts = np.array([1, 1, 0, 0])

    rewards, outcomes = compute_reward(labels, alerts)
    np.testing.assert_array_equal(rewards, np.array([9.0, -6.0, -20.0, 0.0]))
    np.testing.assert_array_equal(outcomes, np.array(["TP", "FP", "FN", "TN"]))

    distances = np.array([0.5, 1.4, 2.75, 5.0, 6.0, 0.1])
    expected_p = np.array([1.0, 0.8, 0.5, 0.0, 0.0, 1.0])
    np.testing.assert_allclose(compute_p_dist(distances), expected_p, rtol=1e-5)

    pirs = np.array([1, 1, 0, 0])
    p_dists = np.array([0.8, 0.2, 0.8, 0.2])
    # 0.4*1 + 0.6*0.8 = 0.88
    # 0.4*1 + 0.6*0.2 = 0.52
    # 0.4*0 + 0.6*0.8 = 0.48
    # 0.4*0 + 0.6*0.2 = 0.12
    expected_s = np.array([0.88, 0.52, 0.48, 0.12])
    np.testing.assert_allclose(compute_fusion_score(pirs, p_dists), expected_s, rtol=1e-5)

    alerts_computed = compute_alert(expected_s, tau=0.50)
    np.testing.assert_array_equal(alerts_computed, np.array([1, 1, 0, 0]))


def test_invalid_input_error():
    """Ensure invalid non-binary label/alert and invalid distance bounds raise ValueError."""
    with pytest.raises(ValueError):
        compute_reward(label=2, alert=1)
    with pytest.raises(ValueError):
        compute_reward(label=1, alert=3)
    with pytest.raises(ValueError):
        compute_reward(label=1.5, alert=1)
    with pytest.raises(ValueError):
        compute_reward(label=np.array([0.7]), alert=np.array([1]))
    with pytest.raises(ValueError):
        compute_reward(label=np.array([0, 2]), alert=np.array([0, 1]))
    with pytest.raises(ValueError):
        compute_reward(label=np.array([0, 1]), alert=np.array([0, -1]))
    with pytest.raises(ValueError):
        compute_reward(label=np.array([0, 1]), alert=np.array([0, 1, 0]))
    with pytest.raises(ValueError):
        compute_p_dist(2.0, d_min=2.0, d_max=2.0)
    with pytest.raises(ValueError):
        compute_p_dist(float("nan"))
    with pytest.raises(ValueError):
        compute_fusion_score(float("nan"), 0.5)
    with pytest.raises(ValueError):
        compute_alert(float("nan"), 0.5)
    with pytest.raises(ValueError):
        evaluate_sensor_step(pir=1, distance=float("nan"), label=1, tau=0.5)


def test_netra_env_invalid_inputs_and_determinism(tmp_path):
    """Verify NetraEnv rejects empty/NaN/non-binary CSVs and invalid episode_len, and is deterministic under seed."""
    import pandas as pd
    from env.netra_env import NetraEnv

    empty_csv = tmp_path / "empty.csv"
    pd.DataFrame(columns=["hour", "pir", "distance", "label"]).to_csv(empty_csv, index=False)
    with pytest.raises(ValueError):
        NetraEnv(str(empty_csv))

    nan_csv = tmp_path / "nan.csv"
    pd.DataFrame([{"hour": 0, "pir": np.nan, "distance": 1.0, "label": 1}]).to_csv(nan_csv, index=False)
    with pytest.raises(ValueError):
        NetraEnv(str(nan_csv))

    bad_label_csv = tmp_path / "bad_label.csv"
    pd.DataFrame([{"hour": 0, "pir": 1, "distance": 1.0, "label": 2}]).to_csv(bad_label_csv, index=False)
    with pytest.raises(ValueError):
        NetraEnv(str(bad_label_csv))

    bad_pir_csv = tmp_path / "bad_pir.csv"
    pd.DataFrame([{"hour": 0, "pir": 2, "distance": 1.0, "label": 1}]).to_csv(bad_pir_csv, index=False)
    with pytest.raises(ValueError):
        NetraEnv(str(bad_pir_csv))

    valid_csv = tmp_path / "valid.csv"
    pd.DataFrame([
        {"hour": h, "pir": h % 2, "distance": 1.5 if h % 2 else 4.2, "label": h % 2}
        for h in range(24)
    ]).to_csv(valid_csv, index=False)
    with pytest.raises(ValueError):
        NetraEnv(str(valid_csv), episode_len=0)

    e1 = NetraEnv(str(valid_csv), episode_len=10)
    e2 = NetraEnv(str(valid_csv), episode_len=10)
    o1, _ = e1.reset(seed=123)
    o2, _ = e2.reset(seed=123)
    np.testing.assert_allclose(o1, o2)
    for a in (0, 2, 4, 1, 5):
        n1, r1, t1, tr1, _ = e1.step(a)
        n2, r2, t2, tr2, _ = e2.step(a)
        np.testing.assert_allclose(n1, n2)
        assert (r1, t1, tr1) == (r2, t2, tr2)


def test_netra_env_mdp_and_battery(tmp_path):
    """Verify NetraEnv scores the observed row, progresses diurnally, and terminates on battery depletion."""
    import pandas as pd
    from env.netra_env import NetraEnv, TAUS, BATTERY_DEAD_PENALTY

    rows = [
        {"hour": h, "event": "human", "pir": 1, "distance": 1.0, "label": 1}
        for h in range(24)
    ]
    csv_path = tmp_path / "tiny_sensor.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    env = NetraEnv(str(csv_path), episode_len=400, diurnal=True)
    obs, info = env.reset(seed=42)
    start_hour = info["hour"]

    # Step with tau=0.3 (index 0): observed row has pir=1, d=1.0 -> alert=1, TP=+9.0
    obs2, reward, terminated, truncated, step_info = env.step(0)
    assert step_info["tau"] == TAUS[0]
    assert step_info["alert"] == 1
    assert reward == 9.0
    assert not terminated
    assert not truncated

    # Next observation should advance by +1 hour mod 24
    expected_ang = 2.0 * np.pi * ((start_hour + 1) % 24) / 24.0
    assert pytest.approx(obs2[2], abs=1e-5) == np.sin(expected_ang)
    assert pytest.approx(obs2[3], abs=1e-5) == np.cos(expected_ang)

    # Continue alerting until battery depletes (1.0 / 0.011 = 91 steps total)
    while not (terminated or truncated):
        obs2, reward, terminated, truncated, step_info = env.step(0)
    assert terminated
    assert not truncated
    assert step_info["battery"] == 0.0
    assert reward == 9.0 + BATTERY_DEAD_PENALTY
