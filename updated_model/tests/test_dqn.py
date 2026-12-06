"""
tests/test_dqn.py: Unit and smoke tests for Week 3 DQN pipeline (agent/train_dqn.py).
"""

from pathlib import Path
import numpy as np

from agent.baselines import BENCHMARK_SEEDS
from agent.train_dqn import (
    make_dqn_policy,
    select_train_val_csvs,
    train_single_seed,
)
from env.netra_env import NetraEnv, TAUS


def test_train_val_split_excludes_benchmark_seeds():
    """Ensure training and validation CSVs never overlap with held-out BENCHMARK_SEEDS."""
    data_dir = Path(__file__).resolve().parent.parent / "data"
    benchmark_names = {f"sensor_v2_seed{s}.csv" for s in BENCHMARK_SEEDS}

    for idx in range(len(BENCHMARK_SEEDS)):
        train_csvs, val_csv = select_train_val_csvs(data_dir, seed_idx=idx)
        assert len(train_csvs) >= 1
        for p in train_csvs + [val_csv]:
            assert p.exists()
            assert p.name not in benchmark_names
        assert val_csv not in train_csvs


def test_dqn_train_and_policy_smoke(tmp_path):
    """Smoke test DQN training, saving, loading, and deterministic action selection."""
    data_dir = Path(__file__).resolve().parent.parent / "data"
    models_dir = tmp_path / "models"

    model_path, curve_df = train_single_seed(
        seed=42,
        seed_idx=0,
        data_dir=data_dir,
        models_dir=models_dir,
        total_timesteps=2500,
        eval_freq=2000,
        n_eval_episodes=2,
    )
    assert model_path.exists()
    assert not curve_df.empty
    assert {"seed", "timesteps", "val_return_mean"} <= set(curve_df.columns)

    from stable_baselines3 import DQN

    loaded = DQN.load(str(model_path), device="cpu")
    policy = make_dqn_policy(loaded)
    env = NetraEnv(str(data_dir / "sensor_v2_seed42.csv"), episode_len=20)
    obs, _ = env.reset(seed=42)
    action = policy(obs, np.random.default_rng(42))
    assert 0 <= action < len(TAUS)
    env.close()
