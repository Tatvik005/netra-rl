"""
agent/train_dqn.py: Week 3 DQN agent training, evaluation, and policy analysis.

Trains a Stable-Baselines3 DQN policy on disjoint training seeds (never touching
the 5 held-out benchmark test datasets), evaluates across the 5 benchmark seeds
[42, 100, 287, 523, 1024] using the exact Task D protocol (100 episodes/seed),
and compares DQN against all Week 2 baseline policies.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
for p in (PROJECT_ROOT, Path.cwd()):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from agent.baselines import (  # noqa: E402
    BENCHMARK_SEEDS,
    EPISODE_LEN,
    METRICS,
    Policy,
    resolve_dirs,
    run_episode,
    summarize,
)
from env.netra_env import NetraEnv, TAUS  # noqa: E402

BENCHMARK_SET = set(BENCHMARK_SEEDS)


def select_train_val_csvs(
    data_dir: Path,
    seed_idx: int,
    n_train: int = 4,
) -> Tuple[List[Path], Path]:
    """Select disjoint training CSVs and a validation CSV outside BENCHMARK_SEEDS."""
    seeds_dir = data_dir / "seeds_100"
    pool: List[Path] = []
    if seeds_dir.exists():
        for path in sorted(seeds_dir.glob("sensor_v2_seed*.csv")):
            stem = path.stem.replace("sensor_v2_seed", "")
            if stem.isdigit() and int(stem) not in BENCHMARK_SET:
                pool.append(path)

    if len(pool) >= n_train + 1:
        start = (seed_idx * n_train) % (len(pool) - n_train)
        train_csvs = pool[start : start + n_train]
        val_csv = pool[(start + n_train) % len(pool)]
        return train_csvs, val_csv

    # Fallback: generate disjoint synthetic CSVs under results/tmp_train if seeds_100 is absent
    from data.simulate_sensors_v2 import generate_sensor_data

    cache_dir = data_dir / "train_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    train_csvs = []
    for k in range(n_train):
        s = 20000 + seed_idx * 100 + k
        p = cache_dir / f"train_seed{s}.csv"
        if not p.exists():
            generate_sensor_data(seed=s, n_samples=5000).to_csv(p, index=False)
        train_csvs.append(p)
    val_seed = 29000 + seed_idx
    val_csv = cache_dir / f"val_seed{val_seed}.csv"
    if not val_csv.exists():
        generate_sensor_data(seed=val_seed, n_samples=5000).to_csv(val_csv, index=False)
    return train_csvs, val_csv


def make_dqn_policy(model: DQN) -> Policy:
    """Wrap an SB3 DQN model as a deterministic Policy callable."""
    def policy(obs: np.ndarray, rng: np.random.Generator) -> int:
        action, _ = model.predict(obs, deterministic=True)
        return int(action)
    return policy


class EvalCurveCallback(BaseCallback):
    """Periodically evaluates the DQN on a disjoint validation CSV and tracks best weights."""

    def __init__(
        self,
        val_csv: Path,
        eval_freq: int,
        n_eval_episodes: int,
        seed: int,
        best_model_path: Path,
    ):
        super().__init__(verbose=0)
        self.val_csv = val_csv
        self.eval_freq = int(eval_freq)
        self.n_eval_episodes = int(n_eval_episodes)
        self.seed = int(seed)
        self.best_model_path = best_model_path
        self.best_mean_return = -np.inf
        self.records: List[Dict[str, float]] = []
        self._last_eval_step = 0

    def _evaluate_val(self) -> float:
        env = NetraEnv(str(self.val_csv), episode_len=EPISODE_LEN)
        policy = make_dqn_policy(self.model)
        rng = np.random.default_rng(self.seed)
        eps = [
            run_episode(env, policy, rng, seed=(self.seed + 5000) if ep == 0 else None)
            for ep in range(self.n_eval_episodes)
        ]
        env.close()

        df = pd.DataFrame(eps)
        tp, fp, fn, tn = (df[k].sum() for k in ("TP", "FP", "FN", "TN"))
        mean_ret = float(df["return"].mean())
        self.records.append({
            "seed": self.seed,
            "timesteps": int(self.num_timesteps),
            "val_return_mean": mean_ret,
            "val_return_std": float(df["return"].std(ddof=1)),
            "val_detection_rate": float(tp / (tp + fn)) if (tp + fn) > 0 else np.nan,
            "val_far": float(fp / (fp + tn)) if (fp + tn) > 0 else np.nan,
            "val_battery_dead_frac": float(df["battery_dead"].mean()),
        })
        if mean_ret > self.best_mean_return:
            self.best_mean_return = mean_ret
            self.best_model_path.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(str(self.best_model_path))
        return mean_ret

    def _on_step(self) -> bool:
        if (self.num_timesteps - self._last_eval_step) >= self.eval_freq:
            self._last_eval_step = int(self.num_timesteps)
            self._evaluate_val()
        return True

    def _on_training_end(self) -> None:
        if self.num_timesteps > self._last_eval_step or not self.records:
            self._last_eval_step = int(self.num_timesteps)
            self._evaluate_val()


def train_single_seed(
    seed: int,
    seed_idx: int,
    data_dir: Path,
    models_dir: Path,
    total_timesteps: int,
    eval_freq: int,
    n_eval_episodes: int,
) -> Tuple[Path, pd.DataFrame]:
    """Train a DQN for one benchmark seed on disjoint training/validation CSVs."""
    train_csvs, val_csv = select_train_val_csvs(data_dir, seed_idx=seed_idx)

    def make_env_fn(csv_path: Path, offset: int):
        def _init():
            env = NetraEnv(str(csv_path), episode_len=EPISODE_LEN)
            env.reset(seed=seed + 1000 + offset)
            return Monitor(env)
        return _init

    vec_env = DummyVecEnv([make_env_fn(p, i) for i, p in enumerate(train_csvs)])

    model = DQN(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=3e-4,
        buffer_size=50_000,
        learning_starts=2_000,
        batch_size=128,
        tau=1.0,
        gamma=0.99,
        train_freq=1,
        gradient_steps=2,
        target_update_interval=1_000,
        exploration_fraction=0.35,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.05,
        policy_kwargs={"net_arch": [128, 128]},
        seed=seed,
        device="cpu",
        verbose=0,
    )

    best_path = models_dir / f"dqn_seed{seed}.zip"
    callback = EvalCurveCallback(
        val_csv=val_csv,
        eval_freq=eval_freq,
        n_eval_episodes=n_eval_episodes,
        seed=seed,
        best_model_path=best_path,
    )
    model.learn(total_timesteps=total_timesteps, callback=callback, progress_bar=False)
    if not best_path.exists():
        best_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(best_path))
    vec_env.close()

    return best_path, pd.DataFrame(callback.records)


def evaluate_models(
    model_paths: Dict[int, Path],
    data_dir: Path,
    episodes: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate each seed's trained DQN on its held-out benchmark test CSV."""
    episode_rows = []
    seed_rows = []
    policy_name = "DQN (Week 3)"

    for seed in BENCHMARK_SEEDS:
        csv_path = data_dir / f"sensor_v2_seed{seed}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing dataset: {csv_path}")

        model = DQN.load(str(model_paths[seed]), device="cpu")
        policy = make_dqn_policy(model)
        env = NetraEnv(str(csv_path), episode_len=EPISODE_LEN)
        rng = np.random.default_rng(seed)

        eps = []
        for ep in range(episodes):
            res = run_episode(env, policy, rng, seed=seed if ep == 0 else None)
            res.update(policy=policy_name, seed=seed, episode=ep)
            eps.append(res)
        episode_rows.extend(eps)

        df = pd.DataFrame(eps)
        tp, fp, fn, tn = (df[k].sum() for k in ("TP", "FP", "FN", "TN"))
        seed_rows.append({
            "policy": policy_name,
            "seed": seed,
            "return": df["return"].mean(),
            "detection_rate": tp / (tp + fn) if (tp + fn) > 0 else np.nan,
            "far": fp / (fp + tn) if (fp + tn) > 0 else np.nan,
            "alerts": df["alerts"].mean(),
            "length": df["length"].mean(),
            "battery_dead_frac": df["battery_dead"].mean(),
        })
        env.close()

    return pd.DataFrame(episode_rows), pd.DataFrame(seed_rows)


def plot_learning_curve(
    curves_df: pd.DataFrame,
    baseline_best_return: Optional[float],
    baseline_best_name: str,
    out_path: Path,
) -> None:
    """Plot validation episode return vs. training timesteps (mean +/- std across seeds)."""
    agg = curves_df.groupby("timesteps")["val_return_mean"].agg(["mean", "std"]).reset_index()

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(agg["timesteps"], agg["mean"], color="#1f77b4", marker="o", lw=2.2, label="DQN Validation Return")
    ax.fill_between(
        agg["timesteps"],
        agg["mean"] - agg["std"].fillna(0.0),
        agg["mean"] + agg["std"].fillna(0.0),
        color="#1f77b4",
        alpha=0.2,
    )
    if baseline_best_return is not None:
        ax.axhline(
            baseline_best_return,
            color="#d62728",
            linestyle="--",
            lw=1.8,
            label=f"Best Week 2 Baseline: {baseline_best_name} ({baseline_best_return:.1f})",
        )
    ax.set_xlabel("Training Timesteps", fontsize=11, fontweight="bold")
    ax.set_ylabel("Validation Episode Return", fontsize=11, fontweight="bold")
    ax.set_title("NETRA-RL Week 3: DQN Learning Curve (mean ± std across 5 seeds)", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", framealpha=0.9)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved 300 DPI learning curve to: {out_path}")


def plot_comparison_bars(combined_df: pd.DataFrame, out_path: Path) -> None:
    """6-panel bar chart comparing DQN against all Week 2 baselines."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    colors = ["#7f7f7f", "#ff7f0e", "#9467bd", "#2ca02c", "#d62728", "#1f77b4"]
    x = np.arange(len(combined_df))

    for ax, (key, title) in zip(axes.ravel(), METRICS):
        bar_colors = colors[: len(combined_df)]
        ax.bar(
            x,
            combined_df[f"{key}_mean"],
            yerr=combined_df[f"{key}_std"],
            capsize=4,
            color=bar_colors,
            edgecolor="black",
            linewidth=0.6,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(combined_df["policy"], rotation=30, ha="right", fontsize=8)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)
        ax.axhline(0, color="black", lw=0.8)

    fig.suptitle("NETRA-RL Week 3: DQN vs. Week 2 Baseline Policies (mean ± std across 5 seeds)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved 300 DPI comparison chart to: {out_path}")


def plot_policy_analysis(model_path: Path, out_path: Path) -> None:
    """Visualize learned tau threshold across (p_dist, pir) and (battery, hour)."""
    model = DQN.load(str(model_path), device="cpu")
    p_dists = np.linspace(0.0, 1.0, 50)
    batteries = np.linspace(0.05, 1.0, 40)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Panel 1: Mean chosen tau vs. p_dist for PIR=0 vs PIR=1 (Midday, Battery=0.6)
    ang_day = 2.0 * np.pi * 12.0 / 24.0
    for pir_val, color, label in [(0.0, "#1f77b4", "PIR = 0 (No Motion)"), (1.0, "#d62728", "PIR = 1 (Motion)")]:
        obs_batch = np.column_stack([
            np.full_like(p_dists, pir_val),
            p_dists,
            np.full_like(p_dists, np.sin(ang_day)),
            np.full_like(p_dists, np.cos(ang_day)),
            np.full_like(p_dists, 0.6),
        ]).astype(np.float32)
        actions, _ = model.predict(obs_batch, deterministic=True)
        chosen_taus = np.array([TAUS[int(a)] for a in actions])
        axes[0].plot(p_dists, chosen_taus, color=color, lw=2.2, label=label)

    axes[0].set_xlabel("Proximity Score (P_dist)", fontweight="bold")
    axes[0].set_ylabel("Selected Threshold (τ)", fontweight="bold")
    axes[0].set_title("Learned Threshold vs. Proximity & PIR\n(Hour=12, Battery=0.6)", fontsize=10.5, fontweight="bold")
    axes[0].set_ylim(0.25, 0.85)
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(framealpha=0.9)

    # Panel 2: Heatmap of chosen tau over (Battery, Hour) for ambiguous borderline reading (PIR=1, P_dist=0.2)
    hours = np.arange(24)
    grid = np.zeros((len(batteries), len(hours)))
    for bi, b in enumerate(batteries):
        angs = 2.0 * np.pi * hours / 24.0
        obs_batch = np.column_stack([
            np.ones(24),
            np.full(24, 0.2),
            np.sin(angs),
            np.cos(angs),
            np.full(24, b),
        ]).astype(np.float32)
        actions, _ = model.predict(obs_batch, deterministic=True)
        grid[bi, :] = np.array([TAUS[int(a)] for a in actions])

    im = axes[1].imshow(
        grid,
        origin="lower",
        aspect="auto",
        extent=[0, 23, batteries[0], batteries[-1]],
        cmap="viridis",
        vmin=0.3,
        vmax=0.8,
    )
    cbar = fig.colorbar(im, ax=axes[1])
    cbar.set_label("Selected Threshold (τ)", fontweight="bold")
    axes[1].set_xlabel("Hour of Day", fontweight="bold")
    axes[1].set_ylabel("Battery State (B_t)", fontweight="bold")
    axes[1].set_title("Threshold Adaptation on Borderline Signal\n(PIR=1, P_dist=0.2)", fontsize=10.5, fontweight="bold")

    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved 300 DPI policy analysis plot to: {out_path}")


def print_comparison_table(combined_df: pd.DataFrame, episodes: int) -> None:
    """Print comparative summary table of Week 3 DQN vs. Week 2 Baselines."""
    print("\n" + "=" * 118)
    print(f"  NETRA-RL WEEK 3: DQN vs. WEEK 2 BASELINES ({episodes} episodes x {len(BENCHMARK_SEEDS)} seeds, "
          f"episode_len={EPISODE_LEN})")
    print("=" * 118)
    print(f"{'Policy':<20} | {'Return':>16} | {'Detection':>15} | {'FAR':>15} | "
          f"{'Alerts/ep':>15} | {'Ep. length':>14} | {'Dead':>6}")
    print("-" * 118)
    for _, r in combined_df.iterrows():
        print(
            f"{r['policy']:<20} | "
            f"{r['return_mean']:>8.1f} ± {r['return_std']:<5.1f} | "
            f"{r['detection_rate_mean']:>6.1%} ± {r['detection_rate_std']:<5.1%} | "
            f"{r['far_mean']:>6.2%} ± {r['far_std']:<5.2%} | "
            f"{r['alerts_mean']:>7.1f} ± {r['alerts_std']:<4.1f} | "
            f"{r['length_mean']:>6.1f} ± {r['length_std']:<4.1f} | "
            f"{r['battery_dead_frac_mean']:>5.0%}"
        )
    print("=" * 118 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="NETRA-RL Week 3 DQN Training & Evaluation")
    parser.add_argument("--timesteps", type=int, default=80_000, help="Training timesteps per seed (default 80000)")
    parser.add_argument("--eval-freq", type=int, default=5_000, help="Validation eval interval in steps (default 5000)")
    parser.add_argument("--val-episodes", type=int, default=25, help="Episodes per validation checkpoint (default 25)")
    parser.add_argument("--episodes", type=int, default=100, help="Test episodes per benchmark seed (default 100)")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and evaluate saved models")
    args = parser.parse_args()

    data_dir, results_dir = resolve_dirs()
    models_dir = results_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    model_paths: Dict[int, Path] = {}
    curve_frames: List[pd.DataFrame] = []

    if args.eval_only:
        for seed in BENCHMARK_SEEDS:
            p = models_dir / f"dqn_seed{seed}.zip"
            if not p.exists():
                raise FileNotFoundError(f"Missing saved model for seed {seed}: {p}")
            model_paths[seed] = p
    else:
        print(f"Training DQN across {len(BENCHMARK_SEEDS)} benchmark seeds "
              f"({args.timesteps:,} timesteps/seed, episode_len={EPISODE_LEN})...")
        for idx, seed in enumerate(BENCHMARK_SEEDS):
            path, curve_df = train_single_seed(
                seed=seed,
                seed_idx=idx,
                data_dir=data_dir,
                models_dir=models_dir,
                total_timesteps=args.timesteps,
                eval_freq=args.eval_freq,
                n_eval_episodes=args.val_episodes,
            )
            model_paths[seed] = path
            curve_frames.append(curve_df)
            last_ret = curve_df["val_return_mean"].iloc[-1] if not curve_df.empty else float("nan")
            best_ret = curve_df["val_return_mean"].max() if not curve_df.empty else float("nan")
            print(f"  • Seed {seed:>4}: best val return = {best_ret:.1f}, final val return = {last_ret:.1f} -> {path.name}")

    df_eps, df_seed = evaluate_models(model_paths, data_dir=data_dir, episodes=args.episodes)
    dqn_summary = summarize(df_seed, ["DQN (Week 3)"])

    df_eps.to_csv(results_dir / "dqn_episodes.csv", index=False)
    df_seed.to_csv(results_dir / "dqn_per_seed.csv", index=False)
    dqn_summary.to_csv(results_dir / "dqn_summary.csv", index=False)

    # Combine with Week 2 baselines if present
    baselines_path = results_dir / "baselines_summary.csv"
    if baselines_path.exists():
        base_summary = pd.read_csv(baselines_path)
        combined = pd.concat([base_summary, dqn_summary], ignore_index=True)
        best_base_idx = base_summary["return_mean"].idxmax()
        best_base_name = str(base_summary.loc[best_base_idx, "policy"])
        best_base_ret = float(base_summary.loc[best_base_idx, "return_mean"])
    else:
        combined = dqn_summary
        best_base_name = ""
        best_base_ret = None

    combined.to_csv(results_dir / "dqn_vs_baselines.csv", index=False)
    print_comparison_table(combined, episodes=args.episodes)

    if curve_frames:
        curves_df = pd.concat(curve_frames, ignore_index=True)
        curves_df.to_csv(results_dir / "dqn_learning_curves.csv", index=False)
        plot_learning_curve(curves_df, best_base_ret, best_base_name, results_dir / "dqn_learning_curve.png")

    plot_comparison_bars(combined, results_dir / "dqn_vs_baselines.png")
    plot_policy_analysis(model_paths[BENCHMARK_SEEDS[0]], results_dir / "dqn_policy_analysis.png")


if __name__ == "__main__":
    main()
