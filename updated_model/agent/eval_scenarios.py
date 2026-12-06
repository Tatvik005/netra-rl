"""
agent/eval_scenarios.py: Cross-scenario generalization benchmark for Week 3 DQN.

Evaluates saved Week 3 DQN models against Week 2 baselines (Fixed tau_c=0.65
and Always 0.3) across all 4 SCM operational scenarios:
  - benchmark
  - intrusion_surge
  - wildlife_corridor
  - harsh_weather

Uses freshly seeded out-of-distribution test CSVs in a temporary directory so
canonical data/ files are never overwritten.
"""

import argparse
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import DQN

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
for p in (PROJECT_ROOT, Path.cwd()):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from agent.baselines import (  # noqa: E402
    BENCHMARK_SEEDS,
    EPISODE_LEN,
    Policy,
    resolve_dirs,
    run_episode,
    tau_to_action,
)
from agent.train_dqn import make_dqn_policy  # noqa: E402
from data.simulate_sensors_v2 import (  # noqa: E402
    SCENARIOS,
    SCENARIO_OFFSETS,
    generate_sensor_data,
)
from env.netra_env import NetraEnv  # noqa: E402

SCENARIO_ORDER = ["benchmark", "intrusion_surge", "wildlife_corridor", "harsh_weather"]
SCENARIO_LABELS = {
    "benchmark": "Benchmark\n(16% Intrusion)",
    "intrusion_surge": "Intrusion Surge\n(55% Intrusion)",
    "wildlife_corridor": "Wildlife Corridor\n(50% Animal)",
    "harsh_weather": "Harsh Weather\n(45% False PIR)",
}


def evaluate_all_scenarios(
    models_dir: Path,
    episodes: int = 50,
) -> pd.DataFrame:
    """Evaluate DQN and key baselines across all 4 operational scenarios and 5 seeds."""
    loaded_models: Dict[int, DQN] = {}
    for seed in BENCHMARK_SEEDS:
        mpath = models_dir / f"dqn_seed{seed}.zip"
        if not mpath.exists():
            raise FileNotFoundError(f"Missing trained model: {mpath}. Run agent/train_dqn.py first.")
        loaded_models[seed] = DQN.load(str(mpath), device="cpu")

    seed_records: List[Dict[str, float]] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        for sc_key in SCENARIO_ORDER:
            cfg = SCENARIOS[sc_key]
            offset = SCENARIO_OFFSETS.get(sc_key, 0)

            for seed in BENCHMARK_SEEDS:
                eval_seed = (seed + offset + 90001) % 2147483647
                csv_path = tmp_path / f"{sc_key}_seed{seed}.csv"
                generate_sensor_data(
                    seed=eval_seed,
                    n_samples=5000,
                    p_day=cfg["p_day"],
                    p_night=cfg["p_night"],
                    p_pir_none=cfg["p_pir_none"],
                    noise_std=cfg["noise_std"],
                ).to_csv(csv_path, index=False)

                policies: Dict[str, Policy] = {
                    "Fixed tau_c (0.65)": lambda obs, rng: tau_to_action(0.65),
                    "Always 0.3": lambda obs, rng: tau_to_action(0.3),
                    "DQN (Week 3)": make_dqn_policy(loaded_models[seed]),
                }

                for pname, pol in policies.items():
                    env = NetraEnv(str(csv_path), episode_len=EPISODE_LEN)
                    rng = np.random.default_rng(eval_seed)
                    eps = [
                        run_episode(env, pol, rng, seed=eval_seed if ep == 0 else None)
                        for ep in range(episodes)
                    ]
                    env.close()

                    df = pd.DataFrame(eps)
                    tp, fp, fn, tn = (df[k].sum() for k in ("TP", "FP", "FN", "TN"))
                    seed_records.append({
                        "scenario": sc_key,
                        "policy": pname,
                        "seed": seed,
                        "return": float(df["return"].mean()),
                        "detection_rate": float(tp / (tp + fn)) if (tp + fn) > 0 else np.nan,
                        "far": float(fp / (fp + tn)) if (fp + tn) > 0 else np.nan,
                        "alerts": float(df["alerts"].mean()),
                        "length": float(df["length"].mean()),
                        "battery_dead_frac": float(df["battery_dead"].mean()),
                    })

    return pd.DataFrame(seed_records)


def summarize_scenarios(df_seed: pd.DataFrame) -> pd.DataFrame:
    """Aggregate mean +/- std across the 5 seeds for each (scenario, policy)."""
    rows = []
    policy_order = ["Fixed tau_c (0.65)", "Always 0.3", "DQN (Week 3)"]
    for sc in SCENARIO_ORDER:
        for pol in policy_order:
            sub = df_seed[(df_seed["scenario"] == sc) & (df_seed["policy"] == pol)]
            rows.append({
                "scenario": sc,
                "policy": pol,
                "return_mean": sub["return"].mean(),
                "return_std": sub["return"].std(ddof=1),
                "detection_rate_mean": sub["detection_rate"].mean(),
                "detection_rate_std": sub["detection_rate"].std(ddof=1),
                "far_mean": sub["far"].mean(),
                "far_std": sub["far"].std(ddof=1),
                "length_mean": sub["length"].mean(),
                "battery_dead_frac_mean": sub["battery_dead_frac"].mean(),
            })
    return pd.DataFrame(rows)


def plot_scenarios(summary: pd.DataFrame, out_path: Path) -> None:
    """Generate 300 DPI grouped bar chart across the 4 operational scenarios."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    policies = ["Fixed tau_c (0.65)", "Always 0.3", "DQN (Week 3)"]
    colors = ["#ff7f0e", "#2ca02c", "#1f77b4"]
    x = np.arange(len(SCENARIO_ORDER))
    width = 0.26

    metrics = [
        ("return", "Episode Return", None),
        ("detection_rate", "Detection Rate (Recall)", (0.0, 1.08)),
        ("far", "False Alarm Rate (FAR)", None),
    ]

    for ax, (key, title, ylim) in zip(axes, metrics):
        for i, (pol, col) in enumerate(zip(policies, colors)):
            sub = summary[summary["policy"] == pol].set_index("scenario").loc[SCENARIO_ORDER]
            ax.bar(
                x + (i - 1) * width,
                sub[f"{key}_mean"],
                width=width,
                yerr=sub[f"{key}_std"],
                capsize=3,
                color=col,
                edgecolor="black",
                linewidth=0.6,
                label=pol,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([SCENARIO_LABELS[s] for s in SCENARIO_ORDER], fontsize=8.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)
        ax.axhline(0, color="black", lw=0.8)

    axes[0].legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    fig.suptitle(
        "NETRA-RL Zero-Shot Generalization Across Operational Scenarios (mean ± std across 5 seeds)",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved 300 DPI scenario generalization chart to: {out_path}")


def print_scenario_table(summary: pd.DataFrame, episodes: int) -> None:
    """Print formatted cross-scenario comparison table."""
    print("\n" + "=" * 106)
    print(f"  NETRA-RL CROSS-SCENARIO GENERALIZATION ({episodes} episodes x {len(BENCHMARK_SEEDS)} seeds, episode_len={EPISODE_LEN})")
    print("=" * 106)
    print(f"{'Scenario':<18} | {'Policy':<18} | {'Return':>16} | {'Detection':>15} | {'FAR':>15} | {'Ep. len':>7}")
    print("-" * 106)
    for sc in SCENARIO_ORDER:
        sub = summary[summary["scenario"] == sc]
        for _, r in sub.iterrows():
            print(
                f"{r['scenario']:<18} | {r['policy']:<18} | "
                f"{r['return_mean']:>7.1f} ± {r['return_std']:<6.1f} | "
                f"{r['detection_rate_mean']:>6.1%} ± {r['detection_rate_std']:<5.1%} | "
                f"{r['far_mean']:>6.2%} ± {r['far_std']:<5.2%} | "
                f"{r['length_mean']:>7.1f}"
            )
        print("-" * 106)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-scenario evaluation of Week 3 DQN")
    parser.add_argument("--episodes", type=int, default=50, help="Episodes per seed per scenario (default 50)")
    args = parser.parse_args()

    _, results_dir = resolve_dirs()
    models_dir = results_dir / "models"

    df_seed = evaluate_all_scenarios(models_dir=models_dir, episodes=args.episodes)
    summary = summarize_scenarios(df_seed)

    df_seed.to_csv(results_dir / "dqn_scenarios_per_seed.csv", index=False)
    summary.to_csv(results_dir / "dqn_scenarios.csv", index=False)
    print_scenario_table(summary, episodes=args.episodes)
    plot_scenarios(summary, results_dir / "dqn_scenarios.png")


if __name__ == "__main__":
    main()
