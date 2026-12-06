"""
demo.py: Live presentation demo for NETRA-RL (CLI + Interactive Web Dashboard).

Usage:
    python demo.py                 # Fast terminal demo (edge cases + 400-step episode)
    python demo.py --web           # Launch interactive browser dashboard at http://127.0.0.1:8501
    python demo.py --scenario harsh_weather  # Run CLI episode demo on storm/wind glare
"""

import argparse
import json
import sys
import tempfile
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch as th
from stable_baselines3 import DQN

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.baselines import BENCHMARK_SEEDS, EPISODE_LEN, Policy, tau_to_action  # noqa: E402
from agent.train_dqn import make_dqn_policy  # noqa: E402
from data.simulate_sensors_v2 import SCENARIOS, generate_sensor_data  # noqa: E402
from env.fusion_reward import (  # noqa: E402
    compute_alert,
    compute_fusion_score,
    compute_p_dist,
    compute_reward,
)
from env.netra_env import NetraEnv, TAUS  # noqa: E402

CURATED_CASES = [
    {
        "name": "Thermal / Wind False Alarm",
        "hour": 14,
        "pir": 1,
        "distance": 4.3,
        "battery": 0.70,
        "true_event": "none",
        "note": "PIR false trigger on empty background (d > 3.5m)",
    },
    {
        "name": "Stealth Intruder (PIR Miss)",
        "hour": 2,
        "pir": 0,
        "distance": 1.3,
        "battery": 0.70,
        "true_event": "human",
        "note": "Close intruder missed by PIR; ultrasonic proximity is high",
    },
    {
        "name": "Clear Human Intrusion",
        "hour": 22,
        "pir": 1,
        "distance": 1.4,
        "battery": 0.65,
        "true_event": "human",
        "note": "Both PIR=1 and close distance agree strongly",
    },
    {
        "name": "Low-Battery Background Noise",
        "hour": 11,
        "pir": 1,
        "distance": 4.6,
        "battery": 0.12,
        "true_event": "none",
        "note": "Critical battery state with weak false-PIR signal",
    },
]


def load_demo_model(seed: int = 42) -> DQN:
    """Load a trained Week 3 DQN checkpoint from results/models/."""
    model_path = PROJECT_ROOT / "results" / "models" / f"dqn_seed{seed}.zip"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained DQN model not found at {model_path}. Run `python agent/train_dqn.py` first."
        )
    return DQN.load(str(model_path), device="cpu")


def build_observation(hour: int, pir: int, distance: float, battery: float) -> np.ndarray:
    """Construct the 5D NetraEnv observation vector from raw sensor inputs."""
    ang = 2.0 * np.pi * (int(hour) % 24) / 24.0
    p_dist = float(compute_p_dist(float(distance)))
    obs = np.array(
        [float(int(pir)), p_dist, float(np.sin(ang)), float(np.cos(ang)), float(battery)],
        dtype=np.float32,
    )
    return np.clip(
        obs,
        np.array([0.0, 0.0, -1.0, -1.0, 0.0], dtype=np.float32),
        np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
    )


def predict_sensor_case(
    model: DQN,
    hour: int,
    pir: int,
    distance: float,
    battery: float,
    true_event: Optional[str] = None,
) -> Dict[str, Any]:
    """Run live DQN vs. fixed-threshold comparison for a single sensor reading."""
    hour = int(hour) % 24
    pir = 1 if int(pir) else 0
    distance = float(np.clip(float(distance), 0.5, 5.0))
    battery = float(np.clip(float(battery), 0.0, 1.0))

    obs = build_observation(hour, pir, distance, battery)
    p_dist = float(obs[1])
    score = float(compute_fusion_score(pir, p_dist))

    with th.no_grad():
        obs_t = th.as_tensor(obs[None, :], device=model.device)
        q_vals = model.q_net(obs_t).cpu().numpy()[0]

    dqn_action = int(np.argmax(q_vals))
    dqn_tau = float(TAUS[dqn_action])

    label: Optional[int] = None
    if true_event in {"none", "human", "animal"}:
        label = 0 if true_event == "none" else 1

    policies = {}
    for name, tau in [
        ("DQN", dqn_tau),
        ("Fixed tau_c (0.65)", 0.65),
        ("Always 0.3", 0.3),
    ]:
        alert = int(compute_alert(score, tau))
        entry: Dict[str, Any] = {"tau": tau, "alert": alert}
        if label is not None:
            rew, outcome = compute_reward(label, alert)
            entry["reward"] = float(rew)
            entry["outcome"] = outcome
        policies[name] = entry

    return {
        "inputs": {
            "hour": hour,
            "pir": pir,
            "distance": round(distance, 3),
            "battery": round(battery, 3),
            "true_event": true_event,
        },
        "p_dist": round(p_dist, 4),
        "score": round(score, 4),
        "taus": [float(t) for t in TAUS],
        "q_values": [round(float(q), 3) for q in q_vals],
        "policies": policies,
    }


def _run_trace_episode(
    csv_path: Path,
    policy: Policy,
    seed: int,
    episode_len: int,
) -> Dict[str, Any]:
    """Run one seeded NetraEnv episode and record step-by-step traces."""
    env = NetraEnv(str(csv_path), episode_len=episode_len)
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)

    total_reward = 0.0
    alerts = 0
    counts = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
    return_trace: List[float] = [0.0]
    battery_trace: List[float] = [1.0]
    terminated = truncated = False

    while not (terminated or truncated):
        action = policy(obs, rng)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        alerts += int(info["alert"])
        counts[info["outcome"]] += 1
        return_trace.append(round(total_reward, 2))
        battery_trace.append(round(float(info["battery"]), 4))

    env.close()
    tp, fp, fn, tn = counts["TP"], counts["FP"], counts["FN"], counts["TN"]
    return {
        "return": round(total_reward, 2),
        "detection_rate": round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0,
        "far": round(fp / (fp + tn), 4) if (fp + tn) > 0 else 0.0,
        "alerts": alerts,
        "length": len(return_trace) - 1,
        "battery_dead": bool(terminated),
        "counts": counts,
        "return_trace": return_trace,
        "battery_trace": battery_trace,
    }


def simulate_comparison_episode(
    model: DQN,
    scenario: str = "benchmark",
    seed: int = 42,
    episode_len: int = EPISODE_LEN,
    data_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Generate fresh SCM data via simulate_sensors_v2 and run a synchronized episode."""
    if scenario not in SCENARIOS:
        scenario = "benchmark"
    episode_len = max(10, min(1000, int(episode_len)))
    seed = int(seed)
    gen_seed = int(seed if data_seed is None else data_seed)
    if gen_seed < 0:
        raise ValueError(f"data_seed must be >= 0, got {gen_seed}")

    policies: Dict[str, Policy] = {
        "DQN": make_dqn_policy(model),
        "Fixed tau_c (0.65)": lambda obs, rng: tau_to_action(0.65),
        "Always 0.3": lambda obs, rng: tau_to_action(0.3),
    }

    cfg = SCENARIOS[scenario]
    with tempfile.TemporaryDirectory() as td:
        csv_path = Path(td) / f"{scenario}_seed{gen_seed}.csv"
        df = generate_sensor_data(
            seed=gen_seed,
            n_samples=5000,
            p_day=cfg["p_day"],
            p_night=cfg["p_night"],
            p_pir_none=cfg["p_pir_none"],
            noise_std=cfg["noise_std"],
        )
        df.to_csv(csv_path, index=False)
        intrusion_pct = round(float((df["label"] == 1).mean() * 100.0), 1)
        results = {
            name: _run_trace_episode(csv_path, pol, seed=gen_seed, episode_len=episode_len)
            for name, pol in policies.items()
        }

    return {
        "scenario": scenario,
        "scenario_name": cfg["name"],
        "seed": seed,
        "gen_seed": gen_seed,
        "n_rows": len(df),
        "intrusion_pct": intrusion_pct,
        "episode_len": episode_len,
        "policies": results,
    }


def run_cli_demo(scenario: str, seed: int, episode_len: int) -> None:
    """Print live edge-case decisions and a synchronized episode replay to stdout."""
    model = load_demo_model(seed=seed)

    print("\n" + "=" * 96)
    print("  NETRA-RL LIVE DEMO: WEEK 3 DQN vs. WEEK 2 FIXED THRESHOLDS")
    print("=" * 96)
    print("1) Live Single-Step Decisions on Key Edge Cases:\n")
    for case in CURATED_CASES:
        res = predict_sensor_case(
            model,
            hour=case["hour"],
            pir=case["pir"],
            distance=case["distance"],
            battery=case["battery"],
            true_event=case["true_event"],
        )
        dqn_p = res["policies"]["DQN"]
        tauc_p = res["policies"]["Fixed tau_c (0.65)"]
        low_p = res["policies"]["Always 0.3"]
        print(f"  [{case['name']}] {case['note']}")
        print(
            f"    Inputs: hour={case['hour']:02d}, PIR={case['pir']}, d={case['distance']:.1f}m "
            f"(P_dist={res['p_dist']:.2f}, S={res['score']:.2f}), Batt={case['battery']:.0%}, Truth={case['true_event']}"
        )
        print(
            f"    • DQN               -> tau={dqn_p['tau']:<4g} | alert={dqn_p['alert']} | "
            f"{dqn_p['outcome']} (reward {dqn_p['reward']:+.1f})"
        )
        print(
            f"    • Fixed tau_c (0.65)-> tau=0.65 | alert={tauc_p['alert']} | "
            f"{tauc_p['outcome']} (reward {tauc_p['reward']:+.1f})"
        )
        print(
            f"    • Always 0.3        -> tau=0.3  | alert={low_p['alert']} | "
            f"{low_p['outcome']} (reward {low_p['reward']:+.1f})\n"
        )

    sim = simulate_comparison_episode(model, scenario=scenario, seed=seed, episode_len=episode_len)
    print("-" * 96)
    print(f"2) Synchronized {episode_len}-Step Episode Replay (Scenario: {sim['scenario_name']}, Seed={seed}):\n")
    print(f"{'Policy':<20} | {'Return':>8} | {'Detection':>9} | {'FAR':>7} | {'Alerts':>6} | {'Steps':>5} | {'Battery Dead'}")
    print("-" * 96)
    for name, r in sim["policies"].items():
        print(
            f"{name:<20} | {r['return']:>8.1f} | {r['detection_rate']:>8.1%} | "
            f"{r['far']:>6.2%} | {r['alerts']:>6d} | {r['length']:>5d} | "
            f"{'YES' if r['battery_dead'] else 'NO'}"
        )
    print("=" * 96 + "\n")


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>NETRA-RL | Live Edge Threat Recognition Demo</title>
<style>
  :root {
    --bg: #0f172a; --card: #1e293b; --border: #334155;
    --text: #f8fafc; --muted: #94a3b8;
    --blue: #38bdf8; --green: #22c55e; --red: #ef4444; --orange: #f59e0b;
  }
  * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); padding: 20px; }
  .container { max-width: 1200px; margin: 0 auto; }
  header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 18px; border-bottom: 1px solid var(--border); padding-bottom: 12px; }
  h1 { margin: 0; font-size: 22px; letter-spacing: 0.3px; }
  .sub { color: var(--muted); font-size: 13px; margin-top: 4px; }
  .badge { background: #1d4ed8; color: #dbeafe; padding: 5px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; }
  .grid { display: grid; grid-template-columns: 360px 1fr; gap: 16px; margin-bottom: 18px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }
  .card h2 { margin: 0 0 12px 0; font-size: 15px; color: #e2e8f0; text-transform: uppercase; letter-spacing: 0.5px; }
  .presets { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 14px; }
  button { background: #334155; color: var(--text); border: 1px solid #475569; border-radius: 8px; padding: 6px 10px; font-size: 12px; cursor: pointer; font-weight: 500; }
  button:hover { background: #475569; }
  button.primary { background: #0284c7; border-color: #0ea5e9; font-weight: 600; padding: 8px 14px; }
  button.primary:hover { background: #0369a1; }
  .field { margin-bottom: 12px; }
  .field label { display: flex; justify-content: space-between; font-size: 13px; color: #cbd5e1; margin-bottom: 4px; }
  input[type=range] { width: 100%; accent-color: var(--blue); }
  select { width: 100%; background: #0f172a; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 7px; font-size: 13px; }
  .metrics-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-bottom: 14px; }
  .stat { background: #0f172a; border: 1px solid var(--border); border-radius: 10px; padding: 12px; }
  .stat .label { font-size: 11px; color: var(--muted); text-transform: uppercase; }
  .stat .val { font-size: 20px; font-weight: 700; margin-top: 4px; }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 6px; font-size: 11px; font-weight: 700; }
  .alert-on { background: rgba(239,68,68,0.2); color: #fca5a5; border: 1px solid #ef4444; }
  .alert-off { background: rgba(34,197,94,0.18); color: #86efac; border: 1px solid #22c55e; }
  .q-bars { display: grid; grid-template-columns: repeat(7, 1fr); gap: 8px; align-items: end; height: 110px; margin-top: 10px; background: #0f172a; padding: 12px; border-radius: 10px; border: 1px solid var(--border); }
  .q-col { display: flex; flex-direction: column; align-items: center; height: 100%; justify-content: flex-end; }
  .q-bar { width: 100%; background: #475569; border-radius: 4px 4px 0 0; min-height: 4px; transition: height 0.2s; }
  .q-bar.best { background: var(--blue); }
  .q-lbl { font-size: 11px; color: var(--muted); margin-top: 5px; }
  .q-num { font-size: 10px; color: #cbd5e1; margin-bottom: 3px; }
  .sim-bar { display: flex; gap: 10px; align-items: center; margin-bottom: 12px; flex-wrap: wrap; }
  .charts { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  svg { width: 100%; height: 220px; background: #0f172a; border-radius: 10px; border: 1px solid var(--border); }
  table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 12px; }
  th, td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }
  th { color: var(--muted); font-weight: 600; font-size: 12px; }
  .legend { display: flex; gap: 16px; font-size: 12px; margin-top: 8px; color: #cbd5e1; }
  .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 5px; }
  @media (max-width: 900px) { .grid, .charts, .metrics-row { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>NETRA-RL: Live Edge Threat Recognition Dashboard</h1>
      <div class="sub">Trained DQN Checkpoint (<code>dqn_seed<span id="hdr-seed">42</span>.zip</code>) vs. Fixed Baselines on <code>NetraEnv</code></div>
    </div>
    <span class="badge">Live Model Inference</span>
  </header>

  <div class="grid">
    <div class="card">
      <h2>Sensor Node Inputs</h2>
      <div class="presets">
        <button onclick="applyPreset(14,1,4.3,0.70,'none')">Thermal False Alarm</button>
        <button onclick="applyPreset(2,0,1.3,0.70,'human')">Stealth Intruder (PIR Miss)</button>
        <button onclick="applyPreset(22,1,1.4,0.65,'human')">Clear Intrusion</button>
        <button onclick="applyPreset(11,1,4.6,0.12,'none')">Low Battery Noise</button>
      </div>
      <div class="field">
        <label>Hour of Day <strong id="v-hour">14:00</strong></label>
        <input id="hour" type="range" min="0" max="23" value="14" oninput="updateLive()" />
      </div>
      <div class="field">
        <label>PIR Motion Sensor <strong id="v-pir">1 (Motion)</strong></label>
        <select id="pir" onchange="updateLive()">
          <option value="1" selected>1 — Motion Triggered</option>
          <option value="0">0 — Quiet / No Motion</option>
        </select>
      </div>
      <div class="field">
        <label>Ultrasonic Distance <strong id="v-dist">4.30 m</strong></label>
        <input id="dist" type="range" min="0.5" max="5.0" step="0.05" value="4.3" oninput="updateLive()" />
      </div>
      <div class="field">
        <label>Node Battery (B_t) <strong id="v-batt">70%</strong></label>
        <input id="batt" type="range" min="0.05" max="1.0" step="0.01" value="0.70" oninput="updateLive()" />
      </div>
      <div class="field">
        <label>Ground Truth Event (for Reward Preview)</label>
        <select id="truth" onchange="updateLive()">
          <option value="none" selected>none (Safe / Background)</option>
          <option value="human">human (Intrusion)</option>
          <option value="animal">animal (Wildlife Intrusion)</option>
        </select>
      </div>
    </div>

    <div class="card">
      <h2>Real-Time Policy Comparison</h2>
      <div class="sub" id="fusion-summary" style="margin-bottom:10px;">Loading...</div>
      <div class="metrics-row" id="policy-cards"></div>
      <div style="font-size:12px;color:#cbd5e1;font-weight:600;">DQN Q-Values Across Threshold Actions (&tau;)</div>
      <div class="q-bars" id="q-bars"></div>
    </div>
  </div>

  <div class="card">
    <h2>400-Step Live Episode Simulator</h2>
    <div class="sim-bar">
      <label style="font-size:13px;color:#cbd5e1;">Scenario:</label>
      <select id="scenario" style="width:240px;">
        <option value="benchmark">Benchmark SCM v2 (16% Intrusions)</option>
        <option value="intrusion_surge">Intrusion Surge (55% Intrusions)</option>
        <option value="wildlife_corridor">Wildlife Corridor (50% Animals)</option>
        <option value="harsh_weather">Harsh Weather (45% False PIR)</option>
      </select>
      <label style="font-size:13px;color:#cbd5e1;">Seed:</label>
      <select id="seed" style="width:155px;" onchange="onSeedChange()">
        <option value="42" selected>42</option>
        <option value="100">100</option>
        <option value="287">287</option>
        <option value="523">523</option>
        <option value="1024">1024</option>
        <option value="random">Random (Fresh)</option>
      </select>
      <button class="primary" onclick="runEpisode()">Run 400-Step Episode</button>
      <span id="sim-status" class="sub"></span>
    </div>
    <div class="charts">
      <div>
        <div style="font-size:12px;color:#cbd5e1;margin-bottom:6px;font-weight:600;">Cumulative Episode Return</div>
        <svg id="svg-return" viewBox="0 0 520 220"></svg>
      </div>
      <div>
        <div style="font-size:12px;color:#cbd5e1;margin-bottom:6px;font-weight:600;">Battery State of Charge (B_t)</div>
        <svg id="svg-battery" viewBox="0 0 520 220"></svg>
      </div>
    </div>
    <div class="legend">
      <span><span class="dot" style="background:#38bdf8;"></span>DQN</span>
      <span><span class="dot" style="background:#f59e0b;"></span>Fixed tau_c (0.65)</span>
      <span><span class="dot" style="background:#22c55e;"></span>Always 0.3</span>
    </div>
    <table id="sim-table"></table>
  </div>
</div>

<script>
function getSelectedModelSeed() {
  const raw = document.getElementById('seed').value;
  return raw === 'random' ? 42 : Number(raw);
}

function onSeedChange() {
  const modelSeed = getSelectedModelSeed();
  document.getElementById('hdr-seed').textContent = String(modelSeed);
  updateLive();
  runEpisode();
}

function applyPreset(h, p, d, b, t) {
  document.getElementById('hour').value = h;
  document.getElementById('pir').value = p;
  document.getElementById('dist').value = d;
  document.getElementById('batt').value = b;
  document.getElementById('truth').value = t;
  updateLive();
}

async function updateLive() {
  const hour = Number(document.getElementById('hour').value);
  const pir = Number(document.getElementById('pir').value);
  const distance = Number(document.getElementById('dist').value);
  const battery = Number(document.getElementById('batt').value);
  const true_event = document.getElementById('truth').value;
  const seed = getSelectedModelSeed();

  document.getElementById('v-hour').textContent = String(hour).padStart(2, '0') + ':00';
  document.getElementById('v-pir').textContent = pir ? '1 (Motion)' : '0 (Quiet)';
  document.getElementById('v-dist').textContent = distance.toFixed(2) + ' m';
  document.getElementById('v-batt').textContent = Math.round(battery * 100) + '%';

  const res = await fetch('/api/predict', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({hour, pir, distance, battery, true_event, seed})
  });
  const data = await res.json();

  document.getElementById('fusion-summary').innerHTML =
    `Proximity Score <strong>P_dist = ${data.p_dist.toFixed(3)}</strong> &nbsp;|&nbsp; Fused Threat Score <strong>S = ${data.score.toFixed(3)}</strong>`;

  const cards = document.getElementById('policy-cards');
  cards.innerHTML = '';
  for (const name of ['DQN', 'Fixed tau_c (0.65)', 'Always 0.3']) {
    const p = data.policies[name];
    const badge = p.alert ? '<span class="pill alert-on">ALERT SENT (-0.01 Batt)</span>' : '<span class="pill alert-off">SUPPRESSED</span>';
    const hasOutcome = p.outcome !== undefined && p.reward !== undefined;
    const rewColor = !hasOutcome ? '#cbd5e1' : (p.reward > 0 ? '#22c55e' : (p.reward < 0 ? '#ef4444' : '#cbd5e1'));
    const outcomeLine = hasOutcome ? `${p.outcome}: ${p.reward >= 0 ? '+' : ''}${p.reward.toFixed(1)}` : 'Reward preview N/A';
    cards.innerHTML += `
      <div class="stat">
        <div class="label">${name}</div>
        <div class="val">&tau; = ${p.tau}</div>
        <div style="margin:6px 0;">${badge}</div>
        <div style="font-size:12px;color:${rewColor};font-weight:600;">${outcomeLine}</div>
      </div>`;
  }

  const qMin = Math.min(...data.q_values);
  const qMax = Math.max(...data.q_values);
  const span = Math.max(1e-6, qMax - qMin);
  const bars = document.getElementById('q-bars');
  bars.innerHTML = '';
  data.q_values.forEach((q, idx) => {
    const hPct = 15 + 75 * ((q - qMin) / span);
    const isBest = (q === qMax);
    bars.innerHTML += `
      <div class="q-col">
        <div class="q-num">${q.toFixed(1)}</div>
        <div class="q-bar ${isBest ? 'best' : ''}" style="height:${hPct}%"></div>
        <div class="q-lbl">&tau;=${data.taus[idx]}</div>
      </div>`;
  });
}

function drawLines(svgId, traces, yMinFixed, yMaxFixed) {
  const svg = document.getElementById(svgId);
  const W = 520, H = 220, padL = 42, padR = 14, padT = 14, padB = 26;
  const allVals = traces.flatMap(t => t.vals);
  const yMin = yMinFixed !== null ? yMinFixed : Math.min(0, ...allVals);
  const yMax = yMaxFixed !== null ? yMaxFixed : Math.max(10, ...allVals);
  const ySpan = Math.max(1e-6, yMax - yMin);
  const maxX = Math.max(1, ...traces.map(t => t.vals.length - 1));

  let html = '';
  for (let i = 0; i <= 4; i++) {
    const yVal = yMin + (ySpan * i / 4);
    const y = H - padB - ((yVal - yMin) / ySpan) * (H - padT - padB);
    html += `<line x1="${padL}" y1="${y}" x2="${W-padR}" y2="${y}" stroke="#1e293b" stroke-width="1"/>`;
    html += `<text x="${padL-6}" y="${y+4}" fill="#94a3b8" font-size="10" text-anchor="end">${yVal.toFixed(yMax <= 1.1 ? 2 : 0)}</text>`;
  }
  for (const t of traces) {
    const pts = t.vals.map((v, i) => {
      const x = padL + (i / maxX) * (W - padL - padR);
      const y = H - padB - ((v - yMin) / ySpan) * (H - padT - padB);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
    html += `<polyline fill="none" stroke="${t.color}" stroke-width="2.2" points="${pts}" />`;
  }
  html += `<text x="${W/2}" y="${H-6}" fill="#94a3b8" font-size="10" text-anchor="middle">Step (0 to ${maxX})</text>`;
  svg.innerHTML = html;
}

async function runEpisode() {
  const scenario = document.getElementById('scenario').value;
  const rawSeed = document.getElementById('seed').value;
  const modelSeed = getSelectedModelSeed();
  const dataSeed = rawSeed === 'random' ? Math.floor(1 + Math.random() * 99999) : Number(rawSeed);
  document.getElementById('sim-status').textContent = `Generating data (Seed ${dataSeed}) & running 400 steps...`;
  const res = await fetch('/api/simulate', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({scenario, seed: modelSeed, data_seed: dataSeed, episode_len: 400})
  });
  const data = await res.json();
  document.getElementById('sim-status').textContent =
    `${data.scenario_name} | Model Seed ${data.seed} | Generated Data Seed ${data.gen_seed} (${data.n_rows.toLocaleString()} rows, ${data.intrusion_pct}% intrusions)`;

  const p = data.policies;
  drawLines('svg-return', [
    {vals: p['Fixed tau_c (0.65)'].return_trace, color: '#f59e0b'},
    {vals: p['Always 0.3'].return_trace, color: '#22c55e'},
    {vals: p['DQN'].return_trace, color: '#38bdf8'},
  ], null, null);
  drawLines('svg-battery', [
    {vals: p['Fixed tau_c (0.65)'].battery_trace, color: '#f59e0b'},
    {vals: p['Always 0.3'].battery_trace, color: '#22c55e'},
    {vals: p['DQN'].battery_trace, color: '#38bdf8'},
  ], 0, 1);

  let tbl = '<tr><th>Policy</th><th>Episode Return</th><th>Detection Rate</th><th>FAR</th><th>Alerts</th><th>Steps</th><th>Battery Dead</th></tr>';
  for (const name of ['DQN', 'Fixed tau_c (0.65)', 'Always 0.3']) {
    const r = p[name];
    tbl += `<tr>
      <td><strong>${name}</strong></td>
      <td>${r.return.toFixed(1)}</td>
      <td>${(r.detection_rate * 100).toFixed(1)}%</td>
      <td>${(r.far * 100).toFixed(2)}%</td>
      <td>${r.alerts}</td>
      <td>${r.length}</td>
      <td>${r.battery_dead ? 'YES (-50)' : 'NO'}</td>
    </tr>`;
  }
  document.getElementById('sim-table').innerHTML = tbl;
}

updateLive();
runEpisode();
</script>
</body>
</html>
"""


class DemoHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server with higher listen backlog for concurrent dashboard requests."""

    request_queue_size = 64
    daemon_threads = True


def make_handler(model: DQN, default_seed: int = 42):
    """Create an HTTP handler bound to a per-seed cache of trained DQN models."""
    infer_lock = threading.Lock()
    model_cache: Dict[int, DQN] = {int(default_seed): model}

    def get_model(seed: int) -> DQN:
        s = int(seed)
        if s not in BENCHMARK_SEEDS:
            raise ValueError(f"Unsupported seed {s}. Choose one of {BENCHMARK_SEEDS}.")
        if s not in model_cache:
            model_cache[s] = load_demo_model(seed=s)
        return model_cache[s]

    class DemoHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/" or self.path.startswith("/?"):
                body = DASHBOARD_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(body.decode("utf-8"))
                if not isinstance(req, dict):
                    raise ValueError("JSON body must be an object.")
            except (json.JSONDecodeError, ValueError) as exc:
                self._send_json({"error": f"Invalid JSON: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                return

            try:
                if self.path == "/api/predict":
                    with infer_lock:
                        req_seed = int(req.get("seed", default_seed))
                        active_model = get_model(req_seed)
                        res = predict_sensor_case(
                            active_model,
                            hour=req.get("hour", 12),
                            pir=req.get("pir", 0),
                            distance=req.get("distance", 2.5),
                            battery=req.get("battery", 0.7),
                            true_event=req.get("true_event"),
                        )
                    self._send_json(res)
                elif self.path == "/api/simulate":
                    with infer_lock:
                        req_seed = int(req.get("seed", default_seed))
                        active_model = get_model(req_seed)
                        raw_data_seed = req.get("data_seed")
                        res = simulate_comparison_episode(
                            active_model,
                            scenario=req.get("scenario", "benchmark"),
                            seed=req_seed,
                            episode_len=int(req.get("episode_len", EPISODE_LEN)),
                            data_seed=int(raw_data_seed) if raw_data_seed is not None else None,
                        )
                    self._send_json(res)
                else:
                    self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            except (ValueError, TypeError) as exc:
                self._send_json({"error": f"Invalid request parameters: {exc}"}, status=HTTPStatus.BAD_REQUEST)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return DemoHandler


def serve_web_demo(seed: int = 42, port: int = 8501, open_browser: bool = True) -> None:
    """Start the local HTTP dashboard server."""
    model = load_demo_model(seed=seed)
    server = DemoHTTPServer(("127.0.0.1", port), make_handler(model, default_seed=seed))
    url = f"http://127.0.0.1:{port}"
    print(f"NETRA-RL Live Dashboard running at: {url}")
    print("Press Ctrl+C to stop.")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard.")
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="NETRA-RL Presentation Live Demo")
    parser.add_argument("--web", action="store_true", help="Launch interactive browser dashboard")
    parser.add_argument("--port", type=int, default=8501, help="Web dashboard port (default 8501)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser in --web mode")
    parser.add_argument("--seed", type=int, default=42, help="Model/episode benchmark seed (default 42)")
    parser.add_argument(
        "--scenario",
        type=str,
        default="benchmark",
        choices=list(SCENARIOS.keys()),
        help="Scenario for CLI episode replay (default benchmark)",
    )
    parser.add_argument("--episode-len", type=int, default=EPISODE_LEN, help="Steps in CLI episode replay")
    args = parser.parse_args()

    if args.web:
        serve_web_demo(seed=args.seed, port=args.port, open_browser=not args.no_browser)
    else:
        run_cli_demo(scenario=args.scenario, seed=args.seed, episode_len=args.episode_len)


if __name__ == "__main__":
    main()
