"""env/netra_env.py: NETRA-RL Week 2 Task C - Gymnasium environment.

Each step the agent observes the current sensor reading (pir, p_dist, hour)
and battery state, picks a threshold tau, and is scored with the Task B
confusion-matrix reward + LoRa energy cost. Time advances diurnally and
battery depletion triggers a terminal penalty, making this a true MDP.
"""
from typing import Any, Dict, Optional

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from env.fusion_reward import (
    compute_alert,
    compute_fusion_score,
    compute_p_dist,
    compute_reward,
)

TAUS = (0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.8)
BATTERY_STEP_COST = 0.001
BATTERY_ALERT_COST = 0.01
BATTERY_DEAD_PENALTY = -50.0


class NetraEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        csv_path: str,
        episode_len: int = 400,
        diurnal: bool = True,
        render_mode=None,
    ):
        super().__init__()
        df = pd.read_csv(csv_path)
        missing = {"hour", "pir", "distance", "label"} - set(df.columns)
        if missing:
            raise ValueError(f"CSV missing columns: {missing}")
        if len(df) == 0:
            raise ValueError(f"CSV contains no rows: {csv_path}")
        if int(episode_len) < 1:
            raise ValueError(f"episode_len must be >= 1, got {episode_len}")

        self.hours = df["hour"].to_numpy(dtype=np.float64)
        self.pir = df["pir"].to_numpy(dtype=np.float64)
        distances = df["distance"].to_numpy(dtype=float)
        label_floats = df["label"].to_numpy(dtype=float)
        if not (
            np.all(np.isfinite(self.hours))
            and np.all(np.isfinite(self.pir))
            and np.all(np.isfinite(distances))
            and np.all(np.isfinite(label_floats))
        ):
            raise ValueError(f"CSV contains NaN or infinite values: {csv_path}")
        if np.any((self.pir != 0.0) & (self.pir != 1.0)):
            raise ValueError(f"CSV 'pir' column must contain only 0 or 1: {csv_path}")
        if np.any((label_floats != 0.0) & (label_floats != 1.0)):
            raise ValueError(f"CSV 'label' column must contain only 0 or 1: {csv_path}")
        self.p_dist = np.asarray(compute_p_dist(distances), dtype=np.float64)
        self.labels = label_floats.astype(int)
        self.n_rows = len(df)
        self.episode_len = int(episode_len)
        self.diurnal = bool(diurnal)
        self.render_mode = render_mode
        self.taus = np.array(TAUS, dtype=np.float64)

        hours_int = np.round(self.hours).astype(int) % 24
        self._rows_by_hour: Dict[int, np.ndarray] = {
            h: np.flatnonzero(hours_int == h) for h in range(24)
        }

        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, -1.0, -1.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(len(TAUS))

        self.battery = 1.0
        self.steps = 0
        self.current_hour = 0
        self.row_idx = 0

    def _sample_row(self, hour: Optional[int] = None) -> int:
        if hour is not None:
            pool = self._rows_by_hour.get(hour % 24)
            if pool is not None and len(pool) > 0:
                idx = int(self.np_random.integers(0, len(pool)))
                return int(pool[idx])
        return int(self.np_random.integers(0, self.n_rows))

    def _obs(self) -> np.ndarray:
        i = self.row_idx
        ang = 2.0 * np.pi * self.hours[i] / 24.0
        obs = np.array(
            [self.pir[i], self.p_dist[i], np.sin(ang), np.cos(ang), self.battery],
            dtype=np.float32,
        )
        return np.clip(obs, self.observation_space.low, self.observation_space.high)

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        super().reset(seed=seed)
        self.battery = 1.0
        self.steps = 0
        self.current_hour = int(self.np_random.integers(0, 24))
        self.row_idx = self._sample_row(hour=self.current_hour if self.diurnal else None)
        return self._obs(), {
            "battery": self.battery,
            "row": self.row_idx,
            "hour": int(self.hours[self.row_idx]),
        }

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action}")
        tau = float(self.taus[int(action)])

        # Score the currently observed sensor reading (never leaking label in obs).
        i = self.row_idx
        score = compute_fusion_score(float(self.pir[i]), float(self.p_dist[i]))
        alert = int(compute_alert(score, tau))
        label = int(self.labels[i])
        reward, outcome = compute_reward(label, alert)
        reward = float(reward)

        self.battery -= BATTERY_STEP_COST + (BATTERY_ALERT_COST if alert else 0.0)
        self.steps += 1

        terminated = False
        if self.battery <= 0.0:
            self.battery = 0.0
            terminated = True
            reward += BATTERY_DEAD_PENALTY
        truncated = (not terminated) and self.steps >= self.episode_len

        # Advance to the next sensor reading (diurnally conditioned when enabled).
        self.current_hour = (self.current_hour + 1) % 24
        self.row_idx = self._sample_row(hour=self.current_hour if self.diurnal else None)

        info = {
            "tau": tau, "alert": alert, "label": label, "outcome": outcome,
            "score": float(score), "battery": self.battery, "step": self.steps,
        }
        return self._obs(), reward, terminated, truncated, info

    def render(self):
        return None
