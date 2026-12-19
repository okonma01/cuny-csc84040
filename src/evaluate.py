"""Evaluate one TORCS actor on ten fixed reset seeds."""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import yaml

from .ddpg import build_actor, policy_action


TEST_SEEDS = tuple(range(1000, 1010))


def load_config(path, run=None):
    settings = yaml.safe_load(Path(path).read_text())
    runs = settings.pop("runs", {})

    if runs:
        if run not in runs:
            raise ValueError(f"Choose --run from {', '.join(runs)}")
        overrides = runs[run].copy()
        exploration = overrides.pop("exploration", {})
        settings["exploration"].update(exploration)
        settings.update(overrides)
    elif run is not None:
        raise ValueError("This configuration describes a single run")
    return settings


class ActionRepeat(gym.Wrapper):
    """Sum rewards and count underlying steps for one chosen action."""

    def __init__(self, env, repeat):
        super().__init__(env)

        if type(repeat) is not int or repeat < 1:
            raise ValueError("action_repeat must be a positive integer")
        self.repeat = repeat

    def step(self, action):
        total_reward = 0.0
        off_track = crashed = False

        for executed in range(1, self.repeat + 1):
            obs, reward, terminated, truncated, info = self.env.step(action.copy())

            if (info.get("torcs_timeout") or not np.isfinite(obs).all()
                    or not np.isfinite(reward) or not np.isfinite(float(info["damage"]))):
                raise RuntimeError("Invalid simulator result")
            total_reward += float(reward)
            off_track |= bool(info["offTrack"])
            crashed |= bool(info["crashed"])

            if terminated or truncated:
                break
        return obs, total_reward, terminated, truncated, dict(
            info, steps_executed=executed, offTrack=off_track, crashed=crashed,
        )


def make_env(settings, port, simulator_url=None):
    env = gym.make(
        "gym_torcs:TorcsSCR-v0",
        port=port,
        simulator_url=simulator_url,
        track_name=settings["track"],
        track_category=settings["category"],
        telemetry_mode="enhanced",
        observation_noise=True,
        truncate_on_successful_lap=True,
    )
    return ActionRepeat(env, settings["action_repeat"])


def evaluate(actor, env, validate_reset=None):
    attempts = []

    for seed in TEST_SEEDS:
        obs, info = env.reset(seed=seed)

        if validate_reset is not None:
            validate_reset(info)
        initial_damage = float(info["raw_telemetry"]["damage"])

        if not np.isfinite(initial_damage) or not np.isfinite(obs).all():
            raise ValueError("Evaluation reset requires finite observations and damage")

        total_reward = 0.0
        simulator_steps = 0
        off_track = damaged = terminated = truncated = False

        while not (terminated or truncated):
            action = policy_action(actor, obs).cpu().numpy()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            simulator_steps += info["steps_executed"]
            off_track |= bool(info["offTrack"])
            damaged |= bool(info["crashed"]) or float(info["damage"]) > initial_damage

        completed = bool(info["successfulLap"])
        clean = completed and not (off_track or damaged or terminated)
        lap_time = float(info["lastLapTime"]) if clean else None

        if clean and (not np.isfinite(lap_time) or lap_time <= 0):
            raise ValueError("Clean lap requires a positive finite lap time")
        attempts.append(dict(
            test_seed=seed,
            reward=total_reward,
            completed_lap=completed,
            clean_lap=clean,
            successful_lap_time_seconds=lap_time,
            off_track=off_track,
            damage_increased=damaged,
            terminated=bool(terminated),
            truncated=bool(truncated),
            test_simulator_steps=simulator_steps,
        ))

    rewards = [attempt["reward"] for attempt in attempts]
    lap_times = [
        attempt["successful_lap_time_seconds"]
        for attempt in attempts if attempt["clean_lap"]
    ]
    q25, median, q75 = np.percentile(rewards, [25, 50, 75])
    return dict(
        clean_laps=len(lap_times),
        clean_lap_rate=len(lap_times) / len(TEST_SEEDS),
        successful_lap_times_seconds=lap_times,
        reward_min=min(rewards),
        reward_q25=float(q25),
        reward_median=float(median),
        reward_q75=float(q75),
        reward_max=max(rewards),
        attempts=attempts,
    )


def first_target_step(checks):
    """Return the second step in the first pair of checks with at least 8/10."""
    previous_qualified = False

    for check in checks:
        if check["simulator_steps"] == 0:
            continue
        qualified = check["clean_laps"] >= 8

        if qualified and previous_qualified:
            return check["simulator_steps"]
        previous_qualified = qualified
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("actor", type=Path, help="Path to a saved actor state dict")
    parser.add_argument("--run")
    parser.add_argument("--port", type=int, default=3002)
    parser.add_argument("--simulator-url", help="Address of an existing TORCS bridge")
    args = parser.parse_args()

    settings = load_config(args.config, args.run)
    env = make_env(settings, args.port, args.simulator_url)
    try:
        actor = build_actor(
            env.observation_space.shape[0], env.action_space.low, env.action_space.high,
            settings["network"], settings["hidden_dimensions"], settings["layer_norm"],
        )
        actor.load_state_dict(torch.load(args.actor, map_location="cpu", weights_only=True))
        print(json.dumps(evaluate(actor, env), indent=2, allow_nan=False))
    finally:
        env.close()


if __name__ == "__main__":
    main()
