"""Train DDPG with an initial prefix of expert transitions."""

import argparse
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import random

import numpy as np
import torch

from .ddpg import DDPG
from .evaluate import evaluate, first_target_step, load_config, make_env


TRANSITIONS = ("obs", "actions", "rewards", "obs_next", "terminated")


class ReplayBuffer:
    """Uniform replay with an optional expert prefix outside the online ring."""

    def __init__(self, capacity, obs_shape, action_shape):
        self.capacity = capacity
        self.arrays = (
            np.empty((capacity, *obs_shape), dtype=np.float32),
            np.empty((capacity, *action_shape), dtype=np.float32),
            np.empty(capacity, dtype=np.float32),
            np.empty((capacity, *obs_shape), dtype=np.float32),
            np.empty(capacity, dtype=np.float32),
        )
        self.size = self.position = self.protected_size = 0

    def load_expert(self, archive, settings, action_space):
        count = settings["warmup"]

        if not settings["batch_size"] <= count <= self.capacity:
            raise ValueError("Expert warmup must fill a batch and fit in replay")

        if count == self.capacity and settings["retain_expert_transitions"]:
            raise ValueError("Reserved replay must leave space for online transitions")

        with np.load(archive, allow_pickle=False) as data:
            repeat = data["action_repeat"].item()

            if repeat != settings["action_repeat"]:
                raise ValueError("Expert archive and environment action repeat must match")

            if data["reward_convention"].item() != "sum_per_decision":
                raise ValueError("Expert rewards must be summed across repeated steps")
            metadata = json.loads(data["preprocessing_metadata"].item())

            if (metadata.get("clip_observations") is not False
                    or metadata.get("noise", {}).get("enabled") is not False):
                raise ValueError("Expected unclipped, noise-free expert observations")
            durations = data["steps_executed"][:count]

            if (durations.shape != (count,) or durations.dtype.kind not in "iu"
                    or (durations < 1).any() or (durations > repeat).any()):
                raise ValueError("Invalid expert simulator step counts")

            for name, destination in zip(TRANSITIONS, self.arrays):
                rows = data[name][:count]

                if rows.shape != destination[:count].shape or not np.isfinite(rows).all():
                    raise ValueError(f"Invalid expert transition field: {name}")
                destination[:count] = rows

            if ((self.arrays[1][:count] < action_space.low).any()
                    or (self.arrays[1][:count] > action_space.high).any()):
                raise ValueError("Expert actions must be inside the control bounds")

        self.protected_size = count if settings["retain_expert_transitions"] else 0
        self.size = count
        self.position = count % self.capacity
        return metadata, int(durations.sum())

    def push(self, obs, action, reward, next_obs, terminated):
        for array, value in zip(self.arrays, (obs, action, reward, next_obs, terminated)):
            array[self.position] = value
        self.size = min(self.size + 1, self.capacity)
        self.position += 1

        if self.position == self.capacity:
            self.position = self.protected_size

    def sample(self, batch_size, device):
        indices = np.random.randint(0, self.size, size=batch_size)
        return tuple(torch.as_tensor(array[indices], device=device) for array in self.arrays)


def validate_preprocessing(expert, info):
    online = deepcopy(info["observation_metadata"])
    expert = deepcopy(expert)
    enabled = online["noise"].pop("enabled")
    expert["noise"].pop("enabled")

    if enabled is not True or online != expert:
        raise ValueError("Online preprocessing must match the expert recipe with observation noise enabled")


def train(settings, expert_archive, train_env, eval_env, output):
    seed = settings["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    obs_shape = train_env.observation_space.shape
    action_space = train_env.action_space

    if obs_shape != (45,) or action_space.shape != (3,):
        raise ValueError("TORCS training expects 45 observations and three controls")
    replay = ReplayBuffer(settings["buffer_size"], obs_shape, action_space.shape)
    metadata, warmup_steps = replay.load_expert(expert_archive, settings, action_space)
    agent = DDPG(obs_shape[0], action_space.low, action_space.high, settings)

    output.mkdir(parents=True, exist_ok=False)
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")

    def validate_reset(info):
        validate_preprocessing(metadata, info)

    def check(reason):
        result = evaluate(agent.actor, eval_env, validate_reset)
        record = dict(simulator_steps=steps, reason=reason, **result)
        with (output / "evaluations.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        checks.append(record)

    obs, info = train_env.reset(seed=seed)
    validate_reset(info)
    checks = []
    steps = 0
    interval = next_check = settings["eval_every"]
    check("before_training")

    while steps < settings["steps"]:
        action = agent.act(obs)
        next_obs, reward, terminated, truncated, info = train_env.step(action)
        steps += info["steps_executed"]
        agent.exploration.simulator_steps = steps
        # Truncations keep the bootstrap from the final observation.
        replay.push(obs, action, reward, next_obs, terminated)
        agent.update(replay.sample(settings["batch_size"], agent.device))
        obs = next_obs

        if terminated or truncated:
            agent.exploration.reset()

            if steps >= next_check:
                check("episode_end")
                next_check = (steps // interval + 1) * interval

            if steps < settings["steps"]:
                obs, info = train_env.reset()
                validate_reset(info)

    if checks[-1]["simulator_steps"] != steps:
        check("budget_end")
    torch.save(agent.actor.state_dict(), output / "actor.pt")
    return dict(
        simulator_steps=steps,
        critic_updates=agent.critic_updates,
        warmup_simulator_steps=warmup_steps,
        target_step=first_target_step(checks),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("expert_archive", type=Path)
    parser.add_argument("output", type=Path, help="New directory for local run outputs")
    parser.add_argument("--run")
    parser.add_argument("--train-port", type=int, default=3001)
    parser.add_argument("--eval-port", type=int, default=3002)
    parser.add_argument("--simulator-url", help="Address of an existing TORCS bridge")
    args = parser.parse_args()

    if args.train_port == args.eval_port:
        parser.error("Training and evaluation require separate TORCS ports")

    settings = load_config(args.config, args.run)
    with ExitStack() as stack:
        train_env = make_env(settings, args.train_port, args.simulator_url)
        stack.callback(train_env.close)
        eval_env = make_env(settings, args.eval_port, args.simulator_url)
        stack.callback(eval_env.close)
        result = train(settings, args.expert_archive, train_env, eval_env, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
