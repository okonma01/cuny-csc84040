"""DDPG networks, updates, and exploration for the three TORCS controls."""

from copy import deepcopy
from dataclasses import dataclass
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F


class Actor(nn.Module):
    def __init__(self, low, high):
        super().__init__()
        low = torch.as_tensor(low, dtype=torch.float32)
        high = torch.as_tensor(high, dtype=torch.float32)
        self.register_buffer("action_scale", (high - low) / 2)
        self.register_buffer("action_bias", (high + low) / 2)


def hidden_layer(in_features, out_features, layer_norm):
    layers = [nn.Linear(in_features, out_features)]

    if layer_norm:
        layers.append(nn.LayerNorm(out_features))
        
    layers.append(nn.ReLU(inplace=True))
    return layers


class ActorMLP(Actor):
    def __init__(self, obs_dim, low, high, widths, layer_norm=False):
        super().__init__(low, high)
        h1, h2 = widths
        self.mlp = nn.Sequential(
            *hidden_layer(obs_dim, h1, layer_norm),
            *hidden_layer(h1, h2, layer_norm),
            nn.Linear(h2, len(low)),
            nn.Tanh(),
        )

    def forward(self, obs):
        return self.mlp(obs) * self.action_scale + self.action_bias


class CriticMLP(nn.Module):
    def __init__(self, obs_dim, action_dim, widths, layer_norm=False):
        super().__init__()
        h1, h2 = widths
        self.mlp = nn.Sequential(
            *hidden_layer(obs_dim + action_dim, h1, layer_norm),
            *hidden_layer(h1, h2, layer_norm),
            nn.Linear(h2, 1),
        )

    def forward(self, obs, action):
        return self.mlp(torch.cat((obs, action), dim=-1))


def initialize_paper_layers(network):
    layers = [layer for layer in network.modules() if isinstance(layer, nn.Linear)]

    for layer in layers:
        bound = 0.003 if layer is layers[-1] else 1 / sqrt(layer.in_features)
        nn.init.uniform_(layer.weight, -bound, bound)
        nn.init.uniform_(layer.bias, -bound, bound)


class PaperActor(Actor):
    def __init__(self, obs_dim, low, high, widths):
        super().__init__(low, high)
        h1, h2 = widths
        self.state_norm = nn.BatchNorm1d(obs_dim)
        self.fc1 = nn.Linear(obs_dim, h1)
        self.norm1 = nn.BatchNorm1d(h1)
        self.fc2 = nn.Linear(h1, h2)
        self.norm2 = nn.BatchNorm1d(h2)
        self.output = nn.Linear(h2, len(low))
        initialize_paper_layers(self)

    def forward(self, obs):
        x = torch.relu(self.norm1(self.fc1(self.state_norm(obs))))
        x = torch.relu(self.norm2(self.fc2(x)))
        return torch.tanh(self.output(x)) * self.action_scale + self.action_bias


class PaperCritic(nn.Module):
    def __init__(self, obs_dim, action_dim, widths):
        super().__init__()
        h1, h2 = widths
        self.state_norm = nn.BatchNorm1d(obs_dim)
        self.fc1 = nn.Linear(obs_dim, h1)
        self.norm1 = nn.BatchNorm1d(h1)
        self.fc2 = nn.Linear(h1 + action_dim, h2)
        self.output = nn.Linear(h2, 1)
        initialize_paper_layers(self)

    def forward(self, obs, action):
        x = torch.relu(self.norm1(self.fc1(self.state_norm(obs))))
        x = torch.relu(self.fc2(torch.cat((x, action), dim=-1)))
        return self.output(x)


def build_actor(obs_dim, low, high, network, widths, layer_norm=False):
    if network == "paper":
        return PaperActor(obs_dim, low, high, widths)

    if network == "repo":
        return ActorMLP(obs_dim, low, high, widths, layer_norm)
    
    raise ValueError(f"Invalid value for network: {network}")


@dataclass(frozen=True)
class ExplorationConfig:
    decay_simulator_steps: int
    theta: float
    sigma: float
    brake_probability: float
    brake_noise_multiplier: float


class Exploration:
    """OU state resets per episode. Noise strength decays with online steps."""

    def __init__(self, config, seed, low, high):
        self.config = config
        self.low, self.high = low, high
        self.scale = (high - low) / 2
        self.device = low.device
        self.noise_rng = torch.Generator(device=self.device).manual_seed(seed)
        self.brake_rng = torch.Generator(device=self.device).manual_seed(seed + 1)
        self.state = torch.zeros_like(low)
        self.simulator_steps = 0

    def reset(self):
        self.state.zero_()

    def apply(self, action):
        strength = max(0.0, 1.0 - self.simulator_steps / self.config.decay_simulator_steps)

        if strength == 0:
            return action.clamp(self.low, self.high)
        
        innovation = torch.randn(self.state.shape, generator=self.noise_rng, device=self.device)
        self.state = (1 - self.config.theta) * self.state + self.config.sigma * innovation
        noise = self.state.clone()
        
        # A separate stream keeps OU draws paired across brake probabilities.
        brake_draw = torch.rand((), generator=self.brake_rng, device=self.device).item()
        brake_event = brake_draw < self.config.brake_probability

        if brake_event:
            noise[2] = self.config.brake_noise_multiplier * noise[2].abs()
        
        action = action + strength * noise * self.scale

        if brake_event:
            action[..., 1] *= 1 - strength
            
        return action.clamp(self.low, self.high)


@torch.no_grad()
def policy_action(actor, obs):
    device = actor.action_scale.device
    obs = torch.as_tensor(obs, dtype=torch.float32, device=device)
    training = actor.training
    actor.eval()
    try:
        return actor(obs.unsqueeze(0)).squeeze(0)
    finally:
        actor.train(training)


class DDPG:
    def __init__(self, obs_dim, low, high, settings):
        self.device = torch.device(settings["device"])
        self.gamma = settings["gamma"]
        self.tau = settings["tau"]
        self.policy_delay = settings["policy_delay"]
        self.max_grad_norm = settings["max_grad_norm"]
        self.critic_updates = 0

        network = settings["network"]
        widths = settings["hidden_dimensions"]
        layer_norm = settings["layer_norm"]
        self.actor = build_actor(obs_dim, low, high, network, widths, layer_norm).to(self.device)
        self.actor_target = deepcopy(self.actor).eval()

        if network == "paper":
            self.critic = PaperCritic(obs_dim, len(low), widths).to(self.device)

            # Apply L2 regularization to the critic's linear weights.
            weights = [layer.weight for layer in self.critic.modules() if isinstance(layer, nn.Linear)]
            weight_ids = {id(weight) for weight in weights}
            other = [p for p in self.critic.parameters() if id(p) not in weight_ids]
            critic_parameters = [
                {"params": weights, "weight_decay": 0.01},
                {"params": other},
            ]
        else:
            self.critic = CriticMLP(obs_dim, len(low), widths, layer_norm).to(self.device)
            critic_parameters = self.critic.parameters()

        self.critic_target = deepcopy(self.critic).eval()
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=settings["lr_actor"])
        self.critic_optimizer = torch.optim.Adam(critic_parameters, lr=settings["lr_critic"])

        action_low = torch.as_tensor(low, dtype=torch.float32, device=self.device)
        action_high = torch.as_tensor(high, dtype=torch.float32, device=self.device)
        noise = ExplorationConfig(**settings["exploration"])
        self.exploration = Exploration(noise, settings["seed"], action_low, action_high)

    def act(self, obs):
        action = policy_action(self.actor, obs)
        return self.exploration.apply(action).cpu().numpy()

    def update(self, batch):
        obs, action, reward, next_obs, terminated = batch

        with torch.no_grad():
            next_action = self.actor_target(next_obs)
            next_q = self.critic_target(next_obs, next_action).squeeze(-1)
            target = reward + self.gamma * (1 - terminated) * next_q

        value = self.critic(obs, action).squeeze(-1)
        self.optimize(F.mse_loss(value, target), self.critic, self.critic_optimizer)
        self.critic_updates += 1

        if self.critic_updates % self.policy_delay == 0:
            self.critic.requires_grad_(False).eval()

            try:
                loss = -self.critic(obs, self.actor(obs)).mean()
                self.optimize(loss, self.actor, self.actor_optimizer)
            finally:
                self.critic.requires_grad_(True).train()

            self.update_targets()

    def optimize(self, loss, network, optimizer):
        optimizer.zero_grad()
        loss.backward()

        if self.max_grad_norm is not None:
            nn.utils.clip_grad_norm_(network.parameters(), self.max_grad_norm)

        optimizer.step()

    @torch.no_grad()
    def update_targets(self):
        for source, target in ((self.actor, self.actor_target), (self.critic, self.critic_target)):
            for current, averaged in zip(source.parameters(), target.parameters()):
                averaged.lerp_(current, self.tau)

            # BatchNorm running statistics are averaged. Integer counters are copied.
            for current, averaged in zip(source.buffers(), target.buffers()):
                if averaged.is_floating_point():
                    averaged.lerp_(current, self.tau)
                else:
                    averaged.copy_(current)
