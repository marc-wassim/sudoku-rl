import numpy as np
import torch
import torch.nn as nn
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3 import DQN
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.dqn.policies import DQNPolicy, QNetwork

from sudoku_env import SudokuEnv

N_BOARD, N_MOVES, WIDTH = 810, 729, 16
BLOCKED = -1e8


# ---------------- network shared by all three algorithms ----------------
def unit_sums(x):
    # x: [batch, row, col, digit, ch]. Each move receives the sums over its cell, row, column and box
    cell = x.sum(3, keepdim=True).expand_as(x)
    row = x.sum(2, keepdim=True).expand_as(x)       # same row, same digit
    col = x.sum(1, keepdim=True).expand_as(x)       # same column, same digit
    boxes = x.reshape(x.shape[0], 3, 3, 3, 3, 9, x.shape[-1])
    box = boxes.sum((2, 4), keepdim=True).expand_as(boxes).reshape(x.shape)
    return torch.cat([cell, row, col, box], dim=-1) / 3.0


def mlp(n_in, n_out, hidden=64):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, n_out))


class ConstraintNet(BaseFeaturesExtractor):
    # one small set of weights is reused for all 729 moves; output keeps a legal flag per move
    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=N_MOVES * (WIDTH + 1))
        self.layer1 = mlp(9, WIDTH)
        self.layer2 = mlp(5 * WIDTH, WIDTH)

    def forward(self, obs):
        legal = obs[:, N_BOARD:].reshape(-1, 9, 9, 9, 1)
        sums = unit_sums(legal)
        rarity = 1.0 / (3.0 * sums).clamp(min=1.0)      # 1 when a move has no competitor in that unit
        h = torch.relu(self.layer1(torch.cat([legal, sums, rarity], -1))) * legal
        h = torch.relu(self.layer2(torch.cat([h, unit_sums(h)], -1))) * legal
        return torch.cat([legal, h], -1).flatten(1)


def split(features):
    x = features.reshape(features.shape[0], N_MOVES, WIDTH + 1)
    return x[..., 0], x[..., 1:]


def board_summary(legal, h):
    n = legal.sum(1, keepdim=True)
    return torch.cat([h.sum(1) / n.clamp(min=1), h.amax(1), n / 81.0], -1)


class MoveHead(nn.Module):
    def __init__(self, use_mask=True):
        super().__init__()
        self.use_mask = use_mask
        self.score = nn.Linear(WIDTH, 1)

    def forward(self, features):
        legal, h = split(features)
        logits = self.score(h).squeeze(-1)
        return logits.masked_fill(legal == 0, BLOCKED) if self.use_mask else logits


class ValueHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp(2 * WIDTH + 1, 1)

    def forward(self, features):
        return self.net(board_summary(*split(features)))


class QHead(nn.Module):
    # dueling form: Q = V(board) + advantage(move), illegal moves blocked
    def __init__(self):
        super().__init__()
        self.value = ValueHead()
        self.adv = nn.Linear(WIDTH, 1)

    def forward(self, features):
        legal, h = split(features)
        adv = self.adv(h).squeeze(-1)
        mean = (adv * legal).sum(1, keepdim=True) / legal.sum(1, keepdim=True).clamp(min=1)
        q = self.value(features) + adv - mean
        return q.masked_fill(legal == 0, BLOCKED)


# ---------------- policies ----------------
class _SharedHeads:
    use_mask = True

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net = MoveHead(self.use_mask)
        self.value_net = ValueHead()
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


class PPOPolicy(_SharedHeads, MaskableActorCriticPolicy):
    pass


class A2CPolicy(_SharedHeads, ActorCriticPolicy):
    pass


class UnmaskedPolicy(_SharedHeads, ActorCriticPolicy):
    use_mask = False


class SudokuQNetwork(QNetwork):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.q_net = QHead()


class SudokuDQNPolicy(DQNPolicy):
    def make_q_net(self):
        args = self._update_features_extractor(self.net_args, features_extractor=None)
        return SudokuQNetwork(**args).to(self.device)


def random_legal(obs):
    return np.array([np.random.choice(np.flatnonzero(row[N_BOARD:])) for row in obs])


class MaskedDQN(DQN):
    # exploration must also stay inside the legal moves, otherwise DQN alone would play illegal ones
    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        warmup = self.num_timesteps < learning_starts
        if warmup or np.random.rand() < self.exploration_rate:
            action = random_legal(self._last_obs)
        else:
            action, _ = self.predict(self._last_obs, deterministic=True)
        return action, action


# ---------------- fast batched evaluation ----------------
def evaluate_batched(model, quizzes, solutions, blanks, n_episodes, seed=0):
    envs = [SudokuEnv(quizzes, solutions) for _ in range(n_episodes)]
    obs = np.stack([e.reset(seed=seed + i, options={"blanks": blanks})[0] for i, e in enumerate(envs)])
    reward, steps = np.zeros(n_episodes), np.zeros(n_episodes, dtype=int)
    success = np.zeros(n_episodes, dtype=bool)
    invalid = np.zeros(n_episodes, dtype=int)
    active = list(range(n_episodes))
    while active:
        batch = obs[active]
        extra = {"action_masks": batch[:, N_BOARD:].astype(bool)} if isinstance(model, MaskablePPO) else {}
        actions, _ = model.predict(batch, deterministic=True, **extra)
        still = []
        for i, a in zip(active, actions):
            obs[i], r, term, trunc, info = envs[i].step(a)
            reward[i] += r
            steps[i] += 1
            success[i], invalid[i] = info["is_success"], info["n_invalid"]
            if not (term or trunc):
                still.append(i)
        active = still
    return dict(success=success, reward=reward, steps=steps, invalid=invalid)