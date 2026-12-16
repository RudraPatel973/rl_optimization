"""Phase II agents: Double-DQN (Phase I algorithm, unchanged) with selectable state variant."""
import copy
from collections import deque

import numpy as np
import torch
import torch.nn as nn

import ev_common as C
from ev_common import (build_state, state_size, day_config, run_controller_episode,
                       discrete_to_ev2gym_action)

torch.set_num_threads(1)
ACT = 21

HP = dict(lr=1e-4, gamma=0.99, eps_start=1.0, eps_end=0.02, eps_decay_steps=30_000,
          charge_bias=0.7, n_step=3, hidden=256, buffer_size=100_000, batch_size=128,
          warmup_steps=1_000, target_sync=1_000, reward_scale=0.01, grad_clip=10.0)


def build_network(obs, act, hidden):
    return nn.Sequential(nn.Linear(obs, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, act))


class Replay:
    def __init__(self, cap, rng):
        self.buf, self.rng = deque(maxlen=cap), rng

    def push(self, *t):
        self.buf.append(t)

    def sample(self, n):
        idx = self.rng.integers(len(self.buf), size=n)
        s, a, r, s2, d, g = zip(*(self.buf[i] for i in idx))
        f = torch.float32
        return (torch.as_tensor(np.stack(s), dtype=f), torch.as_tensor(a, dtype=torch.int64),
                torch.as_tensor(r, dtype=f), torch.as_tensor(np.stack(s2), dtype=f),
                torch.as_tensor(d, dtype=f), torch.as_tensor(g, dtype=f))

    def __len__(self):
        return len(self.buf)


class QFunction:
    """Double DQN + n-step returns + replay + target net (Phase I algorithm)."""

    def __init__(self, obs, act=ACT, seed=0, hp=None):
        self.hp = dict(HP, **(hp or {}))
        h = self.hp
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.act = act
        self.model = build_network(obs, act, h["hidden"])
        self.target = build_network(obs, act, h["hidden"])
        self.target.load_state_dict(self.model.state_dict())
        self.opt = torch.optim.Adam(self.model.parameters(), lr=h["lr"])
        self.loss_fn = nn.SmoothL1Loss()
        self.buffer = Replay(h["buffer_size"], self.rng)
        self.pending = deque()
        self.env_steps = self.grad_steps = 0

    @property
    def epsilon(self):
        h = self.hp
        f = min(1.0, self.env_steps / h["eps_decay_steps"])
        return h["eps_start"] + f * (h["eps_end"] - h["eps_start"])

    def select_action(self, state, training=False):
        if training:
            eps = self.epsilon
            self.env_steps += 1
            if self.rng.random() < eps:
                if self.rng.random() < self.hp["charge_bias"]:
                    return int(self.rng.integers(self.act // 2, self.act))
                return int(self.rng.integers(self.act))
        with torch.no_grad():
            q = self.model(torch.as_tensor(state, dtype=torch.float32).unsqueeze(0))
        return int(q.argmax(1).item())

    def _store(self, nxt, done):
        ret, disc = 0.0, 1.0
        for _, _, r in self.pending:
            ret += disc * r
            disc *= self.hp["gamma"]
        s0, a0, _ = self.pending[0]
        self.buffer.push(s0, a0, ret, nxt, done, disc)
        self.pending.popleft()

    def update(self, s, a, r, s2, done):
        h = self.hp
        self.pending.append((np.asarray(s, np.float32), int(a), float(r) * h["reward_scale"]))
        s2 = np.asarray(s2, np.float32)
        if len(self.pending) >= h["n_step"]:
            self._store(s2, float(done))
        if done:
            while self.pending:
                self._store(s2, 1.0)
        if len(self.buffer) < max(h["warmup_steps"], h["batch_size"]):
            return
        S, A, R, S2, D, G = self.buffer.sample(h["batch_size"])
        q = self.model(S).gather(1, A.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            na = self.model(S2).argmax(1, keepdim=True)
            tgt = R + G * (1 - D) * self.target(S2).gather(1, na).squeeze(1)
        loss = self.loss_fn(q, tgt)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), h["grad_clip"])
        self.opt.step()
        self.grad_steps += 1
        if self.grad_steps % h["target_sync"] == 0:
            self.target.load_state_dict(self.model.state_dict())


class DQNController:
    def __init__(self, model, variant):
        self.model, self.variant = model, variant

    def get_action(self, env):
        s = build_state(self.variant, env._get_observation(), env)
        with torch.no_grad():
            idx = int(self.model(torch.as_tensor(s).unsqueeze(0)).argmax(1).item())
        return discrete_to_ev2gym_action(env, idx)

    @classmethod
    def load(cls, path, variant):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        net = build_network(ck["obssize"], ck["actsize"], HP["hidden"])
        net.load_state_dict(ck["model_state_dict"])
        net.eval()
        return cls(net, variant)


def evaluate(controller, days, seed0=None):
    seed0 = C.TEST_SEED0 if seed0 is None else seed0
    """Same (day, seed) pairs for every controller -> paired comparison."""
    rows = []
    for i, day in enumerate(days):
        m = run_controller_episode(controller, day_config(day), seed0 + i)
        rows.append(dict(day=day.isoformat(), seed=seed0 + i, **m))
    return rows
