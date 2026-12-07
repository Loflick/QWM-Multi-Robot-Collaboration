"""Replay buffer of features. PLAN.md section 6.

One row holds one observation of one env: features and proprioception. A row with `valid` set
also holds the action taken there, the reward, and the end flags. The last observation of an
episode gets a row without `valid`. So the next observation of a row is always the next row of
the same env, also at the last step of an episode. Rows are a ring over ticks.

The goal features are stored one time for each episode, in a second ring. A row points to its
episode.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor

from lgt.nets import ACT, CHANNELS, PROPRIO


class Buffer:
    def __init__(self, ticks: int, envs: int, g: int, device: str | torch.device = "cpu",
                 min_episode_rows: int = 15, max_episode_rows: int = 201) -> None:
        if ticks < 8 or envs < 1:
            raise ValueError(f"the buffer needs at least 8 ticks and 1 env, got {ticks} and {envs}.")
        self.T, self.E, self.g, self.device = int(ticks), int(envs), int(g), torch.device(device)
        dev = self.device
        self.feat = torch.zeros(self.T, self.E, g, g, CHANNELS, dtype=torch.float16, device=dev)
        self.proprio = torch.zeros(self.T, self.E, PROPRIO, device=dev)
        self.action = torch.zeros(self.T, self.E, ACT, device=dev)
        self.reward = torch.zeros(self.T, self.E, device=dev)
        self.term = torch.zeros(self.T, self.E, dtype=torch.bool, device=dev)
        self.trunc = torch.zeros(self.T, self.E, dtype=torch.bool, device=dev)
        self.valid = torch.zeros(self.T, self.E, dtype=torch.bool, device=dev)
        self.ep = torch.zeros(self.T, self.E, dtype=torch.long, device=dev)
        # A row can belong to an episode that started `max_episode_rows` before the oldest row, and
        # an episode has at least `min_episode_rows` rows. So this many slots outlive every row.
        self.C = self.E * ((self.T + max_episode_rows) // min_episode_rows + 2)
        self.goal = torch.zeros(self.C, g, g, CHANNELS, dtype=torch.float16, device=dev)
        self.cur = torch.zeros(self.E, dtype=torch.long, device=dev)
        self.next_slot, self.head = 0, 0
        self.env_ids = torch.arange(self.E, device=dev)

    def bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in vars(self).values() if isinstance(t, Tensor))

    def add(self, feat: Tensor, proprio: Tensor, action: Tensor, reward: Tensor, term: Tensor, trunc: Tensor,
            valid: Tensor, new_ep: Tensor, goal_feat: Tensor) -> None:
        """Write one tick. `new_ep` marks the envs whose row starts an episode."""
        dev = self.device
        if feat.shape != self.feat.shape[1:]:
            raise ValueError(f"features must have shape {tuple(self.feat.shape[1:])}, got {tuple(feat.shape)}.")
        new_ep = new_ep.to(dev)
        idx = new_ep.nonzero().squeeze(-1)
        if idx.numel():
            slots = (self.next_slot + torch.arange(idx.numel(), device=dev)) % self.C
            self.goal[slots] = goal_feat.to(dev)[idx]
            self.cur[idx] = slots
            self.next_slot = (self.next_slot + idx.numel()) % self.C
        s = self.head % self.T
        valid = valid.to(dev)
        self.feat[s], self.proprio[s], self.action[s] = feat.to(dev), proprio.to(dev), action.to(dev)
        self.reward[s] = reward.to(dev) * valid
        self.term[s], self.trunc[s], self.valid[s] = term.to(dev) & valid, trunc.to(dev) & valid, valid
        self.ep[s] = self.cur
        self.head += 1

    def _draw(self, batch: int, gen: torch.Generator, room: int) -> tuple[Tensor, Tensor]:
        """Ticks and envs of `batch` valid rows that have at least `room` later ticks written."""
        lo, hi = max(0, self.head - self.T), self.head - room
        if hi <= lo:
            raise RuntimeError(f"the buffer holds {self.head} ticks; it needs more than {room} to sample.")
        t = (torch.randint(lo, hi, (4 * batch,), generator=gen)).to(self.device)
        e = torch.randint(0, self.E, (4 * batch,), generator=gen).to(self.device)
        keep = self.valid[t % self.T, e].nonzero().squeeze(-1)[:batch]
        if keep.numel() < batch:
            raise RuntimeError(f"only {keep.numel()} of {4 * batch} drawn rows are valid; the buffer is nearly empty.")
        return t[keep], e[keep]

    def _window(self, t: Tensor, e: Tensor, n: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """For rows (t, e): slots [B, n+1], row flags [B, n+1], and for the n transitions that
        follow: usable (same episode, recorded), term, trunc."""
        steps = t[:, None] + torch.arange(n + 1, device=self.device)
        slot, e2 = steps % self.T, e[:, None]
        have = self.valid[slot, e2] & (steps < self.head)
        term, trunc = self.term[slot[:, :n], e2] & have[:, :n], self.trunc[slot[:, :n], e2] & have[:, :n]
        ended = (term | trunc).long().cumsum(1)
        before = torch.cat((torch.zeros_like(ended[:, :1]), ended[:, :-1]), 1) > 0
        return slot, have, have[:, :n] & ~before, term, trunc

    def sample(self, batch: int, gen: torch.Generator, nstep: int = 5, gamma: float = 0.99) -> dict[str, Tensor]:
        """A batch of valid rows with the n-step return on the recorded actions.

        target = ret + disc * Q(boot row, recorded action there). The window never crosses an
        episode end. After a success there is no bootstrap (disc = 0). A window that meets the
        time limit bootstraps on the last row that has an action. `has_target` is false for a row
        with neither.
        """
        t, e = self._draw(batch, gen, room=2)
        slot, have, usable, term, trunc = self._window(t, e, nstep)
        e2 = e[:, None]
        powers = gamma ** torch.arange(nstep, device=self.device)
        ret = (self.reward[slot[:, :nstep], e2] * usable * powers).sum(1)
        success = (term & usable).any(1)
        m = (usable & ~trunc).sum(1)
        m = torch.where(have.gather(1, m[:, None]).squeeze(1), m, m - 1)       # the boot row needs an action
        has_boot = ~success & (m >= 1)
        boot = (t + m.clamp(min=0)) % self.T
        nxt = (t + 1) % self.T
        s0 = t % self.T
        return {
            "feat": self.feat[s0, e], "proprio": self.proprio[s0, e], "action": self.action[s0, e],
            "goal": self.goal[self.ep[s0, e]],
            "next_feat": self.feat[nxt, e], "next_proprio": self.proprio[nxt, e],
            "ret": ret, "disc": gamma ** m.clamp(min=0).float() * has_boot, "has_target": success | has_boot,
            "boot_feat": self.feat[boot, e], "boot_proprio": self.proprio[boot, e], "boot_action": self.action[boot, e],
        }

    def windows(self, batch: int, length: int, gen: torch.Generator) -> dict[str, Tensor]:
        """Rows followed by `length` recorded transitions of the same episode: features and
        proprioception [B, length + 1, ...], actions [B, length, 3], and `ok` [B]."""
        t, e = self._draw(batch, gen, room=length + 1)
        slot, _, usable, _, _ = self._window(t, e, length)
        e2 = e[:, None]
        return {"feat": self.feat[slot, e2], "proprio": self.proprio[slot, e2],
                "action": self.action[slot[:, :length], e2], "ok": usable.all(1)}

    def save(self, path: str | Path, record: dict) -> None:
        if self.head > self.T:
            raise RuntimeError("save() is for a buffer that did not wrap; this one did.")
        n = self.head
        data = {k: getattr(self, k)[:n].cpu() for k in ("feat", "proprio", "action", "reward", "term", "trunc", "valid", "ep")}
        data.update(goal=self.goal.cpu(), cur=self.cur.cpu(), next_slot=self.next_slot, head=n, g=self.g,
                    envs=self.E, record=record)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        torch.save(data, tmp)
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device) -> tuple["Buffer", dict]:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"{path} does not exist. Run scripts/collect.py for this form, backbone, and seed first.")
        data = torch.load(path, map_location="cpu", weights_only=False)
        buf = cls(data["head"], data["envs"], data["g"], device)
        for k in ("feat", "proprio", "action", "reward", "term", "trunc", "valid", "ep"):
            getattr(buf, k).copy_(data[k])
        if data["goal"].shape[0] != buf.C:
            raise RuntimeError(f"{path} has {data['goal'].shape[0]} goal slots, this code expects {buf.C}.")
        buf.goal.copy_(data["goal"])
        buf.cur.copy_(data["cur"])
        buf.next_slot, buf.head = data["next_slot"], data["head"]
        return buf, data["record"]
