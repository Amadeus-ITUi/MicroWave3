from __future__ import annotations

import json
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Transition:
    state_img_seq: torch.Tensor
    state_low_seq: torch.Tensor
    action_prop: torch.Tensor
    reward: float
    next_img_seq: torch.Tensor
    next_low_seq: torch.Tensor
    done: float


class DiskReplay:
    def __init__(self, root: Path, inmem_capacity: int = 2048) -> None:
        self.root = root
        self.data_dir = root / "data"
        self.index_file = root / "index.jsonl"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.root.mkdir(parents=True, exist_ok=True)
        if not self.index_file.exists():
            self.index_file.write_text("", encoding="utf-8")
        self.paths: list[str] = []
        self._load_existing_index()
        self.cache: deque[Transition] = deque(maxlen=inmem_capacity)
        self.next_id = len(self.paths) + 1

    def _load_existing_index(self) -> None:
        for line in self.index_file.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                p = str(obj["file"])
            except Exception:
                continue
            self.paths.append(p)

    def __len__(self) -> int:
        return len(self.paths)

    def add(self, tr: Transition) -> None:
        file_name = f"tr_{self.next_id:09d}.pt"
        rel_path = str(Path("data") / file_name)
        abs_path = self.root / rel_path
        obj = {
            "state_img_seq": tr.state_img_seq.cpu(),
            "state_low_seq": tr.state_low_seq.cpu(),
            "action_prop": tr.action_prop.cpu(),
            "reward": float(tr.reward),
            "next_img_seq": tr.next_img_seq.cpu(),
            "next_low_seq": tr.next_low_seq.cpu(),
            "done": float(tr.done),
        }
        torch.save(obj, abs_path)
        with self.index_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"id": self.next_id, "file": rel_path}, ensure_ascii=False) + "\n")
        self.paths.append(rel_path)
        self.next_id += 1
        self.cache.append(tr)

    def sample(self, batch_size: int) -> list[Transition]:
        if len(self.paths) < batch_size:
            raise ValueError(f"not enough replay samples: have={len(self.paths)}, need={batch_size}")
        picks = random.sample(self.paths, batch_size)
        out: list[Transition] = []
        for rel in picks:
            obj = torch.load(self.root / rel, map_location="cpu")
            out.append(
                Transition(
                    state_img_seq=obj["state_img_seq"],
                    state_low_seq=obj["state_low_seq"],
                    action_prop=obj["action_prop"],
                    reward=float(obj["reward"]),
                    next_img_seq=obj["next_img_seq"],
                    next_low_seq=obj["next_low_seq"],
                    done=float(obj["done"]),
                )
            )
        return out


class ConvEncoder(nn.Module):
    def __init__(self, out_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, out_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RecurrentActor(nn.Module):
    def __init__(self, low_dim: int, hidden_dim: int, action_dim: int, img_feat_dim: int = 64) -> None:
        super().__init__()
        self.encoder = ConvEncoder(out_dim=img_feat_dim)
        self.rnn = nn.GRU(img_feat_dim + low_dim, hidden_dim, batch_first=True)
        self.fc_mean = nn.Linear(hidden_dim, action_dim)
        self.fc_log_std = nn.Linear(hidden_dim, action_dim)

    def forward(self, img_seq: torch.Tensor, low_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, c, h, w = img_seq.shape
        img_flat = img_seq.view(b * t, c, h, w)
        img_feat = self.encoder(img_flat).view(b, t, -1)
        fused = torch.cat([img_feat, low_seq], dim=2)
        out, _ = self.rnn(fused)
        h_last = out[:, -1, :]
        mean = self.fc_mean(h_last)
        log_std = self.fc_log_std(h_last).clamp(-5.0, 2.0)
        return mean, log_std

    def sample(self, img_seq: torch.Tensor, low_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self.forward(img_seq, low_seq)
        std = log_std.exp()
        eps = torch.randn_like(mean)
        u = mean + std * eps
        log2pi = torch.log(torch.tensor(2.0 * 3.141592653589793, device=u.device))
        log_prob = -0.5 * (((u - mean) / (std + 1e-8)) ** 2 + 2.0 * log_std + log2pi).sum(dim=1, keepdim=True)
        return u, log_prob


class RecurrentCritic(nn.Module):
    def __init__(self, low_dim: int, hidden_dim: int, action_dim: int, img_feat_dim: int = 64) -> None:
        super().__init__()
        self.encoder = ConvEncoder(out_dim=img_feat_dim)
        self.rnn = nn.GRU(img_feat_dim + low_dim, hidden_dim, batch_first=True)
        self.fc1 = nn.Linear(hidden_dim + action_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, 1)

    def forward(self, img_seq: torch.Tensor, low_seq: torch.Tensor, action_prop: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = img_seq.shape
        img_flat = img_seq.view(b * t, c, h, w)
        img_feat = self.encoder(img_flat).view(b, t, -1)
        fused = torch.cat([img_feat, low_seq], dim=2)
        out, _ = self.rnn(fused)
        h_last = out[:, -1, :]
        x = torch.cat([h_last, action_prop], dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc_out(x)


class RecurrentSACPlanner:
    def __init__(
        self,
        *,
        run_dir: Path,
        action_dim: int,
        total_heat_time_s: float,
        random_seed: Optional[int] = None,
        history_rounds: int = 3,
        seq_len: int = 8,
        hidden_dim: int = 128,
        batch_size: int = 16,
        gamma: float = 0.99,
        tau: float = 0.005,
        lr: float = 3e-4,
        updates_per_step: int = 1,
    ) -> None:
        if random_seed is not None:
            random.seed(random_seed)
            torch.manual_seed(random_seed)

        self.run_dir = run_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.action_dim = action_dim
        self.total_heat_time_s = float(total_heat_time_s)
        self.history_rounds = history_rounds
        self.seq_len = seq_len
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.updates_per_step = updates_per_step
        self.learn_rate_dim = action_dim
        self.history_block_dim = self.action_dim + 1
        self.history_feat_dim = self.history_rounds * self.history_block_dim
        self.low_dim = 2 + self.learn_rate_dim + self.history_feat_dim

        self.actor = RecurrentActor(self.low_dim, hidden_dim, action_dim).to(self.device)
        self.q1 = RecurrentCritic(self.low_dim, hidden_dim, action_dim).to(self.device)
        self.q2 = RecurrentCritic(self.low_dim, hidden_dim, action_dim).to(self.device)
        self.tq1 = RecurrentCritic(self.low_dim, hidden_dim, action_dim).to(self.device)
        self.tq2 = RecurrentCritic(self.low_dim, hidden_dim, action_dim).to(self.device)
        self.tq1.load_state_dict(self.q1.state_dict())
        self.tq2.load_state_dict(self.q2.state_dict())
        for p in self.tq1.parameters():
            p.requires_grad = False
        for p in self.tq2.parameters():
            p.requires_grad = False

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.q1_opt = torch.optim.Adam(self.q1.parameters(), lr=lr)
        self.q2_opt = torch.optim.Adam(self.q2.parameters(), lr=lr)
        self.log_alpha = torch.tensor(0.0, device=self.device, requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)
        self.target_entropy = -float(action_dim)

        self.replay = DiskReplay(run_dir / "rl" / "replay")
        self.low_seq_window: deque[list[float]] = deque(maxlen=self.seq_len)
        self.img_seq_window: deque[torch.Tensor] = deque(maxlen=self.seq_len)
        self.latest_learn_rate: list[float] = [0.0] * self.learn_rate_dim
        self.pending_state_img_seq: Optional[torch.Tensor] = None
        self.pending_state_low_seq: Optional[torch.Tensor] = None
        self.pending_action_prop: Optional[torch.Tensor] = None
        self.update_steps = 0

        self.ckpt_dir = run_dir / "rl" / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_file = self.ckpt_dir / "recurrent_sac_latest.pt"
        self.metrics_file = run_dir / "rl" / "trainer_metrics.json"
        self._load_checkpoint_if_exists()

    def _read_temp32_matrix(self, rel_path: Optional[str]) -> torch.Tensor:
        if not rel_path:
            return torch.zeros((1, 32, 32), dtype=torch.float32)
        p = self.run_dir / rel_path
        if not p.exists():
            return torch.zeros((1, 32, 32), dtype=torch.float32)
        lines = p.read_text(encoding="utf-8").splitlines()
        rows: list[list[float]] = []
        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) == 3:
                # x y temp format is not accepted for state matrix file, fallback zeros.
                return torch.zeros((1, 32, 32), dtype=torch.float32)
            if len(parts) < 32:
                return torch.zeros((1, 32, 32), dtype=torch.float32)
            try:
                rows.append([float(v) for v in parts[:32]])
            except ValueError:
                return torch.zeros((1, 32, 32), dtype=torch.float32)
        if len(rows) != 32:
            return torch.zeros((1, 32, 32), dtype=torch.float32)
        mat = torch.tensor(rows, dtype=torch.float32)
        mean = mat.mean()
        std = mat.std(unbiased=False)
        norm = (mat - mean) / (std + 1e-6)
        return norm.unsqueeze(0)

    def _load_learn_rate(self, rel_path: Optional[str]) -> list[float]:
        if not rel_path:
            return self.latest_learn_rate
        p = self.run_dir / rel_path
        if not p.exists():
            return self.latest_learn_rate
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            steps = obj.get("steps", [])
            vals = [float(s.get("heating_rate_k_per_s") or 0.0) for s in steps]
            if len(vals) == self.learn_rate_dim:
                self.latest_learn_rate = vals
        except Exception:
            pass
        return self.latest_learn_rate

    def _normalize_history_feature(self, history_feature: list[float]) -> list[float]:
        hist = [float(v) for v in history_feature]
        if len(hist) > self.history_feat_dim:
            hist = hist[-self.history_feat_dim :]
        if len(hist) < self.history_feat_dim:
            hist = [0.0] * (self.history_feat_dim - len(hist)) + hist
        return hist

    def _append_round_to_history(
        self,
        history_feature: list[float],
        action_heat_times: list[float],
        cov_delta: float,
    ) -> list[float]:
        hist = self._normalize_history_feature(history_feature)
        action = [float(v) for v in action_heat_times[: self.action_dim]]
        if len(action) < self.action_dim:
            action = action + [0.0] * (self.action_dim - len(action))
        block = action + [float(cov_delta)]
        merged = hist + block
        return merged[-self.history_feat_dim :]

    def _low_obs_vec(
        self, *, round_idx: int, cov_current: Optional[float], history_feature: list[float], learn_rate: list[float]
    ) -> list[float]:
        cov_val = float(cov_current) if cov_current is not None else 0.0
        round_norm = float(round_idx) / 4.0
        lr = learn_rate[: self.learn_rate_dim]
        if len(lr) < self.learn_rate_dim:
            lr = lr + [0.0] * (self.learn_rate_dim - len(lr))
        hist = self._normalize_history_feature(history_feature)
        return [round_norm, cov_val] + lr + [float(v) for v in hist]

    def _state_seq_tensors(self) -> tuple[torch.Tensor, torch.Tensor]:
        low_seq = list(self.low_seq_window)
        img_seq = list(self.img_seq_window)
        while len(low_seq) < self.seq_len:
            low_seq.insert(0, [0.0] * self.low_dim)
        while len(img_seq) < self.seq_len:
            img_seq.insert(0, torch.zeros((1, 32, 32), dtype=torch.float32))
        low_seq = low_seq[-self.seq_len :]
        img_seq = img_seq[-self.seq_len :]
        low = torch.tensor([low_seq], dtype=torch.float32, device=self.device)
        img = torch.stack(img_seq, dim=0).unsqueeze(0).to(self.device)
        return img, low

    def _softmax_action(self, latent_u: torch.Tensor) -> torch.Tensor:
        return torch.softmax(latent_u, dim=1)

    def plan(self, request_json: dict[str, Any]) -> dict[str, Any]:
        state = request_json.get("state", {})
        round_idx = int(request_json["round_idx"])
        cov_current = state.get("cov_current")
        history_feature = list(state.get("history_feature") or [])
        learn_rate = self._load_learn_rate(state.get("learn_rate_24_file"))
        state_img = self._read_temp32_matrix(state.get("state_temp_32x32_file"))
        state_low = self._low_obs_vec(
            round_idx=round_idx,
            cov_current=cov_current,
            history_feature=history_feature,
            learn_rate=learn_rate,
        )
        self.img_seq_window.append(state_img)
        self.low_seq_window.append(state_low)
        state_img_seq, state_low_seq = self._state_seq_tensors()

        with torch.no_grad():
            latent_u, _ = self.actor.sample(state_img_seq, state_low_seq)
            action_prop = self._softmax_action(latent_u)
            heat = action_prop * self.total_heat_time_s
            heat_list = heat.squeeze(0).cpu().tolist()

        self.pending_state_img_seq = state_img_seq.detach().cpu()
        self.pending_state_low_seq = state_low_seq.detach().cpu()
        self.pending_action_prop = action_prop.detach().cpu()

        angles = request_json["constraints"]["angles"]
        steps = [
            {"step_idx": i, "angle_deg": int(angles[i]), "heat_time_s": float(heat_list[i])}
            for i in range(self.action_dim)
        ]
        return {
            "schema_version": "v2_round_plan",
            "planner": "recurrent_sac",
            "round_idx": round_idx,
            "total_heat_time_s": self.total_heat_time_s,
            "steps": steps,
        }

    def observe_rl_step(self, rl_record: dict[str, Any]) -> None:
        if self.pending_state_img_seq is None or self.pending_state_low_seq is None or self.pending_action_prop is None:
            return

        reward = float(rl_record["reward"]["value"])
        done = 1.0 if bool(rl_record["done"]) else 0.0
        round_idx = int(rl_record["round_idx"])
        next_cov = rl_record.get("next_state_ref", {}).get("cov_next")
        state_ref = rl_record.get("state_ref", {})
        next_ref = rl_record.get("next_state_ref", {})
        hist = list(state_ref.get("history_feature") or [])
        reward_obj = rl_record.get("reward") or {}
        cov_start = reward_obj.get("cov_start")
        cov_end = reward_obj.get("cov_end")
        cov_delta = 0.0
        if cov_start is not None and cov_end is not None:
            cov_delta = float(cov_end) - float(cov_start)
        action_obj = rl_record.get("action") or {}
        action_heat_times = [float(v) for v in list(action_obj.get("heat_times_s") or [])]
        next_hist = self._append_round_to_history(hist, action_heat_times, cov_delta)

        next_low_vec = self._low_obs_vec(
            round_idx=min(round_idx + 1, 4),
            cov_current=next_cov,
            history_feature=next_hist,
            learn_rate=self.latest_learn_rate,
        )
        next_img = self._read_temp32_matrix(next_ref.get("temp_32x32_file"))

        state_img_seq = self.pending_state_img_seq.clone()
        state_low_seq = self.pending_state_low_seq.clone()
        action_prop = self.pending_action_prop.clone()

        base_img_seq = state_img_seq.squeeze(0)
        base_low_seq = state_low_seq.squeeze(0)
        next_img_seq = torch.cat([base_img_seq[1:], next_img.unsqueeze(0)], dim=0).unsqueeze(0)
        next_low_tail = torch.tensor([next_low_vec], dtype=torch.float32)
        next_low_seq = torch.cat([base_low_seq[1:], next_low_tail], dim=0).unsqueeze(0)

        tr = Transition(
            state_img_seq=state_img_seq,
            state_low_seq=state_low_seq,
            action_prop=action_prop,
            reward=reward,
            next_img_seq=next_img_seq,
            next_low_seq=next_low_seq,
            done=done,
        )
        self.replay.add(tr)

        self.pending_state_img_seq = None
        self.pending_state_low_seq = None
        self.pending_action_prop = None

        for _ in range(self.updates_per_step):
            self._update_once()

    def _update_once(self) -> None:
        if len(self.replay) < self.batch_size:
            return
        batch = self.replay.sample(self.batch_size)
        s_img = torch.cat([b.state_img_seq for b in batch], dim=0).to(self.device)
        s_low = torch.cat([b.state_low_seq for b in batch], dim=0).to(self.device)
        a = torch.cat([b.action_prop for b in batch], dim=0).to(self.device)
        r = torch.tensor([[b.reward] for b in batch], dtype=torch.float32, device=self.device)
        ns_img = torch.cat([b.next_img_seq for b in batch], dim=0).to(self.device)
        ns_low = torch.cat([b.next_low_seq for b in batch], dim=0).to(self.device)
        d = torch.tensor([[b.done] for b in batch], dtype=torch.float32, device=self.device)

        with torch.no_grad():
            nu, nlogp = self.actor.sample(ns_img, ns_low)
            na = self._softmax_action(nu)
            tq1 = self.tq1(ns_img, ns_low, na)
            tq2 = self.tq2(ns_img, ns_low, na)
            tq = torch.min(tq1, tq2) - self.log_alpha.exp() * nlogp
            y = r + (1.0 - d) * self.gamma * tq

        q1 = self.q1(s_img, s_low, a)
        q2 = self.q2(s_img, s_low, a)
        q1_loss = F.mse_loss(q1, y)
        q2_loss = F.mse_loss(q2, y)

        self.q1_opt.zero_grad(set_to_none=True)
        q1_loss.backward()
        self.q1_opt.step()

        self.q2_opt.zero_grad(set_to_none=True)
        q2_loss.backward()
        self.q2_opt.step()

        u, logp = self.actor.sample(s_img, s_low)
        pa = self._softmax_action(u)
        actor_q = torch.min(self.q1(s_img, s_low, pa), self.q2(s_img, s_low, pa))
        actor_loss = (self.log_alpha.exp() * logp - actor_q).mean()

        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()

        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()

        self._soft_update(self.tq1, self.q1, self.tau)
        self._soft_update(self.tq2, self.q2, self.tau)

        self.update_steps += 1
        if self.update_steps % 10 == 0:
            self._save_metrics(
                {
                    "update_steps": self.update_steps,
                    "replay_size": len(self.replay),
                    "q1_loss": float(q1_loss.item()),
                    "q2_loss": float(q2_loss.item()),
                    "actor_loss": float(actor_loss.item()),
                    "alpha": float(self.log_alpha.exp().item()),
                }
            )
        if self.update_steps % 50 == 0:
            self.save_checkpoint()

    def _soft_update(self, target: nn.Module, source: nn.Module, tau: float) -> None:
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.data.mul_(1.0 - tau).add_(tau * sp.data)

    def _save_metrics(self, metrics: dict[str, Any]) -> None:
        self.metrics_file.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    def save_checkpoint(self) -> None:
        obj = {
            "actor": self.actor.state_dict(),
            "q1": self.q1.state_dict(),
            "q2": self.q2.state_dict(),
            "tq1": self.tq1.state_dict(),
            "tq2": self.tq2.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "q1_opt": self.q1_opt.state_dict(),
            "q2_opt": self.q2_opt.state_dict(),
            "alpha_opt": self.alpha_opt.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "update_steps": self.update_steps,
        }
        torch.save(obj, self.ckpt_file)

    def _load_checkpoint_if_exists(self) -> None:
        if not self.ckpt_file.exists():
            return
        obj = torch.load(self.ckpt_file, map_location=self.device)
        self.actor.load_state_dict(obj["actor"])
        self.q1.load_state_dict(obj["q1"])
        self.q2.load_state_dict(obj["q2"])
        self.tq1.load_state_dict(obj["tq1"])
        self.tq2.load_state_dict(obj["tq2"])
        self.actor_opt.load_state_dict(obj["actor_opt"])
        self.q1_opt.load_state_dict(obj["q1_opt"])
        self.q2_opt.load_state_dict(obj["q2_opt"])
        self.alpha_opt.load_state_dict(obj["alpha_opt"])
        self.log_alpha = obj["log_alpha"].to(self.device).requires_grad_(True)
        self.update_steps = int(obj.get("update_steps", 0))
