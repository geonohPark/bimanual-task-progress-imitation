"""Run a trained ACT checkpoint inside the vectorized env (batched, temporally ensembled)."""

from __future__ import annotations

import torch

from . import data as D
from .act import ACT, TemporalEnsembler


class ACTPolicy:
    GRIPPER_DIMS = (5, 6, 12, 13)

    def __init__(self, ckpt_path: str, num_envs: int, device, ensemble_m: float = 0.01,
                 grip_latest: bool = False, grip_snap: float = 0.0):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.meta = ck["meta"]
        cfg = self.meta["cfg"]
        self.model = ACT(**cfg, pretrained=False).to(device).eval()
        self.model.load_state_dict(ck["model"])
        self.use_image = cfg["use_image"]
        self.device = device
        st = {k: torch.tensor(v, device=device) for k, v in self.meta["stats"].items()}
        self.st = st
        self.ens = TemporalEnsembler(num_envs, cfg["chunk"], cfg["action_dim"], device, m=ensemble_m)
        self.state_cols = torch.tensor(D.STATE_COLS, device=device)
        # Temporal ensembling averages the gripper command over ~100 overlapping chunks. While a
        # cube is carried the expert commands "fully shut" and the grip force is the gap between
        # that and the blocked finger angle (~0.3 rad), so a slightly averaged-up command loosens
        # the grip. grip_latest takes the gripper channels from the newest chunk only.
        self.grip_latest = grip_latest
        # grip_snap > 0: a finger command below this (closing / holding) is sent as fully shut, so
        # the ensemble's averaged-up command cannot loosen a grasp (finger 1 in [0, 2.8], finger 2 = -finger 1)
        self.grip_snap = grip_snap
        # optional inputs (cube relay study): stage one-hot, past joints, past frames. Past readings
        # live in per-env ring buffers that start filled with the first reading after a reset, which
        # matches training (history clipped at the episode start).
        self.stage_dim = cfg.get("stage_dim", 0)
        a = self.meta["args"]
        self.hist_q = tuple(a.get("hist_q", (0, 1))) if cfg.get("hist_dim", 0) else (0, 1)
        self.hist_img = tuple(a.get("hist_img", (1, 1))) if cfg.get("n_frames", 1) > 1 else (1, 1)
        nq, sq = self.hist_q
        nf, sf = self.hist_img
        self.qlen = nq * sq + 1 if nq else 0
        self.ilen = (nf - 1) * sf + 1 if nf > 1 else 0
        self.qbuf = self.ibuf = None
        self.fresh = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.n_envs = num_envs

    def reset(self, ids):
        self.ens.reset(ids)
        self.fresh[ids] = True

    def _push(self, buf, x, ids):
        """Shift env rows `ids` of a ring buffer (n, L, ...) by one and put x at slot 0."""
        fresh = self.fresh[ids]
        b = buf[ids].roll(1, dims=1)
        b[:, 0] = x
        if fresh.any():
            b[fresh] = x[fresh].unsqueeze(1).expand_as(b[fresh])
        buf[ids] = b
        return b

    @torch.no_grad()
    def __call__(self, obs: dict, ids: torch.Tensor, stage: torch.Tensor | None = None) -> torch.Tensor:
        """obs: torch tensors for ALL envs (qpos (n,14), state (n,12), image (n,H,W,3) uint8).
        stage (len(ids),) long: the task stage, for checkpoints trained with --stage_input.
        Returns actions (len(ids), 14) for envs `ids`."""
        st = self.st
        q = (obs["qpos"][ids] - st["qpos_mean"]) / st["qpos_std"]
        image = state = hist = stg = None
        if self.use_image:
            if self.ilen:
                if self.ibuf is None:
                    self.ibuf = torch.zeros((self.n_envs, self.ilen) + tuple(obs["image"].shape[1:]),
                                            dtype=obs["image"].dtype, device=self.device)
                b = self._push(self.ibuf, obs["image"][ids], ids)
                nf, sf = self.hist_img
                image = b[:, ::sf][:, :nf].permute(0, 1, 4, 2, 3).float() / 255.0     # (n, F, 3, H, W)
            else:
                image = obs["image"][ids].permute(0, 3, 1, 2).float() / 255.0
        else:
            state = (obs["state"][ids][:, self.state_cols] - st["state_mean"]) / st["state_std"]
        if self.qlen:
            if self.qbuf is None:
                self.qbuf = torch.zeros((self.n_envs, self.qlen, q.shape[1]), device=self.device)
            b = self._push(self.qbuf, q, ids)
            nq, sq = self.hist_q
            hist = b[:, sq::sq][:, :nq].flatten(1)
        if self.stage_dim:
            stg = torch.nn.functional.one_hot(stage.clamp(0, self.stage_dim - 1), self.stage_dim).float()
        self.fresh[ids] = False
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred, _ = self.model(q, image, state, stage=stg, hist=hist)
        pred = pred.float() * st["actions_std"] + st["actions_mean"]
        out = self.ens(pred, ids)
        if self.grip_latest:
            g = list(self.GRIPPER_DIMS)
            out[:, g] = pred[:, 0, g]
        if self.grip_snap > 0:
            fing = obs["qpos"][ids]
            for j in (5, 12):
                # only while the hand is actually holding something (finger stopped in the holding band):
                # snapping during an approach closed half-open fingers onto the cube
                holding = (fing[:, j] > 0.18) & (fing[:, j] < 0.45)
                shut = (out[:, j] < self.grip_snap) & holding
                out[:, j] = torch.where(shut, torch.zeros_like(out[:, j]), out[:, j])
                out[:, j + 1] = torch.where(shut, torch.zeros_like(out[:, j + 1]), out[:, j + 1])
        return out
