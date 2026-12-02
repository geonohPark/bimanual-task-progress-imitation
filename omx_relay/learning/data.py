"""Demonstration loading and chunk sampling for ACT (no Isaac Sim needed).

Every policy, monolithic or per-stage, is trained from the same recorded episodes. A stage
policy sees only the steps labelled with its stage; each contiguous run of them is treated as an
episode of its own, so its action chunks are padded (and masked) where the stage ends instead of
running on into the next stage's motion.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import h5py
import numpy as np
import torch

# Image sets larger than this are staged in a memory-mapped file on disk instead of RAM (300 demos
# with long recovery episodes are ~25 GB against 31 GB of RAM; the OS page cache does the rest).
RAM_IMAGE_LIMIT = 10e9

# fine-grained label -> stage index (A=0, B=1, C=2); 0 (scripted homing) belongs to no stage
SUBSTAGE_TO_STAGE = np.array([-1, 0, 0, 1, 1, 2, 2])
STAGES = {"A": 0, "B": 1, "C": 2}
STATE_COLS = [0, 1, 2, 3, 4, 5, 10, 11]          # cube xyz, cup xyz, pad xy (drop cup quat)


def demo_keys(f: h5py.File) -> list[str]:
    return sorted(f["data"].keys(), key=lambda k: int(k.split("_")[1]))


def relay_stage_labels(qpos: np.ndarray, task: str = "relay") -> np.ndarray:
    """Stage per step from the grip-event estimator (the same rule the policies get online),
    0..n-1 (relay: 4 stages, stack: 6); the tail after the last release belongs to the last stage."""
    from .stage_estimator import ORDERS, estimate_sequence
    order = ORDERS[task]
    return np.minimum(estimate_sequence(qpos, order), len(order) - 1)


def _segments(sub: np.ndarray, stage: str, est: np.ndarray | None = None):
    if stage == "all":
        mask = np.ones(len(sub), dtype=bool)
    elif stage.startswith("r"):
        mask = est == int(stage[1:])
    else:
        mask = SUBSTAGE_TO_STAGE[sub] == STAGES[stage]
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return [(s, e) for s, e in zip(edges[0::2], edges[1::2]) if e - s >= 10]


def _split_path(path):
    """"file.hdf5:25" -> ("file.hdf5", 25): take only the first 25 demos of that file."""
    p, _, n = str(path).rpartition(":")
    return (p, int(n)) if p and n.isdigit() else (str(path), 0)


def _selection(paths, max_demos, skip_demos):
    sel, n = [], 0
    for path in paths:
        path, per_file = _split_path(path)
        with h5py.File(path, "r") as f:
            keys = demo_keys(f)[skip_demos:]
            if per_file:
                keys = keys[:per_file]
            for k in keys:
                if max_demos and n >= max_demos:
                    return sel
                sel.append((path, k))
                n += 1
    return sel


def load(paths: list[str], stage: str = "all", use_image: bool = True, max_demos: int = 0,
         skip_demos: int = 0, verbose: bool = True, cache_dir: str | None = None, relay: bool = False,
         task: str = "relay") -> dict:
    """Concatenate segments from the given files. Returns numpy arrays and per-frame segment end.
    relay=True adds out["stage"] (estimated relay stage per frame) and allows stage "r0".."r3"."""
    sel = _selection(paths, max_demos, skip_demos)
    plan, n_frames, shape = [], 0, None
    ests = {}
    for path, k in sel:
        with h5py.File(path, "r") as f:
            g = f["data"][k]
            est = relay_stage_labels(g["obs/qpos"][:], task) if (relay or stage.startswith("r")) else None
            ests[(path, k)] = est
            segs = _segments(g["substage"][:], stage, est)
            if use_image and shape is None:
                shape = g["obs/image"].shape[1:]
        plan.append((path, k, segs))
        n_frames += sum(e - s for s, e in segs)
    img = None
    if use_image:
        nbytes = n_frames * int(np.prod(shape))
        if nbytes > RAM_IMAGE_LIMIT:
            cdir = Path(cache_dir or Path(paths[0]).parent / "cache")
            cdir.mkdir(parents=True, exist_ok=True)
            key = hashlib.md5(repr((sorted(map(str, paths)), stage, max_demos, skip_demos)).encode()).hexdigest()[:12]
            cdir = Path(cache_dir or Path(_split_path(paths[0])[0]).parent / "cache")
            cdir.mkdir(parents=True, exist_ok=True)
            fn = cdir / f"img_{stage}_{key}.npy"
            done = fn.with_suffix(".done")
            img = np.lib.format.open_memmap(fn, mode="r+" if done.exists() else "w+", dtype=np.uint8,
                                            shape=(n_frames,) + tuple(shape))
            fill_img = not done.exists()
            if verbose:
                print(f"[data] images {nbytes / 1e9:.1f} GB -> disk cache {fn} ({'reuse' if not fill_img else 'build'})", flush=True)
        else:
            img = np.empty((n_frames,) + tuple(shape), dtype=np.uint8)
            fill_img = True
    qpos, act, state, seg_end, seg_start, stg = [], [], [], [], [], []
    pos, n_demos, n_segs = 0, 0, 0
    for path, k, segs in plan:
        if segs:
            with h5py.File(path, "r") as f:
                g = f["data"][k]
                q_all, a_all, s_all = g["obs/qpos"][:], g["actions"][:], g["state"][:]
                s_all = s_all[:, STATE_COLS] if s_all.shape[1] > max(STATE_COLS) else s_all
                im_all = g["obs/image"][:] if (use_image and fill_img) else None
            for s, e in segs:
                qpos.append(q_all[s:e]); act.append(a_all[s:e]); state.append(s_all[s:e])
                if ests[(path, k)] is not None:
                    stg.append(ests[(path, k)][s:e])
                if im_all is not None:
                    img[pos:pos + e - s] = im_all[s:e]
                seg_start.append(np.full(e - s, pos)); seg_end.append(np.full(e - s, pos + e - s))
                pos += e - s
                n_segs += 1
        n_demos += 1
    if use_image and isinstance(img, np.memmap):
        img.flush()
        if fill_img:
            done.touch()
    if verbose:
        print(f"[data] {n_demos} demos, {n_segs} segments, {n_frames} frames (stage {stage})", flush=True)
    out = dict(qpos=np.concatenate(qpos).astype(np.float32), actions=np.concatenate(act).astype(np.float32),
               state=np.concatenate(state).astype(np.float32), seg_end=np.concatenate(seg_end),
               seg_start=np.concatenate(seg_start), n_demos=n_demos, n_segs=n_segs)
    if stg:
        out["stage"] = np.concatenate(stg).astype(np.int64)
    if use_image:
        out["image"] = img
    return out


def norm_stats(d: dict) -> dict:
    def ms(x):
        return x.mean(0), np.clip(x.std(0), 1e-2, None)
    s = {}
    for k in ("qpos", "actions", "state"):
        s[k + "_mean"], s[k + "_std"] = ms(d[k])
    return {k: v.astype(np.float32) for k, v in s.items()}


class ChunkSampler:
    """Random (frame, chunk) batches straight from in-memory tensors."""

    def __init__(self, d: dict, stats: dict, chunk: int, frames: np.ndarray, device, use_image=True,
                 use_state=False, shift=4, n_stages=0, hist_q=(0, 1), hist_img=(1, 1)):
        """n_stages > 0: also a one-hot of d["stage"]. hist_q = (n, stride): the n past joint
        readings every `stride` steps. hist_img = (frames, stride): the current image plus
        frames-1 past ones every `stride` steps. History never reaches before the episode start."""
        self.chunk, self.device, self.use_image, self.use_state, self.shift = chunk, device, use_image, use_state, shift
        self.n_stages, self.hist_q, self.hist_img = n_stages, hist_q, hist_img
        self.stage = torch.from_numpy(d["stage"]).long() if n_stages else None
        self.seg_start = torch.from_numpy(np.ascontiguousarray(d["seg_start"])).long()
        t = lambda x: torch.from_numpy(np.ascontiguousarray(x))
        self.qpos = t((d["qpos"] - stats["qpos_mean"]) / stats["qpos_std"])
        self.actions = t((d["actions"] - stats["actions_mean"]) / stats["actions_std"])
        self.state = t((d["state"] - stats["state_mean"]) / stats["state_std"])
        self.seg_end = t(d["seg_end"]).long()
        self.image = d["image"] if use_image else None          # numpy (RAM or memmap)
        self.frames = t(frames).long()

    def batch(self, n: int, augment=True):
        idx = self.frames[torch.randint(len(self.frames), (n,))]
        j = idx.unsqueeze(1) + torch.arange(self.chunk).unsqueeze(0)
        end = self.seg_end[idx].unsqueeze(1)
        is_pad = j >= end
        j = torch.minimum(j, end - 1)
        out = {"qpos": self.qpos[idx].to(self.device, non_blocking=True),
               "actions": self.actions[j].to(self.device, non_blocking=True),
               "is_pad": is_pad.to(self.device, non_blocking=True)}
        if self.use_state:
            out["state"] = self.state[idx].to(self.device, non_blocking=True)
        start = self.seg_start[idx]
        if self.n_stages:
            out["stage"] = torch.nn.functional.one_hot(self.stage[idx].clamp(0, self.n_stages - 1),
                                                       self.n_stages).float().to(self.device)
        nq, sq = self.hist_q
        if nq:
            hj = torch.maximum(idx.unsqueeze(1) - sq * torch.arange(1, nq + 1).unsqueeze(0), start.unsqueeze(1))
            out["hist"] = self.qpos[hj].flatten(1).to(self.device, non_blocking=True)
        if self.use_image:
            nf, sf = self.hist_img
            fj = torch.maximum(idx.unsqueeze(1) - sf * torch.arange(nf).unsqueeze(0), start.unsqueeze(1))   # (n, nf)
            ii = fj.flatten().numpy()
            order = np.argsort(ii)                       # sorted reads are kinder to a memmap
            raw = np.empty((len(ii),) + self.image.shape[1:], dtype=np.uint8)
            raw[order] = self.image[ii[order]]
            im = torch.from_numpy(raw).to(self.device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
            if augment and self.shift:
                im = random_shift(im, self.shift)
            out["image"] = im if nf == 1 else im.view(len(idx), nf, *im.shape[1:])
        return out


def random_shift(x: torch.Tensor, pad: int) -> torch.Tensor:
    """DrQ-style random translation by up to `pad` pixels (replicate border)."""
    n, c, h, w = x.shape
    x = torch.nn.functional.pad(x, (pad, pad, pad, pad), mode="replicate")
    ox = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
    oy = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
    rows = (torch.arange(h, device=x.device).unsqueeze(0) + oy.unsqueeze(1))          # (n, h)
    cols = (torch.arange(w, device=x.device).unsqueeze(0) + ox.unsqueeze(1))          # (n, w)
    x = x[torch.arange(n, device=x.device)[:, None, None], :, rows[:, :, None], cols[:, None, :]]
    return x.permute(0, 3, 1, 2)
