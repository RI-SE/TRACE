# training/dataset_pair.py
import os
import numpy as np
from torch.utils.data import Dataset

from training.paths_library import (
    load_cleaned_if_exists,
    build_global_paths_library_cached,
    assign_path_id
)

# -------------------- geometry helpers --------------------
def _curv_s(poly):
    poly = np.asarray(poly, np.float32)
    if len(poly) < 2:
        return np.zeros(len(poly), np.float32)
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    return np.r_[0, np.cumsum(seg)]

def _nearest_point(p, P):
    p = np.asarray(p, np.float32)
    best = (P[0], 0, 0.0, 1e18)
    for i in range(len(P) - 1):
        a, b = P[i], P[i+1]
        ab = b - a
        denom = float(np.dot(ab, ab))
        t = 0.0 if denom < 1e-8 else np.clip(np.dot(p - a, ab) / denom, 0, 1)
        q = a + t * ab
        d = float(np.linalg.norm(p - q))
        if d < best[3]:
            best = (q, i, t, d)
    return best

def _proj_residuals(points, centerline):
    """
    Raw (unnormalized) residuals for one vehicle:
      returns (T,4): [d, d_dot, psi, psi_dot]
    """
    pts = np.asarray(points, np.float32)
    pts = pts[::3]       # from 30Hz → 10Hz
    P = np.asarray(centerline, np.float32)
    if len(pts) < 3:
        return None

    sP = _curv_s(P)
    qs, tans, nors = [], [], []
    for p in pts:
        q, idx, t, _ = _nearest_point(p, P)
        seg = P[idx+1] - P[idx]
        L = np.linalg.norm(seg) + 1e-8
        tan = seg / L
        nor = np.array([-tan[1], tan[0]], np.float32)
        qs.append(q); tans.append(tan); nors.append(nor)

    qs = np.vstack(qs)
    tans = np.vstack(tans)
    nors = np.vstack(nors)

    # lateral deviation
    d = np.sum((pts - qs) * nors, axis=1)

    # heading diff
    vel = np.gradient(pts, axis=0)
    theta_v = np.arctan2(vel[:,1], vel[:,0] + 1e-6)
    theta_c = np.arctan2(tans[:,1], tans[:,0] + 1e-6)
    psi = (theta_v - theta_c + np.pi) % (2*np.pi) - np.pi

    d_dot = np.gradient(d)
    psi_dot = np.gradient(psi)

    return np.stack([d, d_dot, psi, psi_dot], axis=1).astype(np.float32)

# -------------------- normalization helpers --------------------
def _normalize_single(feats_raw, GLOBAL_DDOT, GLOBAL_PSIDOT, lane_half_width_px):
    """
    feats_raw: (T,4) -> normalized (T,4)
    """
    d      = feats_raw[:,0]
    d_dot  = feats_raw[:,1]
    psi    = feats_raw[:,2]
    psi_dot= feats_raw[:,3]

    eps = 1e-6
    d_norm     = d   / (lane_half_width_px + eps)
    psi_norm   = psi / np.pi
    d_dot_norm = d_dot  / GLOBAL_DDOT
    psi_dot_norm = psi_dot / GLOBAL_PSIDOT

    return np.stack([d_norm, d_dot_norm, psi_norm, psi_dot_norm], axis=1).astype(np.float32)

def _pair_b1(feats1_norm, feats2_norm):
    """
    B1 symmetric pair features from already-normalized per-vehicle residuals.
      feats1_norm, feats2_norm: (T,4)
    returns (T,12) = [v1(4), v2(4), pair(4)]
    """
    d1, d1d, p1, p1d = feats1_norm.T
    d2, d2d, p2, p2d = feats2_norm.T

    d_rel   = d2 - d1
    psi_rel = p2 - p1
    dist_n  = np.abs(d_rel)
    dv_n    = d2d - d1d

    pair = np.stack([d_rel, psi_rel, dist_n, dv_n], axis=1).astype(np.float32)
    return np.concatenate([feats1_norm, feats2_norm, pair], axis=1).astype(np.float32)

# -------------------- dataset --------------------
class OpenLabelPairDataset(Dataset):
    """
    Pair residual dataset with GLOBAL normalization (Option B1):
      - cached cleaned JSON & paths
      - per-vehicle projection -> raw residuals
      - GLOBAL normalization (two-pass)
      - B1 symmetric pair features (12 dims)
      - returns: (window(T,12), path1_id, path2_id, scalers)
    """

    def __init__(self,
                 openlabel_paths,
                 window_size=40,
                 stride=5,
                 paths_library_json="cleaned/paths_library.json",
                 lane_half_width_px=40.0):

        self.window_size = window_size
        self.stride = stride
        self.lane_half_width_px = lane_half_width_px
        self.samples = []

        # 1) global path library
        self.paths = build_global_paths_library_cached(
            openlabel_paths,
            out_json=paths_library_json,
            lane_half_width_px=lane_half_width_px
        )
        self.num_paths = len(self.paths)
        if self.num_paths == 0:
            raise RuntimeError("No paths discovered for pair dataset.")

        # ---------- PASS 1: collect global scales ----------
        d_dot_vals = []
        psi_dot_vals = []
        raw_pairs = []   # list of (feats1_raw, feats2_raw, p1, p2)

        for src_path in openlabel_paths:
            base = os.path.basename(src_path)
            _, traj_clean, _ = load_cleaned_if_exists(src_path)

            oids = list(traj_clean.keys())
            for i in range(len(oids)):
                for j in range(i+1, len(oids)):
                    tr1 = traj_clean[oids[i]]
                    tr2 = traj_clean[oids[j]]

                    pts1 = np.array([[x,y] for _,x,y in tr1], np.float32)
                    pts2 = np.array([[x,y] for _,x,y in tr2], np.float32)
                    if len(pts1) < window_size or len(pts2) < window_size:
                        continue

                    p1 = assign_path_id(pts1, self.paths, source_hint=base)
                    p2 = assign_path_id(pts2, self.paths, source_hint=base)
                    if p1 < 0 or p2 < 0:
                        continue

                    c1 = np.asarray(self.paths[p1]["polyline"], np.float32)
                    c2 = np.asarray(self.paths[p2]["polyline"], np.float32)

                    f1_raw = _proj_residuals(pts1, c1)
                    f2_raw = _proj_residuals(pts2, c2)
                    if f1_raw is None or f2_raw is None:
                        continue

                    # collect global scales
                    d_dot_vals.append(np.max(np.abs(f1_raw[:,1])))
                    d_dot_vals.append(np.max(np.abs(f2_raw[:,1])))
                    psi_dot_vals.append(np.max(np.abs(f1_raw[:,3])))
                    psi_dot_vals.append(np.max(np.abs(f2_raw[:,3])))

                    raw_pairs.append((f1_raw, f2_raw, p1, p2))

        if not raw_pairs:
            raise RuntimeError("Pair dataset empty during global normalization pass.")

        GLOBAL_DDOT   = np.percentile(d_dot_vals, 95) + 1e-6
        GLOBAL_PSIDOT = np.percentile(psi_dot_vals, 95) + 1e-6

        # ---------- PASS 2: normalize + window ----------
        for f1_raw, f2_raw, p1, p2 in raw_pairs:
            f1_n = _normalize_single(f1_raw, GLOBAL_DDOT, GLOBAL_PSIDOT, lane_half_width_px)
            f2_n = _normalize_single(f2_raw, GLOBAL_DDOT, GLOBAL_PSIDOT, lane_half_width_px)

            T = min(len(f1_n), len(f2_n))
            if T < window_size:
                continue
            f1_n = f1_n[:T]
            f2_n = f2_n[:T]

            pair_feats = _pair_b1(f1_n, f2_n)  # (T,12)

            for start in range(0, T - window_size, stride):
                win = pair_feats[start:start+window_size]
                scalers = {
                    "lane_half_width_px": lane_half_width_px,
                    "GLOBAL_DDOT": float(GLOBAL_DDOT),
                    "GLOBAL_PSIDOT": float(GLOBAL_PSIDOT),
                    "p1": int(p1), "p2": int(p2)
                }
                self.samples.append((win, p1, p2, scalers))

        print(f"[PAIR DATASET] Total samples: {len(self.samples)}")
        if len(self.samples) == 0:
            raise RuntimeError("Pair dataset empty after normalization.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]