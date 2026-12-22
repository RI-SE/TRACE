# training/dataset_single.py

import os
import numpy as np
from torch.utils.data import Dataset

from training.utils_openlabel import load_openlabel, save_openlabel_cleaned
from training.preprocess_openlabel import clean_openlabel
from training.paths_library import (
    load_cleaned_if_exists,
    build_paths_for_file_cached,
    build_global_paths_library_cached,
    assign_path_id
)


# ======================================================================
# Geometry helpers (unchanged)
# ======================================================================

def _curvilinear_s(pts):
    pts = np.asarray(pts, np.float32)
    if len(pts) < 2:
        return np.zeros(len(pts), np.float32)
    diff = np.diff(pts, axis=0)
    seg = np.linalg.norm(diff, axis=1)
    return np.r_[0.0, np.cumsum(seg)]


def _nearest(point, poly):
    p = np.asarray(point, np.float32)
    best = (poly[0], 0, 0.0, 1e18)
    for i in range(len(poly) - 1):
        a, b = poly[i], poly[i+1]
        ab = b - a
        denom = float(np.dot(ab, ab))
        t = 0.0 if denom < 1e-8 else np.clip(np.dot(p - a, ab) / denom, 0, 1)
        q = a + t*ab
        d = float(np.linalg.norm(p - q))
        if d < best[3]:
            best = (q, i, t, d)
    return best


# ======================================================================
# Raw (non‑normalized) residual computation (unchanged)
# ======================================================================

def _project_residuals(points, centerline):
    pts = np.asarray(points, np.float32)
    pts = pts[::3]       # from 30Hz → 10Hz
    P = np.asarray(centerline, np.float32)
    if len(pts) < 3:
        return None

    sP = _curvilinear_s(P)
    qs, tans, nors, svals = [], [], [], []

    for p in pts:
        q, idx, t, dist = _nearest(p, P)
        seg = P[idx+1] - P[idx]
        L = np.linalg.norm(seg) + 1e-8
        tan = seg / L
        nor = np.array([-tan[1], tan[0]], np.float32)
        s = sP[idx] + t*L
        qs.append(q), tans.append(tan), nors.append(nor), svals.append(s)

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


# ======================================================================
# GLOBAL NORMALIZATION PATCH (NEW)
# ======================================================================

def _normalize_residuals_global(feats_raw, GLOBAL_DDOT, GLOBAL_PSIDOT, lane_half_width_px):
    """
    Normalize using dataset-global scale factors.
    feats_raw: (T,4) = [d, d_dot, psi, psi_dot]
    """
    d = feats_raw[:,0]
    d_dot = feats_raw[:,1]
    psi = feats_raw[:,2]
    psi_dot = feats_raw[:,3]

    eps = 1e-6

    d_norm = d / (lane_half_width_px + eps)
    psi_norm = psi / np.pi

    d_dot_norm = d_dot / GLOBAL_DDOT
    psi_dot_norm = psi_dot / GLOBAL_PSIDOT

    d_norm      = np.clip(d_norm,      -1.25,  1.25)   # ~ ±1.25 lane half-widths
    psi_norm    = np.clip(psi_norm,    -0.50,  0.50)   # ~ ±90°/π → ±0.5
    d_dot_norm  = np.clip(d_dot_norm,  -1.00,  1.00)   # normalized by GLOBAL_DDOT
    psi_dot_norm= np.clip(psi_dot_norm,-1.00,  1.00)   # normalized by GLOBAL_PSIDOT

    feats_norm = np.stack(
        [d_norm, d_dot_norm, psi_norm, psi_dot_norm],
        axis=1
    ).astype(np.float32)

    scalers = {
        "lane_half_width_px": lane_half_width_px,
        "GLOBAL_DDOT": float(GLOBAL_DDOT),
        "GLOBAL_PSIDOT": float(GLOBAL_PSIDOT),
    }

    return feats_norm, scalers


# ======================================================================
# DATASET (PATCHED)
# ======================================================================

class OpenLabelSingleDataset(Dataset):

    def __init__(
        self,
        openlabel_paths,
        window_size=40,
        stride=5,
        paths_library_json="cleaned/paths_library.json",
        lane_half_width_px=40.0
    ):
        self.samples = []
        self.window_size = window_size
        self.stride = stride
        self.lane_half_width_px = lane_half_width_px

        # ------------------------------------------------------------
        # 1) Build global paths library (cached)
        # ------------------------------------------------------------
        self.paths = build_global_paths_library_cached(
            openlabel_paths,
            out_json=paths_library_json,
            lane_half_width_px=lane_half_width_px
        )
        self.num_paths = len(self.paths)
        if self.num_paths == 0:
            raise RuntimeError("No paths discovered.")

        # ------------------------------------------------------------
        # 2) PASS 1 — collect global d_dot and psi_dot maxima
        # ------------------------------------------------------------
        d_dot_vals = []
        psi_dot_vals = []

        # Store raw residuals temporarily for second pass
        raw_data = []   # (feats_raw, path_idx)

        for src_path in openlabel_paths:
            base = os.path.basename(src_path)
            frames_clean, traj_clean, cleaned_json = load_cleaned_if_exists(src_path)

            for oid, tr in traj_clean.items():
                pts = np.array([[x,y] for _,x,y in tr], np.float32)
                if len(pts) < self.window_size:
                    continue

                path_idx = assign_path_id(pts, self.paths, source_hint=base)
                if path_idx < 0:
                    continue

                center = np.asarray(self.paths[path_idx]["polyline"], np.float32)

                feats_raw = _project_residuals(pts, center)
                if feats_raw is None or len(feats_raw) < self.window_size:
                    continue

                # collect global stats
                d_dot_vals.append(np.max(np.abs(feats_raw[:,1])))
                psi_dot_vals.append(np.max(np.abs(feats_raw[:,3])))

                raw_data.append((feats_raw, path_idx))

        if len(raw_data) == 0:
            raise RuntimeError("Dataset empty during global normalization pass.")

        # GLOBAL NORMALIZATION CONSTANTS (95th percentile robust)
        GLOBAL_DDOT = np.percentile(d_dot_vals, 95) + 1e-6
        GLOBAL_PSIDOT = np.percentile(psi_dot_vals, 95) + 1e-6

        # ------------------------------------------------------------
        # 3) PASS 2 — normalize with global constants + window
        # ------------------------------------------------------------
        for feats_raw, path_idx in raw_data:
            feats_norm, scalers = _normalize_residuals_global(
                feats_raw,
                GLOBAL_DDOT,
                GLOBAL_PSIDOT,
                self.lane_half_width_px
            )

            T = len(feats_norm)
            for start in range(0, T - self.window_size, self.stride):
                win = feats_norm[start:start+self.window_size]
                self.samples.append((win, path_idx, scalers))

        print(f"[DATASET] Total samples: {len(self.samples)}")
        if len(self.samples) == 0:
            raise RuntimeError("Dataset empty after normalization.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]