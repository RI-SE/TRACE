# training/paths_library.py
import os, json
import numpy as np
from collections import defaultdict

from training.utils_openlabel import load_openlabel, save_openlabel_cleaned
from training.preprocess_openlabel import clean_openlabel

CLEAN_DIR = "cleaned"


# ----------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------

def _curvilinear_s(pts):
    pts = np.asarray(pts, dtype=np.float32)
    if len(pts) < 2:
        return np.zeros(len(pts), np.float32)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    return np.r_[0.0, np.cumsum(seg)]


def _resample_polyline(pts, N=200):
    pts = np.asarray(pts, np.float32)
    s = _curvilinear_s(pts)
    if s[-1] <= 1e-6:
        return np.repeat(pts[:1], N, axis=0).astype(np.float32)

    si = np.linspace(0.0, s[-1], N, dtype=np.float32)
    xi = np.interp(si, s, pts[:,0])
    yi = np.interp(si, s, pts[:,1])
    return np.stack([xi, yi], axis=1).astype(np.float32)


def _smooth_moving(pts, k=9):
    if len(pts) < k:
        return pts
    pad = k//2
    padpts = np.pad(pts, ((pad,pad),(0,0)), mode="edge")
    ker = np.ones((k,1), np.float32) / k
    return np.vstack([(padpts[i:i+k] * ker).sum(axis=0) for i in range(len(pts))]).astype(np.float32)


def _entry_exit_sector(pts, n_sectors=8):
    if len(pts) < 3:
        return 0, 0

    v0 = pts[1] - pts[0]
    v1 = pts[-1] - pts[-2]

    h0 = (np.arctan2(v0[1], v0[0]) + np.pi) % (2*np.pi)
    h1 = (np.arctan2(v1[1], v1[0]) + np.pi) % (2*np.pi)

    sb = int(h0/(2*np.pi) * n_sectors) % n_sectors
    eb = int(h1/(2*np.pi) * n_sectors) % n_sectors
    return sb, eb


def _nearest_on_poly(p, P):
    p = np.asarray(p, np.float32)
    best = (P[0], 0, 0.0, 1e18)
    for i in range(len(P)-1):
        a, b = P[i], P[i+1]
        ab = b - a
        denom = float(np.dot(ab, ab))
        t = 0.0 if denom < 1e-8 else np.clip(np.dot(p-a, ab)/denom, 0.0, 1.0)
        q = a + t*ab
        d = float(np.linalg.norm(p-q))
        if d < best[3]:
            best = (q, i, t, d)
    return best


# ----------------------------------------------------------------------
# CLEANED FILE LOADER WITH CACHE
# ----------------------------------------------------------------------

def load_cleaned_if_exists(openlabel_path):
    os.makedirs(CLEAN_DIR, exist_ok=True)
    base = os.path.basename(openlabel_path)
    clean_path = os.path.join(CLEAN_DIR, base.replace(".json", "_clean.json"))

    if os.path.exists(clean_path):
        print(f"[CACHE] Using cleaned: {clean_path}")
        frames, traj, fmin, fmax = load_openlabel(clean_path)
        return frames, traj, clean_path

    print(f"[CLEAN] Cleaning {openlabel_path} ...")
    frames, traj, fmin, fmax = load_openlabel(openlabel_path)
    frames_clean, traj_clean = clean_openlabel(frames, traj)

    save_openlabel_cleaned(
        openlabel_path, frames_clean,
        out_suffix="_clean.json",
        out_dir=CLEAN_DIR
    )
    return frames_clean, traj_clean, clean_path


# ----------------------------------------------------------------------
# ** FIXED ** per-file path builder (median centerline + smoothing)
# ----------------------------------------------------------------------

def build_paths_for_openlabel(
        openlabel_path,
        load_openlabel_fn,
        clean_openlabel_fn,
        n_sectors=8,
        N_resample=200,
        lane_half_width_px=40.0,
        cleaning_kwargs=None,
        downsample_factor=None  # <- allow temporal downsampling before path clustering
    ):
    """
    Build per-file paths:
        - cleaned & cached
        - group by (entry,exit)
        - compute *median centerline* per group (NOT longest trajectory)
        - resample & smooth
    """
    if cleaning_kwargs is None:
        cleaning_kwargs = {}

    # 1. load cleaned trajectories (possibly cached)
    frames, traj_map, _ = load_cleaned_if_exists(openlabel_path)

    # 2. group into (sb,eb)
    groups = defaultdict(list)
    for _, traj in traj_map.items():
        pts = np.array([[x,y] for _,x,y in traj], np.float32)

        # optional: temporal downsample to reduce 30Hz noise BEFORE clustering
        if downsample_factor is not None:
            pts = pts[::downsample_factor]

        if len(pts) < 5:
            continue

        key = _entry_exit_sector(pts, n_sectors=n_sectors)
        groups[key].append(pts)

    base = os.path.basename(openlabel_path)
    per_file_paths = []

    # 3. median centerline per group (FIX)
    for (sb, eb), polys in groups.items():
        if not polys:
            continue

        # resample all trajectories → (M,N,2)
        resampled = [_resample_polyline(p, N=N_resample) for p in polys]
        stack = np.stack(resampled, axis=0)

        # compute median centerline
        med = np.median(stack, axis=0).astype(np.float32)

        # smooth median
        rep = _smooth_moving(med, k=9)

        s = _curvilinear_s(rep)
        local_id = f"{sb}_{eb}"

        per_file_paths.append({
            "source": base,
            "local_id": local_id,
            "global_id": f"{base}::{local_id}",
            "polyline": rep.tolist(),
            "s": s.tolist(),
            "lane_half_width_px": float(lane_half_width_px),
        })

    return per_file_paths


# ----------------------------------------------------------------------
# SAVE + LOAD GLOBAL LIBRARY (unchanged)
# ----------------------------------------------------------------------

def build_paths_library_per_file(openlabel_paths,
                                 load_openlabel_fn,
                                 clean_openlabel_fn,
                                 out_json="data/paths_library.json",
                                 **kwargs):
    all_paths = []
    for p in openlabel_paths:
        per_file = build_paths_for_openlabel(
            p, load_openlabel_fn, clean_openlabel_fn, **kwargs
        )
        all_paths.extend(per_file)

    os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"paths": all_paths}, f, indent=2)

    return all_paths


def load_paths_library(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)["paths"]


# ----------------------------------------------------------------------
# ASSIGN PATH ID (unchanged)
# ----------------------------------------------------------------------

def assign_path_id(trajectory_xy, paths, *,
                   source_hint=None,
                   max_dist_px=120.0,
                   min_forward_idx=2.0):
    if len(trajectory_xy) < 3 or not paths:
        return -1

    cand_idx = [i for i,p in enumerate(paths)
                if (source_hint is None or p.get("source")==source_hint)]
    if not cand_idx:
        cand_idx = list(range(len(paths)))

    pts = np.asarray(trajectory_xy, np.float32)
    p0, pN = pts[0], pts[-1]
    scores = []

    for i in cand_idx:
        P = np.asarray(paths[i]["polyline"], np.float32)
        (q0, i0, t0, d0) = _nearest_on_poly(p0, P)
        (qN, iN, tN, dN) = _nearest_on_poly(pN, P)

        prog = (iN + tN) - (i0 + t0)
        if d0 > max_dist_px or dN > max_dist_px or prog < min_forward_idx:
            continue

        score = d0 + dN + 0.1 * np.hypot(*(qN - q0))
        scores.append((score, i))

    if not scores:
        return -1

    scores.sort(key=lambda x: x[0])
    return scores[0][1]



def load_cleaned_if_exists(openlabel_path):
    """
    If cleaned/<filename>_clean.json exists and is fresh -> load it.
    Otherwise clean raw, save cleaned, and return cleaned.

    "Fresh" means: cleaned mtime >= raw mtime.
    """
    os.makedirs(CLEAN_DIR, exist_ok=True)

    base = os.path.basename(openlabel_path)
    clean_path = os.path.join(CLEAN_DIR, base.replace(".json", "_clean.json"))

    def _load(path):
        with open(path, "r", encoding="utf-8") as f:
            # Your existing loader expects full OpenLABEL structure.
            # The cleaned writer preserves that, so this is safe.
            frames, traj, fmin, fmax = load_openlabel(path)
        return frames, traj

    need_rebuild = True
    if os.path.exists(clean_path):
        try:
            src_mtime   = os.path.getmtime(openlabel_path)
            clean_mtime = os.path.getmtime(clean_path)
            # if cleaned is as new or newer than source -> use cache
            if clean_mtime >= src_mtime:
                print(f"[CACHE] Using cleaned: {clean_path}")
                frames, traj = _load(clean_path)
                return frames, traj, clean_path
        except OSError:
            # fall through to rebuild
            pass

    # not cached or stale -> rebuild
    print(f"[CLEAN] Cleaning {openlabel_path} ...")
    frames, traj, *_ = load_openlabel(openlabel_path)
    frames_clean, traj_clean = clean_openlabel(frames, traj)

    # write cleaned file into cache dir
    save_openlabel_cleaned(
        openlabel_path, frames_clean,
        out_suffix="_clean.json",
        out_dir=CLEAN_DIR
    )

    # load from the just-written file to ensure structure
    frames2, traj2 = _load(clean_path)
    return frames2, traj2, clean_path


def build_paths_for_file_cached(openlabel_path,
                                n_sectors=8, N_resample=200,
                                lane_half_width_px=40.0,
                                downsample_factor=None):
    """
    Build per-file representative paths (namespaced by filename) with cache.

    Cache freshness:
      - If cleaned/<file>_paths.json exists and is fresher than the raw JSON,
        and also fresher than the cleaned JSON, we reuse it.
      - Otherwise we rebuild from cleaned trajectories.

    Representative path per (sb, eb) category:
      - RESAMPLE all trajectories in the group to N_resample
      - MEDIAN centerline across all members
      - Smooth the median
    """
    os.makedirs(CLEAN_DIR, exist_ok=True)

    base = os.path.basename(openlabel_path)
    paths_json = os.path.join(CLEAN_DIR, base.replace(".json", "_paths.json"))
    clean_path = os.path.join(CLEAN_DIR, base.replace(".json", "_clean.json"))

    # If cache is present and fresh, use it
    if os.path.exists(paths_json):
        try:
            src_mtime   = os.path.getmtime(openlabel_path)
            paths_mtime = os.path.getmtime(paths_json)
            clean_mtime = os.path.getmtime(clean_path) if os.path.exists(clean_path) else 0.0
            if paths_mtime >= max(src_mtime, clean_mtime):
                print(f"[CACHE] Using paths: {paths_json}")
                with open(paths_json, "r", encoding="utf-8") as f:
                    return json.load(f)
        except OSError:
            # fall through to rebuild
            pass

    # load cleaned (cached or rebuild if needed)
    _, traj_clean, _ = load_cleaned_if_exists(openlabel_path)

    # group by entry/exit category
    groups = defaultdict(list)
    for _, tr in traj_clean.items():
        pts = np.array([[x, y] for _, x, y in tr], dtype=np.float32)
        if downsample_factor is not None and downsample_factor > 1:
            pts = pts[::downsample_factor]
        if len(pts) < 5:
            continue
        key = _entry_exit_sector(pts, n_sectors)
        groups[key].append(pts)

    per_file_paths = []
    for (sb, eb), polys in groups.items():
        if not polys:
            continue

        # RESAMPLE all members then compute MEDIAN
        resampled = [_resample_polyline(p, N=N_resample) for p in polys]
        stack     = np.stack(resampled, axis=0)            # (M,N,2)
        med       = np.median(stack, axis=0).astype(np.float32)
        rep       = _smooth_moving(med, k=9)
        s         = _curvilinear_s(rep)

        local_id = f"{sb}_{eb}"
        per_file_paths.append({
            "source": base,
            "local_id": local_id,
            "global_id": f"{base}::{local_id}",
            "polyline": rep.tolist(),
            "s": s.tolist(),
            "lane_half_width_px": float(lane_half_width_px)
        })

    # write paths cache
    with open(paths_json, "w", encoding="utf-8") as f:
        json.dump(per_file_paths, f, indent=2)
    print(f"[SAVE] Wrote per-file paths: {paths_json}")

    return per_file_paths


def build_global_paths_library_cached(openlabel_paths,
                                      out_json=os.path.join(CLEAN_DIR, "paths_library.json"),
                                      **kwargs):
    """
    Build per-file paths (cached) and merge into a global library (cached).
    Freshness:
      - If the global library exists and is fresher than every per-file
        <file>_paths.json (and the raw/cleaned inputs), reuse it.
      - Otherwise rebuild from per-file caches.
    """
    os.makedirs(CLEAN_DIR, exist_ok=True)

    # Quick reuse if present and *likely* fresh
    if os.path.exists(out_json):
        try:
            lib_mtime = os.path.getmtime(out_json)
            stale = False
            for p in openlabel_paths:
                base = os.path.basename(p)
                paths_json = os.path.join(CLEAN_DIR, base.replace(".json", "_paths.json"))
                clean_json = os.path.join(CLEAN_DIR, base.replace(".json", "_clean.json"))
                # If any per-file cache is newer than lib => lib is stale
                for candidate in (p, clean_json, paths_json):
                    if os.path.exists(candidate) and os.path.getmtime(candidate) > lib_mtime:
                        stale = True
                        break
                if stale:
                    break
            if not stale:
                print(f"[CACHE] Loading global paths library: {out_json}")
                with open(out_json, "r", encoding="utf-8") as f:
                    return json.load(f)["paths"]
        except OSError:
            pass  # fall through to rebuild

    # (Re)build per-file caches and merge
    all_paths = []
    for p in openlabel_paths:
        pf = build_paths_for_file_cached(p, **kwargs)
        all_paths.extend(pf)

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"paths": all_paths}, f, indent=2)
    print(f"[SAVE] Wrote global paths library: {out_json}")

    return all_paths