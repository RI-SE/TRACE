# preprocess_openlabel.py

from typing import Dict, List, Tuple, Any
import numpy as np
import math
from collections import defaultdict

Row = List[float]  # [cx, cy, w, h, ang, oid]; oid is int but kept as float in list

def _track_len(traj: List[Tuple[int, float, float]]) -> int:
    return len(traj)

def _total_disp(traj: List[Tuple[int, float, float]]) -> float:
    if len(traj) < 2: return 0.0
    pts = np.array([[x, y] for _, x, y in traj], dtype=np.float32)
    dif = np.diff(pts, axis=0)
    return float(np.linalg.norm(pts[-1] - pts[0]))

def _median_speed(traj: List[Tuple[int, float, float]]) -> float:
    if len(traj) < 2: return 0.0
    f = np.array([t for t, _, _ in traj], dtype=np.int32)
    p = np.array([[x, y] for _, x, y in traj], dtype=np.float32)
    df = np.diff(f)
    dp = np.linalg.norm(np.diff(p, axis=0), axis=1)
    spd = dp / np.clip(df, 1, None)
    return float(np.median(spd))

def _median_wh_ang(frames_dict: Dict[int, List[Row]], oid: int) -> Tuple[float, float, float]:
    W, H, A = [], [], []
    for fr, rows in frames_dict.items():
        for cx, cy, w, h, ang, oid_i in rows:
            if int(oid_i) == oid:
                W.append(w); H.append(h); A.append(ang)
    if not W: return 0.0, 0.0, 0.0
    return float(np.median(W)), float(np.median(H)), float(np.median(A))

def _angle_diff(a, b):
    d = (a - b + math.pi) % (2*math.pi) - math.pi
    return abs(d)

def _build_per_frame_index(frames_dict: Dict[int, List[Row]]) -> Dict[int, Dict[int, Row]]:
    idx = {}
    for fr, rows in frames_dict.items():
        idx[fr] = {int(r[-1]): r for r in rows}  # oid->row
    return idx

def _remove_stationary_and_short(traj_map: Dict[int, List[Tuple[int,float,float]]],
                                 min_len=20,
                                 min_total_disp_px=50.0,
                                 min_median_speed_px_per_frame=0.5) -> Tuple[Dict[int, List[Tuple[int,float,float]]], List[int]]:
    keep = {}
    dropped = []
    for oid, traj in traj_map.items():
        if _track_len(traj) < min_len:
            dropped.append(oid); continue
        if _total_disp(traj) < min_total_disp_px:
            dropped.append(oid); continue
        if _median_speed(traj) < min_median_speed_px_per_frame:
            dropped.append(oid); continue
        keep[oid] = traj
    return keep, dropped

def _merge_id_switches(frames_dict: Dict[int, List[Row]],
                       traj_map: Dict[int, List[Tuple[int,float,float]]],
                       max_gap_frames=5, merge_dist_px=50.0,
                       size_tol=0.35, ang_tol_rad=0.7) -> Dict[int, int]:
    """
    Heuristic merge for ID switches:
      - If track B starts within 'max_gap_frames' after A ends,
      - endpoints are within 'merge_dist_px',
      - and w/h/angle roughly match → merge B into A.
    Returns a remap dict: new_oid = remap[old_oid].
    """
    # build meta for each oid
    meta = {}
    for oid, traj in traj_map.items():
        frs = [f for f, _, _ in traj]
        xs  = [x for _, x, _ in traj]
        ys  = [y for _, _, y in traj]
        w_med, h_med, a_med = _median_wh_ang(frames_dict, oid)
        meta[oid] = {
            "f_start": min(frs), "f_end": max(frs),
            "p_start": np.array([xs[0], ys[0]], dtype=np.float32),
            "p_end":   np.array([xs[-1], ys[-1]], dtype=np.float32),
            "w": w_med, "h": h_med, "ang": a_med
        }

    oids = list(traj_map.keys())
    oids.sort(key=lambda k: meta[k]["f_start"])
    parent = {oid: oid for oid in oids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb: parent[rb] = ra

    # try to link A→B
    for i, a in enumerate(oids):
        for b in oids[i+1:]:
            if meta[b]["f_start"] - meta[a]["f_end"] not in range(0, max_gap_frames+1):
                continue
            # distance between A.end and B.start
            d = np.linalg.norm(meta[b]["p_start"] - meta[a]["p_end"])
            if d > merge_dist_px: 
                continue
            # size/angle similarity if available
            w_ok = (meta[a]["w"] == 0 or meta[b]["w"] == 0 or abs(meta[a]["w"]-meta[b]["w"]) <= size_tol*max(meta[a]["w"], meta[b]["w"]))
            h_ok = (meta[a]["h"] == 0 or meta[b]["h"] == 0 or abs(meta[a]["h"]-meta[b]["h"]) <= size_tol*max(meta[a]["h"], meta[b]["h"]))
            a_ok = (_angle_diff(meta[a]["ang"], meta[b]["ang"]) <= ang_tol_rad) if (meta[a]["ang"] and meta[b]["ang"]) else True
            if w_ok and h_ok and a_ok:
                union(a, b)

    # build remap
    remap = {}
    for oid in oids:
        root = find(oid)
        remap[oid] = root
    return remap

def _apply_oid_remap(frames_dict: Dict[int, List[Row]],
                     traj_map: Dict[int, List[Tuple[int,float,float]]],
                     remap: Dict[int,int]):
    if not remap: return frames_dict, traj_map
    # update frames_dict rows
    for fr, rows in frames_dict.items():
        for r in rows:
            r[-1] = float(remap.get(int(r[-1]), int(r[-1])))
    # rebuild traj_map
    new_traj = defaultdict(list)
    for oid, traj in traj_map.items():
        nid = remap.get(oid, oid)
        new_traj[nid].extend(traj)
    # resort per oid & dedupe frames
    for nid in new_traj:
        new_traj[nid] = sorted(set(new_traj[nid]), key=lambda t: t[0])
    return frames_dict, dict(new_traj)

def _dedupe_same_frame(frames_dict: Dict[int, List[Row]],
                       pref_longer_track=True,
                       center_dist_px=30.0):
    """
    If two IDs occupy (almost) the same place in the same frame,
    keep the one that has the longer total track (approx from frames_dict).
    """
    # simple length proxy: count occurrences across frames
    count = defaultdict(int)
    for rows in frames_dict.values():
        for r in rows:
            count[int(r[-1])] += 1

    for fr, rows in list(frames_dict.items()):
        if len(rows) <= 1: 
            continue
        rows_sorted = sorted(rows, key=lambda r: -count[int(r[-1])])  # longer first
        keep = []
        taken = []
        for r in rows_sorted:
            oid = int(r[-1]); cx, cy = r[0], r[1]
            ok = True
            for t in taken:
                if np.hypot(cx - t[0], cy - t[1]) <= center_dist_px:
                    ok = False; break
            if ok:
                keep.append(r)
                taken.append((cx, cy))
        frames_dict[fr] = keep
    return frames_dict

def _clip_spikes_per_track(traj: List[Tuple[int,float,float]],
                           max_speed_px_per_frame=150.0,
                           max_accel_px_per_frame2=100.0) -> List[Tuple[int,float,float]]:
    if len(traj) < 3: return traj
    f = np.array([t for t, _, _ in traj], dtype=np.int32)
    p = np.array([[x, y] for _, x, y in traj], dtype=np.float32)
    df = np.diff(f); df = np.clip(df, 1, None)
    v = np.diff(p, axis=0) / df[:,None]
    a = np.diff(v, axis=0)
    good = np.ones(len(traj), dtype=bool)
    # mark middle points with spikes
    for i in range(1, len(traj)-1):
        spd = np.linalg.norm(v[i-1])
        if spd > max_speed_px_per_frame:
            good[i] = False
    for i in range(2, len(traj)-1):
        acc = np.linalg.norm(a[i-2])
        if acc > max_accel_px_per_frame2:
            good[i] = False
    # keep endpoints to maintain continuity
    good[0] = True; good[-1] = True
    return [traj[i] for i in range(len(traj)) if good[i]]

def _smooth_track(traj: List[Tuple[int,float,float]], win=5) -> List[Tuple[int,float,float]]:
    if len(traj) < 3: return traj
    f = np.array([t for t, _, _ in traj], dtype=np.int32)
    p = np.array([[x, y] for _, x, y in traj], dtype=np.float32)
    k = max(3, min(win, len(traj)//2*2+1))  # odd
    # simple moving average
    pad = k//2
    p_pad = np.pad(p, ((pad,pad),(0,0)), mode='edge')
    kernel = np.ones((k,1), dtype=np.float32) / k
    p_s = np.vstack([
        (p_pad[i:i+k] * kernel).sum(axis=0) for i in range(len(p))
    ])
    return list(zip(f.tolist(), p_s[:,0].tolist(), p_s[:,1].tolist()))

def clean_openlabel(frames_dict: Dict[int, List[Row]],
                    traj_map: Dict[int, List[Tuple[int,float,float]]],
                    *,
                    min_len=20,
                    min_total_disp_px=50.0,
                    min_median_speed_px_per_frame=0.5,
                    max_gap_frames=5,
                    merge_dist_px=50.0,
                    size_tol=0.35,
                    ang_tol_rad=0.7,
                    dup_center_dist_px=30.0,
                    max_speed_px_per_frame=150.0,
                    max_accel_px_per_frame2=100.0,
                    smooth_win=5) -> Tuple[Dict[int, List[Row]], Dict[int, List[Tuple[int,float,float]]]]:
    """
    Full cleaning pipeline:
      1) remove short / stationary
      2) merge id-switches
      3) dedupe per frame
      4) clip spikes + smooth
    """
    # 1) remove short / stationary
    traj_keep, dropped = _remove_stationary_and_short(
        traj_map, min_len=min_len,
        min_total_disp_px=min_total_disp_px,
        min_median_speed_px_per_frame=min_median_speed_px_per_frame
    )

    # drop from frames_dict too
    keep_ids = set(traj_keep.keys())
    frames_dict = {
        fr: [r for r in rows if int(r[-1]) in keep_ids]
        for fr, rows in frames_dict.items()
    }

    # 2) merge id switches
    remap = _merge_id_switches(frames_dict, traj_keep,
                               max_gap_frames=max_gap_frames,
                               merge_dist_px=merge_dist_px,
                               size_tol=size_tol,
                               ang_tol_rad=ang_tol_rad)
    frames_dict, traj_keep = _apply_oid_remap(frames_dict, traj_keep, remap)

    # 3) de-duplicate per frame
    frames_dict = _dedupe_same_frame(frames_dict, center_dist_px=dup_center_dist_px)

    # 4) clip spikes & smooth per track, then reflect back to frames_dict
    final_traj = {}
    for oid, traj in traj_keep.items():
        t1 = _clip_spikes_per_track(traj,
                                    max_speed_px_per_frame=max_speed_px_per_frame,
                                    max_accel_px_per_frame2=max_accel_px_per_frame2)
        t2 = _smooth_track(t1, win=smooth_win)
        if len(t2) >= min_len:
            final_traj[oid] = t2

    # rebuild frames_dict positions for cleaned tracks
    # keep last known w/h/ang for each oid (median over original frames)
    wha_cache = {}
    for oid in final_traj.keys():
        wha_cache[oid] = _median_wh_ang(frames_dict, oid)

    # clear & rebuild
    clean_frames = defaultdict(list)
    for oid, traj in final_traj.items():
        w, h, ang = wha_cache.get(oid, (0.0, 0.0, 0.0))
        for fr, cx, cy in traj:
            clean_frames[int(fr)].append([float(cx), float(cy), float(w), float(h), float(ang), float(oid)])

    # sort frame keys and rows
    clean_frames = {fr: sorted(rows, key=lambda r: int(r[-1])) for fr, rows in clean_frames.items()}

    return clean_frames, final_traj