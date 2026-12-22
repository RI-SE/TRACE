# training/residual_features.py
import numpy as np
from training.geom_projection import project_point

def traj_to_residuals(points, centerline, S):
    """
    points: Nx2 pixels
    centerline: Mx2
    S: cumulative s of centerline
    returns dict with arrays for s, d, psi, and their deltas
    """
    P = np.asarray(centerline, dtype=np.float32)
    s_list, d_list, th_list = [], [], []

    # Heading of centerline at projection ~ angle of tangent
    for p in points:
        prj = project_point(p, P, S)
        s_list.append(prj["s"])
        d_list.append(prj["d"])
        th_list.append(np.arctan2(prj["tan"][1], prj["tan"][0]))

    s = np.array(s_list, dtype=np.float32)
    d = np.array(d_list, dtype=np.float32)
    # approx vehicle heading from finite diff
    vels = np.gradient(points, axis=0)
    theta_v = np.arctan2(vels[:,1], vels[:,0] + 1e-6)
    psi = (theta_v - np.array(th_list))
    # wrap to [-pi,pi]
    psi = (psi + np.pi) % (2*np.pi) - np.pi

    d_dot = np.gradient(d)
    psi_dot = np.gradient(psi)
    # no speed residual here; add if you have a path speed profile
    feats = np.stack([d, d_dot, psi, psi_dot], axis=1)
    return dict(s=s, feats=feats)

def residuals_to_pixels(s_grid, feats, centerline):
    """
    feats: [d, d_dot, psi, psi_dot]; we only use d here for reconstruction.
    """
    P = np.asarray(centerline, dtype=np.float32)
    # prepare helpers
    S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    # map desired s to q,tan,nor
    out = []
    for s in s_grid:
        # binary search/coarse search
        j = np.searchsorted(S, s) - 1
        j = int(np.clip(j, 0, len(P)-2))
        seg_len = max(1e-6, np.linalg.norm(P[j+1]-P[j]))
        t = float((s - S[j]) / seg_len)
        t = np.clip(t, 0, 1)
        q = P[j] + t*(P[j+1]-P[j])
        tan = (P[j+1]-P[j]) / seg_len
        nor = np.array([-tan[1], tan[0]], dtype=np.float32)
        out.append((q, nor))
    d = feats[:,0]
    pts = [q + d_i*nor for (q,nor), d_i in zip(out, d)]
    return np.array(pts, dtype=np.float32)