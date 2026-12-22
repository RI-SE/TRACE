# training/geom_projection.py
import numpy as np

def cumulative_s(poly):
    poly = np.asarray(poly, dtype=np.float32)
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))]

def nearest_point_on_poly(point, poly):
    """
    Discrete nearest with segment projection.
    Returns (closest_xy, seg_idx, t in [0,1], distance)
    """
    P = np.asarray(poly, dtype=np.float32)
    p = np.asarray(point, dtype=np.float32)
    best_d = 1e18; best = (P[0], 0, 0.0, best_d)
    for i in range(len(P)-1):
        a, b = P[i], P[i+1]
        ab = b - a
        t = 0.0 if (ab==0).all() else np.clip(np.dot(p-a, ab)/np.dot(ab, ab), 0, 1)
        q = a + t*ab
        d = np.linalg.norm(p-q)
        if d < best_d:
            best_d = d; best = (q, i, t, d)
    return best  # (q, i, t, d)

def tangent_normal(P, i, t):
    a, b = P[i], P[i+1]
    tan = b - a
    if np.allclose(tan, 0): tan = np.array([1.0,0.0], dtype=np.float32)
    tan = tan / (np.linalg.norm(tan)+1e-8)
    nor = np.array([-tan[1], tan[0]], dtype=np.float32)
    return tan, nor

def s_at(P, S, i, t):
    # cumulative s at segment i plus local t
    seg_len = np.linalg.norm(P[i+1]-P[i])
    return S[i] + t*seg_len

def project_point(point, P, S):
    q, i, t, d = nearest_point_on_poly(point, P)
    tan, nor = tangent_normal(P, i, t)
    s = s_at(P, S, i, t)
    # signed lateral deviation
    v = np.asarray(point) - q
    d_signed = float(np.dot(v, nor))
    return dict(q=q, i=i, t=t, s=s, tan=tan, nor=nor, d=d_signed, dist=float(d))