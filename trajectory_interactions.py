"""Conservative, map-agnostic interaction evidence for OpenDRIVE-matched trajectories.

Trajectory intersections are OBSERVED path crossings, not inferred intentions or
right-of-way violations. Coordinates must be common world coordinates in metres.
"""
import math


def _xy(sample):
    w = sample.get('world') or {}
    try:
        x, y = float(w['x']), float(w['y'])
        if math.isfinite(x) and math.isfinite(y):
            return x, y
    except (KeyError, TypeError, ValueError):
        pass
    return None


def _segments(timeline):
    pts = [(int(k), _xy(v)) for k, v in timeline.items() if isinstance(v, dict)]
    pts = sorted((k, xy) for k, xy in pts if xy is not None)
    return [(a, b, pa, pb) for (a, pa), (b, pb) in zip(pts, pts[1:])
            if 0 < b - a <= 5 and pa != pb]


def _cross(a, b):
    return a[0]*b[1] - a[1]*b[0]


def _intersection(a, b, c, d):
    r = (b[0]-a[0], b[1]-a[1]); s = (d[0]-c[0], d[1]-c[1])
    denom = _cross(r, s)
    if abs(denom) < 1e-9:
        return None
    delta = (c[0]-a[0], c[1]-a[1])
    u = _cross(delta, s)/denom; v = _cross(delta, r)/denom
    if not (0 <= u <= 1 and 0 <= v <= 1):
        return None
    cos_angle = abs((r[0]*s[0]+r[1]*s[1]) /
                    (math.hypot(*r)*math.hypot(*s)))
    return u, v, (a[0]+u*r[0], a[1]+u*r[1]), max(-1., min(1., cos_angle))


def analyze_pair(timeline_a, timeline_b, fps=30., max_arrival_gap_s=2.,
                 min_crossing_angle_deg=15.):
    """Intersect observed movement segments, checking arrival-time agreement.

    O(n*m) with bounding-box rejection. Returns explicit unverified states
    when there is no measured crossing or insufficient data.
    """
    aa, bb = _segments(timeline_a), _segments(timeline_b)
    result = {'method':'observed_world_trajectory_intersection_v1',
              'path_intersection_observed':False, 'temporal_conflict_candidate':False,
              'path_conflict_verified':False, 'right_of_way_verified':False,
              'conflict_count':0, 'closest_arrival_gap_s':None,
              'conflict_point_world':None, 'crossing_angle_deg':None,
              'arrival_frame_A':None, 'arrival_frame_B':None,
              'evidence_level':'insufficient_trajectory' if not aa or not bb else 'no_observed_intersection'}
    if not aa or not bb:
        return result
    fps = max(1e-6, float(fps))
    best = None; count = 0
    for fa, ga, pa, qa in aa:
        ax0, ax1 = sorted((pa[0], qa[0])); ay0, ay1 = sorted((pa[1], qa[1]))
        for fb, gb, pb, qb in bb:
            if max(pa[0], qa[0]) < min(pb[0], qb[0]) or max(pb[0], qb[0]) < ax0:
                continue
            if max(pa[1], qa[1]) < min(pb[1], qb[1]) or max(pb[1], qb[1]) < ay0:
                continue
            hit = _intersection(pa, qa, pb, qb)
            if hit is None:
                continue
            u, v, point, cosine = hit
            angle = math.degrees(math.acos(cosine))
            if angle < min_crossing_angle_deg:
                continue  # collinear following/overlap is not a crossing
            count += 1
            gap = abs((fa + u*(ga-fa))-(fb + v*(gb-fb)))/fps
            if best is None or gap < best[0]:
                best = (gap, point, angle, fa + u*(ga-fa), fb + v*(gb-fb))
    if best:
        gap, point, angle, arrival_a, arrival_b = best
        result.update(path_intersection_observed=True,
                      temporal_conflict_candidate=gap <= max_arrival_gap_s,
                      conflict_count=count, closest_arrival_gap_s=round(gap, 4),
                      conflict_point_world=[round(v, 4) for v in point],
                      crossing_angle_deg=round(angle, 2),
                      arrival_frame_A=round(arrival_a, 2),
                      arrival_frame_B=round(arrival_b, 2),
                      evidence_level=('temporally_close_observed_crossing'
                                      if gap <= max_arrival_gap_s else 'spatial_only_crossing'))
    return result


def temporal_motifs(events, rule_types, interaction):
    """Build interpretable motifs without asserting causation or traffic priority."""
    names = [str(e.get('event','')).lower() for e in events if isinstance(e,dict)]
    rules = {str(r).lower() for r in rule_types}
    motifs = []
    if 'lane_change' in names and 'proximity' in names:
        motifs.append('LANE_CHANGE_AND_PROXIMITY')
    if 'waiting' in names and 'proximity' in names:
        motifs.append('WAITING_AND_PROXIMITY')
    # Timing is represented by normalized event positions, not by assuming
    # all events in one indexed window occurred together.
    for first, second, label in (
        ('lane_change', 'proximity', 'LANE_CHANGE_NEAR_PROXIMITY'),
        ('waiting', 'proximity', 'WAITING_NEAR_PROXIMITY')):
        a = [e for e in events if isinstance(e, dict) and e.get('event') == first]
        b = [e for e in events if isinstance(e, dict) and e.get('event') == second]
        if any(abs(float(x.get('start_ratio', 0)) - float(y.get('start_ratio', 0))) <= .2
               for x in a for y in b):
            motifs.append(label)
    if interaction.get('path_intersection_observed'):
        motifs.append('OBSERVED_PATH_CROSSING')
    if interaction.get('temporal_conflict_candidate'):
        motifs.append('TEMPORALLY_CLOSE_PATH_CROSSING')
    if 'yield' in rules:
        motifs.append('RULE_CLASSIFIED_YIELD')
    if 'junction_crossing_interaction' in rules:
        motifs.append('RULE_CLASSIFIED_JUNCTION_INTERACTION')
    return motifs


def right_of_way_evidence(timeline_a, timeline_b, meta, crossing):
    """Interpret only explicit map priority/yield tags near a measured crossing.

    OpenDRIVE junction connectivity alone does not determine right-of-way.
    This does NOT establish a traffic violation or infer driver intention.
    """
    result = {'status': 'not_established', 'priority_actor': None,
              'yielding_actor': None, 'violation_inferred': False,
              'source': None}
    if not crossing.get('path_intersection_observed'):
        return result

    def explicit_role(timeline, arrival):
        if arrival is None:
            return None, None
        samples = []
        for frame, sample in timeline.items():
            try:
                samples.append((abs(float(frame)-float(arrival)), sample.get('region_id')))
            except (TypeError, ValueError, AttributeError):
                continue
        if not samples:
            return None, None
        lane = min(samples, key=lambda x: x[0])[1]
        info = (meta or {}).get(str(lane), {}) or {}
        # Conservative explicit-tag vocabulary. Never infer from direction or
        # predecessor/successor count.
        values = [str(info.get(key, '')).strip().lower() for key in
                  ('right_of_way', 'priority', 'yield', 'traffic_sign')]
        if any(v in ('yield', 'give_way', 'give way', 'stop', 'yield_sign', 'true')
               for v in values[2:]) or values[0] in ('yield', 'give_way', 'stop'):
            return 'yield', str(lane)
        if values[0] in ('priority', 'right_of_way', 'has_priority') or values[1] in ('priority', 'high', 'major'):
            return 'priority', str(lane)
        return None, str(lane)

    a, lane_a = explicit_role(timeline_a, crossing.get('arrival_frame_A'))
    b, lane_b = explicit_role(timeline_b, crossing.get('arrival_frame_B'))
    if a == 'yield' and b == 'priority':
        result.update(status='explicit_map_priority', priority_actor='B',
                      yielding_actor='A', source={'A':lane_a, 'B':lane_b})
    elif b == 'yield' and a == 'priority':
        result.update(status='explicit_map_priority', priority_actor='A',
                      yielding_actor='B', source={'A':lane_a, 'B':lane_b})
    return result
