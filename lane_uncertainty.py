"""Probabilistic lane occupancy from OpenLABEL rotated boxes and lane polygons.

Probabilities are geometric occupancy estimates, not calibrated detection confidence.
Direction is intentionally NOT a hard exclusion: wrong-way driving and noisy
boxes must remain representable. Polygons and boxes share the same coordinates.
"""
import math


def _inside(x, y, polygon):
    hit = False
    for i, (ax, ay) in enumerate(polygon):
        bx, by = polygon[i - 1]
        if (ay > y) != (by > y) and x < (bx - ax) * (y - ay) / (by - ay) + ax:
            hit = not hit
    return hit


def lane_occupancy(rbbox, lane_polygons, adjacent=None, samples=11, direction_penalty=0.0,
                   opposite_direction_lanes=()):
    """Return normalized lane probabilities and unassigned footprint fraction.

    rbbox: [cx,cy,width,height,rotation_radians] (OpenLABEL convention).
    lane_polygons: {lane_id: [(x,y),...]}; adjacent: {lane_id: [lane_id,...]}.
    A soft direction penalty is optional and never removes a candidate lane.
    """
    if len(rbbox) < 5 or samples < 3:
        raise ValueError('Expected rotated box [cx,cy,w,h,angle] and samples >= 3')
    cx, cy, w, h, theta = map(float, rbbox[:5])
    if not all(map(math.isfinite, (cx, cy, w, h, theta))) or w <= 0 or h <= 0:
        raise ValueError('Invalid rotated box')
    adjacent = adjacent or {}
    ct, st = math.cos(theta), math.sin(theta)
    counts = {str(k): 0.0 for k in lane_polygons}
    unassigned = 0
    for i in range(samples):
        u = (i + .5) / samples - .5
        for j in range(samples):
            v = (j + .5) / samples - .5
            x, y = cx + ct * u*w - st * v*h, cy + st * u*w + ct * v*h
            matched = [str(k) for k, poly in lane_polygons.items()
                       if len(poly) >= 3 and _inside(x, y, poly)]
            if matched:
                for key in matched:
                    counts[key] += 1 / len(matched)
            else:
                unassigned += 1
    # Preserve geometric mass before conditional normalization.
    n = samples * samples
    raw = {k: val / n for k, val in counts.items()}
    # Small adjacency prior helps retain plausible neighboring lanes, but cannot
    # create a lane with zero geometric evidence.
    weights = dict(raw)
    for lane, neighbors in adjacent.items():
        lane = str(lane)
        if lane in raw:
            weights[lane] += .05 * sum(raw.get(str(nb), 0) for nb in neighbors)
    penalty = max(0., min(1., float(direction_penalty)))
    opposite = {str(x) for x in opposite_direction_lanes}
    for lane in opposite:
        if lane in weights:
            weights[lane] *= 1. - .5 * penalty
    total = sum(weights.values())
    conditional = {k: v / total for k, v in weights.items() if v > 0} if total else {}
    entropy = -sum(p * math.log(p) for p in conditional.values()) if conditional else 0.
    return {'lane_probabilities': conditional, 'footprint_fraction': raw,
            'unassigned_fraction': unassigned / n, 'entropy_nats': entropy,
            'method': 'rotated_box_grid_overlap_v1', 'samples': n,
            'calibrated': False}
