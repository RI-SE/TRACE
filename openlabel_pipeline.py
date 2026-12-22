"""OpenLABEL candidate mining and multi-actor OpenSCENARIO XML 1.0 export.

Inputs are observed pixel tracks; coordinates must be transformed into the
OpenDRIVE local world frame by a loaded homography before exporting.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from math import atan2, hypot, isfinite
from pathlib import Path
import os
import xml.etree.ElementTree as ET


def _track_points(track, start=None, end=None):
    rows = sorted((int(f), float(x), float(y)) for f, x, y in track
                  if (start is None or int(f) >= start) and (end is None or int(f) <= end))
    return [p for p in rows if all(isfinite(v) for v in p[1:])]


def topology_signature(routes, region_at):
    """Abstract pair relations, independent of region, road and lane IDs.

    region_at(x,y) returns (road_id, lane_id, downstream_merge_key).
    A shared merge key represents the *same downstream topology node* within
    the current map, but only the boolean relationship is stored in signature.
    """
    if len(routes) != 2:
        return ('single',)
    starts = [region_at(*r[0][1:]) for r in routes]
    ends = [region_at(*r[-1][1:]) for r in routes]
    distinct_start = starts[0][:2] != starts[1][:2]
    same_end = ends[0][:2] == ends[1][:2]
    merge = bool(starts[0][2] and starts[0][2] == starts[1][2])
    return ('two_distinct_lanes' if distinct_start else 'shared_start_lane',
            'merge_to_common_lane' if same_end or merge else 'no_common_merge')


def event_sequence_signature(events):
    """Event type and actor role only, never numeric map identifiers."""
    return tuple(str(e.get('event_token') or e.get('event') or '')
                 .split('@')[0] for e in events if isinstance(e, dict))


def similarity(query, candidate):
    """Order-sensitive event similarity plus abstract topology similarity."""
    qa, ca = query.get('events', ()), candidate.get('events', ())
    prev = [0] * (len(ca) + 1)
    for token in qa:
        curr = [0] * (len(ca) + 1)
        for j, other in enumerate(ca):
            curr[j + 1] = prev[j] + 1 if token == other else max(curr[j], prev[j + 1])
        prev = curr
    event_score = 2 * prev[-1] / max(1, len(qa) + len(ca))
    qt, ct = set(query.get('topology', ())), set(candidate.get('topology', ()))
    topology_score = len(qt & ct) / max(1, len(qt | ct))
    return .65 * event_score + .35 * topology_score


def candidate_windows(tracks, window_frames=150, stride_frames=75, min_points=3):
    """Enumerate bounded overlapping windows with actual temporal overlap."""
    if window_frames <= 0 or stride_frames <= 0:
        raise ValueError('Window and stride must be positive')
    out = []
    for a, b in combinations(sorted(tracks, key=str), 2):
        ta, tb = _track_points(tracks[a]), _track_points(tracks[b])
        if len(ta) < min_points or len(tb) < min_points:
            continue
        lo, hi = max(ta[0][0], tb[0][0]), min(ta[-1][0], tb[-1][0])
        if hi - lo < 2:
            continue
        for start in range(lo, hi + 1, stride_frames):
            end = min(hi, start + window_frames - 1)
            if end - start < 2:
                continue
            if sum(start <= f <= end for f, _, _ in ta) < min_points or sum(start <= f <= end for f, _, _ in tb) < min_points:
                continue
            out.append({'actor_ids': [str(a), str(b)], 'start_frame': start, 'end_frame': end})
    return out


def export_actors(path, xodr_path, tracks, pixel_to_world, fps=5.0, start=None, end=None):
    """Export all supplied actors with observed time-stamped world trajectories.

    Each track is a list of (frame, pixel_x, pixel_y). This does not invent
    semantic maneuvers; it replays observed trajectories via FollowTrajectoryAction.
    """
    if not xodr_path or not os.path.isfile(xodr_path):
        raise FileNotFoundError('An existing OpenDRIVE .xodr is required')
    if fps <= 0 or not isfinite(fps):
        raise ValueError('FPS must be finite and positive')
    actors = {}
    for oid, track in tracks.items():
        rows = _track_points(track, start, end)
        world = []
        for f, px, py in rows:
            pt = pixel_to_world(px, py)
            if pt is None or len(pt) < 2 or not all(isfinite(float(v)) for v in pt[:2]):
                raise ValueError(f'Invalid world transformation for actor {oid} frame {f}')
            world.append((f, float(pt[0]), float(pt[1])))
        if len(world) >= 2 and any(hypot(x-world[0][1], y-world[0][2]) > 1e-6 for _, x, y in world[1:]):
            actors[str(oid)] = world
    from xodr_coordinates import localize_tracks
    actors = localize_tracks(actors, xodr_path)
    if not actors:
        raise ValueError('No valid vehicle trajectories in the selected frame interval')
    base = min(rows[0][0] for rows in actors.values())
    duration = max(rows[-1][0] for rows in actors.values()) - base
    root = ET.Element('OpenSCENARIO')
    ET.SubElement(root, 'FileHeader', revMajor='1', revMinor='0', description='TRACE OpenLABEL observed trajectories', author='TRACE')
    rn = ET.SubElement(root, 'RoadNetwork')
    ET.SubElement(rn, 'LogicFile', filepath=os.path.relpath(os.path.abspath(xodr_path), os.path.dirname(os.path.abspath(path))))
    ents = ET.SubElement(root, 'Entities')
    sb = ET.SubElement(root, 'Storyboard')
    init = ET.SubElement(sb, 'Init')
    actions = ET.SubElement(init, 'Actions')
    story = ET.SubElement(sb, 'Story', name='OpenLABELTracks')
    act = ET.SubElement(story, 'Act', name='Replay')
    for i, (oid, rows) in enumerate(sorted(actors.items())):
        name = f'vehicle_{i+1}'
        obj = ET.SubElement(ents, 'ScenarioObject', name=name)
        veh = ET.SubElement(obj, 'Vehicle', name=name, vehicleCategory='car')
        bb = ET.SubElement(veh, 'BoundingBox')
        ET.SubElement(bb, 'Center', x='1.5', y='0', z='0.9')
        ET.SubElement(bb, 'Dimensions', width='2', length='4.5', height='1.5')
        ET.SubElement(veh, 'Performance', maxSpeed='70', maxAcceleration='8', maxDeceleration='10')
        axles = ET.SubElement(veh, 'Axles')
        ET.SubElement(axles, 'FrontAxle', maxSteering='0.5', wheelDiameter='0.65', trackWidth='1.8', positionX='3.1', positionZ='0.33')
        ET.SubElement(axles, 'RearAxle', maxSteering='0', wheelDiameter='0.65', trackWidth='1.8', positionX='0', positionZ='0.33')
        priv = ET.SubElement(actions, 'Private', entityRef=name)
        tp = ET.SubElement(ET.SubElement(priv, 'PrivateAction'), 'TeleportAction')
        pos = ET.SubElement(tp, 'Position')
        headings = []
        for k, (_, x, y) in enumerate(rows):
            nxt = next(((xx, yy) for _, xx, yy in rows[k+1:] if hypot(xx-x, yy-y) > 1e-6), None)
            if nxt is None:
                nxt = (x, y) if k == 0 else (x + (x-rows[k-1][1]), y + (y-rows[k-1][2]))
            headings.append(atan2(nxt[1]-y, nxt[0]-x))
        ET.SubElement(pos, 'WorldPosition', x=str(rows[0][1]), y=str(rows[0][2]), z='0', h=str(headings[0]), p='0', r='0')
        mg = ET.SubElement(act, 'ManeuverGroup', name=f'{name}_group', maximumExecutionCount='1')
        refs = ET.SubElement(mg, 'Actors', selectTriggeringEntities='false')
        ET.SubElement(refs, 'EntityRef', entityRef=name)
        man = ET.SubElement(mg, 'Maneuver', name=f'{name}_maneuver')
        ev = ET.SubElement(man, 'Event', name=f'{name}_follow', priority='overwrite')
        action = ET.SubElement(ev, 'Action', name=f'{name}_trajectory_action')
        follow = ET.SubElement(ET.SubElement(ET.SubElement(action, 'PrivateAction'), 'RoutingAction'), 'FollowTrajectoryAction')
        tr = ET.SubElement(ET.SubElement(follow, 'Trajectory', name=f'{name}_observed', closed='false'), 'Shape')
        poly = ET.SubElement(tr, 'Polyline')
        for k, (frame, x, y) in enumerate(rows):
            vertex = ET.SubElement(poly, 'Vertex', time=str((frame-base)/fps))
            p = ET.SubElement(vertex, 'Position')
            ET.SubElement(p, 'WorldPosition', x=str(x), y=str(y), z='0', h=str(headings[k]), p='0', r='0')
        ET.SubElement(ET.SubElement(follow, 'TimeReference'), 'Timing',
                      domainAbsoluteRelative='relative', scale='1.0', offset='0.0')
        ET.SubElement(follow, 'TrajectoryFollowingMode', followingMode='position')
        _trigger(ev, max(0.0, (rows[0][0]-base)/fps))
    _trigger(act, 0.0)
    _trigger(sb, max(.1, duration/fps + .1), stop=True)
    ET.indent(root, space='  ')
    ET.ElementTree(root).write(path, encoding='utf-8', xml_declaration=True)
    return len(actors)


def _trigger(parent, seconds, stop=False):
    trigger = ET.SubElement(parent, 'StopTrigger' if stop else 'StartTrigger')
    group = ET.SubElement(trigger, 'ConditionGroup')
    condition = ET.SubElement(group, 'Condition', name='simulation_time', delay='0', conditionEdge='none')
    by = ET.SubElement(condition, 'ByValueCondition')
    ET.SubElement(by, 'SimulationTimeCondition', value=str(seconds), rule='greaterThan')
