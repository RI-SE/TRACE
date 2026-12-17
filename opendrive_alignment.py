"""Read-only OpenDRIVE map matching for TRACE export diagnostics.
Supports line and paramPoly3 plan-view segments; uses sampled driving-lane strips.
Does not modify observed trajectory coordinates.
"""
import math
import xml.etree.ElementTree as ET


def _children(el, name):
    return [x for x in el if x.tag.rsplit('}', 1)[-1] == name]


def _one(el, name):
    return next(iter(_children(el, name)), None) if el is not None else None


class OpenDriveAlignment:
    def __init__(self, path, step=0.5):
        root = ET.parse(path).getroot()
        self.segments = []
        for road in _children(root, 'road'):
            rid = road.get('id')
            sections = _children(_one(road, 'lanes'), 'laneSection')
            geometries = _children(_one(road, 'planView'), 'geometry')
            for geom in geometries:
                length = float(geom.get('length'))
                s0 = float(geom.get('s'))
                x0, y0, h = (float(geom.get(k)) for k in ('x', 'y', 'hdg'))
                curve = _one(geom, 'paramPoly3')
                if curve is None and _one(geom, 'line') is None:
                    continue
                n = max(1, math.ceil(length / step))
                for j in range(n + 1):
                    ds = length * j / n
                    if curve is None:
                        x, y = x0 + ds * math.cos(h), y0 + ds * math.sin(h)
                    else:
                        p = ds / length if curve.get('pRange') == 'normalized' else ds
                        def polynomial(axis):
                            return sum(float(curve.get(k + axis, '0')) * p ** i for i, k in enumerate('abcd'))
                        u, v = polynomial('U'), polynomial('V')
                        x, y = x0 + u * math.cos(h) - v * math.sin(h), y0 + u * math.sin(h) + v * math.cos(h)
                    self.segments.append((rid, s0 + ds, x, y))
        if not self.segments:
            raise ValueError('No supported OpenDRIVE reference geometry')
        # Build line segments with lane widths evaluated at segment s.
        self.lines = []
        roads = {r.get('id'): r for r in _children(root, 'road')}
        for a, b in zip(self.segments, self.segments[1:]):
            if a[0] != b[0] or b[1] <= a[1]:
                continue
            road = roads[a[0]]
            sections = _children(_one(road, 'lanes'), 'laneSection')
            section = max((sec for sec in sections if float(sec.get('s', 0)) <= a[1] + 1e-8),
                          key=lambda sec: float(sec.get('s', 0)), default=None)
            if section is None:
                continue
            lanes = _children(_one(section, 'right'), 'lane')
            widths = []
            for lane in sorted(lanes, key=lambda l: abs(int(l.get('id')))):
                if lane.get('type') != 'driving':
                    continue
                records = _children(lane, 'width')
                w = max((rec for rec in records if float(rec.get('sOffset', 0)) <= a[1] - float(section.get('s', 0)) + 1e-8),
                        key=lambda rec: float(rec.get('sOffset', 0)), default=None)
                if w is None:
                    continue
                delta = a[1] - float(section.get('s', 0)) - float(w.get('sOffset', 0))
                width = sum(float(w.get(k, 0)) * delta ** i for i, k in enumerate('abcd'))
                widths.append((int(lane.get('id')), max(0.0, width)))
            if widths:
                self.lines.append((a, b, widths))

    def match(self, x, y):
        best = None
        for a, b, widths in self.lines:
            dx, dy = b[2] - a[2], b[3] - a[3]
            d2 = dx * dx + dy * dy
            if d2 < 1e-12:
                continue
            u = max(0.0, min(1.0, ((x - a[2]) * dx + (y - a[3]) * dy) / d2))
            px, py = a[2] + u * dx, a[3] + u * dy
            t = (dx * (y - py) - dy * (x - px)) / math.sqrt(d2)
            inner = 0.0
            for lid, width in widths:
                outer = inner - width
                error = max(0.0, t - inner, outer - t)
                candidate = (error, math.hypot(x - px, y - py), a[0], lid,
                             a[1] + u * (b[1] - a[1]), t, width)
                if best is None or (candidate[1], candidate[0]) < (best[1], best[0]):
                    best = candidate
                inner = outer
        if best is None:
            return {'status': 'unmatched'}
        error, distance, road, lane, s, t, width = best
        return {'status': 'inside' if error <= 1e-6 else 'outside', 'road_id': road,
                'lane_id': lane, 's_m': round(s, 4), 't_m': round(t, 4),
                'lane_width_m': round(width, 4), 'outside_m': round(error, 4),
                'reference_distance_m': round(distance, 4)}
