"""Convert georeferenced OpenLABEL world coordinates to OpenDRIVE local XY."""
import math
import xml.etree.ElementTree as ET


def xodr_frame(path):
    root = ET.parse(path).getroot()
    header = next((e for e in root if e.tag.split('}')[-1] == 'header'), None)
    if header is None:
        raise ValueError('OpenDRIVE header missing')
    offset = next((e for e in header if e.tag.split('}')[-1] == 'offset'), None)
    vals = {key: float(offset.get(key, '0')) if offset is not None else 0.0
            for key in ('x', 'y', 'hdg')}
    bounds = tuple(float(header.get(k)) for k in ('west', 'east', 'south', 'north') if header.get(k) is not None)
    return vals, bounds


def localize_tracks(actors, xodr_path):
    frame, bounds = xodr_frame(xodr_path)
    ox, oy, angle = frame['x'], frame['y'], frame['hdg']
    c, s = math.cos(angle), math.sin(angle)
    all_points = [p for rows in actors.values() for _, *p in rows]
    if not all_points:
        return actors
    def convert(x, y):
        dx, dy = x - ox, y - oy
        return (c*dx + s*dy, -s*dx + c*dy)
    converted = [convert(*p) for p in all_points]
    if len(bounds) == 4:
        west, east, south, north = bounds
        pad = max(25.0, 0.25 * max(east-west, north-south))
        def fraction(points):
            return sum(west-pad <= x <= east+pad and south-pad <= y <= north+pad for x,y in points) / len(points)
        raw_score, local_score = fraction(all_points), fraction(converted)
        if raw_score > 0.8 and local_score < 0.2:
            return actors  # input already in OpenDRIVE coordinates
        if local_score < 0.5:
            raise ValueError('Trajectory coordinates do not align with OpenDRIVE map bounds; check homography and XODR offset.')
    return {oid: [(f, *convert(x,y)) for f,x,y in rows] for oid,rows in actors.items()}
