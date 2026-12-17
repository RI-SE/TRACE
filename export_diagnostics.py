"""Reproducible pre-export OpenLABEL diagnostics, saved alongside XOSC."""
import json
from datetime import datetime, timezone
from pathlib import Path
from openlabel_pipeline import _track_points


def write_export_context(xosc_path, *, xodr_path, tracks, pixel_to_world, fps,
                         start=None, end=None, candidate=None, signature=None,
                         engine_context=None, source_path=None):
    output = Path(xosc_path).with_suffix('.context.json')
    data = {
        'format': 'TRACE OpenLABEL export context v1',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'xosc_path': str(Path(xosc_path).resolve()),
        'xodr_path': str(Path(xodr_path).resolve()),
        'xodr_exists': Path(xodr_path).is_file(),
        'source_openlabel_path': str(source_path) if source_path else None,
        'fps': fps, 'start_frame': start, 'end_frame': end,
        'selected_candidate': candidate,
        'semantic_signature': signature,
        'engine_context': engine_context,
        'actors': {},
    }
    from opendrive_alignment import OpenDriveAlignment
    matcher = OpenDriveAlignment(xodr_path)
    data['alignment_summary'] = {}
    for oid, track in tracks.items():
        rows = _track_points(track, start, end)
        transformed = []
        for frame, x, y in rows:
            world = pixel_to_world(x, y)
            alignment = matcher.match(float(world[0]), float(world[1]))
            transformed.append({'frame': frame, 'opendrive_match': alignment, 'pixel_xy': [x, y],
                                'world_xy': [float(world[0]), float(world[1])]})
        data['actors'][str(oid)] = transformed
        outside = [p['opendrive_match']['outside_m'] for p in transformed if p['opendrive_match'].get('status') == 'outside']
        data['alignment_summary'][str(oid)] = {'points': len(transformed), 'outside_points': len(outside), 'max_outside_m': max(outside, default=0.0), 'first_match': transformed[0]['opendrive_match'] if transformed else None}
    def safe(obj):
        if hasattr(obj, 'tolist'):
            return obj.tolist()
        if isinstance(obj, Path):
            return str(obj)
        if isinstance(obj, set):
            return sorted(obj, key=str)
        if hasattr(obj, 'item'):
            return obj.item()
        return str(obj)
    with output.open('w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=safe)
    return output
