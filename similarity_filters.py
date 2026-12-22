"""Pair-scoped event filters for TRACE similarity search.

Only events co-occurring in one indexed pair track can satisfy ALL.
Do not fabricate an interaction from separate single-vehicle records.
"""
from collections import Counter

ALIASES = {
    'aggressive_lane_change': 'lane_change',
    'unstable_lane_change': 'lane_change',
    'trace_multi_stage_lane_change': 'lane_change',
    'junction_crossing_interaction': 'junction_crossing',
}


def canonical_event(name):
    value = str(name or '').strip().lower()
    return ALIASES.get(value, value)


def event_set(track):
    sequence = track.get('event_sequence') or []
    events = {canonical_event(e.get('event')) for e in sequence
              if isinstance(e, dict) and e.get('event')}
    # Rules are a separate evidence channel; do not relabel rules as observed events.
    events.update('rule:' + canonical_event(r) for r in track.get('rule_types', []) if r)
    events.update('motif:' + canonical_event(m) for m in track.get('temporal_motifs', []) if m)
    return events


def pair_tracks(db):
    return [t for t in (db or {}).get('tracks', []) if t.get('scope') == 'pair'
            and len(t.get('actor_ids', [])) >= 2 and t['actor_ids'][0] != t['actor_ids'][1]]


def pair_event_counts(db):
    counts = Counter()
    for track in pair_tracks(db):
        counts.update(event_set(track))
    return counts


def required_event_match(events, required, mode='any'):
    required = {canonical_event(e) for e in required if canonical_event(e)}
    if not required:
        return True
    events = {canonical_event(e) for e in events}
    return required <= events if mode == 'all' else bool(required & events)


def matching_pair_count(db, required, mode='any'):
    return sum(required_event_match(event_set(track), required, mode) for track in pair_tracks(db))
