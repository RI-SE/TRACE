"""Identity-aware retrieval for OpenLABEL queries, independent of semantic filters."""

def overlap(a, b, c, d):
    return max(0, min(b, d) - max(a, c) + 1)


def select_source_matches(tracks, actor_ids, start, end):
    ids = frozenset(str(x) for x in actor_ids)
    if len(ids) != 2 or start is None or end is None or start > end:
        return []
    found = []
    for t in tracks:
        if t.get('scope') != 'pair' or frozenset(str(x) for x in t.get('actor_ids', ())) != ids:
            continue
        try:
            a = int(t.get('start_frame', t.get('first_frame')))
            b = int(t.get('end_frame', t.get('last_frame')))
        except (ValueError, TypeError):
            continue
        n = overlap(a, b, start, end)
        if n:
            exact_window = a == start and b == end
            coverage = n / max(1, end-start+1)
            found.append((t, exact_window, coverage, n))
    return sorted(found, key=lambda x: (-int(x[1]), -x[2], -x[3], abs((int(x[0].get('start_frame', x[0].get('first_frame'))) + int(x[0].get('end_frame', x[0].get('last_frame'))))-(start+end))))


def prepend_source_matches(results, tracks, actor_ids, start, end, max_results):
    matches = select_source_matches(tracks, actor_ids, start, end)
    seen = set()
    out = []
    for track, exact, coverage, frames in matches:
        key = id(track)
        existing = next((r for r in results if r.get('track') is track), None)
        row = dict(existing) if existing else {'components': {}, 'actor_mapping': 'source identity', 'evidence': {'candidate_level': 'indexed source'}}
        row.update(track=track, exact_source=True, exact_window=exact, source_coverage=coverage,
                   source_overlap_frames=frames, score=1.0 if exact else max(0.0, min(0.999, coverage)),
                   scope='pair')
        out.append(row)
        seen.add(key)
    for row in results:
        if id(row['track']) not in seen:
            out.append(row)
            seen.add(id(row['track']))
    return out[:max_results], len(matches)
