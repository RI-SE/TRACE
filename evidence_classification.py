"""Conservative, non-calibrated evidence annotations for TRACE index records.

This layer does not overwrite legacy GoRules labels. It separates measured
observations from hypotheses and maps only supported concepts to ASAM roles.
"""
from __future__ import annotations
import json
from pathlib import Path

MAPPING = json.loads(Path(__file__).with_name('asam_semantic_mapping.json').read_text(encoding='utf-8'))


def classify_track(track: dict) -> dict:
    events = track.get('event_sequence') or []
    rules = track.get('rule_types') or []
    crossing = track.get('trajectory_interaction') or {}
    observed = {str(e.get('event')) for e in events if isinstance(e, dict)}
    output = []

    def add(name, source, evidence, supported, missing=()):
        mapping = MAPPING['concepts'].get(name, MAPPING['fallback'])
        output.append({
            'label': name, 'kind': source,
            'evidence_status': 'observed' if source == 'observation' and supported else
                               'supported_candidate' if supported else 'unverified_hypothesis',
            'evidence': evidence, 'missing_evidence': list(missing),
            'asam_mapping': mapping,
            'calibrated_confidence': None,
        })

    for event in sorted(observed):
        if event == 'proximity':
            add(event, 'observation', {'source': 'pair_distance_episode'}, True)
        elif event == 'lane_change':
            add(event, 'maneuver_candidate', {'source': 'lane_region_transition'}, False,
                ('stable_lane_occupancy', 'lateral_displacement_validation'))
        elif event == 'waiting':
            add(event, 'maneuver_candidate', {'source': 'road_longitudinal_speed'}, False,
                ('world_coordinate_speed',))
        else:
            add(event, 'observation', {'source': 'event_sequence'}, False, ('detector_validation',))

    if crossing.get('path_intersection_observed'):
        add('observed_path_crossing', 'observation', {
            'method': crossing.get('method'), 'crossing_angle_deg': crossing.get('crossing_angle_deg'),
            'closest_arrival_gap_s': crossing.get('closest_arrival_gap_s')}, True)
    if crossing.get('temporal_conflict_candidate'):
        add('temporal_crossing', 'interaction_candidate', {
            'closest_arrival_gap_s': crossing.get('closest_arrival_gap_s')}, True,
            ('vehicle_footprint_clearance', 'conflict_metric_validation'))

    for rule in sorted(set(map(str, rules))):
        missing = []
        evidence = {'source': 'GoRules', 'rule_label': rule}
        if rule in ('yield', 'waiting_for_gap', 'gap_acceptance'):
            if crossing.get('right_of_way', {}).get('status') != 'explicit_map_priority':
                missing.append('explicit_right_of_way')
            missing.append('actor_response_timing')
        elif rule.startswith('near_miss') or rule == 'critical_proximity':
            missing.extend(('minimum_footprint_clearance', 'validated_ttc_or_pet'))
        elif rule in ('cut_in', 'merge', 'overtake'):
            missing.extend(('actor_relative_lane_order', 'time_aligned_lateral_transition'))
        elif rule in ('junction_crossing_interaction', 'cooperative_junction_crossing'):
            if not crossing.get('path_intersection_observed'):
                missing.append('observed_path_crossing')
            if not crossing.get('temporal_conflict_candidate'):
                missing.append('temporally_close_arrival')
        else:
            missing.append('independent_behavioral_validation')
        add(rule, 'rule_hypothesis', evidence, False, missing)

    return {'schema_version': '1.0.0', 'method': 'conservative_evidence_v1',
            'classifications': output, 'calibration': 'not_calibrated',
            'note': 'Legacy rule_types are hypotheses, not ASAM-conformant events.'}
