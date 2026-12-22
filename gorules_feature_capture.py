"""Loss-aware, JSON-safe GoRules input snapshot for index auditing and tuning."""
import math


def _safe(value, depth=0):
    if depth > 7:
        return {'unavailable': 'maximum_nesting'}
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else {'unavailable': str(value)}
    if isinstance(value, (list, tuple)):
        return [_safe(v, depth+1) for v in value]
    if isinstance(value, dict):
        return {str(k): _safe(v, depth+1) for k, v in value.items()}
    if hasattr(value, 'item'):
        try: return _safe(value.item(), depth+1)
        except Exception: pass
    return {'unavailable': 'unsupported_type', 'type': type(value).__name__}


def capture(ctx):
    derived = ctx.get('derived') or {}
    events = ctx.get('events') or []
    return {
        'schema_version': 1,
        'rule_inputs': _safe(derived.get('rule_inputs', {})),
        'interaction_features': _safe(derived.get('interaction_features', {})),
        'signals': _safe(derived.get('signals', {})),
        'behavior': _safe(ctx.get('behavior', {})),
        'event_inputs': [_safe({'type': e.get('type'), 'participants': e.get('participants'),
                               't_start': e.get('t_start'), 't_end': e.get('t_end'),
                               'metrics': e.get('metrics', {}), 'features': e.get('features', {}),
                               'interaction': e.get('interaction', {})}) for e in events if isinstance(e, dict)],
        'available': bool(derived.get('rule_inputs')),
        'note': 'Captured feature groups; engine-internal per-rule evaluation traces are not yet available.'
    }
