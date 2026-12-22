"""Replay the actual GoRules expression/decision nodes on captured event contexts.

This is event-window replay, not reconstruction of uncaptured per-frame operands.
Missing inputs produce 'unavailable', never an invented negative result.
"""
from copy import deepcopy
from scenario_engine import load_templates, _build_eval_ns, _compiled_expr, _eval_compiled


def config_options(model=None):
    model = model or load_templates()
    return {k: float(v) for k, v in model.get('config', {}).items()
            if isinstance(v, (float, int)) and not isinstance(v, bool)}


def evaluate_snapshot(snapshot, overrides=None, model=None):
    model = deepcopy(model or load_templates())
    cfg = dict(model.get('config', {}))
    for key, val in (overrides or {}).items():
        if key not in cfg or isinstance(cfg[key], bool) or not isinstance(cfg[key], (float, int)):
            raise ValueError('Unsupported GoRules configuration key: ' + str(key))
        cfg[key] = float(val)
    rows = []
    nodes = model.get('decision', {}).get('nodes', [])
    capture = snapshot.get('gorules_feature_capture') or {}
    if not capture.get('available'):
        return {'status': 'missing_capture', 'events': [], 'config': cfg}
    base = {}
    for group in ('rule_inputs', 'interaction_features', 'signals', 'behavior'):
        base.update({k: v for k, v in (capture.get(group) or {}).items() if not isinstance(v, dict) or 'unavailable' not in v})
    base['config'] = cfg
    for i, event in enumerate(capture.get('event_inputs') or []):
        ctx = {**base, 'event': event,
               'actor': {'id': (event.get('participants') or ['both'])[0], 'lane_shift_count': 0,
                         'path_complexity': 0, 'path_region_count': 0, 'connector_transitions': 0},
               **(event.get('features') or {}), **(event.get('interaction') or {})}
        ns = _build_eval_ns(ctx)
        expressions = []
        for node in nodes:
            if node.get('type') != 'expression': continue
            try:
                value = _eval_compiled(_compiled_expr(node['expr']), ns)
                ns[node['id']] = value
                expressions.append({'id': node['id'], 'value': value, 'status': 'evaluated'})
            except Exception as exc:
                expressions.append({'id': node.get('id'), 'status': 'unavailable', 'reason': type(exc).__name__})
        conditions = []
        for node in nodes:
            if node.get('type') != 'decision': continue
            for j, condition in enumerate(node.get('conditions') or []):
                try:
                    result = bool(_eval_compiled(_compiled_expr(condition['if']), ns))
                    status = 'pass' if result else 'fail'
                except Exception as exc:
                    status = 'unavailable'
                    reason = type(exc).__name__
                outcome = condition.get('then') or {}
                label = (outcome.get('tag') or (outcome.get('interaction') or {}).get('type')
                         or (outcome.get('behavior') or {}).get('type') or node.get('id'))
                record = {'node': node.get('id'), 'condition_index': j, 'expression': condition.get('if'),
                          'label': label, 'status': status}
                if status == 'unavailable': record['reason'] = reason
                conditions.append(record)
        rows.append({'event_index': i, 'type': event.get('type'),
                     't_start': event.get('t_start'), 't_end': event.get('t_end'),
                     'expressions': expressions, 'conditions': conditions})
    return {'status': 'evaluated', 'events': rows, 'config': cfg,
            'limitations': 'Event-window captured inputs; not independently sampled per-frame GoRules states.'}
