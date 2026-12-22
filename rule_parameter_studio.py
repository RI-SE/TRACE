"""GoRules expert review: original detections, candidate pool and draggable thresholds.

Candidate inclusion is a transparent feature-based screening aid, not a full
GoRules rerun. Original detected scenarios are always visible.
"""
import json
import math
import re
from pathlib import Path
from scenario_engine import load_templates

RULE_FEATURES = {
 'cut_in':['lane_change_count','min_distance','min_ttc'],
 'lane_change':['lane_change_count'], 'smooth_lane_change':['lane_change_count'],
 'aggressive_lane_change':['lane_change_count','min_distance'],
 'merge':['lane_change_count','shared_lane_fraction'],
 'yield':['waiting_count','min_distance'], 'waiting_for_gap':['waiting_count'],
 'gap_acceptance':['waiting_count'], 'near_miss_lateral':['min_distance','min_ttc','crossing_arrival_gap_s'],
 'near_miss_longitudinal':['min_distance','min_ttc'],
 'junction_crossing_interaction':['crossing_arrival_gap_s','min_distance'],
 'critical_proximity':['min_distance'], 'close_cooperative_pass':['min_distance'],
 'overtake':['lane_change_count','min_distance'], 'avoidance':['min_distance','min_ttc'],
}
FEATURES = {r:(fs[0], 'max' if fs[0] in ('min_distance','min_ttc','crossing_arrival_gap_s') else 'min') for r,fs in RULE_FEATURES.items()}


def feature_rows(db):
    rows=[]
    for t in db.get('tracks',[]):
        if t.get('scope')!='pair': continue
        events=t.get('event_sequence') or []
        crossing=t.get('trajectory_interaction') or {}
        captured=t.get('gorules_feature_capture') or {}
        inputs=captured.get('rule_inputs') or {}
        signals=captured.get('signals') or {}
        def numeric(*values):
            for v in values:
                if isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v):return float(v)
            return None
        rows.append({
            'id':'|'.join(map(str,t.get('actor_ids',[])))+':'+str(t.get('start_frame'))+'-'+str(t.get('end_frame')),
            'actors':t.get('actor_ids',[]),'start_frame':t.get('start_frame'),'end_frame':t.get('end_frame'),
            'lane_change_count':sum(e.get('event')=='lane_change' for e in events),
            'waiting_count':sum(e.get('event')=='waiting' for e in events),
            'crossing_arrival_gap_s':numeric(crossing.get('closest_arrival_gap_s')),
            'min_distance':numeric(inputs.get('distance_min'),signals.get('min_distance')),
            'min_ttc':numeric(inputs.get('min_ttc')),
            'shared_lane_fraction':numeric(inputs.get('shared_lane_fraction'),t.get('interaction_topology',{}).get('shared_lane_ratio')),
            'legacy_rules':list(t.get('rule_types') or []),
        })
    return rows


def threshold_hits(rows,rule,threshold,feature=None):
    feature=feature or FEATURES[rule][0]
    op='max' if feature in ('min_distance','min_ttc','crossing_arrival_gap_s') else 'min'
    return {r['id'] for r in rows if r.get(feature) is not None and
            (r[feature]<=threshold if op=='max' else r[feature]>=threshold)}


def evaluate(hits,labels,rows):
    positives={k for k,v in labels.items() if v is True}
    negatives={k for k,v in labels.items() if v is False}
    tp=len(hits&positives);fp=len(hits&negatives);fn=len(positives-hits)
    return {'labeled':len(positives|negatives),'precision':tp/(tp+fp) if tp+fp else None,
            'recall':tp/(tp+fn) if tp+fn else None,'tp':tp,'fp':fp,'fn':fn}


def percentile(values,p):
    a=sorted(values)
    if not a:return None
    x=(len(a)-1)*p/100;i=int(x)
    return a[i] if i==len(a)-1 else a[i]*(1-(x-i))+a[i+1]*(x-i)


def related_config(rule,model=None):
    """Relevant editable config keys from the actual GoRules condition expressions."""
    model=model or load_templates();cfg=model.get('config',{})
    terms={'cut_in':['cut','lane','distance','ttc','gap'],
           'yield':['yield','wait','decel','gap','ttc'],
           'near_miss_lateral':['near_miss','lateral','ttc','distance']}
    words=terms.get(rule,[part for part in rule.split('_') if len(part)>2])
    return {k:v for k,v in cfg.items() if isinstance(v,(int,float)) and not isinstance(v,bool)
            and any(w in k for w in words)}


class RuleParameterStudio:
    def __init__(self,db,state=None,map_viewer=None):
        self.rows=feature_rows(db);self.map_viewer=map_viewer
        self.track_lookup={('|'.join(map(str,t.get('actor_ids',[])))+':'+str(t.get('start_frame'))+'-'+str(t.get('end_frame'))):t
                           for t in db.get('tracks',[]) if t.get('scope')=='pair'}
        self.state=state if isinstance(state,dict) else {}
        for key,default in [('labels',{}),('profiles',[]),('thresholds',{})]:self.state.setdefault(key,default)

    def open(self,parent=None):
        from PyQt6.QtCore import Qt
        from PyQt6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QComboBox,QDoubleSpinBox,
                                     QPushButton,QListWidget,QMessageBox,QInputDialog,QFileDialog)
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        dialog=QDialog(parent);dialog.setWindowTitle('GoRules Parameter Studio | Expert review');dialog.resize(1150,820)
        root=QVBoxLayout(dialog)
        bar=QHBoxLayout();root.addLayout(bar)
        bar.addWidget(QLabel('Maneuver / interaction'))
        rule_box=QComboBox();rule_box.addItems(RULE_FEATURES);bar.addWidget(rule_box,2)
        bar.addWidget(QLabel('Measurement'))
        feature_box=QComboBox();bar.addWidget(feature_box,2)
        bar.addWidget(QLabel('Threshold'))
        threshold=QDoubleSpinBox();threshold.setRange(-1e6,1e6);threshold.setDecimals(3);bar.addWidget(threshold)
        config_row=QHBoxLayout();root.addLayout(config_row)
        config_row.addWidget(QLabel('Related GoRules parameters'))
        config_box=QComboBox();config_row.addWidget(config_box,2)
        config_value=QDoubleSpinBox();config_value.setRange(-1e6,1e6);config_value.setDecimals(3);config_row.addWidget(config_value)
        config_note=QLabel('GoRules configuration is shown for reference; threshold screening below is independent.')
        root.addWidget(config_note)
        fig=Figure(figsize=(9,4));canvas=FigureCanvasQTAgg(fig);root.addWidget(canvas,3)
        summary=QLabel();root.addWidget(summary)
        view_row=QHBoxLayout();root.addLayout(view_row)
        view_row.addWidget(QLabel('Review candidates'))
        group_box=QComboBox();group_box.addItems(['Detected by GoRules','Outside GoRules detections','Threshold additions','Threshold removals','All eligible']);view_row.addWidget(group_box)
        candidates=QListWidget();root.addWidget(candidates,2)
        buttons=QHBoxLayout();root.addLayout(buttons)
        replay=QPushButton('Replay selected');yes=QPushButton('Positive');no=QPushButton('Negative')
        unknown=QPushButton('Clear label');save=QPushButton('Save profile');export=QPushButton('Export JSON')
        for b in (replay,yes,no,unknown,save,export):buttons.addWidget(b)
        dragging={'active':False};plot={'line':None,'axes':None}
        def current():
            rule=rule_box.currentText();feature=feature_box.currentText()
            legacy={r['id'] for r in self.rows if rule in r['legacy_rules']}
            hits=threshold_hits(self.rows,rule,threshold.value(),feature)
            eligible={r['id'] for r in self.rows if r.get(feature) is not None}
            return rule,feature,legacy,hits,eligible
        def refresh():
            rule,feature,legacy,hits,eligible=current()
            vals=[r[feature] for r in self.rows if r.get(feature) is not None]
            selected=candidates.currentItem().data(Qt.ItemDataRole.UserRole) if candidates.currentItem() else None
            fig.clear();ax=fig.add_subplot(121);bx=fig.add_subplot(122)
            if vals:
                ax.hist(vals,bins=min(30,max(3,int(len(vals)**.5))))
                grid=sorted(set(vals+[threshold.value()]))
                bx.plot(grid,[len(threshold_hits(self.rows,rule,x,feature)) for x in grid])
            for a in (ax,bx):a.axvline(threshold.value(),color='red',linestyle='--',linewidth=2,picker=8)
            ax.set(xlabel=feature,ylabel='Pair records',title=f'Distribution (n={len(vals)})')
            bx.set(xlabel='Threshold',ylabel='Screened pairs',title='Threshold sensitivity')
            plot['axes']=(ax,bx);fig.tight_layout();canvas.draw_idle()
            scores=evaluate(hits,self.state['labels'].get(rule,{}),self.rows)
            summary.setText(f'Original GoRules: {len(legacy)} | Screened: {len(hits)} | Added: {len(hits-legacy)} | '
                f'Removed: {len(legacy-hits)} | Missing measurement: {len(self.rows)-len(eligible)} | '
                f'Labeled: {scores["labeled"]} | Precision: {scores["precision"] if scores["precision"] is not None else "N/A"} | '
                f'Recall: {scores["recall"] if scores["recall"] is not None else "N/A"}')
            group=group_box.currentText()
            subsets={'Detected by GoRules':legacy,'Outside GoRules detections':eligible-legacy,
                     'Threshold additions':hits-legacy,'Threshold removals':legacy-hits,'All eligible':eligible}
            shown=subsets[group];candidates.clear()
            for r in self.rows:
                if r['id'] not in shown:continue
                label=self.state['labels'].get(rule,{}).get(r['id'])
                tag='Detected' if r['id'] in legacy else 'Outside'
                screen='IN' if r['id'] in hits else 'OUT'
                val=r.get(feature)
                candidates.addItem(f'{tag} | screen {screen} | {"+" if label is True else "-" if label is False else "?"} | {r["id"]} | {feature}={val if val is not None else "missing"}')
                item=candidates.item(candidates.count()-1);item.setData(Qt.ItemDataRole.UserRole,r['id'])
                if r['id']==selected:candidates.setCurrentItem(item)
            self.state['thresholds'][rule+':'+feature]=threshold.value()
        def feature_changed():
            rule=rule_box.currentText();feature=feature_box.currentText()
            if not feature:return
            vals=[r[feature] for r in self.rows if r.get(feature) is not None]
            threshold.blockSignals(True)
            threshold.setValue(self.state['thresholds'].get(rule+':'+feature,percentile(vals,50) or 0))
            threshold.blockSignals(False);refresh()
        def rule_changed():
            rule=rule_box.currentText();feature_box.blockSignals(True);feature_box.clear()
            feature_box.addItems(RULE_FEATURES[rule]);feature_box.blockSignals(False)
            cfg=related_config(rule);config_box.blockSignals(True);config_box.clear();config_box.addItems(cfg);config_box.blockSignals(False)
            sync_config();feature_changed()
        def sync_config():
            cfg=related_config(rule_box.currentText());config_value.blockSignals(True)
            config_value.setValue(float(cfg.get(config_box.currentText(),0)));config_value.blockSignals(False)
        def move_line(event):
            if event.inaxes not in plot.get('axes',()):return
            if event.xdata is None:return
            threshold.setValue(float(event.xdata))
        def press(event):
            if event.inaxes not in plot.get('axes',()) or event.xdata is None:return
            ax=event.inaxes
            tol=0.035*(ax.get_xlim()[1]-ax.get_xlim()[0])
            if abs(event.xdata-threshold.value())<=tol:
                dragging['active']=True
        def motion(event):
            if dragging['active']:move_line(event)
        def release(event):dragging['active']=False
        canvas.mpl_connect('button_press_event',press);canvas.mpl_connect('motion_notify_event',motion)
        canvas.mpl_connect('button_release_event',release)
        def mark(value):
            item=candidates.currentItem()
            if item is None:return
            labels=self.state['labels'].setdefault(rule_box.currentText(),{})
            if value is None:labels.pop(item.data(Qt.ItemDataRole.UserRole),None)
            else:labels[item.data(Qt.ItemDataRole.UserRole)]=value
            refresh()
        def save_profile():
            name,ok=QInputDialog.getText(dialog,'Save profile','Profile name')
            if ok and name.strip():
                rule,feature,legacy,hits,_=current()
                self.state['profiles'].append({'version':len(self.state['profiles'])+1,'name':name.strip(),
                    'rule':rule,'feature':feature,'threshold':threshold.value(),
                    'original_detected':len(legacy),'screened':len(hits),'related_config':{config_box.currentText():config_value.value()}})
        def export_json():
            path,_=QFileDialog.getSaveFileName(dialog,'Export review','rule_parameter_review.json','JSON (*.json)')
            if path:Path(path).write_text(json.dumps({'schema_version':2,'state':self.state,'feature_rows':self.rows},indent=2),encoding='utf-8')
        def open_replay():
            item=candidates.currentItem()
            if item is None or self.map_viewer is None:return
            from candidate_replay import CandidateReplay
            try:CandidateReplay(self.map_viewer,self.track_lookup[item.data(Qt.ItemDataRole.UserRole)]).open(dialog)
            except Exception as exc:QMessageBox.warning(dialog,'Replay unavailable',str(exc))
        rule_box.currentTextChanged.connect(rule_changed);feature_box.currentTextChanged.connect(feature_changed)
        threshold.valueChanged.connect(refresh);group_box.currentTextChanged.connect(refresh)
        config_box.currentTextChanged.connect(sync_config)
        replay.clicked.connect(open_replay);yes.clicked.connect(lambda:mark(True));no.clicked.connect(lambda:mark(False))
        unknown.clicked.connect(lambda:mark(None));save.clicked.connect(save_profile);export.clicked.connect(export_json)
        rule_changed();dialog.exec();return self.state
