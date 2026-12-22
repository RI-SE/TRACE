"""Frame-accurate map replay of indexed actor trajectories.

Uses the existing LaneMapViewer scene, including the loaded OpenDRIVE-derived map.
Rule decisions are episode-level unless per-frame traces exist in the index.
"""
from bisect import bisect_left
from math import hypot
from gorules_whatif import config_options, evaluate_snapshot


def nearest_point(samples, frame, max_gap=3):
    """Do not interpolate through long tracking gaps."""
    if not samples:
        return None
    frames = [p[0] for p in samples]
    i = bisect_left(frames, frame)
    choices = [samples[j] for j in (i-1, i) if 0 <= j < len(samples)]
    best = min(choices, key=lambda p: abs(p[0]-frame))
    return best if abs(best[0]-frame) <= max_gap else None


class CandidateReplay:
    def __init__(self, map_viewer, track):
        self.owner = map_viewer
        self.track = track

    def open(self, parent=None):
        from PyQt6.QtCore import Qt, QTimer
        from PyQt6.QtGui import QColor, QBrush, QPen, QPainter
        from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel,
            QPushButton, QSpinBox, QSlider, QComboBox, QGraphicsView, QTextEdit, QDoubleSpinBox)
        scene = self.owner.view.scene
        actors = [str(a) for a in self.track.get('actor_ids', [])[:2]]
        source = self.owner.openlabel_traj_map or {}
        if len(actors) != 2 or any(a not in source for a in actors):
            raise ValueError('Load the matching OpenLABEL recording before replaying this pair.')
        tracks = [sorted(source[a]) for a in actors]
        lo = min(t[0][0] for t in tracks if t)
        hi = max(t[-1][0] for t in tracks if t)
        start = max(lo, int(self.track.get('start_frame', lo)))
        end = min(hi, int(self.track.get('end_frame', hi)))
        if start > end: raise ValueError('Indexed frame interval is outside loaded trajectories.')
        dlg = QDialog(parent)
        dlg.setWindowTitle(f'Candidate replay: {actors[0]} / {actors[1]}')
        dlg.resize(1080, 760)
        root = QVBoxLayout(dlg)
        root.addWidget(QLabel('Map replay | cyan = actor A, orange = actor B | indexed GoRules decisions are episode-level'))
        class ZoomView(QGraphicsView):
            def wheelEvent(self, event):
                factor = 1.2 if event.angleDelta().y() > 0 else 1/1.2
                self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
                self.scale(factor, factor)
                event.accept()
        replay_view = ZoomView(scene)
        replay_view.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        replay_view.setRenderHints(self.owner.view.renderHints())
        root.addWidget(replay_view, 3)
        zoom_bar = QHBoxLayout();root.addLayout(zoom_bar)
        zoom_in = QPushButton('Zoom +');zoom_out = QPushButton('Zoom -');zoom_fit = QPushButton('Fit map')
        for b in (zoom_in, zoom_out, zoom_fit): zoom_bar.addWidget(b)
        zoom_in.clicked.connect(lambda: replay_view.scale(1.25,1.25))
        zoom_out.clicked.connect(lambda: replay_view.scale(.8,.8))
        zoom_fit.clicked.connect(lambda: replay_view.fitInView(scene.sceneRect(),Qt.AspectRatioMode.KeepAspectRatio))
        zoom_bar.addWidget(QLabel('Wheel: zoom at cursor | drag: pan'))
        control = QHBoxLayout();root.addLayout(control)
        play = QPushButton('Play');control.addWidget(play)
        control.addWidget(QLabel('Start frame'))
        start_box = QSpinBox();start_box.setRange(lo,hi);start_box.setValue(start);control.addWidget(start_box)
        control.addWidget(QLabel('End frame'))
        end_box = QSpinBox();end_box.setRange(lo,hi);end_box.setValue(end);control.addWidget(end_box)
        speed = QComboBox();speed.addItems(['0.25x','0.5x','1x','2x','4x']);speed.setCurrentText('1x');control.addWidget(speed)
        whatif = QHBoxLayout();root.addLayout(whatif)
        whatif.addWidget(QLabel('GoRules config parameter'))
        options = config_options()
        parameter_name = QComboBox();parameter_name.addItems(sorted(options));whatif.addWidget(parameter_name)
        parameter_value = QDoubleSpinBox();parameter_value.setRange(-100000,100000);parameter_value.setDecimals(3)
        parameter_value.setSingleStep(.1);whatif.addWidget(parameter_value)
        whatif_status = QLabel();root.addWidget(whatif_status)
        overrides = {}
        replay_cache = {"result": None}
        def sync_config():
            name=parameter_name.currentText()
            parameter_value.blockSignals(True)
            parameter_value.setValue(overrides.get(name,options.get(name,0)))
            parameter_value.blockSignals(False)
        def rerun():
            name=parameter_name.currentText()
            if not name:return
            overrides[name]=parameter_value.value()
            result=evaluate_snapshot(self.track,overrides)
            replay_cache["result"] = result
            passed=sum(c['status']=='pass' for e in result['events'] for c in e['conditions'])
            missing=sum(c['status']=='unavailable' for e in result['events'] for c in e['conditions'])
            whatif_status.setText(f'Actual GoRules expressions: {result["status"]}; passing conditions: {passed}; unavailable: {missing}')
            render(slider.value())
        parameter_name.currentTextChanged.connect(sync_config)
        parameter_value.valueChanged.connect(lambda _:rerun())
        sync_config()
        parameter_bar = QHBoxLayout();root.addLayout(parameter_bar)
        parameter_bar.addWidget(QLabel('Live proximity threshold (map units)'))
        proximity = QDoubleSpinBox();proximity.setRange(0.01,100000);proximity.setValue(10.0);proximity.setSingleStep(1);parameter_bar.addWidget(proximity)
        parameter_slider = QSlider(Qt.Orientation.Horizontal);parameter_slider.setRange(1,1000);parameter_slider.setValue(100);parameter_bar.addWidget(parameter_slider)
        parameter_slider.valueChanged.connect(lambda v: proximity.setValue(v/10))
        proximity.valueChanged.connect(lambda v: parameter_slider.setValue(min(1000,max(1,round(v*10)))))
        slider = QSlider(Qt.Orientation.Horizontal);slider.setRange(start,end);slider.setValue(start);root.addWidget(slider)
        frame_label = QLabel();root.addWidget(frame_label)
        evidence = QTextEdit();evidence.setReadOnly(True);root.addWidget(evidence,1)
        # Overlay is owned by this dialog and removed on close.
        colors = [QColor('#00D8F0'), QColor('#FF8A24')]
        markers = []
        for color in colors:
            item = scene.addEllipse(-7,-7,14,14,QPen(QColor('#151515'),2),QBrush(color))
            item.setZValue(1000);markers.append(item)
        timer = QTimer(dlg)
        def render(frame):
            frame_label.setText(f'Frame {frame} | Selected interval {start_box.value()}–{end_box.value()}')
            lines=[]
            positions = []
            for a, samples, marker in zip(actors,tracks,markers):
                p=nearest_point(samples,frame)
                marker.setVisible(p is not None)
                positions.append(p)
                if p:
                    marker.setPos(float(p[1]),float(p[2]))
                    lines.append(f'{a}: ({p[1]:.1f}, {p[2]:.1f}) at observed frame {p[0]}')
                else: lines.append(f'{a}: no observation near this frame')
            rules=self.track.get('rule_types') or []
            events=self.track.get('event_sequence') or []
            active=[e.get('event') for e in events if isinstance(e,dict) and
                    start <= frame <= end and
                    float(e.get('start_ratio',0)) <= (frame-start)/max(1,end-start) <= float(e.get('end_ratio',1))]
            if all(positions):
                separation = hypot(positions[0][1]-positions[1][1],positions[0][2]-positions[1][2])
                lines.append(f'Frame {frame} separation: {separation:.2f} map units')
                lines.append(f'LIVE what-if proximity ({proximity.value():.2f}): '+
                             ('WITHIN threshold' if separation <= proximity.value() else 'OUTSIDE threshold'))
            else:
                lines.append('LIVE proximity: unavailable (missing actor observation)')
            replay=replay_cache["result"] or evaluate_snapshot(self.track,overrides)
            lines.append('GoRules what-if evaluation: '+replay['status'])
            for ev in replay['events']:
                conditions=ev['conditions']
                counts={state:sum(c['status']==state for c in conditions) for state in ('pass','fail','unavailable')}
                lines.append(f'  {ev["type"]}: {counts}')
                for c in conditions:
                    if c['status'] in ('pass','unavailable'):
                        lines.append(f'    {c["label"]}: {c["status"]} | {c["expression"]}')
            lines += ['', 'Indexed GoRules decisions (episode-level, NOT per-frame):',
                      ', '.join(rules) or 'None',
                      'Indexed event timeline (approximate frame alignment): '+(', '.join(active) or 'None'),
                      'Per-frame rule-condition traces: not available in this index.',
                      'Crossing evidence: '+str(self.track.get('trajectory_interaction',{}).get('evidence_level','unavailable'))]
            evidence.setPlainText('\n'.join(lines))
        def advance():
            n=slider.value()+1
            if n>end_box.value():timer.stop();play.setText('Play');return
            slider.setValue(n)
        def toggle():
            if timer.isActive():timer.stop();play.setText('Play')
            else:
                if slider.value()>=end_box.value():slider.setValue(start_box.value())
                timer.start(max(10,int(1000/30/float(speed.currentText().replace('x','')))))
                play.setText('Pause')
        def range_changed():
            if start_box.value()>end_box.value():return
            slider.setRange(start_box.value(),end_box.value())
            render(slider.value())
        timer.timeout.connect(advance);play.clicked.connect(toggle)
        slider.valueChanged.connect(render)
        proximity.valueChanged.connect(lambda _: render(slider.value()))
        start_box.valueChanged.connect(range_changed);end_box.valueChanged.connect(range_changed)
        speed.currentTextChanged.connect(lambda _: timer.setInterval(max(10,int(1000/30/float(speed.currentText().replace('x',''))))) if timer.isActive() else None)
        replay_view.fitInView(scene.sceneRect(),Qt.AspectRatioMode.KeepAspectRatio)
        render(start)
        rerun()
        try: dlg.exec()
        finally:
            timer.stop()
            for marker in markers: scene.removeItem(marker)
