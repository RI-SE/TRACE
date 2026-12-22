"""Explicit, map-independent controls for TRACE similarity ranking."""
from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel,
    QComboBox, QDoubleSpinBox, QSpinBox, QCheckBox, QDialogButtonBox,
    QGroupBox, QFormLayout, QListWidget, QListWidgetItem)
from PyQt6.QtCore import Qt
from similarity_filters import matching_pair_count

DEFAULT = dict(weights=dict(events=.25, interaction=.30, topology=.30, timing=.15),
    min_score=.15, min_interaction=0., min_topology=0., max_results=50,
    require_event_overlap=True, exclude_maneuver_only=False,
    required_events=[], event_match='any')
PRESETS = {
    'Balanced': (.25, .30, .30, .15),
    'Same driving interaction': (.10, .55, .25, .10),
    'Same road topology and maneuvers': (.10, .20, .60, .10),
    'Same event sequence': (.65, .15, .10, .10),
    'Similar temporal dynamics': (.15, .20, .15, .50),
}


class AdvancedSimilarityDialog(QDialog):
    def __init__(self, config=None, event_types=(), parent=None, db=None):
        super().__init__(parent)
        self.setWindowTitle('Advanced similarity search')
        self.setMinimumWidth(460)
        cfg = {**DEFAULT, **(config or {})}
        self._db = db or {}
        weights = {**DEFAULT['weights'], **cfg.get('weights', {})}
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel('Define which aspects make two scenarios similar.\n'
            'Weights affect ranking; filters are mandatory constraints.'))
        self.preset = QComboBox()
        self.preset.addItems(list(PRESETS) + ['Custom'])
        layout.addWidget(self.preset)
        group = QGroupBox('Relative importance (automatically normalized)')
        form = QFormLayout(group)
        self.weights = {}
        for key, label in (('events','Event sequence'), ('interaction','Vehicle roles and interactions'),
                           ('topology','Road graph and maneuvers'), ('timing','Event timing')):
            spin = QDoubleSpinBox()
            spin.setRange(0, 100)
            spin.setDecimals(0)
            spin.setSuffix(' points')
            spin.setValue(round(weights[key] * 100))
            spin.valueChanged.connect(self._custom)
            form.addRow(label, spin)
            self.weights[key] = spin
        layout.addWidget(group)
        filt = QGroupBox('Evidence and result filters')
        ff = QFormLayout(filt)
        self.min_score = QDoubleSpinBox(); self.min_score.setRange(0, 1); self.min_score.setSingleStep(.05)
        self.min_score.setValue(cfg['min_score']); ff.addRow('Minimum overall score', self.min_score)
        self.min_interaction = QDoubleSpinBox(); self.min_interaction.setRange(0, 1); self.min_interaction.setSingleStep(.05)
        self.min_interaction.setValue(cfg['min_interaction']); ff.addRow('Minimum role/interaction score', self.min_interaction)
        self.min_topology = QDoubleSpinBox(); self.min_topology.setRange(0, 1); self.min_topology.setSingleStep(.05)
        self.min_topology.setValue(cfg['min_topology']); ff.addRow('Minimum topology score', self.min_topology)
        self.max_results = QSpinBox(); self.max_results.setRange(1, 500)
        self.max_results.setValue(cfg['max_results']); ff.addRow('Maximum results', self.max_results)
        self.overlap = QCheckBox('Require at least one shared event type')
        self.overlap.setChecked(cfg['require_event_overlap']); ff.addRow(self.overlap)
        self.verified = QCheckBox('Exclude maneuver-only candidates for interaction queries')
        self.verified.setChecked(cfg['exclude_maneuver_only']); ff.addRow(self.verified)
        layout.addWidget(filt)
        layout.addWidget(QLabel('Required candidate event types (optional, Ctrl+click to select):'))
        self.events = QListWidget(); self.events.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
        self.events.setMaximumHeight(135)
        for ev in sorted(set(event_types)):
            item = QListWidgetItem(ev); self.events.addItem(item)
            if ev in cfg.get('required_events', []): item.setSelected(True)
        layout.addWidget(self.events)
        row = QHBoxLayout(); row.addWidget(QLabel('Selected events must match:'))
        self.event_match = QComboBox(); self.event_match.addItems(['any', 'all'])
        self.event_match.setCurrentText(cfg.get('event_match', 'any'))
        row.addWidget(self.event_match); layout.addLayout(row)
        self.summary = QLabel(''); layout.addWidget(self.summary)
        self.event_summary = QLabel(''); self.event_summary.setWordWrap(True)
        layout.addWidget(self.event_summary)
        self.events.itemSelectionChanged.connect(self._update_summary)
        self.event_match.currentTextChanged.connect(self._update_summary)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                   QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._accept); buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.preset.currentTextChanged.connect(self._preset_changed)
        for spin in self.weights.values(): spin.valueChanged.connect(self._update_summary)
        self.preset.setCurrentText('Custom')
        self._update_summary()

    def _custom(self, *_):
        if self.preset.currentText() != 'Custom':
            self.preset.blockSignals(True); self.preset.setCurrentText('Custom'); self.preset.blockSignals(False)

    def _preset_changed(self, name):
        if name in PRESETS:
            for spin, value in zip(self.weights.values(), PRESETS[name]):
                spin.blockSignals(True); spin.setValue(value * 100); spin.blockSignals(False)
        self._update_summary()

    def _update_summary(self, *_):
        total = sum(spin.value() for spin in self.weights.values())
        self.summary.setText(f'Total importance: {total:.0f} points; normalized to 100% when searching.'
                             if total else 'Select at least one nonzero importance weight.')
        selected = [item.text() for item in self.events.selectedItems()]
        count = matching_pair_count(self._db, selected, self.event_match.currentText())
        if selected:
            self.event_summary.setText(f'{count} indexed vehicle pairs contain the selected events '
                f'({self.event_match.currentText().upper()}). Other similarity filters may reduce results.')
        else:
            self.event_summary.setText('No required events selected. All indexed pairs remain eligible.')

    def _accept(self):
        if sum(s.value() for s in self.weights.values()) <= 0:
            self._update_summary(); return
        selected = [item.text() for item in self.events.selectedItems()]
        if selected and matching_pair_count(self._db, selected, self.event_match.currentText()) == 0:
            self.event_summary.setText('No indexed pair contains this combination. '
                'Remove a required event or choose ANY instead of ALL.')
            return
        self.accept()

    def settings(self):
        total = sum(spin.value() for spin in self.weights.values())
        return dict(weights={k: spin.value()/total for k, spin in self.weights.items()},
            min_score=self.min_score.value(), min_interaction=self.min_interaction.value(),
            min_topology=self.min_topology.value(), max_results=self.max_results.value(),
            require_event_overlap=self.overlap.isChecked(),
            exclude_maneuver_only=self.verified.isChecked(),
            required_events=[item.text() for item in self.events.selectedItems()],
            event_match=self.event_match.currentText())
