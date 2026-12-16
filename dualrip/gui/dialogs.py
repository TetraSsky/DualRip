"""Settings and Export dialogs."""

import json
import os
from PySide6.QtCore import QElapsedTimer, QSettings, QTimer, Qt
from PySide6.QtGui import QFontDatabase, QPalette
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)
from .._core import parse_bank_map
from .workers import BatchWorker, ChannelExportWorker, layer_label, stored_wave_count, stream_layers as _stream_layers

RATES = ('32728', '44100', '48000') # presets, the combo box stays editable
RATE_MIN, RATE_MAX = 8000, 192000
EXPORT_DIALOG_SIZE = (680, 460)
LOG_MAX_LINES = 20000 # bounds the log on large batches

# ways to write a multi-channel stream, the first one by default
STREAM_MODES = {
    'multiple': 'One file per layer (c0-1, c2-3, ...)',
    'single': 'One multichannel file',
    'both': 'Both',
}
# file formats of exported sounds, the first one by default: the looping ones keep the loop in their header
EXPORT_FORMATS = {
    'wav': 'WAV',
    'lwav': 'LWAV (WAV with a looping extension)',
    'bcwav': 'BCWAV (PCM16, looping header)',
    'strm': 'STRM (PCM16, looping header)',
}

def _clock_text(seconds):
    """Format seconds as H:MM:SS, or M:SS below an hour."""
    s = int(seconds)
    h, m = s // 3600, s // 60 % 60
    return f'{h}:{m:02d}:{s % 60:02d}' if h else f'{m}:{s % 60:02d}'

def _duration_text(seconds):
    """Format seconds as "X.Y s" below a minute, else as H:MM:SS."""
    return f'{seconds:.1f} s' if seconds < 60 else _clock_text(seconds)

def load_settings():
    """Returns the saved settings with defaults for missing or invalid values."""
    s = QSettings('DualRip', 'DualRip')
    try:
        rate = int(s.value('rate', 44100))
    except (TypeError, ValueError):
        rate = 44100
    return {
        'out_dir': s.value('out_dir', '') or '',
        'rate': rate,
        'bank_map': s.value('bank_map', '') or '',
        'boot9': s.value('boot9', '') or '',
        'group': s.value('group', '') or '',
        'group_all': s.value('group_all', False, type=bool),
        'export_samples': s.value('export_samples', False, type=bool),
        'stream_mode': mode if (mode := s.value('stream_mode')) in STREAM_MODES else next(iter(STREAM_MODES)),
        'export_format': fmt if (fmt := s.value('export_format')) in EXPORT_FORMATS else next(iter(EXPORT_FORMATS)),
        'channels_open': s.value('channels_open', False, type=bool),
    }

def save_settings(values):
    """Stores the given values in the application settings."""
    s = QSettings('DualRip', 'DualRip')
    for k, v in values.items():
        s.setValue(k, v)

def load_recent_files():
    """Return the recent file entries, most recent first."""
    s = QSettings('DualRip', 'DualRip')
    try:
        entries = json.loads(s.value('recent_files', '[]') or '[]')
        return [e for e in entries if isinstance(e, dict) and e.get('path')]
    except (TypeError, ValueError):
        return []

def save_recent_files(entries):
    """Stores the recent file entries as JSON."""
    s = QSettings('DualRip', 'DualRip')
    s.setValue('recent_files', json.dumps(entries))

class SettingsDialog(QDialog):
    """Dialog for application settings."""

    def __init__(self, parent=None):
        """Builds the form with the current settings and the OK and Cancel buttons."""
        super().__init__(parent)
        self.setWindowTitle('Settings')
        self.setMinimumWidth(480)
        cur = load_settings()

        form = QFormLayout()

        row = QHBoxLayout()
        self.ed_out = QLineEdit(cur['out_dir'])
        self.ed_out.setPlaceholderText('Select Folder...')
        btn = QPushButton('Browse...')
        btn.clicked.connect(self._browse)
        row.addWidget(self.ed_out, 1)
        row.addWidget(btn)
        form.addRow('Default output folder', row)

        self.cb_rate = QComboBox()
        self.cb_rate.setEditable(True)
        self.cb_rate.addItems(RATES)
        self.cb_rate.setCurrentText(str(cur['rate']))
        form.addRow('Sample rate (Hz)', self.cb_rate)

        self.cb_format = QComboBox()
        for key, label in EXPORT_FORMATS.items():
            self.cb_format.addItem(label, key)
        self.cb_format.setCurrentIndex(max(0, self.cb_format.findData(cur['export_format'])))
        form.addRow('Export format', self.cb_format)

        self.ed_map = QLineEdit(cur['bank_map'])
        self.ed_map.setPlaceholderText('4=32+33+43,30=6 (empty = automatic)')
        form.addRow('Bank map override', self.ed_map)

        self.ed_group = QLineEdit(cur.get('group', ''))
        self.ed_group.setPlaceholderText('GROUP_NAME (empty = report ambiguity)')
        form.addRow('3DS group variant', self.ed_group)

        row9 = QHBoxLayout()
        self.ed_boot9 = QLineEdit(cur['boot9'])
        self.ed_boot9.setPlaceholderText('Select File... (encrypted 3DS ROMs)')
        btn9 = QPushButton('Browse...')
        btn9.clicked.connect(self._browse_boot9)
        row9.addWidget(self.ed_boot9, 1)
        row9.addWidget(btn9)
        form.addRow('3DS boot ROM (boot9.bin)', row9)

        hint = QLabel(
            'Bank map replaces the automatic resolution of NULL/dynamic bank slots. '
            'Candidates separated by "+" are tried in order, the first bank able to play all the entry\'s instruments wins.'
        )
        hint.setWordWrap(True)
        hint.setForegroundRole(QPalette.PlaceholderText)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(hint)
        lay.addWidget(buttons)

    def _browse(self):
        """Lets the user pick the default output folder."""
        d = QFileDialog.getExistingDirectory(self, 'Default output folder', self.ed_out.text())
        if d:
            self.ed_out.setText(d)

    def _browse_boot9(self):
        """Lets the user pick the boot ROM file."""
        f, _ = QFileDialog.getOpenFileName(self, '3DS boot ROM', self.ed_boot9.text(), 'Boot ROM (*.bin);;All files (*)')
        if f:
            self.ed_boot9.setText(f)

    def _accept(self):
        """Validates the form, saves the settings and closes the dialog when they are valid."""
        try:
            rate = int(self.cb_rate.currentText())
            if not RATE_MIN <= rate <= RATE_MAX:
                raise ValueError
        except ValueError:
            QMessageBox.warning(self, 'Settings', 'Invalid sample rate.')
            return
        try:
            parse_bank_map(self.ed_map.text().strip())
        except Exception:
            QMessageBox.warning(self, 'Settings', 'Invalid bank map. Expected form: 4=32+33,30=6')
            return
        boot9 = self.ed_boot9.text().strip()
        if boot9 and not os.path.isfile(boot9):
            QMessageBox.warning(self, 'Settings', 'Boot ROM file not found.')
            return
        save_settings(
            {
                'out_dir': self.ed_out.text().strip(),
                'rate': rate,
                'export_format': self.cb_format.currentData(),
                'bank_map': self.ed_map.text().strip(),
                'boot9': boot9,
                'group': self.ed_group.text().strip(),
            }
        )
        self.accept()

# export jobs that write waves as their archives store them
STORED_WAVE_JOBS = ('swar', 'sfpool', 'cwar', 'dswdl')


class ExportDialog(QDialog):
    """Confirmation dialog and live log for a batch export."""

    def __init__(self, sdats, jobs, rate, override_map, parent=None, samples_optional=False):
        """Builds the export dialog, its option widgets and the plan log for the jobs, the stored waves behind a checkbox when optional."""
        super().__init__(parent)
        self.setWindowTitle('Export')
        self.resize(*EXPORT_DIALOG_SIZE)
        self._sdats = sdats
        self._all_jobs = jobs
        # stored waves are a choice only when they come with the sounds rather than selected on their own
        self._samples_optional = samples_optional and any(job[1] in STORED_WAVE_JOBS for job in jobs)
        self._samples = bool(load_settings().get('export_samples')) or not self._samples_optional
        self._jobs = self._wanted_jobs()
        self._rate = rate
        self._override = override_map
        self._worker = None
        self._cancelled = False

        settings = load_settings()
        self._mode = settings['stream_mode']
        self._format = settings['export_format']
        self._group_all = bool(settings.get('group_all'))

        lay = QVBoxLayout(self)

        self.lbl_summary = QLabel(self._summary())
        lay.addWidget(self.lbl_summary)

        row = QHBoxLayout()
        self.ed_out = QLineEdit(settings['out_dir'])
        self.ed_out.setPlaceholderText('Select Folder...')
        btn_browse = QPushButton('Browse...')
        btn_browse.clicked.connect(self._browse)
        row.addWidget(QLabel('Output'))
        row.addWidget(self.ed_out, 1)
        row.addWidget(btn_browse)
        lay.addLayout(row)

        self._add_options(lay)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(LOG_MAX_LINES)
        self.log.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        lay.addWidget(self.log, 1)
        self._plan()

        self.progress = QProgressBar()
        self.progress.setVisible(False)
        lay.addWidget(self.progress)

        self.lbl_time = QLabel('')
        self.lbl_time.setAlignment(Qt.AlignHCenter | Qt.AlignVCenter)
        lay.addWidget(self.lbl_time)

        # elapsed time and remaining time estimate
        self._clock = QElapsedTimer()
        self._tick = QTimer(self)
        self._tick.setInterval(1000)
        self._tick.timeout.connect(self._show_time)

        btns = QHBoxLayout()
        btns.addStretch(1)
        self.btn_export = QPushButton('Export')
        self.btn_export.clicked.connect(self._start)
        self.btn_cancel = QPushButton('Cancel')
        self.btn_cancel.clicked.connect(self._cancel_or_close)
        btns.addWidget(self.btn_export)
        btns.addWidget(self.btn_cancel)
        lay.addLayout(btns)

    def _wanted_jobs(self):
        """Returns the jobs to run, the stored-wave ones left out when their option is off."""
        return [job for job in self._all_jobs if self._samples or job[1] not in STORED_WAVE_JOBS]

    def _summary(self):
        """Returns the line counting the files the export writes."""
        total = sum(self._job_size(sk, kind, ident, sel, layers, self._mode) for sk, kind, ident, sel, layers in self._jobs)
        return f'{total} items from {len(self._jobs)} group(s), {self._rate} Hz'

    def _add_options(self, lay):
        """Adds the stream mode and group variant options of a batch."""
        mode_row = QHBoxLayout()
        self.cb_mode = QComboBox()
        for value, label in STREAM_MODES.items():
            self.cb_mode.addItem(label, value)
        idx = max(self.cb_mode.findData(self._mode), 0)
        self.cb_mode.setCurrentIndex(idx)
        self.cb_mode.currentIndexChanged.connect(self._mode_changed)
        mode_row.addWidget(QLabel('Multi-channel streams'))
        mode_row.addWidget(self.cb_mode, 1)
        lay.addLayout(mode_row)

        self.chk_groups = QCheckBox('Write one file per group variant when a sound is ambiguous')
        self.chk_groups.setChecked(self._group_all)
        self.chk_groups.toggled.connect(self._groups_toggled)
        lay.addWidget(self.chk_groups)

        self.chk_samples = QCheckBox('Raw samples: also write every wave as its archive stores it, before pitch, volume and envelope')
        self.chk_samples.setChecked(self._samples)
        self.chk_samples.toggled.connect(self._samples_toggled)
        self.chk_samples.setVisible(self._samples_optional)
        lay.addWidget(self.chk_samples)

    def _sdat(self, sk):
        """Return the SdatFile stored under key sk."""
        return self._sdats[sk][1]

    def _all_seq_ids(self, sk):
        """Returns the ids of every sequence of an SDAT."""
        sdat = self._sdat(sk)
        return [sid for sid, _n, _b in sdat.sequence_list]

    def _all_strm_ids(self, sk):
        """Returns the ids of every stream of an SDAT."""
        return [sid for sid, _n, _v in self._sdat(sk).stream_list]

    def _job_size(self, sk, kind, ident, sel, layers=None, mode=None):
        """Returns the number of files a job writes in the given stream mode."""
        sdat = self._sdat(sk)
        mode = mode or next(iter(STREAM_MODES))
        if kind == 'seq':
            return len(sel) if sel is not None else len(self._all_seq_ids(sk))
        if kind == 'strm':
            return len(sel) if sel is not None else len(self._all_strm_ids(sk))
        if kind in STORED_WAVE_JOBS:
            return stored_wave_count(sdat, kind, ident, sel)
        if kind == 'carc':
            members = sdat.folders[ident]
            if sel is not None:
                members = [s for s in members if s.index in sel]
            total = 0
            for s in members:
                if sdat.kind_label(s) != 'strm':
                    total += 1
                    continue
                only = (layers or {}).get(s.index)
                n = len(only) if only else _stream_layers(sdat, s)
                if n <= 1:
                    total += 1
                elif mode == 'multiple':
                    total += n
                elif mode == 'single':
                    total += 1
                else:
                    total += n + 1
            return total
        if sel is not None:
            return len(sel)
        if kind in ('dse', 'sdfd', 'sbin'):
            return len(sdat.folders[ident])
        return len(sdat.seqarc(ident).entries)

    def _plan(self):
        """Writes the export plan, listing the selected sounds of each job, to the log."""
        self.log.appendPlainText('Export :')
        self.log.appendPlainText(f'Multi-channel streams: {STREAM_MODES[self._mode]}')
        self.log.appendPlainText(f'File format: {EXPORT_FORMATS[self._format]}')
        for sk, kind, ident, sel, layers in self._jobs:
            sdat = self._sdat(sk)
            sdat_label = self._sdats[sk][0]
            if kind in ('carc', 'dse', 'sdfd', 'sbin'):
                members = sdat.folders[ident]
                if sel is None:
                    self.log.appendPlainText(f'[{sdat_label}] {ident} - all {len(members)} sounds')
                else:
                    self.log.appendPlainText(f'[{sdat_label}] {ident} - {len(sel)} sounds:')
                    for s in members:
                        if s.index in sel:
                            only = (layers or {}).get(s.index)
                            if only:
                                pairs = ', '.join(layer_label(sdat, s, k) for k in sorted(only))
                                self.log.appendPlainText(f'[{s.index:4d}] {s.name} ({pairs})')
                            else:
                                self.log.appendPlainText(f'[{s.index:4d}] {s.name}')
            elif kind == 'seq':
                seq_names = {sid: name for sid, name, _b in sdat.sequence_list}
                ids = sorted(sel) if sel is not None else self._all_seq_ids(sk)
                if sel is None:
                    self.log.appendPlainText(f'[{sdat_label}] SSEQ (music) - all {len(ids)} sequences')
                else:
                    self.log.appendPlainText(f'[{sdat_label}] SSEQ (music) - {len(ids)} sequences:')
                    for sid in ids:
                        self.log.appendPlainText(f'[{sid:3d}] {seq_names.get(sid, sid)}')
            elif kind in STORED_WAVE_JOBS:
                count = stored_wave_count(sdat, kind, ident, None)
                if kind == 'swar':
                    title = next((f'{ident:03d} {name}' for wid, name, _c in sdat.wave_archive_list if wid == ident), f'{ident:03d}')
                    title = f'SWAR {title}'
                elif kind == 'cwar':
                    title = f'CWAR WAR_{ident:03d}'
                elif kind == 'dswdl':
                    title = f'SWDL {sdat.display.get(ident, ident)}'
                else:
                    title = f'SAMPLES {ident:03d}'
                if sel is None:
                    self.log.appendPlainText(f'[{sdat_label}] {title} (raw samples) - all {count} waves')
                else:
                    self.log.appendPlainText(f'[{sdat_label}] {title} (raw samples) - {len(sel)} waves: {", ".join(str(k) for k in sorted(sel))}')
            elif kind == 'strm':
                strm_names = {sid: name for sid, name, _v in sdat.stream_list}
                ids = sorted(sel) if sel is not None else self._all_strm_ids(sk)
                if sel is None:
                    self.log.appendPlainText(f'[{sdat_label}] STRM (streams) - all {len(ids)} sounds')
                else:
                    self.log.appendPlainText(f'[{sdat_label}] STRM (streams) - {len(ids)} sounds:')
                    for sid in ids:
                        self.log.appendPlainText(f'[{sid:3d}] {strm_names.get(sid, sid)}')
            else:
                seqarc = sdat.seqarc(ident)
                if sel is None:
                    self.log.appendPlainText(f'[{sdat_label}] {ident:03d} {seqarc.name} - all {len(seqarc.entries)} sounds')
                else:
                    self.log.appendPlainText(f'[{sdat_label}] {ident:03d} {seqarc.name} - {len(sel)} sounds:')
                    for idx in sorted(sel):
                        self.log.appendPlainText(f'[{idx:3d}] {seqarc.entries[idx].name}')
        self.log.appendPlainText('')

    def _browse(self):
        """Lets the user pick the output folder."""
        d = QFileDialog.getExistingDirectory(self, 'Output folder', self.ed_out.text())
        if d:
            self.ed_out.setText(d)

    def _groups_toggled(self, checked):
        """Save the group variant option."""
        save_settings({'group_all': bool(checked)})

    def _samples_toggled(self, checked):
        """Saves the stored-wave option and updates the item count and the plan."""
        self._samples = bool(checked)
        save_settings({'export_samples': self._samples})
        self._jobs = self._wanted_jobs()
        self.lbl_summary.setText(self._summary())
        self.log.clear()
        self._plan()

    def _mode_changed(self, *_):
        """Update the item count and the plan for the selected stream mode."""
        self._mode = self.cb_mode.currentData()
        save_settings({'stream_mode': self._mode})
        self.lbl_summary.setText(self._summary())
        self.log.clear()
        self._plan()

    def _start(self):
        """Validates the output folder and starts the batch worker."""
        out = self.ed_out.text().strip()
        if not out:
            QMessageBox.warning(self, 'Export', 'Choose an output folder.')
            return
        os.makedirs(out, exist_ok=True)
        self._cancelled = False
        self.btn_export.setEnabled(False)
        self.ed_out.setEnabled(False)
        self._lock_options()
        self.progress.setVisible(True)
        self.progress.setMaximum(0)
        self.progress.setValue(0)
        self._clock.start()
        self._tick.start()
        self._show_time()
        self.log.appendPlainText(f'Exporting to {out}')
        self._worker = self._new_worker(out)
        self._worker.batch_progress.connect(self._on_progress)
        self._worker.batch_done.connect(self._on_done)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _lock_options(self):
        """Freezes the options while the export runs."""
        self.cb_mode.setEnabled(False)
        self.chk_groups.setEnabled(False)
        self.chk_samples.setEnabled(False)

    def _new_worker(self, out):
        """Returns the worker writing the batch to the output folder."""
        worker = BatchWorker(
            self._sdats,
            self._jobs,
            out,
            self._rate,
            self._override,
            self.cb_mode.currentData(),
            self.chk_groups.isChecked(),
            audio_format=self._format,
        )
        worker.archive_done.connect(self._on_archive_done)
        return worker

    def _on_progress(self, done, total, res):
        """Logs one finished item and updates the progress bar."""
        self.progress.setMaximum(total)
        self.progress.setValue(done)
        self._show_time()
        if res is None:
            return
        if res.status in ('ok', 'loop'):
            extra = f'{res.duration:7.2f}s'
            if res.loop_start is not None:
                extra += f' loop {res.loop_start:.3f}-{res.loop_end:.3f}s'
            line = f'[{res.index:3d}] {res.name:44s} {res.status:5s} {extra}'
        elif res.status == 'error':
            line = f'[{res.index:3d}] {res.name:44s} ERROR {res.error}'
        else:
            line = f'[{res.index:3d}] {res.name:44s} {res.status}'
        self.log.appendPlainText(line)

    def _on_archive_done(self, summary):
        """Logs the summary line of a finished archive."""
        if summary.get('note'):
            self.log.appendPlainText(f"note: {summary['note']}")
        self.log.appendPlainText(
            f"== {summary['arc_name']}: "
            f"{summary['ok'] + summary['loop']} WAV written "
            f"({summary['loop']} looping), {summary['empty']} empty"
            + (f", {summary['error']} errors" if summary['error'] else '')
            + (' - CANCELLED' if summary['cancelled'] else '')
        )
        self.log.appendPlainText('')

    def _show_time(self):
        """Update the elapsed time and the estimated remaining time."""
        elapsed = self._clock.elapsed() / 1000.0
        done, total = self.progress.value(), self.progress.maximum()
        if done <= 0 or total <= 0 or done >= total:
            text = f'{_clock_text(elapsed)} elapsed'
        else:
            left = elapsed * (total - done) / done
            text = f'{_clock_text(elapsed)} elapsed ┃ (estimated) {_clock_text(left)} remaining ┃ {done:,}/{total:,} files'
        if text != self.lbl_time.text():
            self.lbl_time.setText(text)

    def _finish_worker(self):
        """Stops the timer and waits for the worker thread to end."""
        self._tick.stop()
        worker, self._worker = self._worker, None
        if worker is not None:
            worker.wait()

    def _on_done(self, _summaries):
        """Logs the final state of the batch and turns the cancel button into Close."""
        self._finish_worker()
        elapsed = self._clock.elapsed() / 1000.0
        if self._cancelled:
            done = self.progress.value()
            total = self.progress.maximum()
            self.log.appendPlainText(f'Cancelled after {_duration_text(elapsed)} ({done}/{total} files).')
            self.lbl_time.setText(f'{_clock_text(elapsed)} elapsed ┃ {done:,}/{total:,} files (cancelled)')
        else:
            total = self.progress.maximum()
            self.log.appendPlainText(f'Done in {_duration_text(elapsed)}.')
            self.lbl_time.setText(f'{_clock_text(elapsed)} elapsed ┃ {total:,}/{total:,} files')
        self.btn_cancel.setVisible(True)
        self.btn_cancel.setText('Close')

    def _on_failed(self, msg):
        """Logs the failure message and turns the cancel button into Close."""
        self._finish_worker()
        self.log.appendPlainText(f'FAILED: {msg}')
        self.lbl_time.setText(f'failed after {_clock_text(self._clock.elapsed() / 1000.0)}')
        self.btn_cancel.setText('Close')

    def _cancel_or_close(self):
        """Cancels a running batch, or closes the dialog when none runs."""
        if self._worker is not None:
            self._cancelled = True
            self._worker.cancel()
            self.log.appendPlainText('Cancelling...')
        else:
            self.reject()

    def closeEvent(self, event):
        """Cancels a running batch before the dialog closes."""
        if self._worker is not None:
            self._cancelled = True
            self._worker.cancel()
        event.accept()


class ChannelExportDialog(ExportDialog):
    """Export dialog writing one file per channel of one sound, each with only that channel in the mix."""

    def __init__(self, name, rate, render, unit, parent=None):
        """Builds the dialog for a sound's name, its render rate, a function rendering it whole with a channel view and the unit."""
        self._name = name
        self._render = render
        self._unit = unit
        super().__init__({}, [], rate, None, parent)
        self.setWindowTitle('Export channels')

    def _noun(self):
        """Returns what one file holds, a voice or a track."""
        return 'voice' if self._unit == 'voices' else 'track'

    def _summary(self):
        """Returns the line saying what the export writes."""
        return f'{self._name}: one file per {self._noun()} heard, {self._rate} Hz'

    def _add_options(self, lay):
        """Adds no option, the channels of one sound have none."""

    def _lock_options(self):
        """Has no option to freeze."""

    def _plan(self):
        """Writes what the export does to the log."""
        self.log.appendPlainText('Export :')
        self.log.appendPlainText(f'{self._name} - one file per {self._noun()} heard, each with only that {self._noun()} in the mix')
        self.log.appendPlainText(f'File format: {EXPORT_FORMATS[self._format]}')
        self.log.appendPlainText('')

    def _new_worker(self, out):
        """Returns the worker writing the channel files to a folder named after the sound and the unit."""
        safe = ''.join(c if c.isalnum() or c in '-_' else '_' for c in self._name)
        return ChannelExportWorker(self._render, self._rate, self._unit, safe, os.path.join(out, f'{safe}_{self._unit}'), self._format)
