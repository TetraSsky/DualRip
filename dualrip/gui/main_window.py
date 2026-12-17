"""Main window with the archive browser, details, preview and export."""

import os
from collections import OrderedDict
from PySide6.QtCore import QEvent, QPoint, Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QDesktopServices, QIcon, QKeySequence, QPalette
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

try:
    from PySide6.QtMultimedia import QMediaDevices
except ImportError:
    QMediaDevices = None
from .. import __version__
from .._core import (
    CTR_KIND_TITLE as KIND_TITLE,
    DSE_KIND_LABEL,
    FIN_BYTE,
    BankResolver,
    CtrArchive,
    DseArchive,
    SdatFile,
    find_sdats_in_rom,
    open_bcsar,
    open_ctr_rom,
    open_dse_rom,
    open_sbin_rom,
    open_sdfd_rom,
    SbinArchive,
    SdfdArchive,
    render_ctr_one,
    render_dse_one,
    render_one,
    render_sbin_one,
    render_strm_one,
    sequence_tracks,
    sequence_variants,
    render_sdfd_one,
    render_sdfd_sample,
    render_sdat_wave,
    render_ctr_wave,
    render_dse_wave,
    ctr_waves,
    dse_waves,
    sdat_waves,
    sdfd_waves,
    parse_bank_map,
)
from . import audio
from .fitscroll import FitScrollArea, fit_height
from .dialogs import ChannelExportDialog, ExportDialog, SettingsDialog, load_recent_files, load_settings, save_recent_files, save_settings
from .player import PlayerBar
from .scope import ChannelPanel, mask_label
from .workers import (
    DSE_RATE,
    CtrLiveWorker,
    DseLiveWorker,
    LiveWorker,
    PreviewWorker,
    layer_label,
    stream_layers,
)

CACHE_SIZE = 48
# hardware voices of each console, the oscilloscope's grid in the voice view
DS_VOICES = 16
CTR_VOICES = 24
BOTH_UNITS = ('voices', 'tracks')
CACHE_MAX_BYTES = 256 * 1024 * 1024

# tree title, sound title and folder prefix per SDFD sound kind
SDFD_KINDS = {
    'music': ('Music Sequences (SDFD)', 'Music sequence (SDFD)', 'MUSIC'),
    'jingle': ('Jingles (SDFD)', 'Jingle (SDFD)', 'JINGLE'),
    'sfx': ('Sound Effects (SDFD)', 'Sound effect (SDFD)', 'SFX'),
}
# names of the SDFD instrument types
SDFD_INSTRUMENT = {1: 'square wave', 3: 'sample', 7: 'drum kit'}
# names of the SDFD sample formats
SDFD_FORMAT = {0: 'PCM8', 1: 'PCM16', 2: 'IMA-ADPCM'}

# title and count noun per DSE collection type
DSE_COLLECTION_TITLE = {'SEQ': 'Music sequence collection', 'SFX': 'Sound effect collection', 'STRM': 'Stream collection'}
DSE_COLLECTION_NOUN = {'SEQ': 'sequences', 'SFX': 'effects', 'STRM': 'streams'}

# noun per CSAR sound kind, used for sounds outside any sound set
CTR_SOUND_NOUN = {'seq': 'sequence', 'wsd': 'wave', 'strm': 'stream', 'req': 'request', 'evt': 'event', 'wem': 'wave'}
# loose 3ds folders: leftover key, table key prefix, tree title, table kind, table noun, entry noun and entry title
CTR_LOOSE_FOLDERS = {
    'STRM': ('STRQ/', 'Streams', 'Stream table (STRQ)', 'stream table', 'streams', 'Stream'),
    'SREQ': ('SREQ/', 'Sound Effects (SREQ)', 'Sound request table (SREQ)', 'request table', 'requests', 'Sound effect'),
    'SE': ('SNDB/', 'Banks (SNDB)', 'Wave bank (SNDB)', 'bank', 'waves', 'Wave'),
    'WEVT': ('WEVT/', 'Events (BNK)', 'Soundbank (BNK)', 'bank', 'events', 'Event'),
    'WBNK': ('WBNK/', 'Banks (BNK)', 'Soundbank (BNK)', 'bank', 'waves', 'Wave'),
    'WPCK': ('WPCK/', 'Streams (PCK)', 'File package (PCK)', 'package', 'streams', 'Stream'),
}


def loose_folder_kind(key):
    """Returns the leftover key of the loose 3DS folder family a folder key belongs to, None for a CSAR sound set."""
    return next((k for k, v in CTR_LOOSE_FOLDERS.items() if key == k or key.startswith(v[0])), None)


def is_loose_folder(key):
    """Returns whether a 3DS folder key holds loose streams, requests or waves rather than a CSAR sound set."""
    return loose_folder_kind(key) is not None


def sdfd_block_name(block):
    """Returns the name of an SDFD block: the common block, or a level block by number."""
    return 'common' if block == 0 else f'block {block:02d}'


def sdfd_bank_number(block, bank):
    """Returns the number the driver selects an SDFD bank by: as is in the common block, from 64 in a level block."""
    return bank if block == 0 else 64 + bank


def sdfd_bank_info(banks):
    """Returns the tree info of the SDFD banks a sound plays from."""
    numbers = [str(number) for number, _block, _bank in banks]
    if not numbers:
        return ''
    return ('bank ' if len(numbers) == 1 else 'banks ') + ', '.join(numbers)


def sbin_format(entry):
    """Returns the codec, channel count and rate of a bank file sample, like the other formats' streams."""
    return f'{entry.codec}, 1 ch, {entry.rate} Hz'


def sdfd_sample_format(fmt, rate):
    """Returns the codec, channel count and rate of an SDFD sample, like the other formats' streams."""
    return f'{SDFD_FORMAT.get(fmt, fmt)}, 1 ch, {rate} Hz'


def stored_wave_format(wave):
    """Returns the codec, channel count and rate of a stored wave."""
    return f'{wave.encoding}, {wave.channels} ch, {wave.rate} Hz'


def stored_wave_unused(wave, players='bank'):
    """Returns the text saying nothing of the given kind plays a stored wave, empty when something does."""
    return '' if wave.banks or wave.sounds else f'in no {players}'


def stored_wave_info(wave, players='bank'):
    """Returns the codec, channel count and rate of a stored wave, with its loop and whether nothing plays it."""
    text = stored_wave_format(wave)
    if wave.loop_start is not None:
        text += ', loop'
    unused = stored_wave_unused(wave, players)
    return f'{text}, {unused}' if unused else text


# export job of each wave archive or sample pool kind and of the waves under it
WAVE_JOBS = {'war': 'swar', 'swav': 'swar', 'sfpool': 'sfpool', 'sfsmp': 'sfpool', 'cwarv': 'cwar', 'cwav': 'cwar', 'dbank': 'dswdl', 'dsmp': 'dswdl'}
# what plays a 3DS wave: an instrument of a bank or a wave sound
CTR_WAVE_PLAYERS = 'bank or wave sound'
# what plays a DSE sample: a program of a preset bank
DSE_SAMPLE_PLAYERS = 'preset'


def counted(count, noun):
    """Returns a count with its noun, singular for one."""
    return f'{count} {noun[:-1] if count == 1 and noun.endswith("s") else noun}'


def unused_suffix(count):
    """Returns the tree text suffix counting unused slots, empty when there are none."""
    return f', {count} unused' if count else ''

FORM_HSPACING = 32
SPLITTER_LEFT = 580
SPLITTER_RIGHT = 440
TREE_COL_NAME = 330
TREE_COL_ID = 46
STATUSBAR_MSG_LEFT = 6
RECENT_MAX = 8

# nds kinds: 'sdat' | 'cat' | 'seqcat' | 'arc' | 'entry' | 'seq' | 'bank' | 'war' | 'swav'
# 3ds kinds: 'csar' | 'carc' | 'centry' | 'cstrmlayer' | 'cstrmcat' | 'ctable' | 'cbank' | 'cwarv' | 'cwav'
ROLE_KIND = Qt.UserRole
ROLE_ARC = Qt.UserRole + 1
ROLE_INDEX = Qt.UserRole + 2
ROLE_SDAT = Qt.UserRole + 3 # key of the owning SdatFile, set on every item
ROLE_KFILTER = Qt.UserRole + 4
ROLE_LAYER = Qt.UserRole + 5 # layer index, set on stream layer items
ROLE_MIX = Qt.UserRole + 6 # mask of the tracks a mix of the game mutes, set on sequence mix items

# detail panel rows as (attribute key, label), in display order
INFO_ROWS = (
    ('name', 'Name'),
    ('kind', 'Type'),
    ('where', 'Location'),
    ('bank', 'Bank'),
    ('format', 'Format'),
    ('volume', 'Entry volume'),
    ('duration', 'Duration'),
    ('loop', 'Loop'),
    ('status', 'Status'),
)
# maximum number of bank panels shown for one CSEQ
MAX_BANK_PANELS = 4

class InfoPanel(QFrame):
    """Framed form of the details rows with selectable values."""

    def __init__(self, parent=None):
        """Builds one label per detail row, in INFO_ROWS order."""
        super().__init__(parent)
        self.setFrameShape(QFrame.StyledPanel)
        form = QFormLayout(self)
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        form.setHorizontalSpacing(FORM_HSPACING)
        self.labels = {}
        for key, title in INFO_ROWS:
            lbl = QLabel('-')
            lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
            if key == 'bank':
                # bank names wrap across the full field width
                lbl.setWordWrap(True)
                lbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            self.labels[key] = lbl
            form.addRow(title, lbl)

    def set(self, key, text):
        self.labels[key].setText(text)

    def clear(self):
        """Resets every detail value to a dash."""
        for lbl in self.labels.values():
            lbl.setText('-')

class MainWindow(QMainWindow):
    """Main window that holds the loaded archives, the tree, the details panel and the player."""

    def __init__(self, icon_path=None):
        """Builds the menus and panels, connects the audio device watcher and shows the empty state."""
        super().__init__()
        self.setWindowTitle('DualRip')
        if icon_path and os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))
        self.resize(1060, 680)
        self.setAcceptDrops(True)

        # _sdats: OrderedDict[key, (label, SdatFile | CtrArchive)]
        self._sdats = OrderedDict()
        self._sdat_path = None # label for the title bar and status bar
        self.settings = load_settings()
        self._resolvers = {} # (sdat_key, arc_id) to a BankResolver
        self._cache = OrderedDict() # (gen, sdat_key, arc_id, index, rate) to a RenderResult
        self._preview_worker = None
        self._mixes = {} # channel view each cached whole render was mixed with, by cache key
        self._preview_view = None # channel view of the whole render under way
        self._remix_worker = None # worker rendering the playing sound again with a new mix
        self._remix_wanted = False # the mix changed again while the remix worker runs
        self._preview_key = None
        self._playing_item = None
        self._item_index = {}
        self._generation = 0

        self._build_menu()
        self._build_ui()
        self._set_loaded(False)

        self._media_devices = None
        if QMediaDevices is not None:
            self._media_devices = QMediaDevices(self)
            self._media_devices.audioOutputsChanged.connect(self._on_audio_outputs_changed)

        if audio.available():
            audio.warmup(self.settings['rate'])

    def _on_audio_outputs_changed(self):
        """Points the audio backend at the default output device."""
        dev = self._media_devices.defaultAudioOutput()
        audio.recheck_device(None if dev.isNull() else bytes(dev.id()))

    # shortcut for the first loaded file
    @property
    def sdat(self):
        """Returns the first SdatFile, or None when nothing is loaded."""
        if self._sdats:
            return next(iter(self._sdats.values()))[1]
        return None

    def _build_menu(self):
        """Creates the File menu actions and their shortcuts."""
        m_file = self.menuBar().addMenu('&File')
        act_open = QAction('&Open File...', self)
        act_open.setShortcut(QKeySequence.Open)
        act_open.triggered.connect(self.open_sdat)
        m_file.addAction(act_open)
        self.menu_file = m_file
        self.menu_recent = m_file.addMenu('Open &Recent')
        self.menu_recent.aboutToShow.connect(self._populate_recent_menu)
        # recent submenu state is updated each time the File menu opens
        m_file.aboutToShow.connect(self._update_recent_enabled)
        self.act_close_sdat = QAction('&Close file', self)
        self.act_close_sdat.setShortcut('Ctrl+W')
        self.act_close_sdat.triggered.connect(self._close_sdat)
        m_file.addAction(self.act_close_sdat)
        m_file.addSeparator()
        self.act_export_sel = QAction('Export &selection...', self)
        self.act_export_sel.setShortcut('Ctrl+E')
        self.act_export_sel.triggered.connect(self.export_selection)
        m_file.addAction(self.act_export_sel)
        self.act_export_all = QAction('Export &all...', self)
        self.act_export_all.triggered.connect(self.export_all)
        m_file.addAction(self.act_export_all)
        m_file.addSeparator()
        act_settings = QAction('Se&ttings...', self)
        act_settings.triggered.connect(self.show_settings)
        m_file.addAction(act_settings)
        m_file.addSeparator()
        act_quit = QAction('&Quit', self)
        act_quit.setShortcut(QKeySequence.Quit)
        act_quit.triggered.connect(self.close)
        m_file.addAction(act_quit)

        m_view = self.menuBar().addMenu('&View')
        self.act_toggle_panel = QAction('&Toggle Panel', self)
        self.act_toggle_panel.setShortcut('Ctrl+D')
        self.act_toggle_panel.triggered.connect(self._toggle_right_panel)
        m_view.addAction(self.act_toggle_panel)
        act_channels = QAction('&Channels', self)
        act_channels.setShortcut('Ctrl+L')
        act_channels.triggered.connect(lambda: self.channel_panel.set_open(not self.channel_panel.is_open()))
        m_view.addAction(act_channels)

        m_help = self.menuBar().addMenu('&Help')
        act_about = QAction('&About DualRip', self)
        act_about.triggered.connect(self.show_about)
        m_help.addAction(act_about)

    def _build_ui(self):
        """Creates the splitter with the tree pane and the details pane."""
        splitter = QSplitter(self)
        self.splitter = splitter
        self._last_right_size = SPLITTER_RIGHT

        # left pane with the filter and the tree
        left = QWidget(splitter)
        self._left_panel = left
        left.installEventFilter(self)
        lv = QVBoxLayout(left)
        lv.setContentsMargins(6, 6, 3, 6)
        self.filter_edit = QLineEdit(left)
        self.filter_edit.setPlaceholderText('Filter...')
        self.filter_edit.setClearButtonEnabled(True)
        self.filter_edit.textChanged.connect(self._apply_filter)
        lv.addWidget(self.filter_edit)
        self.tree = QTreeWidget(left)
        self.tree.setHeaderLabels(['Name', 'ID', 'Info'])
        self.tree.setColumnWidth(0, TREE_COL_NAME)
        self.tree.setColumnWidth(1, TREE_COL_ID)
        self.tree.setUniformRowHeights(True)
        self.tree.setAnimated(True)
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.currentItemChanged.connect(self._selection_changed)
        self.tree.itemActivated.connect(lambda *_: self.play_selected())
        self.tree.installEventFilter(self)

        self.empty_placeholder = QLabel(
            'Open a .sdat, .nds NDS ROM | .bcsar, .cia/.3ds 3DS ROM to get started\n' '(File > Open File, Ctrl+O or drag & drop a file)'
        )
        self.empty_placeholder.setAlignment(Qt.AlignCenter)
        self.empty_placeholder.setWordWrap(True)
        self.empty_placeholder.setForegroundRole(QPalette.PlaceholderText)

        self.tree_stack = QStackedWidget(left)
        self.tree_stack.addWidget(self.tree)
        self.tree_stack.addWidget(self.empty_placeholder)
        lv.addWidget(self.tree_stack)

        # right pane with the details and the export actions
        right = QWidget(splitter)
        rv = QVBoxLayout(right)
        rv.setContentsMargins(3, 6, 6, 6)

        # details of the selected item, followed by the banks a sequence uses
        self.info_scroll = FitScrollArea(right, self._info_floor)
        details = QWidget(self.info_scroll)
        dv = QVBoxLayout(details)
        dv.setContentsMargins(0, 0, 0, 0)
        self.info = InfoPanel(details)
        dv.addWidget(self.info)
        for key, _title in INFO_ROWS:
            setattr(self, f'lbl_{key}', self.info.labels[key])
        self.bank_panels = []
        for _ in range(MAX_BANK_PANELS):
            panel = InfoPanel(details)
            panel.hide()
            dv.addWidget(panel)
            self.bank_panels.append(panel)
        self.info_scroll.setWidget(details)
        rv.addWidget(self.info_scroll)

        self.player = PlayerBar(right)
        self.player.play_clicked.connect(self._on_play_clicked)
        self.player.loaded_changed.connect(self._on_loaded_changed)
        self.player.setVisible(False)
        rv.addWidget(self.player)

        # oscilloscope of the playing sound's channels, folded until opened
        self.channel_panel = ChannelPanel(right)
        self.channel_panel.set_open(load_settings()['channels_open'])
        self.channel_panel.view_changed.connect(self._on_channels_changed)
        self.channel_panel.export_requested.connect(self._export_channels)
        self.channel_panel.setVisible(False)
        rv.addWidget(self.channel_panel)
        rv.addStretch(1)

        note = QLabel(
            'Raw export: loop cut once the sound repeats, native silences, full releases.\n'
            'Loop points go to manifest.csv and into a  smpl chunk in the WAV.\n'
            'Ctrl/Shift-click to select several sound effects, archives or music sequences.'
        )
        note.setWordWrap(True)
        note.setForegroundRole(QPalette.PlaceholderText)
        rv.addWidget(note)

        export_row = QHBoxLayout()
        self.btn_export_sel = QPushButton('Export selection...')
        self.btn_export_sel.clicked.connect(self.export_selection)
        self.btn_export_all = QPushButton('Export all...')
        self.btn_export_all.clicked.connect(self.export_all)
        self.btn_export_sel.setFocusPolicy(Qt.NoFocus)
        self.btn_export_all.setFocusPolicy(Qt.NoFocus)
        export_row.addStretch(1)
        export_row.addWidget(self.btn_export_sel)
        export_row.addWidget(self.btn_export_all)
        rv.addLayout(export_row)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 1)
        splitter.setSizes([SPLITTER_LEFT, SPLITTER_RIGHT])
        self.setCentralWidget(splitter)

        self._render_status = QWidget(self)
        row = QHBoxLayout(self._render_status)
        row.setContentsMargins(0, 0, 0, 0)
        self._render_status_label = QLabel(self._render_status)
        self._render_status_bar = QProgressBar(self._render_status)
        self._render_status_bar.setRange(0, 0)
        self._render_status_bar.setTextVisible(False)
        row.addWidget(self._render_status_label)
        row.addWidget(self._render_status_bar, 1)
        self.statusBar().setStyleSheet('QStatusBar::item { border: none; }')
        self.statusBar().addWidget(self._render_status, 1)
        self._render_status.hide()

    def _info_floor(self, width):
        """Returns the height of the item's details and of its first bank, kept readable when the window is short."""
        shown = [panel for panel in (self.info, *self.bank_panels) if not panel.isHidden()][:2]
        spacing = self.info_scroll.widget().layout().spacing()
        return sum(fit_height(panel, width) for panel in shown) + spacing * (len(shown) - 1)

    def _set_loaded(self, loaded):
        """Enables the loaded-only actions and shows the tree or the empty placeholder."""
        for w in (
            self.act_export_sel,
            self.act_export_all,
            self.act_close_sdat,
            self.player,
            self.btn_export_sel,
            self.btn_export_all,
            self.filter_edit,
        ):
            w.setEnabled(loaded)
        self.tree_stack.setCurrentWidget(self.tree if loaded else self.empty_placeholder)

    def _toggle_right_panel(self):
        """Collapses or restores the right pane, remembering its last width."""
        sizes = self.splitter.sizes()
        if sizes[1] > 0:
            self._last_right_size = sizes[1]
            self.splitter.setSizes([sizes[0] + sizes[1], 0])
        else:
            total = sum(sizes)
            right = self._last_right_size or SPLITTER_RIGHT
            self.splitter.setSizes([max(total - right, 100), right])

    def open_sdat(self):
        """Asks for a file and opens it."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            'Open SDAT, NDS ROM or 3DS ROM',
            '',
            'Audio files (*.sdat *.nds *.cia *.3ds *.bcsar);;'
            'SDAT files (*.sdat);;NDS ROMs (*.nds);;'
            '3DS ROMs (*.cia *.3ds);;CSAR archives (*.bcsar);;All files (*)',
        )
        if not path:
            return
        self._open_path(path)

    def _open_path(self, path, preset=None):
        """Opens a file by path, dispatching on its extension."""
        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            self._cancel_preview()
            low = path.lower()
            if low.endswith('.nds'):
                self._open_nds(path, preset=preset)
            elif low.endswith(('.cia', '.3ds')):
                self._open_ctr_rom(path, preset=preset)
            elif low.endswith('.bcsar'):
                self._open_bcsar_file(path)
            else:
                self._open_sdat_file(path)
        except Exception as exc:
            QMessageBox.critical(self, 'DualRip', f'Cannot open:\n{exc}')
            return
        finally:
            QApplication.restoreOverrideCursor()
        self._set_loaded(True)
        self._update_status_and_title()

    def _remember_recent(self, path, sdat_indices):
        """Puts the path first in the recent list, keeping at most RECENT_MAX entries."""
        path = os.path.abspath(path)
        entries = [e for e in load_recent_files() if os.path.normcase(e['path']) != os.path.normcase(path)]
        entries.insert(0, {'path': path, 'sdats': sdat_indices})
        save_recent_files(entries[:RECENT_MAX])

    @staticmethod
    def _recent_label(path):
        """Returns the display path with the home directory shortened to ~."""
        home = os.path.expanduser('~')
        if os.path.normcase(path).startswith(os.path.normcase(home)):
            path = '~' + path[len(home) :]
        return path.replace('\\', '/')

    def _update_recent_enabled(self):
        self.menu_recent.setEnabled(bool(load_recent_files()))

    def _populate_recent_menu(self):
        """Fills the Open Recent menu from the saved list, with a clear action."""
        self.menu_recent.clear()
        entries = load_recent_files()
        if not entries:
            return
        for e in entries:
            act = self.menu_recent.addAction(self._recent_label(e['path']))
            act.setToolTip(e['path'])
            act.triggered.connect(lambda _=False, entry=e: self._open_recent(entry))
        self.menu_recent.addSeparator()
        self.menu_recent.addAction('Clear list', lambda: save_recent_files([]))

    def _open_recent(self, entry):
        """Opens a recent entry, removing it from the list when the file is gone."""
        if not os.path.exists(entry['path']):
            QMessageBox.warning(self, 'DualRip', f'File not found:\n{entry["path"]}')
            entries = [e for e in load_recent_files() if os.path.normcase(e['path']) != os.path.normcase(entry['path'])]
            save_recent_files(entries)
            return
        self._open_path(entry['path'], preset=entry.get('sdats'))

    def _drag_path(self, event):
        """Returns the path of a single dropped local file, or None."""
        if self._sdats:
            return None
        urls = event.mimeData().urls()
        if len(urls) != 1 or not urls[0].isLocalFile():
            return None
        path = urls[0].toLocalFile()
        if path.lower().endswith(('.sdat', '.nds', '.cia', '.3ds', '.bcsar')):
            return path
        return None

    def _set_drop_hint(self, active):
        """Highlights the empty placeholder while a file is dragged over the window."""
        self.empty_placeholder.setAutoFillBackground(active)
        if active:
            pal = self.empty_placeholder.palette()
            base = self.palette().color(QPalette.Window)
            pal.setColor(QPalette.Window, base.darker())
            pal.setColor(QPalette.WindowText, self.palette().color(QPalette.WindowText))
            pal.setColor(QPalette.PlaceholderText, self.palette().color(QPalette.WindowText))
            self.empty_placeholder.setPalette(pal)
        else:
            self.empty_placeholder.setPalette(self.palette())

    def dragEnterEvent(self, event):
        """Accepts the drag when it carries a usable local file."""
        if self._drag_path(event) is not None:
            event.acceptProposedAction()
            self._set_drop_hint(True)

    def dragLeaveEvent(self, event):
        self._set_drop_hint(False)

    def dropEvent(self, event):
        """Opens the dropped file once the drop completes."""
        self._set_drop_hint(False)
        path = self._drag_path(event)
        if path is None:
            return
        event.acceptProposedAction()
        QTimer.singleShot(0, lambda: self._open_path(path))

    def _open_sdat_file(self, path):
        """Opens an SDAT file."""
        self._clear_all()
        sdat = SdatFile(path)
        self._sdats['0'] = (os.path.basename(path), sdat)
        self._sdat_path = path
        self._generation += 1
        self._fill_tree()
        self._remember_recent(path, None)

    def _open_nds(self, path, preset=None):
        """Opens an NDS ROM, using its SDAT audio or its DSE audio."""
        try:
            sdats = find_sdats_in_rom(path)
        except ValueError:
            self._open_dse_rom(path)
            return
        chosen = None
        if preset:
            chosen = [s for s in sdats if s.index in set(preset)] or None
        if chosen is None:
            if len(sdats) == 1:
                chosen = [sdats[0]]
            else:
                QApplication.restoreOverrideCursor()
                chosen = self._pick_sdats_from_rom(path, sdats)
                QApplication.setOverrideCursor(Qt.WaitCursor)
                if not chosen:
                    raise ValueError('No SDAT selected.')
        self._clear_all()
        rom_name = os.path.basename(path)
        for i, s in enumerate(chosen):
            key = str(i)
            label = f'{rom_name} [SDAT #{s.index}]'
            sdat = s.open()
            self._sdats[key] = (label, sdat)
        self._sdat_path = rom_name
        self._generation += 1
        self._fill_tree()
        self._remember_recent(path, [s.index for s in chosen])

    def _open_ctr_rom(self, path, preset=None):
        """Opens a 3DS ROM and loads its CSAR archives."""
        archives = open_ctr_rom(path, boot9=load_settings()['boot9'] or None)
        chosen = None
        if preset:
            chosen = [a for i, a in enumerate(archives) if i in set(preset)] or None
        if chosen is None:
            if len(archives) == 1:
                chosen = archives
            else:
                QApplication.restoreOverrideCursor()
                chosen = self._pick_csars_from_rom(path, archives)
                QApplication.setOverrideCursor(Qt.WaitCursor)
                if not chosen:
                    raise ValueError('No CSAR selected.')
        self._clear_all()
        group = load_settings()['group']
        for i, arch in enumerate(chosen):
            if group:
                arch.set_prefer_group(group)
            self._sdats[str(i)] = (arch.label, arch)
        self._sdat_path = path
        self._generation += 1
        self._fill_tree()
        self._remember_recent(path, [archives.index(a) for a in chosen])

    def _open_bcsar_file(self, path):
        """Opens a standalone BCSAR file."""
        arch = open_bcsar(path)
        group = load_settings()['group']
        if group:
            arch.set_prefer_group(group)
        self._clear_all()
        self._sdats['0'] = (arch.label, arch)
        self._sdat_path = path
        self._generation += 1
        self._fill_tree()
        self._remember_recent(path, None)

    def _open_dse_rom(self, path):
        """Opens the DSE audio embedded in an NDS ROM."""
        arch = open_dse_rom(path)
        if not arch.sounds:
            try:
                arch = open_sdfd_rom(path)
            except (ValueError, OSError):
                try:
                    arch = open_sbin_rom(path)
                except (ValueError, OSError):
                    raise ValueError('no SDAT, DSE, SDFD or sample bank audio found in this ROM') from None
        self._clear_all()
        self._sdats['0'] = (arch.label, arch)
        self._sdat_path = os.path.basename(path)
        self._generation += 1
        self._fill_tree()
        self._remember_recent(path, None)

    def _clear_all(self):
        """Drops every loaded archive, cache entry and panel state."""
        self._sdats.clear()
        self._resolvers.clear()
        self._cache.clear()
        self.player.clear()
        self._item_index = {}
        self.filter_edit.clear()
        self.info.clear()
        self._show_bank_panels([])
        self.player.setVisible(False)
        self.channel_panel.setVisible(False)

    def _pick_sdats_from_rom(self, rom_path, sdats):
        """Shows a dialog listing the SDATs and returns the selected ones, or None."""
        dlg = QDialog(self)
        dlg.setWindowTitle(f'Select SDAT(s) - {os.path.basename(rom_path)}')
        dlg.resize(680, 440)
        layout = QVBoxLayout(dlg)
        layout.addWidget(QLabel(f'This ROM contains <b>{len(sdats)} SDAT files</b>.<br>Select one or more (Ctrl/Shift-click) to open:'))
        lst = QListWidget(dlg)
        lst.setSelectionMode(QAbstractItemView.ExtendedSelection)
        for s in sdats:
            size_kb = s.size / 1024
            text = (
                f'SDAT #{s.index:>3d} - {size_kb:>6.0f} KB | {s.seqarcs:>2d} SSAR, {s.sseqs:>2d} SSEQ, '
                f'{s.strms:>2d} STRM, {s.banks:>2d} banks, {s.swars:>2d} SWAR'
            )
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, s)
            lst.addItem(item)
        lst.setCurrentRow(0)
        lst.itemDoubleClicked.connect(dlg.accept)
        layout.addWidget(lst)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        layout.addWidget(buttons)
        if dlg.exec() != QDialog.Accepted:
            return None
        return [lst.item(i).data(Qt.UserRole) for i in range(lst.count()) if lst.item(i).isSelected()]

    def _pick_csars_from_rom(self, rom_path, archives):
        """Shows a dialog listing the CSAR archives and returns the selected ones, or None."""
        dlg = QDialog(self)
        dlg.setWindowTitle(f'Select CSAR(s) - {os.path.basename(rom_path)}')
        dlg.resize(680, 440)
        layout = QVBoxLayout(dlg)
        layout.addWidget(QLabel(f'This ROM contains <b>{len(archives)} CSAR sound archives</b>.<br>Select one or more (Ctrl/Shift-click) to open:'))
        lst = QListWidget(dlg)
        lst.setSelectionMode(QAbstractItemView.ExtendedSelection)
        for i, arch in enumerate(archives):
            c = arch.counts()
            text = (
                f'#{i:>3d}  {arch.label}  |  {c["seq"]:>4d} CSEQ, {c["wsd"]:>3d} CWSD, '
                f'{c["strm"]:>3d} BCSTM, {len(arch.banks):>3d} CBNK, {len(arch.wars):>3d} CWAR'
            )
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, arch)
            lst.addItem(item)
        lst.setCurrentRow(0)
        lst.itemDoubleClicked.connect(dlg.accept)
        layout.addWidget(lst)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        layout.addWidget(buttons)
        if dlg.exec() != QDialog.Accepted:
            return None
        return [lst.item(i).data(Qt.UserRole) for i in range(lst.count()) if lst.item(i).isSelected()]

    def _close_sdat(self):
        """Cancels the preview, clears everything and resets the title and the status bar."""
        self._cancel_preview()
        self._clear_all()
        self._sdats.clear()
        self._sdat_path = None
        self._generation += 1
        self.tree.clear()
        self._set_loaded(False)
        self.setWindowTitle('DualRip')
        self.statusBar().clearMessage()

    def _fill_tree(self):
        """Rebuilds the tree from every loaded archive, one branch per archive."""
        self.tree.clear()
        self._item_index = {}
        single = len(self._sdats) == 1

        for sdat_key, (label, sdat) in self._sdats.items():
            if isinstance(sdat, CtrArchive):
                self._fill_tree_ctr(sdat_key, label, sdat, single)
                continue
            if isinstance(sdat, SdfdArchive):
                self._fill_tree_sdfd(sdat_key, label, sdat, single)
                continue
            if isinstance(sdat, SbinArchive):
                self._fill_tree_sbin(sdat_key, label, sdat)
                continue
            if isinstance(sdat, DseArchive):
                self._fill_tree_dse(sdat_key, label, sdat, single)
                continue
            n_arcs = len(sdat.seqarc_list)
            n_sseq = len(sdat.sequence_list)
            n_strm = len(sdat.stream_list)
            n_banks = sdat.num_banks
            n_swar = len(sdat.wave_archive_list)
            total_entries = sum(c for _i, _n, c in sdat.seqarc_list)
            info_parts = [f'{n_arcs} SSAR, {total_entries} entries']
            if n_sseq:
                info_parts.append(f'{n_sseq} SSEQ')
            if n_strm:
                info_parts.append(f'{n_strm} STRM')
            info_parts.append(f'{n_banks} SBNK, {n_swar} SWAR')
            info = ', '.join(info_parts)

            sdat_root = QTreeWidgetItem([label, '', info])
            sdat_root.setData(0, ROLE_KIND, 'sdat')
            sdat_root.setData(0, ROLE_SDAT, sdat_key)
            sdat_root.setFlags(sdat_root.flags() & ~Qt.ItemIsSelectable)

            def _set_sdat(item):
                item.setData(0, ROLE_SDAT, sdat_key)

            def add_ds_variants(it, kind, arc_id, index, labels):
                """Adds one child per variant of a sequence's random choices, each playing like its sound with the choices forced."""
                for k, text in enumerate(labels if len(labels) > 1 else []):
                    child = QTreeWidgetItem([f'v{k}', '', text])
                    child.setData(0, ROLE_KIND, kind)
                    if arc_id is not None:
                        child.setData(0, ROLE_ARC, arc_id)
                    child.setData(0, ROLE_INDEX, index)
                    child.setData(0, ROLE_LAYER, k)
                    _set_sdat(child)
                    it.addChild(child)

            cat_arcs = QTreeWidgetItem(['Sequence Archives (SSAR)', '', f'{n_arcs}'])
            cat_arcs.setData(0, ROLE_KIND, 'cat')
            _set_sdat(cat_arcs)
            for arc_id, name, _count in sdat.seqarc_list:
                seqarc = sdat.seqarc(arc_id)
                top = QTreeWidgetItem([name, str(arc_id), ''])
                top.setData(0, ROLE_KIND, 'arc')
                top.setData(0, ROLE_ARC, arc_id)
                _set_sdat(top)
                playable = 0
                unused = 0
                for e in seqarc.entries:
                    if e.offset is None:
                        continue
                    if seqarc.blob[e.offset : e.offset + 1] == FIN_BYTE:
                        unused += 1
                    bank = str(e.bank_id)
                    if sdat.bank_is_null(e.bank_id):
                        bank += ' (auto)'
                    labels = sequence_variants(seqarc.blob, e)
                    info = f'bank {bank}' + (f', {len(labels)} variants' if len(labels) > 1 else '')
                    it = QTreeWidgetItem([e.name, str(e.index), info])
                    it.setData(0, ROLE_KIND, 'entry')
                    it.setData(0, ROLE_ARC, arc_id)
                    it.setData(0, ROLE_INDEX, e.index)
                    _set_sdat(it)
                    self._item_index[(sdat_key, arc_id, e.index)] = it
                    add_ds_variants(it, 'entry', arc_id, e.index, labels)
                    top.addChild(it)
                    playable += 1
                top.setText(2, f'{playable} entries' + unused_suffix(unused))
                cat_arcs.addChild(top)
            sdat_root.addChild(cat_arcs)

            seqs = sdat.sequence_list
            cat_seq = QTreeWidgetItem(['Sequences (SSEQ)', '', f'{len(seqs)}'])
            cat_seq.setData(0, ROLE_KIND, 'seqcat')
            _set_sdat(cat_seq)
            for sid, name, bank_id in seqs:
                bank = ''
                if bank_id is not None:
                    bank = f'bank {bank_id}'
                    if sdat.bank_is_null(bank_id):
                        bank += ' (auto)'
                seqarc = sdat.sequence(sid)
                labels = sequence_variants(seqarc.blob, seqarc.entries[0]) if seqarc is not None and seqarc.entries else []
                if len(labels) > 1:
                    bank = f'{bank}, {len(labels)} variants' if bank else f'{len(labels)} variants'
                mixes = sdat.track_mixes(sid)
                if mixes:
                    count = f'{len(mixes)} {"mix" if len(mixes) == 1 else "mixes"}'
                    bank = f'{bank}, {count}' if bank else count
                it = QTreeWidgetItem([name, str(sid), bank])
                it.setData(0, ROLE_KIND, 'seq')
                it.setData(0, ROLE_INDEX, sid)
                _set_sdat(it)
                self._item_index[(sdat_key, ('SSEQ', sid), sid)] = it
                add_ds_variants(it, 'seq', None, sid, labels)
                # each mix the game makes by muting tracks plays the sequence with those tracks muted, after the whole sequence as mix 0
                whole = [] if len(labels) > 1 or not mixes else [0]
                for k, mask in enumerate(whole + mixes, start=1 - len(whole)):
                    child = QTreeWidgetItem([f'm{k}', '', mask_label(mask) if mask else 'all tracks'])
                    child.setData(0, ROLE_KIND, 'seq')
                    child.setData(0, ROLE_INDEX, sid)
                    child.setData(0, ROLE_MIX, mask)
                    _set_sdat(child)
                    it.addChild(child)
                cat_seq.addChild(it)
            sdat_root.addChild(cat_seq)

            streams = sdat.stream_list
            if streams:
                cat_strm = QTreeWidgetItem(['Streams (STRM)', '', f'{len(streams)}'])
                cat_strm.setData(0, ROLE_KIND, 'strmcat')
                _set_sdat(cat_strm)
                for sid, name, _vol in streams:
                    it = QTreeWidgetItem([name, str(sid), ''])
                    it.setData(0, ROLE_KIND, 'strm')
                    it.setData(0, ROLE_INDEX, sid)
                    _set_sdat(it)
                    self._item_index[(sdat_key, 'strm', sid)] = it
                    cat_strm.addChild(it)
                sdat_root.addChild(cat_strm)

            banks = sdat.bank_list
            cat_bank = QTreeWidgetItem(['Banks (SBNK)', '', f'{len(banks)}'])
            cat_bank.setData(0, ROLE_KIND, 'cat')
            _set_sdat(cat_bank)
            for bid, name, wids in banks:
                if wids is None:
                    it = QTreeWidgetItem([name or '(null / dynamic slot)', str(bid), 'filled at runtime'])
                else:
                    shown = ', '.join(str(w) for w in wids if w is not None)
                    it = QTreeWidgetItem([name, str(bid), f'wave archives {shown}'])
                it.setData(0, ROLE_KIND, 'bank')
                it.setData(0, ROLE_INDEX, bid)
                _set_sdat(it)
                cat_bank.addChild(it)
            sdat_root.addChild(cat_bank)

            wars = sdat.wave_archive_list
            cat_war = QTreeWidgetItem(['Wave Archives (SWAR)', '', f'{len(wars)}'])
            cat_war.setData(0, ROLE_KIND, 'cat')
            _set_sdat(cat_war)
            for wid, name, cnt in wars:
                waves = sdat_waves(sdat, wid)
                lonely = sum(1 for w in waves if not w.banks)
                it = QTreeWidgetItem([name, str(wid), f'{cnt} waves' + (f', {lonely} in no bank' if lonely else '')])
                it.setData(0, ROLE_KIND, 'war')
                it.setData(0, ROLE_INDEX, wid)
                _set_sdat(it)
                # each wave as the archive stores it, before any instrument's pitch, volume or envelope
                for w in waves:
                    child = QTreeWidgetItem([f'WAVE_{w.index:03d}', str(w.index), stored_wave_info(w)])
                    child.setData(0, ROLE_KIND, 'swav')
                    child.setData(0, ROLE_INDEX, wid)
                    child.setData(0, ROLE_LAYER, w.index)
                    child.setData(0, ROLE_ARC, w)
                    _set_sdat(child)
                    it.addChild(child)
                cat_war.addChild(it)
            sdat_root.addChild(cat_war)

            self.tree.addTopLevelItem(sdat_root)
            if single:
                sdat_root.setExpanded(True)

    def _fill_tree_ctr(self, sdat_key, label, arch, single):
        """Builds the tree of one 3DS CSAR archive."""
        root = QTreeWidgetItem([label, '', ''])
        root.setData(0, ROLE_KIND, 'csar')
        root.setData(0, ROLE_SDAT, sdat_key)
        root.setFlags(root.flags() & ~Qt.ItemIsSelectable)

        def add_centry(parent, folder, s, info=''):
            """Adds a 3DS sound item under a folder, with one child per stereo layer of a stream."""
            it = QTreeWidgetItem([s.name, str(s.index), info])
            it.setData(0, ROLE_KIND, 'centry')
            it.setData(0, ROLE_ARC, folder)
            it.setData(0, ROLE_INDEX, s.index)
            it.setData(0, ROLE_SDAT, sdat_key)
            self._item_index[(sdat_key, 'ctr', s.index)] = it
            parent.addChild(it)
            # multi-channel streams hold one stereo layer per channel pair
            layers = stream_layers(arch, s) if arch.kind_label(s) == 'strm' else 1
            for k in range(layers if layers > 1 else 0):
                child = QTreeWidgetItem([f'c{2 * k}-{2 * k + 1}', '', ''])
                child.setData(0, ROLE_KIND, 'cstrmlayer')
                child.setData(0, ROLE_ARC, folder)
                child.setData(0, ROLE_INDEX, s.index)
                child.setData(0, ROLE_LAYER, k)
                child.setData(0, ROLE_SDAT, sdat_key)
                self._item_index[(sdat_key, 'ctr', s.index, k)] = child
                it.addChild(child)

        def add_layers(it, folder, s, count):
            """Adds one child per draw of a request or variant of an event or a sequence, named like a stream's channel pairs and saying what it picks."""
            for k in range(count if count > 1 else 0):
                child = QTreeWidgetItem([layer_label(arch, s, k), '', arch.layer_label(s, k)])
                child.setData(0, ROLE_KIND, 'cstrmlayer')
                child.setData(0, ROLE_ARC, folder)
                child.setData(0, ROLE_INDEX, s.index)
                child.setData(0, ROLE_LAYER, k)
                child.setData(0, ROLE_SDAT, sdat_key)
                self._item_index[(sdat_key, 'ctr', s.index, k)] = child
                it.addChild(child)

        def add_request(parent, folder, s):
            """Adds a SREQ request under its table, with one child per draw when its program draws among weighted regions."""
            info = arch.request_info(s)
            bank = info[3] if info is not None else None
            add_centry(parent, folder, s, '' if bank is None else f'bank {bank:03d}')
            add_layers(parent.child(parent.childCount() - 1), folder, s, arch.request_variants(s))

        def add_event(parent, folder, s):
            """Adds a Wwise event under its bank, with one child per variant when the game's variables or random picks change what it plays."""
            variants = arch.request_variants(s)
            add_centry(parent, folder, s, f'{variants} variants' if variants > 1 else '')
            add_layers(parent.child(parent.childCount() - 1), folder, s, variants)

        def add_sequence(parent, folder, s):
            """Adds a sequence under its sound set, with one child per variant when its random choices change what it plays."""
            variants = arch.request_variants(s)
            info = bank_info(s)
            if variants > 1:
                info = f'{info}, {variants} variants' if info else f'{variants} variants'
            add_centry(parent, folder, s, info)
            add_layers(parent.child(parent.childCount() - 1), folder, s, variants)

        def bank_info(s):
            """Returns the info text for the bank references of a CSEQ."""
            banks = [b for b in s.bank_ids if b != 0xFFFFFF]
            if not banks:
                return ''
            if len(banks) == 1:
                return f'bank {banks[0]}'
            return 'banks ' + ', '.join(str(b) for b in banks)

        def add_kind_category(title, kfilter):
            """Adds a category of one sound kind to the root and returns its set count."""
            groups = [(folder, [s for s in members if s.kind == kfilter]) for folder, members in arch.folders.items() if not is_loose_folder(folder)]
            groups = [(f, m) for f, m in groups if m]
            if not groups:
                return 0
            cat = QTreeWidgetItem([title, '', f'{len(groups)}'])
            cat.setData(0, ROLE_KIND, 'cat')
            cat.setData(0, ROLE_SDAT, sdat_key)
            for folder, members in groups:
                idx, setname = self._ctr_folder_parts(arch, folder)
                unused = arch.count_unused(members) if kfilter == 'sequence' else 0
                top = QTreeWidgetItem([setname, '' if idx is None else f'{idx:03d}', f'{len(members)} entries' + unused_suffix(unused)])
                top.setData(0, ROLE_KIND, 'carc')
                top.setData(0, ROLE_ARC, folder)
                top.setData(0, ROLE_KFILTER, kfilter)
                top.setData(0, ROLE_SDAT, sdat_key)
                for s in members:
                    if kfilter == 'sequence':
                        add_sequence(top, folder, s)
                    else:
                        add_centry(top, folder, s)
                cat.addChild(top)
            root.addChild(cat)
            return len(groups)

        n_seq_sets = add_kind_category('Sequence Sounds (CSEQ)', 'sequence')
        n_wsd_sets = add_kind_category('Wave Sounds (CWSD)', 'wave')

        loose_parts = []
        for key, (prefix, title, table_kind, _table_noun, noun, _entry) in CTR_LOOSE_FOLDERS.items():
            tables = [k for k in arch.folders if k.startswith(prefix)]
            rest = arch.folders.get(key, [])
            if not tables and not rest:
                continue
            keys = tables + ([key] if rest else [])
            count = len({s.index for k in keys for s in arch.folders[k]})
            formats = ', '.join(sorted({f for k in keys for f in arch.folder_format(k).split(', ') if f}))
            short = table_kind.split()[-1].strip('()')
            if key == 'SREQ':
                loose_parts.append(f'{len(tables)} {short}, {count} requests')
            elif key == 'WEVT':
                loose_parts.append(f'{len(tables)} {short}, {count} events')
            elif tables:
                loose_parts.append(f'{len(tables)} {short}, {count} {formats} {noun}')
            else:
                loose_parts.append(f'{count} {formats}')
            if not tables:
                cat_strm = QTreeWidgetItem([f'{title} ({formats})', '', f'{count}'])
                cat_strm.setData(0, ROLE_KIND, 'cstrmcat')
                cat_strm.setData(0, ROLE_ARC, key)
                cat_strm.setData(0, ROLE_SDAT, sdat_key)
                if not arch.has_csar:
                    # loose streams share one flat folder, sorted by directory and name
                    for s in sorted(rest, key=lambda x: (arch.stream_dir(x.index), x.name)):
                        add_centry(cat_strm, key, s, arch.stream_dir(s.index).lstrip('/'))
                else:
                    for s in rest:
                        add_centry(cat_strm, key, s)
                root.addChild(cat_strm)
                continue
            # the game's tables group the sounds, each table a node like a sound set
            cat = QTreeWidgetItem([title if '(' in title else f'{title} ({formats})', '', f'{len(tables)}'])
            cat.setData(0, ROLE_KIND, 'cat')
            cat.setData(0, ROLE_SDAT, sdat_key)
            for k in keys:
                members = arch.folders[k]
                idx = arch.folder_ids.get(k)
                node = QTreeWidgetItem([k[len(prefix):] if k != key else 'Ungrouped', '' if idx is None else f'{idx:03d}', counted(len(members), noun)])
                node.setData(0, ROLE_KIND, 'ctable')
                node.setData(0, ROLE_ARC, k)
                node.setData(0, ROLE_SDAT, sdat_key)
                for s in members:
                    if key == 'SREQ':
                        add_request(node, k, s)
                    elif key == 'WEVT':
                        add_event(node, k, s)
                    else:
                        add_centry(node, k, s)
                cat.addChild(node)
            root.addChild(cat)

        def war_info(i):
            """Returns the wave count of a CWAR, or an empty string when unresolved."""
            try:
                return f'{arch.war_wave_count(i)} waves'
            except (LookupError, ValueError):
                return ''

        def bank_info_wars(i):
            """Returns the info text for the wave archives of a bank."""
            wars = self._ctr_bank_wars(arch, i)
            if not wars:
                return ''
            return 'wave archives ' + ', '.join(str(w) for w in wars)

        banks = arch.banks
        if banks:
            cat_bank = QTreeWidgetItem(['Banks (CBNK)', '', f'{len(banks)}'])
            cat_bank.setData(0, ROLE_KIND, 'cat')
            cat_bank.setData(0, ROLE_SDAT, sdat_key)
            for i, (_file_id, name) in enumerate(banks):
                it = QTreeWidgetItem([name or f'BANK_{i}', str(i), bank_info_wars(i)])
                it.setData(0, ROLE_KIND, 'cbank')
                it.setData(0, ROLE_INDEX, i)
                it.setData(0, ROLE_SDAT, sdat_key)
                cat_bank.addChild(it)
            root.addChild(cat_bank)

        wars = arch.wars
        if wars:
            cat_war = QTreeWidgetItem(['Wave Archives (CWAR)', '', f'{len(wars)}'])
            cat_war.setData(0, ROLE_KIND, 'cat')
            cat_war.setData(0, ROLE_SDAT, sdat_key)
            for i, _file_id in enumerate(wars):
                waves = ctr_waves(arch, i)
                lonely = sum(1 for w in waves if stored_wave_unused(w))
                info = war_info(i)
                it = QTreeWidgetItem([f'WAR_{i:03d}', str(i), info + (f', {lonely} in no {CTR_WAVE_PLAYERS}' if info and lonely else '')])
                it.setData(0, ROLE_KIND, 'cwarv')
                it.setData(0, ROLE_INDEX, i)
                it.setData(0, ROLE_SDAT, sdat_key)
                # each wave as the archive stores it, before any instrument's pitch, volume or envelope
                for w in waves:
                    child = QTreeWidgetItem([f'WAVE_{w.index:03d}', str(w.index), stored_wave_info(w, CTR_WAVE_PLAYERS)])
                    child.setData(0, ROLE_KIND, 'cwav')
                    child.setData(0, ROLE_INDEX, i)
                    child.setData(0, ROLE_LAYER, w.index)
                    child.setData(0, ROLE_ARC, w)
                    child.setData(0, ROLE_SDAT, sdat_key)
                    it.addChild(child)
                cat_war.addChild(it)
            root.addChild(cat_war)

        c = arch.counts()
        parts = []
        if n_seq_sets:
            parts.append(f'{n_seq_sets} CSEQ, {c["seq"]} entries')
        if n_wsd_sets:
            parts.append(f'{n_wsd_sets} CWSD, {c["wsd"]} entries')
        parts.extend(loose_parts)
        if banks:
            parts.append(f'{len(banks)} CBNK')
        if wars:
            parts.append(f'{len(wars)} CWAR')
        root.setText(2, ', '.join(parts))

        self.tree.addTopLevelItem(root)
        if single:
            root.setExpanded(True)

    def _fill_tree_sbin(self, sdat_key, label, arch):
        """Builds the tree of sample bank files: one category per file, one item per sample."""
        root = QTreeWidgetItem([label, '', ''])
        root.setData(0, ROLE_KIND, 'sbin')
        root.setData(0, ROLE_SDAT, sdat_key)
        root.setFlags(root.flags() & ~Qt.ItemIsSelectable)
        for name, members in arch.folders.items():
            looping = sum(1 for e in members if e.looping)
            cat = QTreeWidgetItem([f'{name} (BIN)', '', f'{len(members)}'])
            cat.setData(0, ROLE_KIND, 'sbcat')
            cat.setData(0, ROLE_ARC, name)
            cat.setData(0, ROLE_SDAT, sdat_key)
            cat.setToolTip(2, f'{"streamed" if members and members[0].streamed else "loaded"}, {looping} looping')
            for e in members:
                it = QTreeWidgetItem([e.name, str(e.index), sbin_format(e) + (', loop' if e.looping else '')])
                it.setData(0, ROLE_KIND, 'sbent')
                it.setData(0, ROLE_ARC, name)
                it.setData(0, ROLE_INDEX, e.index)
                it.setData(0, ROLE_LAYER, e.file)
                it.setData(0, ROLE_SDAT, sdat_key)
                self._item_index[(sdat_key, 'sbin', e.file, e.index)] = it
                cat.addChild(it)
            root.addChild(cat)
        files = arch.files
        root.setText(2, f'{len(arch.sounds)} samples, {len(files)} bank files')
        self.tree.addTopLevelItem(root)
        root.setExpanded(True)

    def _current_sbin_entry(self):
        """Returns (archive, sdat_key, entry) for the current bank file sample, or three Nones."""
        it = self.tree.currentItem()
        if it is None or not self._sdats or it.data(0, ROLE_KIND) != 'sbent':
            return None, None, None
        sk = self._sdat_key_for(it)
        arch = self._sdats[sk][1]
        return arch, sk, arch.folders[it.data(0, ROLE_ARC)][it.data(0, ROLE_INDEX)]

    def _fill_tree_sdfd(self, sdat_key, label, arch, single):
        """Builds the tree of SDFD sound data: sounds by kind then block, each variant a child, then the banks of each block."""
        root = QTreeWidgetItem([label, '', ''])
        root.setData(0, ROLE_KIND, 'sdfd')
        root.setData(0, ROLE_SDAT, sdat_key)
        root.setFlags(root.flags() & ~Qt.ItemIsSelectable)
        folders = arch.folders
        for kind, (title, _sound, prefix) in SDFD_KINDS.items():
            keys = [k for k in folders if k.startswith(prefix + '/')]
            if not keys:
                continue
            cat = QTreeWidgetItem([title, '', f'{len(keys)}'])
            cat.setData(0, ROLE_KIND, 'cat')
            cat.setData(0, ROLE_SDAT, sdat_key)
            for key in keys:
                members = folders[key]
                block = int(key.split('/')[1])
                node = QTreeWidgetItem([sdfd_block_name(block), f'{block:03d}', f'{len(members)} entries'])
                node.setData(0, ROLE_KIND, 'sfblk')
                node.setData(0, ROLE_ARC, key)
                node.setData(0, ROLE_INDEX, block)
                node.setData(0, ROLE_SDAT, sdat_key)
                for s in members:
                    labels = s.variants
                    it = QTreeWidgetItem([s.name, str(s.index), sdfd_bank_info(s.banks(0))])
                    it.setData(0, ROLE_KIND, 'sfsnd')
                    it.setData(0, ROLE_ARC, key)
                    it.setData(0, ROLE_INDEX, s.index)
                    it.setData(0, ROLE_SDAT, sdat_key)
                    self._item_index[(sdat_key, 'sdfd', s.index)] = it
                    for k, text in enumerate(labels if len(labels) > 1 else []):
                        child = QTreeWidgetItem([f'v{k}', '', text])
                        child.setData(0, ROLE_KIND, 'sfvar')
                        child.setData(0, ROLE_ARC, key)
                        child.setData(0, ROLE_INDEX, s.index)
                        child.setData(0, ROLE_LAYER, k)
                        child.setData(0, ROLE_SDAT, sdat_key)
                        self._item_index[(sdat_key, 'sdfd', s.index, k)] = child
                        it.addChild(child)
                    node.addChild(it)
                cat.addChild(node)
            root.addChild(cat)
        blocks = arch.blocks
        cat_bank = QTreeWidgetItem(['Banks (SDFD)', '', f'{len(blocks)}'])
        cat_bank.setData(0, ROLE_KIND, 'cat')
        cat_bank.setData(0, ROLE_SDAT, sdat_key)
        for block, _sounds, banks, _instruments in blocks:
            node = QTreeWidgetItem([sdfd_block_name(block), f'{block:03d}', counted(banks, 'banks')])
            node.setData(0, ROLE_KIND, 'sfbank')
            node.setData(0, ROLE_INDEX, block)
            node.setData(0, ROLE_SDAT, sdat_key)
            for bank, members in enumerate(arch.banks(block)):
                number = sdfd_bank_number(block, bank)
                samples = sum(1 for m in members if m[2] is not None)
                bank_item = QTreeWidgetItem([f'BANK_{number}', str(number), f'{counted(len(members), "instruments")}, {counted(samples, "samples")}'])
                bank_item.setData(0, ROLE_KIND, 'sfbankn')
                bank_item.setData(0, ROLE_INDEX, block)
                bank_item.setData(0, ROLE_LAYER, bank)
                bank_item.setData(0, ROLE_SDAT, sdat_key)
                for position, (itype, _root_note, offset, fmt, rate, looping) in enumerate(members):
                    text = SDFD_INSTRUMENT.get(itype, f'type {itype}')
                    if offset is not None:
                        text = sdfd_sample_format(fmt, rate) + (', loop' if looping else '')
                    inst = QTreeWidgetItem([f'INST_{position:03d}', str(position), text])
                    inst.setData(0, ROLE_KIND, 'sfinst')
                    inst.setData(0, ROLE_INDEX, block)
                    inst.setData(0, ROLE_LAYER, offset)
                    inst.setData(0, ROLE_ARC, (bank, position, itype, fmt, rate))
                    inst.setData(0, ROLE_SDAT, sdat_key)
                    bank_item.addChild(inst)
                node.addChild(bank_item)
            cat_bank.addChild(node)
        root.addChild(cat_bank)
        # every sample a block stores, those no instrument plays included
        pools = [(block, sdfd_waves(arch, block)) for block, *_rest in blocks]
        pools = [(block, waves) for block, waves in pools if waves]
        if pools:
            cat_smp = QTreeWidgetItem(['Samples (SDFD)', '', f'{len(pools)}'])
            cat_smp.setData(0, ROLE_KIND, 'cat')
            cat_smp.setData(0, ROLE_SDAT, sdat_key)
            for block, waves in pools:
                lonely = sum(1 for w in waves if not w.banks)
                node = QTreeWidgetItem([sdfd_block_name(block), f'{block:03d}', counted(len(waves), 'samples') + (f', {lonely} in no bank' if lonely else '')])
                node.setData(0, ROLE_KIND, 'sfpool')
                node.setData(0, ROLE_INDEX, block)
                node.setData(0, ROLE_SDAT, sdat_key)
                for w in waves:
                    child = QTreeWidgetItem([f'SAMPLE_{w.index:03d}', str(w.index), stored_wave_info(w)])
                    child.setData(0, ROLE_KIND, 'sfsmp')
                    child.setData(0, ROLE_INDEX, block)
                    child.setData(0, ROLE_LAYER, w.offset)
                    child.setData(0, ROLE_ARC, w)
                    child.setData(0, ROLE_SDAT, sdat_key)
                    node.addChild(child)
                cat_smp.addChild(node)
            root.addChild(cat_smp)
        c = arch.counts()
        root.setText(2, f'{c["music"]} music sequences, {c["jingle"]} jingles, {c["sfx"]} sound effects, {len(blocks)} blocks')
        self.tree.addTopLevelItem(root)
        if single:
            root.setExpanded(True)

    def _fill_tree_dse(self, sdat_key, label, arch, single):
        """Builds the tree of one DSE archive, grouped by sound type."""
        root = QTreeWidgetItem([label, '', ''])
        root.setData(0, ROLE_KIND, 'dse')
        root.setData(0, ROLE_SDAT, sdat_key)
        root.setFlags(root.flags() & ~Qt.ItemIsSelectable)

        for title, folder in (('Sequences (SMDL)', 'SEQ'), ('Sound Effects (SEDL)', 'SFX'), ('Streams (SADL)', 'STRM')):
            members = arch.folders.get(folder)
            if not members:
                continue
            unused = sum(1 for s in members if s.unused)
            cat = QTreeWidgetItem([title, '', f'{len(members)}'])
            cat.setData(0, ROLE_KIND, 'dseqcat')
            cat.setData(0, ROLE_ARC, folder)
            cat.setData(0, ROLE_SDAT, sdat_key)
            if unused:
                # the category row itself carries the unused count
                cat.setText(2, f'{len(members)}' + unused_suffix(unused))
            for s in members:
                detail = '' if s.kind == 'stream' else f'bank {s.bank_name}'
                it = QTreeWidgetItem([s.name, str(s.index), detail])
                it.setData(0, ROLE_KIND, 'dseq')
                it.setData(0, ROLE_ARC, folder)
                it.setData(0, ROLE_INDEX, s.index)
                it.setData(0, ROLE_SDAT, sdat_key)
                self._item_index[(sdat_key, 'dse', s.index)] = it
                cat.addChild(it)
            root.addChild(cat)

        cat_bank = QTreeWidgetItem(['Sample Banks (SWDL)', '', f'{len(arch.sample_banks)}'])
        cat_bank.setData(0, ROLE_KIND, 'cat')
        cat_bank.setData(0, ROLE_SDAT, sdat_key)
        display = arch.display
        for key, count in sorted(arch.sample_banks.items(), key=lambda kv: display.get(kv[0], kv[0])):
            samples = dse_waves(arch, key)
            lonely = sum(1 for w in samples if stored_wave_unused(w))
            it = QTreeWidgetItem([display.get(key, key), '', f'{count} samples' + (f', {lonely} in no {DSE_SAMPLE_PLAYERS}' if lonely else '')])
            it.setData(0, ROLE_KIND, 'dbank')
            it.setData(0, ROLE_ARC, key)
            it.setData(0, ROLE_SDAT, sdat_key)
            # each sample as the bank stores it, before any program's pitch, volume or envelope
            for w in samples:
                child = QTreeWidgetItem([f'SAMPLE_{w.index:03d}', str(w.index), stored_wave_info(w, DSE_SAMPLE_PLAYERS)])
                child.setData(0, ROLE_KIND, 'dsmp')
                child.setData(0, ROLE_ARC, key)
                child.setData(0, ROLE_LAYER, w.index)
                child.setData(0, ROLE_INDEX, w)
                child.setData(0, ROLE_SDAT, sdat_key)
                it.addChild(child)
            cat_bank.addChild(it)
        root.addChild(cat_bank)

        cat_pre = QTreeWidgetItem(['Preset Banks (SWDL)', '', f'{len(arch.presets)}'])
        cat_pre.setData(0, ROLE_KIND, 'cat')
        cat_pre.setData(0, ROLE_SDAT, sdat_key)
        for key, count in sorted(arch.presets.items(), key=lambda kv: display.get(kv[0], kv[0])):
            it = QTreeWidgetItem([display.get(key, key), '', f'{count} programs'])
            it.setData(0, ROLE_KIND, 'dpre')
            it.setData(0, ROLE_ARC, key)
            it.setData(0, ROLE_SDAT, sdat_key)
            cat_pre.addChild(it)
        root.addChild(cat_pre)

        c = arch.counts()
        parts = []
        if c['seq']:
            parts.append(f'{c["seq"]} SMDL')
        if c['sfx']:
            parts.append(f'{c["sfx"]} SEDL')
        if c['stream']:
            parts.append(f'{c["stream"]} SADL')
        parts.append(f'{len(arch.sample_banks)} sample banks')
        parts.append(f'{len(arch.presets)} presets')
        root.setText(2, ', '.join(parts))
        self.tree.addTopLevelItem(root)
        if single:
            root.setExpanded(True)

    def _update_status_and_title(self):
        """Shows the sound totals of the loaded archives in the status bar and the window title."""
        if not self._sdats:
            return
        total_sounds = 0
        total_sseq = 0
        total_strm = 0
        n_sdats = len(self._sdats)
        for _label, sdat in self._sdats.values():
            if isinstance(sdat, (CtrArchive, DseArchive, SdfdArchive, SbinArchive)):
                total_sounds += len(sdat.sounds)
                continue
            total_sounds += sum(c for _i, _n, c in sdat.seqarc_list)
            total_sseq += len(sdat.sequence_list)
            total_strm += len(sdat.stream_list)
        base = os.path.basename(self._sdat_path or '')
        all_ctr = all(isinstance(o, (CtrArchive, DseArchive, SdfdArchive, SbinArchive)) for _l, o in self._sdats.values())
        if all_ctr:
            self.statusBar().showMessage(f'{base} - {total_sounds} sounds.')
        else:
            parts = [f'{total_sounds} sounds']
            if total_sseq:
                parts.append(f'{total_sseq} music sequences')
            if total_strm:
                parts.append(f'{total_strm} streams')
            head = f'{n_sdats} SDATs, ' if n_sdats > 1 else ''
            self.statusBar().showMessage(f'{base} - {head}{", ".join(parts)}.')
        self.setWindowTitle(f'DualRip - {base}' if base else 'DualRip')

    def _apply_filter(self, text):
        """Hides the tree items that do not match the filter text and collects the matches."""
        text = text.strip().lower()
        matches = []

        def filter_children(item):
            """Hides the children that do not match and returns how many stay visible."""
            visible = 0
            for j in range(item.childCount()):
                child = item.child(j)
                if child.childCount():
                    sub = filter_children(child)
                    child.setHidden(bool(text) and sub == 0)
                    if text and sub:
                        child.setExpanded(True)
                    visible += sub
                else:
                    match = not text or text in child.text(0).lower()
                    child.setHidden(not match)
                    if text and match:
                        matches.append(child)
                    visible += match
            return visible

        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            vis = filter_children(top)
            top.setHidden(bool(text) and vis == 0)
            if text and vis:
                top.setExpanded(True)

        if text:
            self.tree.clearSelection()
            for it in matches:
                it.setSelected(True)
            if matches:
                self.tree.scrollToItem(matches[0])
            n = len(matches)
            self.statusBar().showMessage(f'{n} match' + ('' if n == 1 else 'es'))
        else:
            self._update_status_and_title()

    def _sdat_for(self, it):
        """Returns the SdatFile that owns the tree item, or None."""
        key = it.data(0, ROLE_SDAT)
        if key is not None and key in self._sdats:
            return self._sdats[key][1]
        return None

    def _sdat_key_for(self, it):
        return it.data(0, ROLE_SDAT)

    def _current_playable(self):
        """Returns (sdat, sdat_key, seqarc, entry) for the current item, or four Nones."""
        it = self.tree.currentItem()
        if it is None or not self._sdats:
            return None, None, None, None
        sdat = self._sdat_for(it)
        if sdat is None:
            return None, None, None, None
        kind = it.data(0, ROLE_KIND)
        if kind == 'entry':
            seqarc = sdat.seqarc(it.data(0, ROLE_ARC))
            return sdat, self._sdat_key_for(it), seqarc, seqarc.entries[it.data(0, ROLE_INDEX)]
        if kind == 'seq':
            seqarc = sdat.sequence(it.data(0, ROLE_INDEX))
            return sdat, self._sdat_key_for(it), seqarc, seqarc.entries[0]
        return None, None, None, None

    def _current_stream(self):
        """Returns (sdat, sdat_key, stream_id, name) for the current STRM item, or four Nones."""
        it = self.tree.currentItem()
        if it is None or not self._sdats or it.data(0, ROLE_KIND) != 'strm':
            return None, None, None, None
        sdat = self._sdat_for(it)
        if sdat is None:
            return None, None, None, None
        return sdat, self._sdat_key_for(it), it.data(0, ROLE_INDEX), it.text(0)

    def _strm_cache_key(self, sk, stream_id):
        return (self._generation, sk, 'strm', stream_id)

    def _current_ctr_sound(self):
        """Returns (archive, sdat_key, sound) for the current 3DS item, or three Nones."""
        it = self.tree.currentItem()
        if it is None or not self._sdats or it.data(0, ROLE_KIND) not in ('centry', 'cstrmlayer'):
            return None, None, None
        sk = self._sdat_key_for(it)
        arch = self._sdats[sk][1]
        return arch, sk, arch.sound(it.data(0, ROLE_INDEX))

    def _current_ctr_layer(self):
        """Returns the stereo layer of the current 3DS stream item or the draw of the current request, or None."""
        it = self.tree.currentItem()
        if it is None or it.data(0, ROLE_KIND) != 'cstrmlayer':
            return None
        return it.data(0, ROLE_LAYER)

    def _ctr_cache_key(self, sk, sound, layer=None):
        return (self._generation, sk, 'ctr', sound.index, self.settings['rate'], layer)

    def _current_dse_sound(self):
        """Returns (archive, sdat_key, entry) for the current DSE item, or three Nones."""
        it = self.tree.currentItem()
        if it is None or not self._sdats or it.data(0, ROLE_KIND) != 'dseq':
            return None, None, None
        sk = self._sdat_key_for(it)
        arch = self._sdats[sk][1]
        return arch, sk, arch.sound(it.data(0, ROLE_INDEX))

    def _current_sdfd_sound(self):
        """Returns (archive, sdat_key, sound, variant) for the current SDFD sound or variant item, or four Nones."""
        it = self.tree.currentItem()
        if it is None or not self._sdats or it.data(0, ROLE_KIND) not in ('sfsnd', 'sfvar'):
            return None, None, None, None
        sk = self._sdat_key_for(it)
        arch = self._sdats[sk][1]
        variant = it.data(0, ROLE_LAYER) if it.data(0, ROLE_KIND) == 'sfvar' else None
        return arch, sk, arch.sound(it.data(0, ROLE_INDEX)), variant

    def _sdfd_cache_key(self, sk, sound, variant):
        return (self._generation, sk, 'sdfd', sound.index, variant, self.settings['rate'])

    def _dse_cache_key(self, sk, entry):
        return (self._generation, sk, 'dse', entry.index, DSE_RATE)

    def _current_key(self):
        """Returns the cache key of the current playable item, or None."""
        _sd, sk, seqarc, entry = self._current_playable()
        if entry is not None:
            return self._cache_key(sk, seqarc, entry, self._current_ds_variant())
        _arch, sk, sound = self._current_ctr_sound()
        if sound is not None:
            return self._ctr_cache_key(sk, sound, self._current_ctr_layer())
        _arch, sk, dentry = self._current_dse_sound()
        if dentry is not None:
            return self._dse_cache_key(sk, dentry)
        _arch, sk, fsound, fvariant = self._current_sdfd_sound()
        if fsound is not None:
            return self._sdfd_cache_key(sk, fsound, fvariant)
        _arch, sk, sentry = self._current_sbin_entry()
        if sentry is not None:
            return (self._generation, sk, 'sbin', sentry.file, sentry.index)
        it = self.tree.currentItem()
        if it is not None and it.data(0, ROLE_KIND) in ('sfinst', 'sfsmp') and it.data(0, ROLE_LAYER) is not None:
            return (self._generation, self._sdat_key_for(it), 'sdfdsample', it.data(0, ROLE_INDEX), it.data(0, ROLE_LAYER))
        if it is not None and it.data(0, ROLE_KIND) in ('swav', 'cwav'):
            return (self._generation, self._sdat_key_for(it), it.data(0, ROLE_KIND), it.data(0, ROLE_INDEX), it.data(0, ROLE_LAYER))
        if it is not None and it.data(0, ROLE_KIND) == 'dsmp':
            return (self._generation, self._sdat_key_for(it), 'dsmp', it.data(0, ROLE_ARC), it.data(0, ROLE_LAYER))
        _sd, sk, stream_id, _nm = self._current_stream()
        if stream_id is not None:
            return self._strm_cache_key(sk, stream_id)
        return None

    def _selection_changed(self, *_):
        """Updates the details panel and the player visibility for the selected tree item."""
        it = self.tree.currentItem()
        if it is None or not self._sdats:
            return
        sdat = self._sdat_for(it)
        kind = it.data(0, ROLE_KIND)
        # a sound listed with its variants or mixes plays through them, the first being the whole sound
        listing = self._is_listing(it)
        self.player.setVisible(not listing and kind in ('entry', 'seq', 'centry', 'cstrmlayer', 'dseq', 'strm', 'sfsnd', 'sfvar', 'sfinst', 'sfsmp', 'swav', 'cwav', 'dsmp', 'sbent'))
        self._configure_channels(None if listing else kind)
        self._follow_audio()
        if kind in ('entry', 'seq') and isinstance(sdat, SdatFile):
            self._offer_track_mixes(sdat, kind, it)
        if self.channel_panel.is_live():
            # another mix of the playing sound, mix 0 included, applies to what plays
            self._on_channels_changed(*self.channel_panel.view())
        for lbl in (self.lbl_bank, self.lbl_format, self.lbl_volume, self.lbl_duration, self.lbl_loop, self.lbl_status):
            lbl.setText('-')
        shown_banks = []
        if kind in ('entry', 'seq'):
            _sd, sk, seqarc, entry = self._current_playable()
            self.lbl_name.setText(entry.name)
            if kind == 'entry':
                self.lbl_kind.setText('Sound effect (SSAR)')
                self.lbl_where.setText(f'{seqarc.arc_id:03d}  {seqarc.name}  [{entry.index}]')
            else:
                self.lbl_kind.setText('Music sequence (SSEQ)')
                self.lbl_where.setText(f'sequence {entry.index}')
            bank = str(entry.bank_id)
            if sdat is not None:
                bname = sdat.bank_name(entry.bank_id)
                if sdat.bank_is_null(entry.bank_id):
                    bank += ' (dynamic slot, resolved automatically)'
                elif bname:
                    bank += f' {bname}'
            self.lbl_bank.setText(bank)
            self.lbl_volume.setText(str(entry.volume))
            variant = self._current_ds_variant()
            if variant is not None:
                self.lbl_where.setText(f'{self.lbl_where.text()}, v{variant}')
            if it.data(0, ROLE_MIX) is not None:
                self.lbl_where.setText(f'{self.lbl_where.text()}, {it.text(0)} ({it.text(2)})')
            self._show_render(self._cache.get(self._cache_key(sk, seqarc, entry, variant)))
            if sdat is not None:
                shown_banks = [lambda p, b=entry.bank_id: self._fill_sdat_bank(p, sdat, b)]
        elif kind == 'strm':
            _sd, sk, stream_id, name = self._current_stream()
            self.lbl_name.setText(name)
            self.lbl_kind.setText('Stream (STRM)')
            self.lbl_where.setText(f'stream {stream_id}')
            try:
                strm = sdat.stream(stream_id)
            except (LookupError, ValueError):
                strm = None
            if strm is not None:
                self.lbl_format.setText(f'{strm.codec_name}, {strm.channels} ch, {strm.sample_rate} Hz')
            vol = next((v for i, _n, v in sdat.stream_list if i == stream_id), None)
            if vol is not None:
                self.lbl_volume.setText(str(vol))
            self._show_render(self._cache.get(self._strm_cache_key(sk, stream_id)))
        elif kind in ('centry', 'cstrmlayer'):
            arch, sk, sound = self._current_ctr_sound()
            kl = arch.kind_label(sound)
            layer = self._current_ctr_layer()
            self.lbl_name.setText(sound.name)
            key = it.data(0, ROLE_ARC)
            family = loose_folder_kind(key)
            if kl in ('req', 'evt'):
                self.lbl_kind.setText(KIND_TITLE[kl])
            elif family is not None:
                # loose files name their own format
                self.lbl_kind.setText(f'{CTR_LOOSE_FOLDERS[family][5]} ({arch.folder_format(key)})')
            else:
                self.lbl_kind.setText(KIND_TITLE[kl])
            idx, setname = self._ctr_folder_parts(arch, key)
            folder = arch.stream_dir(sound.index).lstrip('/')
            if idx is not None:
                where = f'{idx:03d} {setname} [{sound.index}]'
            elif folder:
                where = f'{folder} [{sound.index}]'
            else:
                where = f'{CTR_SOUND_NOUN[kl]} {sound.index}'
            if layer is not None:
                where += f', {layer_label(arch, sound, layer)}'
            self.lbl_where.setText(where)
            if kl == 'seq' and sound.bank_ids:
                shown = ', '.join(self._ctr_bank_label(arch, b) for b in sound.bank_ids if b != 0xFFFFFF)
                self.lbl_bank.setText(shown or '-')
                shown_banks = [lambda p, b=b: self._fill_ctr_bank(p, arch, b) for b in sound.bank_ids if b != 0xFFFFFF]
            if kl == 'strm':
                self.lbl_format.setText(self._stream_format_label(arch.stream_format(sound)))
                if family == 'SE' and idx is not None:
                    self.lbl_bank.setText(self._sndb_bank_label(arch, idx))
                    shown_banks = [lambda p, b=idx: self._fill_sndb_bank(p, arch, b)]
            if kl == 'wem':
                self.lbl_format.setText(self._stream_format_label(arch.stream_format(sound)))
            if kl in ('evt', 'wem') and idx is not None and family in ('WEVT', 'WBNK'):
                self.lbl_bank.setText(self._wwise_bank_label(arch, key))
                shown_banks = [lambda p, k=key: self._fill_wwise_bank(p, arch, k)]
            if kl == 'req':
                info = arch.request_info(sound)
                bank = info[3] if info is not None else None
                if bank is not None:
                    self.lbl_bank.setText(self._sndb_bank_label(arch, bank))
                    shown_banks = [lambda p, b=bank: self._fill_sndb_bank(p, arch, b)]
            if sound.volume is not None:
                self.lbl_volume.setText(str(sound.volume))
            self._show_render(self._cache.get(self._ctr_cache_key(sk, sound, layer)))
            if kl == 'strm' and layer is None:
                layers = stream_layers(arch, sound)
                if layers > 1:
                    info = arch.stream_info(sound)
                    if info.sample_rate:
                        dur = info.sample_count / info.sample_rate
                        self.lbl_duration.setText(f'{dur:.3f}s')
                        self.lbl_loop.setText(f'{info.loop_start / info.sample_rate:.3f}s - {dur:.3f}s' if info.loop_flag else 'none')
        elif kind == 'dseq':
            arch, sk, entry = self._current_dse_sound()
            self.lbl_name.setText(entry.name)
            self.lbl_kind.setText(DSE_KIND_LABEL[entry.kind])
            noun = {'seq': 'sequence', 'sfx': 'effect', 'stream': 'stream'}[entry.kind]
            self.lbl_where.setText(f'{noun} {entry.index}')
            if entry.kind == 'stream':
                info = entry.info
                self.lbl_format.setText(f'{info.codec_name}, {info.channels} ch, {info.sample_rate} Hz')
            else:
                self.lbl_bank.setText(entry.bank_name)
            self._show_render(self._cache.get(self._dse_cache_key(sk, entry)))
        elif kind in ('sfsnd', 'sfvar'):
            arch, sk, sound, variant = self._current_sdfd_sound()
            self.lbl_name.setText(sound.name)
            self.lbl_kind.setText(SDFD_KINDS[sound.kind][1])
            where = f'{sound.block:03d} {sdfd_block_name(sound.block)} [{sound.id}]'
            if variant is not None:
                where += f', v{variant}'
            self.lbl_where.setText(where)
            if sound.variants:
                banks = sound.banks(variant or 0)
                self.lbl_bank.setText(', '.join(f'{number} BANK_{number}' for number, _block, _bank in banks) or '-')
                shown_banks = [lambda p, b=b: self._fill_sdfd_bank(p, arch, *b) for b in banks]
            else:
                self.lbl_status.setText('no level block holds the programs it plays')
            self.lbl_volume.setText(str(sound.volume))
            self._show_render(self._cache.get(self._sdfd_cache_key(sk, sound, variant)))
        elif kind == 'sbent':
            _arch, sk, e = self._current_sbin_entry()
            self.lbl_name.setText(e.name)
            self.lbl_kind.setText('Stream (BIN)' if e.streamed else 'Sample (BIN)')
            self.lbl_where.setText(f'{e.file:03d} {e.file_name} [{e.index}]')
            self.lbl_format.setText(sbin_format(e))
            self.lbl_volume.setText(str(e.volume))
            self._show_render(self._cache.get(self._current_key()))
        elif kind == 'sbcat':
            arch = self._sdat_for(it)
            self.lbl_name.setText(it.text(0))
            self.lbl_kind.setText('Sample bank (BIN)')
            self.lbl_where.setText(f'{it.text(2)} samples')
            self.lbl_status.setText(it.toolTip(2))
        elif kind in ('sfblk', 'sfbank'):
            block = it.data(0, ROLE_INDEX)
            self.lbl_name.setText(it.text(0))
            self.lbl_kind.setText('Sound block (SDFD)')
            self.lbl_where.setText(f'block {block:03d}')
            self.lbl_status.setText(it.text(2))
        elif kind == 'sfbankn':
            block = it.data(0, ROLE_INDEX)
            self._fill_sdfd_bank(self.info, self._sdat_for(it), sdfd_bank_number(block, it.data(0, ROLE_LAYER)), block, it.data(0, ROLE_LAYER))
        elif kind == 'sfinst':
            arch = self._sdat_for(it)
            block = it.data(0, ROLE_INDEX)
            bank, position, itype, fmt, rate = it.data(0, ROLE_ARC)
            number = sdfd_bank_number(block, bank)
            self.lbl_name.setText(it.text(0))
            self.lbl_kind.setText(f'Instrument (SDFD), {SDFD_INSTRUMENT.get(itype, f"type {itype}")}')
            self.lbl_where.setText(f'bank {number}, block {block:03d} [{position}]')
            self.lbl_bank.setText(f'{number} BANK_{number}')
            shown_banks = [lambda p: self._fill_sdfd_bank(p, arch, number, block, bank)]
            if it.data(0, ROLE_LAYER) is not None:
                self.lbl_format.setText(sdfd_sample_format(fmt, rate))
                key = self._current_key()
                if key is not None:
                    self._show_render(self._cache.get(key))
        elif kind == 'dseqcat':
            arch = self._sdat_for(it)
            self.lbl_name.setText(it.text(0))
            folder = it.data(0, ROLE_ARC)
            self.lbl_kind.setText(DSE_COLLECTION_TITLE.get(folder, 'Sound collection'))
            count = it.text(2).split(',')[0] # the tree text may carry an unused-slot suffix
            self.lbl_where.setText(f'{count} {DSE_COLLECTION_NOUN.get(folder, "sounds")}')
            self.lbl_status.setText(f'from {arch.label}')
        elif kind == 'dsmp':
            arch = self._sdat_for(it)
            wave = it.data(0, ROLE_INDEX)
            key = it.data(0, ROLE_ARC)
            display = arch.display
            keys = arch.bank_keys
            self.lbl_name.setText(it.text(0))
            self.lbl_kind.setText('Sample (SWDL), as stored')
            self.lbl_where.setText(f'sample bank {display.get(key, key)}, sample {wave.index}, offset {wave.offset:#x}')
            presets = [display.get(keys[b], keys[b]) for b in wave.banks if b < len(keys)]
            self.lbl_bank.setText(', '.join(presets) or stored_wave_unused(wave, DSE_SAMPLE_PLAYERS))
            self.lbl_format.setText(stored_wave_format(wave))
            self._show_render(self._cache.get(self._current_key()))
        elif kind in ('dbank', 'dpre'):
            arch = self._sdat_for(it)
            tables = arch.sample_banks if kind == 'dbank' else arch.presets
            count = tables.get(it.data(0, ROLE_ARC))
            self.lbl_name.setText(it.text(0))
            self.lbl_kind.setText('Sample bank (SWDL)' if kind == 'dbank' else 'Instrument bank (SWDL)')
            if count is not None:
                self.lbl_where.setText(f'{count} samples' if kind == 'dbank' else f'{count} programs')
        elif kind == 'carc':
            arch = self._sdat_for(it)
            idx, _setname = self._ctr_folder_parts(arch, it.data(0, ROLE_ARC))
            self.lbl_name.setText(it.text(0))
            self.lbl_kind.setText('Sound set (CSAR)' if idx is not None else 'Sound collection (CSAR)')
            self.lbl_where.setText(f'sound set {idx:03d}' if idx is not None else 'ungrouped')
            self.lbl_status.setText(it.text(2))
        elif kind == 'cstrmcat':
            _prefix, _title, collection, _table, noun, _entry = CTR_LOOSE_FOLDERS[it.data(0, ROLE_ARC)]
            self.lbl_name.setText(it.text(0))
            self.lbl_kind.setText(collection)
            self.lbl_where.setText(f'{it.text(2)} {noun}')
            if sdat is not None:
                sk = self._sdat_key_for(it)
                lbl = self._sdats[sk][0] if sk in self._sdats else ''
                self.lbl_status.setText(f'from {lbl}' if lbl else f'select to export all {noun}')
        elif kind == 'ctable':
            arch = self._sdat_for(it)
            key = it.data(0, ROLE_ARC)
            family = loose_folder_kind(key)
            _prefix, _title, table_kind, table_noun, _noun, _entry = CTR_LOOSE_FOLDERS[family]
            idx = arch.folder_ids.get(key)
            self.lbl_name.setText(it.text(0))
            self.lbl_kind.setText(table_kind if idx is not None else 'Sound collection')
            self.lbl_where.setText(f'{table_noun} {idx:03d}' if idx is not None else 'ungrouped')
            if family not in ('SREQ', 'WEVT'):
                self.lbl_format.setText(arch.folder_format(key))
            self.lbl_status.setText(it.text(2))
            if family == 'SE' and idx is not None:
                self._fill_sndb_bank(self.info, arch, idx)
            elif family in ('WEVT', 'WBNK') and idx is not None:
                self._fill_wwise_bank(self.info, arch, key)
            elif family == 'SREQ' and idx is not None:
                numbers = self._request_table_banks(arch, key)
                if numbers:
                    self.lbl_bank.setText(', '.join(self._sndb_bank_label(arch, b) for b in numbers))
                    shown_banks = [lambda p, b=b: self._fill_sndb_bank(p, arch, b) for b in numbers]
        elif kind == 'cbank':
            self._fill_ctr_bank(self.info, self._sdat_for(it), it.data(0, ROLE_INDEX))
        elif kind == 'cwarv':
            self.lbl_name.setText(it.text(0))
            self.lbl_kind.setText('Wave archive (CWAR)')
            self.lbl_where.setText(f'wave archive {it.text(1)}')
            self.lbl_status.setText(it.text(2))
        elif kind == 'csar':
            self.lbl_name.setText(it.text(0))
            self.lbl_kind.setText('CSAR container (3DS)')
            self.lbl_where.setText(it.text(2))
        elif kind == 'arc':
            if sdat is not None:
                arc_id = it.data(0, ROLE_ARC)
                seqarc = sdat.seqarc(arc_id)
                self.lbl_name.setText(seqarc.name)
                self.lbl_kind.setText('Sequence archive (SSAR)')
                self.lbl_where.setText(f'archive {arc_id:03d}')
                self.lbl_status.setText(it.text(2))
        elif kind == 'seqcat':
            self.lbl_name.setText('Sequences (SSEQ)')
            self.lbl_kind.setText('Music sequence collection')
            self.lbl_where.setText(f'{it.text(2)} sequences')
            if sdat is not None:
                sk = self._sdat_key_for(it)
                lbl = self._sdats[sk][0] if sk in self._sdats else ''
                self.lbl_status.setText(f'from {lbl}' if lbl else 'select to export all music')
        elif kind == 'strmcat':
            self.lbl_name.setText('Streams (STRM)')
            self.lbl_kind.setText('Stream collection')
            self.lbl_where.setText(f'{it.text(2)} streams')
            if sdat is not None:
                sk = self._sdat_key_for(it)
                lbl = self._sdats[sk][0] if sk in self._sdats else ''
                self.lbl_status.setText(f'from {lbl}' if lbl else 'select to export all streams')
        elif kind == 'bank':
            if sdat is not None:
                self._fill_sdat_bank(self.info, sdat, it.data(0, ROLE_INDEX))
        elif kind == 'swav':
            wave = it.data(0, ROLE_ARC)
            war = it.data(0, ROLE_INDEX)
            war_name = it.parent().text(0) if it.parent() is not None else f'SWAR_{war}'
            self.lbl_name.setText(it.text(0))
            self.lbl_kind.setText('Wave (SWAR), as stored')
            self.lbl_where.setText(f'wave archive {war} {war_name}, wave {wave.index}')
            names = {bid: name for bid, name, _w in sdat.bank_list}
            self.lbl_bank.setText(', '.join(f'{b} {names.get(b) or ""}'.strip() for b in wave.banks) or 'in no bank')
            shown_banks = [lambda p, b=b: self._fill_sdat_bank(p, sdat, b) for b in wave.banks]
            self.lbl_format.setText(stored_wave_format(wave))
            self._show_render(self._cache.get(self._current_key()))
        elif kind == 'cwav':
            arch = self._sdat_for(it)
            wave = it.data(0, ROLE_ARC)
            war = it.data(0, ROLE_INDEX)
            self.lbl_name.setText(it.text(0))
            self.lbl_kind.setText('Wave (CWAR), as stored')
            self.lbl_where.setText(f'wave archive {war} WAR_{war:03d}, wave {wave.index}')
            names = {s.index: s.name for s in arch.sounds}
            users = [f'{b} {arch.banks[b][1] or f"BANK_{b}"}' for b in wave.banks if b < len(arch.banks)]
            users += [f'wave sound {names.get(s) or s}' for s in wave.sounds]
            self.lbl_bank.setText(', '.join(users) or stored_wave_unused(wave, CTR_WAVE_PLAYERS))
            shown_banks = [lambda p, b=b: self._fill_ctr_bank(p, arch, b) for b in wave.banks]
            self.lbl_format.setText(stored_wave_format(wave))
            self._show_render(self._cache.get(self._current_key()))
        elif kind == 'sfpool':
            self.lbl_name.setText(it.text(0))
            self.lbl_kind.setText('Sample pool (SDFD)')
            self.lbl_where.setText(f'block {it.data(0, ROLE_INDEX):03d}')
            self.lbl_status.setText(it.text(2))
        elif kind == 'sfsmp':
            arch = self._sdat_for(it)
            wave = it.data(0, ROLE_ARC)
            block = it.data(0, ROLE_INDEX)
            numbers = [sdfd_bank_number(block, b) for b in wave.banks]
            self.lbl_name.setText(it.text(0))
            self.lbl_kind.setText('Sample (SDFD), as stored')
            self.lbl_where.setText(f'block {block:03d} {sdfd_block_name(block)} [{wave.index}], offset {wave.offset:#x}')
            self.lbl_bank.setText(', '.join(f'{n} BANK_{n}' for n in numbers) or 'in no bank')
            shown_banks = [lambda p, n=n, b=b: self._fill_sdfd_bank(p, arch, n, block, b) for n, b in zip(numbers, wave.banks)]
            self.lbl_format.setText(stored_wave_format(wave))
            self._show_render(self._cache.get(self._current_key()))
        elif kind == 'war':
            self.lbl_name.setText(it.text(0))
            self.lbl_kind.setText('Wave archive (SWAR)')
            self.lbl_where.setText(f'wave archive {it.text(1)}')
            self.lbl_status.setText(it.text(2))
        elif kind == 'sdat':
            self.lbl_name.setText(it.text(0))
            self.lbl_kind.setText('SDAT container')
            self.lbl_where.setText(it.text(2))
        else:
            self.lbl_name.setText(it.text(0))
            self.lbl_kind.setText('-')
            self.lbl_where.setText('-')
        self._show_bank_panels(shown_banks)

    def _show_bank_panels(self, fillers):
        """Shows the bank panels filled by the given callables and hides the rest."""
        used = 0
        for fill in fillers[:MAX_BANK_PANELS]:
            panel = self.bank_panels[used]
            panel.clear()
            if fill(panel):
                panel.show()
                used += 1
        for panel in self.bank_panels[used:]:
            panel.hide()
        self.info_scroll.fit()

    def _fill_sdat_bank(self, panel, sdat, bid):
        """Fills a panel with the SBNK details of a bank, or returns False when the bank is missing."""
        row = next((b for b in sdat.bank_list if b[0] == bid), None)
        if row is None:
            return False
        _bid, name, _wids = row
        null = sdat.bank_is_null(bid)
        panel.set('name', name or ('(null / dynamic slot)' if null else '-'))
        panel.set('kind', 'Instrument bank (SBNK)')
        panel.set('where', f'bank {bid}')
        if null:
            panel.set(
                'bank',
                'NULL slot - filled at runtime by the game, use Settings > Bank map to pin a substitute, or let auto-resolution pick one per entry',
            )
        else:
            wids = sdat.bank_wave_ids(bid)
            if wids is not None:
                names = []
                for w in wids:
                    if w is not None:
                        wn = next((n for i, n, _c2 in sdat.wave_archive_list if i == w), str(w))
                        names.append(f'{w} ({wn})')
                panel.set('bank', 'wave archives: ' + (', '.join(names) or 'none'))
        return True

    def _fill_ctr_bank(self, panel, arch, index):
        """Fills a panel with the CBNK details of a bank, or returns False when the index is out of range."""
        if not 0 <= index < len(arch.banks):
            return False
        panel.set('name', arch.banks[index][1] or f'BANK_{index}')
        panel.set('kind', 'Instrument bank (CBNK)')
        panel.set('where', f'bank {index}')
        wars = self._ctr_bank_wars(arch, index)
        if wars:
            panel.set('bank', 'wave archives: ' + ', '.join(str(w) for w in wars))
        return True

    def _fill_sdfd_bank(self, panel, arch, number, block, bank):
        """Fills a panel with an SDFD bank, its number the one the driver selects, or returns False when the block lacks it."""
        banks = arch.banks(block)
        if not 0 <= bank < len(banks):
            return False
        members = banks[bank]
        samples = sum(1 for m in members if m[2] is not None)
        panel.set('name', f'BANK_{number}')
        panel.set('kind', 'Instrument bank (SDFD)')
        panel.set('where', f'bank {number}, block {block:03d}')
        panel.set('bank', f'{counted(len(members), "instruments")}, {counted(samples, "samples")}')
        return True

    def _ctr_folder_parts(self, arch, key):
        """Returns the sound set ordinal and display name of a CSAR folder key, ordinal None when ungrouped."""
        idx = arch.folder_ids.get(key)
        if idx is None:
            return None, 'Ungrouped'
        if is_loose_folder(key):
            # a table folder is named after its table
            return idx, key.split('/', 1)[1]
        return idx, (key.split('_', 1)[1] if '_' in key else key)

    def _sndb_bank_label(self, arch, number):
        """Returns the number and name of a SNDB bank."""
        return f'{number:03d} {arch.sound_banks[number][0].rsplit("/", 1)[-1]}'

    def _wwise_bank_label(self, arch, key):
        """Returns the number and id of the Wwise soundbank a folder key names."""
        number = arch.folder_ids.get(key)
        bank = key.split('/', 1)[-1]
        return f'{number:03d} {bank}' if number is not None else bank

    def _fill_wwise_bank(self, panel, arch, key):
        """Fills a panel with a Wwise soundbank: its events and waves."""
        bank = key.split('/', 1)[-1]
        number = arch.folder_ids.get(key)
        events = arch.folders.get(f'WEVT/{bank}', [])
        waves = arch.folders.get(f'WBNK/{bank}', [])
        panel.set('name', bank)
        panel.set('kind', 'Soundbank (BNK)')
        panel.set('where', f'bank {number:03d}' if number is not None else '-')
        panel.set('bank', f'{counted(len(events), "events")}, {counted(len(waves), "waves")}')
        return True

    def _request_table_banks(self, arch, key):
        """Returns the SNDB bank numbers a request table folder plays from, absent banks dropped."""
        path = arch.folder_path(key)
        for table_path, _count, banks in arch.request_tables:
            if table_path == path:
                return [number for _bank, number in banks if number is not None]
        return []

    def _fill_sndb_bank(self, panel, arch, number):
        """Fills a panel with the SNDB details of a bank."""
        if not 0 <= number < len(arch.sound_banks):
            return False
        path, programs, regions, waves = arch.sound_banks[number]
        panel.set('name', path.rsplit('/', 1)[-1])
        panel.set('kind', 'Wave bank (SNDB)')
        panel.set('where', f'bank {number:03d}')
        panel.set('bank', f'{counted(programs, "programs")}, {counted(regions, "regions")}, {counted(waves, "waves")}')
        return True

    def _ctr_bank_label(self, arch, bank_id):
        """Returns the bank id with its CSAR name when one is known."""
        name = arch.bank_name(bank_id)
        return f'{bank_id} {name}' if name else str(bank_id)

    def _stream_format_label(self, fmt):
        """Returns the codec, channel count and rate of a stream, or '-' when unknown."""
        if fmt is None:
            return '-'
        codec, channels, rate = fmt
        return f'{codec}, {channels} ch, {rate} Hz'

    def _ctr_bank_wars(self, arch, bank_index):
        """Returns the wave archive indices of a CBNK, or an empty list when unreadable."""
        try:
            return arch.bank_wave_archives(bank_index)
        except (LookupError, ValueError):
            return []

    def _show_render(self, res):
        """Shows the duration, loop, status and bank of a render result, or dashes when there is none."""
        if res is None:
            self.lbl_duration.setText('-')
            self.lbl_loop.setText('-')
            self.lbl_status.setText('-')
            return
        self.lbl_duration.setText(f'{res.duration:.3f}s' if res.duration else '-')
        if res.loop_start is not None:
            self.lbl_loop.setText(f'{res.loop_start:.3f}s - {res.loop_end:.3f}s')
        else:
            self.lbl_loop.setText('none')
        status = f'{res.status}, {res.reason}' if res.reason else res.status
        if res.status == 'empty':
            # a sound that plays nothing has no track to show
            self.channel_panel.set_silent()
        self.lbl_status.setText(status + (f'({res.error})' if res.error else ''))
        if res.bank_label and '->' in res.bank_label:
            self.lbl_bank.setText(self.lbl_bank.text().split('(')[0] + f'(auto: {res.bank_label})')

    def _override_map(self):
        """Returns the bank map override from the settings, or an empty list when it is invalid."""
        try:
            return parse_bank_map(self.settings['bank_map'])
        except Exception:
            return []

    def _resolver(self, sdat, sk, seqarc):
        """Returns the bank resolver of an archive, creating it on first use."""
        key = (sk, seqarc.arc_id)
        if key not in self._resolvers:
            self._resolvers[key] = BankResolver(sdat, seqarc, self._override_map())
        return self._resolvers[key]

    def _cache_key(self, sk, seqarc, entry, variant=None):
        return (self._generation, sk, seqarc.arc_id, entry.index, self.settings['rate'], variant)

    def _current_ds_variant(self):
        """Returns the variant of the current SSAR entry or SSEQ item, None for the sound itself."""
        it = self.tree.currentItem()
        if it is None or it.data(0, ROLE_KIND) not in ('entry', 'seq'):
            return None
        return it.data(0, ROLE_LAYER)

    def _show_render_progress(self, name):
        """Shows the render indicator with the sound name in the status bar."""
        self.statusBar().clearMessage()
        self._render_status_label.setText(f'Rendering {name}')
        self._render_status.show()
        self._update_render_progress_width()

    def _update_render_progress_width(self):
        """Aligns and sizes the render indicator within the status bar."""
        if not self._render_status.isVisible():
            return
        self.statusBar().layout().activate()
        item_x = self._render_status.mapTo(self.statusBar(), QPoint(0, 0)).x()
        self._render_status.layout().setContentsMargins(max(STATUSBAR_MSG_LEFT - item_x, 0), 0, 0, 0)
        panel_right = self.splitter.mapTo(self, QPoint(self.splitter.sizes()[0], 0)).x()
        offset = self._render_status.mapTo(self, QPoint(0, 0)).x()
        self._render_status.setMaximumWidth(max(panel_right - offset, 0))

    def _hide_render_progress(self):
        self._render_status.hide()

    def eventFilter(self, obj, event):
        """Refits the render indicator on resize and toggles playback on Space in the tree."""
        if obj is getattr(self, '_left_panel', None) and event.type() == QEvent.Resize:
            self._update_render_progress_width()
        elif (
            obj is getattr(self, 'tree', None)
            and event.type() == QEvent.KeyPress
            and event.key() == Qt.Key_Space
            and not event.modifiers()
            and not event.isAutoRepeat()
        ):
            self._toggle_play_pause()
            return True
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event):
        """Toggles playback on Space and forwards other keys."""
        if event.key() == Qt.Key_Space and not event.modifiers() and not event.isAutoRepeat():
            self._toggle_play_pause()
            return
        super().keyPressEvent(event)

    def _follow_audio(self):
        """Lets the channel panel draw only while the audio playing is the selected sound's."""
        key = self.player.loaded_key
        self.channel_panel.set_live(key is not None and key == self._current_key())

    def _on_loaded_changed(self, key):
        """Bolds the tree row of the track loaded in the player and tells the channel panel whose audio plays."""
        self._follow_audio()
        item = None
        if key is not None:
            base = tuple(key[1:4])
            layer = key[5] if len(key) > 5 else None
            item = self._item_index.get(base + (layer,)) if layer is not None else self._item_index.get(base)
        self._set_playing_item(item)

    def _set_playing_item(self, item):
        """Bolds the tree item loaded in the player and restores the previous one."""
        if self._playing_item is item:
            return
        if self._playing_item is not None:
            self._set_row_bold(self._playing_item, False)
        self._playing_item = item
        if item is not None:
            self._set_row_bold(item, True)

    def _set_row_bold(self, item, bold):
        """Sets the bold state of every column of a tree row."""
        for col in range(self.tree.columnCount()):
            f = item.font(col)
            f.setBold(bold)
            item.setFont(col, f)

    def _toggle_play_pause(self):
        """Pauses, resumes or starts playback of the selected item."""
        if not self._sdats:
            return
        st = audio.state()
        if st == audio.PLAYING:
            audio.pause()
        elif st == audio.PAUSED:
            self.player.resume()
        else:
            self._on_play_clicked()

    def _on_play_clicked(self):
        """Plays, resumes or restarts the selected item depending on the player state."""
        key = self._current_key()
        if key is None:
            return
        same = self.player.loaded_key == key
        if same and audio.is_live():
            st = audio.state()
            if st == audio.PLAYING:
                return
            if st == audio.PAUSED:
                self.player.resume()
                return
            self.play_selected()
            return
        if same and (audio.state() == audio.PAUSED or audio.position() > 0):
            self.player.resume()
            return
        self.play_selected()

    def _is_listing(self, it):
        """Returns true for a sound listed with its variants, draws or mixes, which only opens on them like a folder.

        A multi-channel stream stays playable, its whole file holding every channel pair.
        """
        if it is None or it.childCount() == 0:
            return False
        kind = it.data(0, ROLE_KIND)
        if kind in ('entry', 'seq', 'sfsnd'):
            return True
        if kind != 'centry':
            return False
        arch = self._sdats[self._sdat_key_for(it)][1]
        return arch.kind_label(arch.sound(it.data(0, ROLE_INDEX))) in ('req', 'evt', 'seq')

    def play_selected(self):
        """Starts playback of the selected item, dispatching on its kind."""
        current = self.tree.currentItem()
        if self._is_listing(current):
            nouns = {'v': 'variants', 'd': 'draws', 'm': 'mixes'}
            first = current.child(0).text(0)[:1]
            self.statusBar().showMessage(f'{current.text(0)}: {current.childCount()} {nouns.get(first, "entries")}, select one')
            return
        arch, csk, sound = self._current_ctr_sound()
        if sound is not None:
            self._play_ctr(arch, csk, sound)
            return
        darch, dsk, dentry = self._current_dse_sound()
        if dentry is not None:
            self._play_dse(darch, dsk, dentry)
            return
        farch, fsk, fsound, fvariant = self._current_sdfd_sound()
        if fsound is not None:
            rate = self.settings['rate']
            variant = fvariant or 0
            self._play_sdfd(
                fsk, farch, fsound.name, lambda a, ch, cancel, s=fsound: render_sdfd_one(a, s, rate, variant=variant, channels=ch, cancel=cancel)
            )
            return
        barch, bsk, bentry = self._current_sbin_entry()
        if bentry is not None:
            self._play_sdfd(bsk, barch, bentry.name, lambda a, ch, cancel, f=bentry.file, k=bentry.index: render_sbin_one(a, f, k, channels=ch))
            return
        it = self.tree.currentItem()
        if it is not None and it.data(0, ROLE_KIND) == 'swav':
            war, index = it.data(0, ROLE_INDEX), it.data(0, ROLE_LAYER)
            sk = self._sdat_key_for(it)
            self._play_sdfd(sk, self._sdats[sk][1], it.text(0), lambda a, ch, cancel: render_sdat_wave(a, war, index, channels=ch))
            return
        if it is not None and it.data(0, ROLE_KIND) == 'dsmp':
            key, index = it.data(0, ROLE_ARC), it.data(0, ROLE_LAYER)
            sk = self._sdat_key_for(it)
            self._play_sdfd(sk, self._sdats[sk][1], it.text(0), lambda a, ch, cancel: render_dse_wave(a, key, index, channels=ch))
            return
        if it is not None and it.data(0, ROLE_KIND) == 'cwav':
            war, index = it.data(0, ROLE_INDEX), it.data(0, ROLE_LAYER)
            sk = self._sdat_key_for(it)
            self._play_sdfd(sk, self._sdats[sk][1], it.text(0), lambda a, ch, cancel: render_ctr_wave(a, war, index, channels=ch))
            return
        if it is not None and it.data(0, ROLE_KIND) == 'sfsmp':
            block, offset = it.data(0, ROLE_INDEX), it.data(0, ROLE_LAYER)
            sk = self._sdat_key_for(it)
            self._play_sdfd(sk, self._sdats[sk][1], it.text(0), lambda a, ch, cancel: render_sdfd_sample(a, block, offset, channels=ch))
            return
        if it is not None and it.data(0, ROLE_KIND) == 'sfinst':
            offset = it.data(0, ROLE_LAYER)
            if offset is None:
                self.statusBar().showMessage(f'{it.text(0)}: {it.text(2)}, no sample to play')
                return
            block = it.data(0, ROLE_INDEX)
            sk = self._sdat_key_for(it)
            self._play_sdfd(sk, self._sdats[sk][1], it.text(0), lambda a, ch, cancel: render_sdfd_sample(a, block, offset, channels=ch))
            return
        ssdat, ssk, stream_id, sname = self._current_stream()
        if stream_id is not None:
            self._play_stream(ssdat, ssk, stream_id, sname)
            return
        sdat, sk, seqarc, entry = self._current_playable()
        if entry is None or sdat is None:
            return
        it = self.tree.currentItem()
        kind = it.data(0, ROLE_KIND) if it is not None else None
        key = self._cache_key(sk, seqarc, entry, self._current_ds_variant())
        if kind in ('entry', 'seq'):
            if self.player.loaded_key == key and audio.is_live():
                audio.request_seek(0)
                self.player.resume()
                return
            self._play_music_live(sdat, sk, key, seqarc, entry)
            return
        cached = self._cache.get(key)
        if cached is not None:
            self._cancel_preview()
            self._show_render(cached)
            if cached.audio is not None:
                self._play(key, cached)
            else:
                self.statusBar().showMessage(f'{cached.name}: {cached.status} ({cached.error})' if cached.error else '')

    def _play_stream(self, sdat, sk, stream_id, name):
        """Plays an SDAT stream from the cache, or decodes it in a worker."""
        key = self._strm_cache_key(sk, stream_id)
        cached = self._cache.get(key)
        if cached is not None:
            self._cancel_preview()
            self._show_render(cached)
            if cached.audio is not None and len(cached.audio):
                self._play(key, cached)
            else:
                self.statusBar().showMessage(f'{cached.name}: {cached.status} ({cached.error})' if cached.error else '')
            return
        self._cancel_preview()
        audio.unload()
        self._show_render_progress(name)
        self._start_preview(key, lambda ch, cancel: render_strm_one(sdat, stream_id, name, channels=ch))

    def _play_ctr(self, archive, sk, sound):
        """Plays a 3DS CSAR sound from the cache, as a live sequence preview or as a one-shot render."""
        layer = self._current_ctr_layer()
        key = self._ctr_cache_key(sk, sound, layer)
        if archive.kind_label(sound) == 'strm' and layer is None:
            layers = stream_layers(archive, sound)
            if layers > 1:
                names = ', '.join(f'c{2 * k}-{2 * k + 1}' for k in range(layers))
                self.statusBar().showMessage(f'{sound.name}: {layers} stereo layers ({names}), select one')
                return
        if archive.kind_label(sound) in ('req', 'evt') and layer is None:
            draws = archive.request_variants(sound)
            if draws > 1:
                noun = 'draws' if archive.kind_label(sound) == 'req' else 'variants'
                self.statusBar().showMessage(f'{sound.name}: {draws} {noun}, select one')
                return
        # a variant of a sequence renders with its choices forced, the sequence itself plays live
        if archive.kind_label(sound) == 'seq' and layer is None and not archive.may_use_driver():
            if self.player.loaded_key == key and audio.is_live():
                audio.request_seek(0)
                self.player.resume()
                return
            self._play_ctr_live(archive, key, sound)
            return
        cached = self._cache.get(key)
        if cached is not None:
            self._cancel_preview()
            self._show_render(cached)
            if cached.audio is not None and len(cached.audio):
                self._play(key, cached)
            else:
                self.statusBar().showMessage(f'{cached.name}: {cached.status} ({cached.error})' if cached.error else '')
            return
        self._cancel_preview()
        audio.unload()
        label = sound.name if layer is None else f'{sound.name} {layer_label(archive, sound, layer)}'
        self._show_render_progress(label)
        rate = self.settings['rate']
        self._start_preview(key, lambda ch, cancel: render_ctr_one(archive, sound, rate, layer=layer, channels=ch, cancel=cancel))

    def _play_ctr_live(self, archive, key, sound):
        """Starts the live preview of a 3DS sequence."""
        self._cancel_preview()
        audio.unload()
        self._show_render_progress(sound.name)
        self._start_live(CtrLiveWorker(key, archive, sound, self.settings['rate']), self._ctr_live_meta, key, self.settings['rate'])

    def _ctr_live_meta(self, key, res):
        """Stores the result of a finished live 3DS preview and shows its length."""
        if key != self._preview_key:
            return
        self._hide_render_progress()
        self._cache[key] = res
        self._cache.move_to_end(key)
        self._evict_cache()
        if self._current_key() == key:
            self._show_render(res)
            if res.status in ('ok', 'loop'):
                self.statusBar().showMessage(f'{res.name}: {res.duration:.2f}s')
            else:
                self.statusBar().showMessage(f'{res.name}: {res.status} ({res.error})' if res.error else '')

    def _play_sdfd(self, sk, archive, name, render):
        """Plays an SDFD sound variant or sample from the cache, or renders it with the game's driver first."""
        key = self._current_key()
        cached = self._cache.get(key)
        if cached is not None:
            self._cancel_preview()
            self._show_render(cached)
            if cached.audio is not None and len(cached.audio):
                self._play(key, cached)
            else:
                self.statusBar().showMessage(f'{cached.name}: {cached.status} ({cached.error})' if cached.error else f'{cached.name}: {cached.status}')
            return
        self._cancel_preview()
        audio.unload()
        self._show_render_progress(name)
        self._start_preview(key, lambda ch, cancel: render(archive, ch, cancel))

    def _play_dse(self, archive, sk, entry):
        """Plays a DSE sound from the cache, as a live sequence preview or as a one-shot decode."""
        key = self._dse_cache_key(sk, entry)
        if entry.kind in ('seq', 'sfx'):
            if self.player.loaded_key == key and audio.is_live():
                audio.request_seek(0)
                self.player.resume()
                return
            self._play_dse_live(archive, key, entry)
            return
        cached = self._cache.get(key)
        if cached is not None:
            self._cancel_preview()
            self._show_render(cached)
            if cached.audio is not None and len(cached.audio):
                self._play(key, cached)
            else:
                self.statusBar().showMessage(f'{cached.name}: {cached.status} ({cached.error})' if cached.error else '')
            return
        self._cancel_preview()
        audio.unload()
        self._show_render_progress(entry.name)
        self._start_preview(key, lambda ch, cancel: render_dse_one(archive, entry, DSE_RATE, channels=ch))

    def _play_dse_live(self, archive, key, entry):
        """Starts the live preview of a DSE sequence."""
        self._cancel_preview()
        audio.unload()
        self._show_render_progress(entry.name)
        self._start_live(DseLiveWorker(key, archive, entry), self._dse_live_meta, key, DSE_RATE)

    def _dse_live_meta(self, key, res):
        """Stores the result of a finished live DSE preview and shows its length."""
        if key != self._preview_key:
            return
        self._hide_render_progress()
        self._cache[key] = res
        self._cache.move_to_end(key)
        self._evict_cache()
        if self._current_key() == key:
            self._show_render(res)
            if res.status in ('ok', 'loop'):
                self.statusBar().showMessage(f'{res.name}: {res.duration:.2f}s')
            else:
                self.statusBar().showMessage(f'{res.name}: {res.status} ({res.error})' if res.error else '')

    def _ctr_preview_done(self, key, res):
        """Caches a finished 3DS preview and plays it, or clears the player when it is silent."""
        if key != self._preview_key:
            return
        self._hide_render_progress()
        self._finish_preview_worker()
        self._preview_key = None
        self._cache[key] = res
        self._mixes[key] = self._preview_view
        self._cache.move_to_end(key)
        self._evict_cache()
        if self._current_key() == key:
            self._show_render(res)
        if res.audio is not None and len(res.audio):
            self._play(key, res)
            layer = key[5] if len(key) > 5 and key[2] == 'ctr' else None
            if layer is not None:
                arch = self._sdats[key[1]][1]
                self.statusBar().showMessage(f'{res.name} {layer_label(arch, arch.sound(key[3]), layer)}: {res.duration:.2f}s')
            elif key[2] == 'sdfd' and key[4] is not None:
                self.statusBar().showMessage(f'{res.name} v{key[4]}: {res.duration:.2f}s')
        else:
            self.player.clear()
            self.statusBar().showMessage(f'{res.name}: {res.status} ({res.error})' if res.error else '')

    def _play_music_live(self, sdat, sk, key, seqarc, entry):
        """Starts the live preview of a music sequence."""
        self._cancel_preview()
        audio.unload()
        self._show_render_progress(entry.name)
        worker = LiveWorker(key, sdat, seqarc, entry, self.settings['rate'], self._resolver(sdat, sk, seqarc), variant=key[-1])
        self._start_live(worker, self._music_meta, key, self.settings['rate'])

    def _start_preview(self, key, render):
        """Starts rendering a sound whole for the preview, render taking the channel view the panel shows and the stop flag."""
        view = self._render_channels()
        self._preview_view = view
        worker = PreviewWorker(key, lambda token: render(view, token))
        worker.done.connect(self._ctr_preview_done)
        worker.failed.connect(self._preview_failed)
        self._preview_worker = worker
        self._preview_key = key
        worker.start()

    def _render_channels(self):
        """Returns the channel view a render takes, (unit, muted) while the panel is open, else None."""
        unit, muted = self.channel_panel.view()
        return None if unit is None or not self.channel_panel.isVisible() else (unit, muted)

    def _start_live(self, worker, on_meta, key, rate):
        """Starts a live preview worker with the channel view the panel shows."""
        worker.meta.connect(on_meta)
        worker.failed.connect(self._preview_failed)
        worker.use_channels(*self.channel_panel.view())
        self._preview_worker = worker
        self._preview_key = key
        self.player.begin_live(key, rate)
        worker.start()

    def _channel_layout(self, kind):
        """Returns the voice count, the units and the track numbers of the current sound's channels, None for an item without sound.

        Sequences show the console's voices, and their tracks when the voices are known to play for them, the tracks read from the sequence before it plays.
        A sound played from its file shows the file's channels, all of them with its first sound.
        """
        if kind in ('entry', 'seq'):
            sdat, sk, seqarc, entry = self._current_playable()
            tracks = None
            if entry is not None and entry.offset is not None:
                # the notes the sound's bank refuses play nothing, so their tracks get no cell
                try:
                    tracks = sdat.entry_tracks(seqarc.blob, entry.offset, self._resolver(sdat, sk, seqarc).resolve(entry))
                except ValueError:
                    tracks = sequence_tracks(seqarc.blob, entry.offset)
            return DS_VOICES, BOTH_UNITS, tracks
        if kind in ('centry', 'cstrmlayer'):
            arch, _sk, sound = self._current_ctr_sound()
            label = arch.kind_label(sound)
            if label == 'seq':
                # the game's driver ties no voice to a track
                if arch.may_use_driver():
                    return CTR_VOICES, ('voices',), None
                try:
                    tracks = sequence_tracks(arch.sequence_blob(sound), sound.start_offset, True)
                except (LookupError, ValueError, OSError):
                    tracks = None
                return CTR_VOICES, BOTH_UNITS, tracks
            return 0, ('voices',), None
        if kind == 'dseq':
            _arch, _sk, entry = self._current_dse_sound()
            # the sequencer gives its voices no hardware channel, only tracks
            return (0, ('voices',), None) if entry.kind == 'stream' else (0, ('tracks',), entry.tracks)
        if kind in ('sfsnd', 'sfvar'):
            return DS_VOICES, ('voices',), None
        if kind in ('strm', 'sfinst', 'sfsmp', 'swav', 'cwav', 'dsmp', 'sbent'):
            return 0, ('voices',), None
        return None

    def _offer_track_mixes(self, sdat, kind, it):
        """Offers the game's mixes of the selected sequence and every mask of its code in the channel panel, applying the mix of a mix item."""
        mixes = sdat.track_mixes(it.data(0, ROLE_INDEX)) if kind == 'seq' else []
        presets = [('mix 0: all tracks', 0)] if mixes else []
        presets += [(f'mix {k + 1}: {mask_label(mask)}', mask) for k, mask in enumerate(mixes)]
        presets += [(mask_label(mask), mask) for mask in sdat.track_presets if mask not in mixes]
        self.channel_panel.set_presets(presets)
        # mix 0 is the whole sequence, played like the sequence itself
        mask = it.data(0, ROLE_MIX)
        if mask:
            self.channel_panel.apply_mask(mask)

    def _configure_channels(self, kind):
        """Shows the channel panel for a sound whose channels can be seen, with its voice count and units."""
        layout = self._channel_layout(kind)
        self.channel_panel.setVisible(layout is not None)
        if layout is not None:
            self.channel_panel.configure(*layout)

    def _whole_render(self):
        """Returns the name of the current sound, its render rate and a function rendering it whole with a channel view, or None."""
        rate = self.settings['rate']
        arch, _sk, sound = self._current_ctr_sound()
        if sound is not None:
            layer = self._current_ctr_layer()
            return sound.name, rate, lambda ch: render_ctr_one(arch, sound, rate, layer=layer, channels=ch)
        darch, _dsk, dentry = self._current_dse_sound()
        if dentry is not None:
            return dentry.name, DSE_RATE, lambda ch: render_dse_one(darch, dentry, DSE_RATE, channels=ch)
        farch, _fsk, fsound, fvariant = self._current_sdfd_sound()
        if fsound is not None:
            return fsound.name, rate, lambda ch: render_sdfd_one(farch, fsound, rate, variant=fvariant or 0, channels=ch)
        barch, _bsk, bentry = self._current_sbin_entry()
        if bentry is not None:
            return bentry.name, rate, lambda ch: render_sbin_one(barch, bentry.file, bentry.index, channels=ch)
        ssdat, _ssk, stream_id, sname = self._current_stream()
        if stream_id is not None:
            return sname, rate, lambda ch: render_strm_one(ssdat, stream_id, sname, channels=ch)
        sdat, sk, seqarc, entry = self._current_playable()
        if entry is not None and sdat is not None:
            resolver = self._resolver(sdat, sk, seqarc)
            variant = self._current_ds_variant()
            return entry.name, rate, lambda ch: render_one(sdat, seqarc, entry, rate, resolver, variant=variant, channels=ch)
        return None

    def _export_channels(self, unit):
        """Opens the export dialog writing one file per channel of the current sound."""
        found = self._whole_render()
        if found is None:
            return
        self._stop_for_export()
        ChannelExportDialog(*found, unit, self).exec()

    def _on_channels_changed(self, unit, muted):
        """Remembers whether the panel is open and gives the playing preview its new mix."""
        save_settings({'channels_open': self.channel_panel.is_open()})
        worker = self._preview_worker
        if worker is not None and hasattr(worker, 'set_channels'):
            worker.set_channels(unit, muted)
            return
        self._remix_whole()

    def _remix_whole(self):
        """Renders the loaded sound again with the panel's mix in the background, the playing buffer swapped for it once done.

        A change made while a remix runs waits for it, then the latest mix renders, so fast clicks never queue renders.
        """
        if self._remix_worker is not None:
            self._remix_wanted = True
            return
        key = self._current_key()
        found = self._whole_render()
        view = self._render_channels()
        if key is None or found is None or self.player.loaded_key != key or self._mixes.get(key) == view:
            return
        render = found[2]
        worker = PreviewWorker(key, lambda token: (view, render(view)))
        worker.done.connect(self._remix_done)
        worker.failed.connect(self._remix_done)
        self._remix_worker = worker
        worker.start()

    def _remix_done(self, key, found):
        """Swaps the playing buffer for the new mix when the same sound is still loaded, then renders a mix asked meanwhile."""
        worker, self._remix_worker = self._remix_worker, None
        if worker is not None:
            worker.wait()
        if isinstance(found, tuple) and self.player.loaded_key == key:
            view, res = found
            if res.audio is not None and audio.replace(res.audio, res.taps, res.owners, res.taps_step):
                self._cache[key] = res
                self._mixes[key] = view
        if self._remix_wanted:
            self._remix_wanted = False
            self._remix_whole()

    def _music_meta(self, key, res):
        """Stores the result of a finished live music preview and shows its length."""
        if key != self._preview_key:
            return
        self._hide_render_progress()
        self._cache[key] = res
        self._cache.move_to_end(key)
        self._evict_cache()
        _sd, sk, cur_arc, cur_entry = self._current_playable()
        if cur_entry is not None and self._cache_key(sk, cur_arc, cur_entry, self._current_ds_variant()) == key:
            self._show_render(res)
            if res.status in ('ok', 'loop'):
                self.statusBar().showMessage(f'{res.name}: {res.duration:.2f}s')
            else:
                self.statusBar().showMessage(f'{res.name}: {res.status} ({res.error})' if res.error else '')

    def _cancel_preview(self):
        """Cancels the running preview worker and waits for it to end."""
        self._hide_render_progress()
        worker, self._preview_worker = self._preview_worker, None
        self._preview_key = None
        if worker is not None:
            worker.cancel()
            worker.wait()

    def _stop_for_export(self):
        """Stops the preview, the export dialog taking the machine until it closes."""
        self._cancel_preview()
        self.player.clear()

    def _finish_preview_worker(self):
        """Waits for the running preview worker to end and forgets it."""
        worker, self._preview_worker = self._preview_worker, None
        if worker is not None:
            worker.wait()

    def _play(self, key, res):
        # without a native rate, use the configured rate
        """Loads a render result into the player and reports whether playback started."""
        if self.player.load_result(key, res, res.rate or self.settings['rate']):
            self.statusBar().showMessage(f'{res.name}: {res.duration:.2f}s')
            # a render cached with another mix plays while the panel's mix renders
            self._remix_whole()
            return True
        self.statusBar().showMessage('Playback unavailable (sounddevice missing or no audio output device).')
        return False

    def _evict_cache(self):
        """Drops the oldest cache entries until the count and byte limits hold."""

        def total_bytes():
            return sum(r.audio.nbytes for r in self._cache.values() if r.audio is not None)

        while len(self._cache) > CACHE_SIZE or (len(self._cache) > 1 and total_bytes() > CACHE_MAX_BYTES):
            self._cache.popitem(last=False)
        self._mixes = {key: view for key, view in self._mixes.items() if key in self._cache}

    def _preview_failed(self, key, msg):
        """Reports a failed preview and clears the player."""
        if key != self._preview_key:
            return
        self._hide_render_progress()
        self._finish_preview_worker()
        self._preview_key = None
        self.player.clear()
        self.statusBar().showMessage(f'Render failed: {msg}')

    def _selected_jobs(self):
        """Returns the export jobs for the current tree selection."""
        per_sdat = {}
        for it in self.tree.selectedItems():
            sk = self._sdat_key_for(it)
            if sk is None:
                continue
            if sk not in per_sdat:
                per_sdat[sk] = {
                    'whole': set(),
                    'partial': {},
                    'seq': set(),
                    'all_seqs': False,
                    'strm': set(),
                    'all_strms': False,
                    'layers': {},
                    'containers': set(),
                    'waves': {},
                }
            p = per_sdat[sk]
            kind = it.data(0, ROLE_KIND)
            if kind in ('arc', 'cstrmcat', 'ctable', 'dseqcat', 'sfblk'):
                p['whole'].add(it.data(0, ROLE_ARC))
            elif kind == 'sfvar':
                # a variant narrows the export to that variant of the sound
                arc = it.data(0, ROLE_ARC)
                idx = it.data(0, ROLE_INDEX)
                p['partial'].setdefault(arc, set()).add(idx)
                p['layers'].setdefault(arc, {}).setdefault(idx, set()).add(it.data(0, ROLE_LAYER))
            elif kind == 'carc':
                arc = it.data(0, ROLE_ARC)
                sdat = self._sdats[sk][1]
                kfilter = it.data(0, ROLE_KFILTER)
                idxs = {s.index for s in sdat.folders[arc] if s.kind == kfilter}
                p['partial'].setdefault(arc, set()).update(idxs)
            elif kind == 'cstrmlayer':
                # a layer narrows the export to that channel pair
                arc = it.data(0, ROLE_ARC)
                idx = it.data(0, ROLE_INDEX)
                p['partial'].setdefault(arc, set()).add(idx)
                p['layers'].setdefault(arc, {}).setdefault(idx, set()).add(it.data(0, ROLE_LAYER))
            elif kind in ('entry', 'centry', 'dseq', 'sfsnd', 'sbent'):
                arc = it.data(0, ROLE_ARC)
                idx = it.data(0, ROLE_INDEX)
                p['partial'].setdefault(arc, set()).add(idx)
                # a container exports every layer of it
                p['containers'].add((arc, idx))
            elif kind == 'seq':
                p['seq'].add(it.data(0, ROLE_INDEX))
            elif kind == 'seqcat':
                p['all_seqs'] = True
            elif kind == 'strm':
                p['strm'].add(it.data(0, ROLE_INDEX))
            elif kind == 'strmcat':
                p['all_strms'] = True
            elif kind in ('war', 'sfpool', 'cwarv', 'dbank'):
                # a wave archive, a block's samples or a sample bank, every stored wave of it
                ident = it.data(0, ROLE_ARC) if kind == 'dbank' else it.data(0, ROLE_INDEX)
                p['waves'][(WAVE_JOBS[kind], ident)] = None
            elif kind in ('swav', 'sfsmp', 'cwav', 'dsmp'):
                ident = it.data(0, ROLE_ARC) if kind == 'dsmp' else it.data(0, ROLE_INDEX)
                key = (WAVE_JOBS[kind], ident)
                wave = it.data(0, ROLE_INDEX) if kind == 'dsmp' else it.data(0, ROLE_ARC)
                if key not in p['waves'] or p['waves'][key] is not None:
                    p['waves'].setdefault(key, set()).add(wave.index)
        jobs = []
        for sk, p in per_sdat.items():
            # 3DS and DSE folders are keyed by name, DS archives by id
            obj = self._sdats[sk][1]
            if isinstance(obj, SbinArchive):
                arc_kind = 'sbin'
            elif isinstance(obj, SdfdArchive):
                arc_kind = 'sdfd'
            elif isinstance(obj, DseArchive):
                arc_kind = 'dse'
            else:
                arc_kind = 'carc' if isinstance(obj, CtrArchive) else 'arc'
            # A selected container drops its layer selections
            for arc, idx in p['containers']:
                p['layers'].get(arc, {}).pop(idx, None)
            for a in sorted(p['whole']):
                jobs.append((sk, arc_kind, a, None, None))
            for a, idxs in sorted(p['partial'].items()):
                if a not in p['whole']:
                    jobs.append((sk, arc_kind, a, idxs, p['layers'].get(a) or None))
            if p['all_seqs']:
                jobs.append((sk, 'seq', None, None, None))
            elif p['seq']:
                jobs.append((sk, 'seq', None, p['seq'], None))
            if p['all_strms']:
                jobs.append((sk, 'strm', None, None, None))
            elif p['strm']:
                jobs.append((sk, 'strm', None, p['strm'], None))
            for (kind, ident), sel in sorted(p['waves'].items(), key=lambda kv: kv[0]):
                jobs.append((sk, kind, ident, sel, None))
        return jobs

    def export_selection(self):
        """Opens the export dialog for the selected items."""
        jobs = self._selected_jobs()
        if not jobs:
            QMessageBox.information(self, 'DualRip', 'Select entries, archives or sequences first (Ctrl/Shift-click for multiple).')
            return
        self._open_export(jobs)

    def export_all(self):
        """Opens the export dialog for every loaded archive, folder and sound set."""
        jobs = []
        for sk, (_label, sdat) in self._sdats.items():
            if isinstance(sdat, SbinArchive):
                for folder in sdat.folders:
                    jobs.append((sk, 'sbin', folder, None, None))
                continue
            if isinstance(sdat, SdfdArchive):
                for folder in sdat.folders:
                    jobs.append((sk, 'sdfd', folder, None, None))
                for block, *_rest in sdat.blocks:
                    if sdfd_waves(sdat, block):
                        jobs.append((sk, 'sfpool', block, None, None))
                continue
            if isinstance(sdat, DseArchive):
                for folder in sdat.folders:
                    jobs.append((sk, 'dse', folder, None, None))
                for key, count in sdat.sample_banks.items():
                    if count:
                        jobs.append((sk, 'dswdl', key, None, None))
                continue
            if isinstance(sdat, CtrArchive):
                for folder in sdat.folders:
                    jobs.append((sk, 'carc', folder, None, None))
                for war in range(len(sdat.wars)):
                    try:
                        if sdat.war_wave_count(war):
                            jobs.append((sk, 'cwar', war, None, None))
                    except (LookupError, ValueError):
                        pass
                continue
            for i, _n, _c in sdat.seqarc_list:
                jobs.append((sk, 'arc', i, None, None))
            if sdat.sequence_list:
                jobs.append((sk, 'seq', None, None, None))
            if sdat.stream_list:
                jobs.append((sk, 'strm', None, None, None))
            for wid, _n, _c in sdat.wave_archive_list:
                jobs.append((sk, 'swar', wid, None, None))
        self._open_export(jobs, samples_optional=True)

    def _open_export(self, jobs, samples_optional=False):
        """Opens the export dialog for the given jobs, the stored waves left to a checkbox when optional."""
        self.settings = load_settings()
        self._stop_for_export()
        dlg = ExportDialog(self._sdats, jobs, self.settings['rate'], self._override_map(), self, samples_optional=samples_optional)
        dlg.exec()

    def show_settings(self):
        """Opens the settings dialog and applies changed rate, bank map or group settings."""
        dlg = SettingsDialog(self)
        if dlg.exec():
            old = self.settings
            self.settings = load_settings()
            if (
                old['rate'] != self.settings['rate']
                or old['bank_map'] != self.settings['bank_map']
                or old.get('group', '') != self.settings.get('group', '')
            ):
                self._cancel_preview()
                self._cache.clear()
                self._resolvers.clear()
                self.player.clear()
                # A group change applies to every loaded CSAR archive
                for _label, sdat in self._sdats.values():
                    if isinstance(sdat, CtrArchive):
                        sdat.set_prefer_group(self.settings.get('group', ''))
            self.statusBar().showMessage('Settings saved.')

    def show_about(self):
        """Shows the About dialog, with a button that opens the project page."""
        box = QMessageBox(self)
        box.setWindowTitle('About DualRip')
        box.setIconPixmap(self.windowIcon().pixmap(64, 64))
        box.setTextFormat(Qt.RichText)
        box.setText(
            f'<b>DualRip {__version__}</b><br>'
            'Nintendo DS and 3DS sound ripper: sequences, wave sounds, samples and streams to WAV, '
            'rendered by emulating each console\'s sound driver.<br><br>'
            'DS: SDAT (SSEQ, SSAR, STRM), DSE, SDFD and sample banks.<br>'
            '3DS: CSAR (CSEQ, CWSD, BCSTM), Wwise soundbanks, MCA streams and SREQ requests.<br><br>'
            'The DS engine is a port of the FeOS Sound System (fincs), as adapted by Naram Qashat (CyberBotX) for the NCSF player (in_xsf). '
            'Driver tables originate from disassembly of Nintendo\'s NNS sound driver by those authors.<br><br>'
            f'<a href="https://github.com/TetraSsky/DualRip">https://github.com/TetraSsky/DualRip</a>'
        )
        box.setTextInteractionFlags(Qt.TextBrowserInteraction)
        github = box.addButton('Open GitHub', QMessageBox.ActionRole)
        box.addButton(QMessageBox.Close)
        box.exec()
        if box.clickedButton() is github:
            QDesktopServices.openUrl(QUrl("https://github.com/TetraSsky/DualRip"))

    def closeEvent(self, event):
        """Cancels the preview and shuts down the audio output before closing."""
        self._cancel_preview()
        audio.shutdown()
        event.accept()
