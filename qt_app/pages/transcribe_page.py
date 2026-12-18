"""Page "Transcription": pick a file, options, progress, then the result:
compact header, Timeline, transcript blocks, speaker list (in-place
renaming), playback, export."""

import os
import sys

from PySide6.QtCore import QEvent, QSettings, Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTextEdit,
    QWidget,
    QApplication,
)

from qt_app import theme
from qt_app.constants import (
    APPLE_SPEECHANALYZER_MODEL,
    FORMATS,
    OPENVINO_MODEL_PREFIX,
    PARAKEET_MODEL_PREFIX,
    REMOTE_MODEL_PREFIX,
    format_time_short,
    local_models,
    model_display_name,
)

# QSettings key of the Model ID the user last picked in the dropdown (#59).
MODEL_SETTING = "transcribe/model"
from qt_app.pages.common import card, page_root
from qt_app.speaker_view import SpeakerView
from qt_app.timeline_model import timeline_from_result
from qt_app.step_timing import STEP_NAMES, realtime_line
from qt_app.transcript_view import (
    longest_turn,
    row_of_turn,
    speaker_turns,
    transcript_html,
    transcript_text,
    turn_at,
    turn_of_row,
)
from qt_app.widgets.playback_bar import PlaybackBar
from qt_app.widgets.speaker_list import SpeakerList
from qt_app.widgets.timeline import Timeline


class TranscribePage(QWidget):
    def __init__(self, window):
        super().__init__()
        self.window_ = window
        self._transcription_result = None
        # Colours/ranks/shares of the current result; built once when it
        # arrives, so a rename never reshuffles the colours.
        self._speaker_view = None
        self._enrollments = None  # an EnrollmentJournal once a name is learned
        # Display name of the running pipeline step, for the status line.
        self._step = ""
        # Turns of the rendered transcript and the one playing (index), for
        # click-to-play and highlighting.
        self._turns = []
        self._playing_turn = None
        self._selected_files = []
        self._settings = QSettings("VoxScribe", "VoxScribe")
        self._hw_recommended_model = None
        self._build_ui()
        self._wire()
        self._refresh_model_choices()
        self._update_pipeline_info()

    # ------------------------------------------------------------------ ui
    def _build_ui(self):
        root = page_root(self)

        header = QLabel("Transcription")
        header.setProperty("role", "title")
        root.addWidget(header)

        # --- File + options: one card, since they belong together ---
        self.opts_card, opts_layout = card("AUDIO FILE & SETTINGS")
        root.addWidget(self.opts_card)

        # Once the result is in, the card above shrinks to this one line, so
        # the Timeline and transcript get the height.
        self.result_header, header_layout = card()
        header_row = QHBoxLayout()
        header_layout.addLayout(header_row)
        # Play/pause sits in front of the file name, as in the who-said-what
        # reference - it plays exactly this file.
        self.playback = PlaybackBar()
        header_row.addWidget(self.playback)
        header_row.addSpacing(8)
        self.result_summary = QLabel("")
        header_row.addWidget(self.result_summary, 1)
        self.new_btn = QPushButton("New transcription")
        header_row.addWidget(self.new_btn)
        self.result_header.hide()
        root.addWidget(self.result_header)

        file_row = QHBoxLayout()
        opts_layout.addLayout(file_row)
        self.file_label = QLabel("No file selected")
        self.file_label.setProperty("role", "muted")
        file_row.addWidget(self.file_label, 1)
        self.browse_btn = QPushButton("Choose file...")
        file_row.addWidget(self.browse_btn)

        sep0 = QFrame()
        sep0.setProperty("role", "separator")
        opts_layout.addWidget(sep0)

        # Language (auto-detect), diarization, and min/max speakers are no
        # longer exposed here - auto-detect works well enough on its own,
        # diarization is always on, and speaker count is always auto-guessed.
        # This whole card only keeps the one setting worth choosing (model/
        # provider) plus a compact readout of the pipeline that will actually
        # run, so the transcript below gets as much vertical space as possible.
        opts_row = QHBoxLayout()
        opts_layout.addLayout(opts_row)

        # The Mac's local models or the Whisper sizes, plus every Provider
        # (constants.local_models(), #59); filled by _refresh_model_choices().
        opts_row.addWidget(QLabel("Model:"))
        self.model_combo = self._combo([], "")
        opts_row.addWidget(self.model_combo)

        # Hardware recommendation stays right behind the dropdown (short,
        # only shown when it actually differs from the current pick; never
        # on macOS, where it would name a Whisper size that isn't offered);
        # the full transcription/alignment/diarization chain gets its own row
        # below since it's usually too long to share a line without truncating.
        self.recommended_hint = QLabel("")
        self.recommended_hint.setProperty("role", "hint")
        opts_row.addWidget(self.recommended_hint)
        opts_row.addStretch(1)

        self.pipeline_info = QLabel("")
        self.pipeline_info.setProperty("role", "hint")
        opts_layout.addWidget(self.pipeline_info)

        # --- Start/progress ---
        self.start_btn = QPushButton("▶  Start transcription")
        self.start_btn.setProperty("role", "success")
        self.start_btn.setMinimumHeight(40)
        self.start_btn.setEnabled(False)
        root.addWidget(self.start_btn)

        self.status_label = QLabel("")
        self.status_label.setProperty("role", "muted")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.hide()
        root.addWidget(self.status_label)

        # While the pipeline runs: a plain progress bar; the step's name and
        # message go to status_label above.
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.hide()
        root.addWidget(self.progress_bar)

        # The result's Timeline, under the header.
        self.timeline = Timeline()
        self.timeline.hide()
        root.addWidget(self.timeline)

        # "× realtime" per step and total, under the Timeline.
        self.realtime_label = QLabel("")
        self.realtime_label.setProperty("role", "hint")
        self.realtime_label.hide()
        root.addWidget(self.realtime_label)

        # --- Transcript + speaker list: side by side rather than stacked,
        # so neither has to fight the other for height (previously the
        # speaker card left the transcript text field almost no visible
        # space once more than 1-2 speakers were detected). Both areas use
        # the page's full available height this way. ---
        self.content_splitter = QSplitter(Qt.Horizontal)
        root.addWidget(self.content_splitter, 1)

        self.transcript_view = QTextEdit()
        self.transcript_view.setReadOnly(True)
        # Blocks on the page's own dark background, as in the reference; only
        # the block that is playing gets a lighter background.
        self.transcript_view.setStyleSheet(
            f"QTextEdit {{ background-color: {theme.BG_ALT}; border: 1px solid {theme.SURFACE}; }}")
        self.content_splitter.addWidget(self.transcript_view)

        self.speaker_frame, speaker_outer = card()
        speaker_outer.setSpacing(6)
        self.speaker_frame.hide()
        self.content_splitter.addWidget(self.speaker_frame)

        self.content_splitter.setStretchFactor(0, 3)
        self.content_splitter.setStretchFactor(1, 1)
        self.content_splitter.setSizes([700, 260])

        self.speaker_list = SpeakerList()
        speaker_outer.addWidget(self.speaker_list, 1)

        # --- Actions ---
        bottom_row = QHBoxLayout()
        root.addLayout(bottom_row)
        self.save_btn = QPushButton("Save")
        self.save_btn.setEnabled(False)
        bottom_row.addWidget(self.save_btn)
        self.copy_btn = QPushButton("Copy")
        self.copy_btn.setEnabled(False)
        bottom_row.addWidget(self.copy_btn)
        bottom_row.addSpacing(12)
        bottom_row.addWidget(QLabel("Format:"))
        self.format_checks = {}
        for fmt in FORMATS:
            cb = QCheckBox(fmt.upper())
            cb.setChecked(fmt == "txt")
            bottom_row.addWidget(cb)
            self.format_checks[fmt] = cb
        bottom_row.addStretch(1)

    def apply_hardware_info(self, info: dict):
        """Slot for HardwareInfoController.infoReady (see docstring there -
        avoids the 1-3 minute whisperx/torch import while building the page)."""
        self._hw_recommended_model = None if "error" in info else info.get("recommended_model")
        # Off the Mac the recommendation is the local default, so the
        # preselection may change with it (a remembered pick still wins).
        self._refresh_model_choices()

    def _current_model_id(self) -> str:
        return self.model_combo.currentData() or ""

    def _local_default(self) -> str | None:
        """default_local_model_size() without importing torch on the GUI
        thread: on macOS it's a constant (cheap to ask), elsewhere it is
        hardware_detect.recommend_model(), which HardwareInfoController
        already ran in the background (None until it has)."""
        if sys.platform == "darwin":
            from voxscribe.transcription.model_ids import default_local_model_size
            return default_local_model_size()
        return self._hw_recommended_model

    def _update_pipeline_info(self):
        """Compact, always-visible readout of what will actually run for each
        of the three pipeline phases (transcription -> alignment ->
        diarization, see CLAUDE.md), instead of exposing individual model
        names as separate dropdowns. Language is always auto-detected and
        diarization/speaker-count are always on/auto now - nothing left to
        configure there, so this label is purely informational."""
        model = self._current_model_id()

        if model == APPLE_SPEECHANALYZER_MODEL:
            # No wav2vec2 alignment step on this path - word-level timestamps
            # already come from SpeechAnalyzer itself, see CLAUDE.md.
            text = "Transcription: Apple SpeechAnalyzer (Neural Engine)  ·  Diarization: pyannote (MPS)"
        elif model.startswith(REMOTE_MODEL_PREFIX):
            text = "Transcription: remote provider  ·  Alignment: wav2vec2 (local)  ·  Diarization: pyannote (local)"
        elif model.startswith(OPENVINO_MODEL_PREFIX):
            text = "Transcription: Intel Arc GPU (OpenVINO)  ·  Alignment: wav2vec2  ·  Diarization: pyannote"
        elif model.startswith(PARAKEET_MODEL_PREFIX):
            text = "Transcription: Parakeet v3 (CPU)  ·  Alignment: wav2vec2  ·  Diarization: pyannote"
        elif model_display_name(model) != model:
            # A named local model without its own line, e.g. Canary.
            text = f"Transcription: {model_display_name(model)}  ·  Alignment: wav2vec2  ·  Diarization: pyannote"
        else:
            text = f"Transcription: {model or '…'} (local)  ·  Alignment: wav2vec2  ·  Diarization: pyannote"

        self.pipeline_info.setText(text)
        self.pipeline_info.setToolTip(text)

        recommended_text = ""
        # The hint names a Whisper size, which the Mac doesn't offer.
        if sys.platform != "darwin" and self._hw_recommended_model and self._hw_recommended_model != model:
            recommended_text = f"⚡ recommended: {model_display_name(self._hw_recommended_model)}"
        self.recommended_hint.setText(recommended_text)

    def _combo(self, values, default):
        from PySide6.QtWidgets import QComboBox
        combo = QComboBox()
        combo.addItems(values)
        if default:
            combo.setCurrentText(default)
        return combo

    def _refresh_model_choices(self):
        """Rebuilds the model dropdown from this platform's local models
        (constants.local_models()) plus every configured provider (see
        providers.py) - called on page show since providers can change on
        the Settings page at any time.

        Preselects (#59): the Model ID the user last picked (QSettings
        `transcribe/model`) if it's still listed, else the default Provider,
        else the local default; a pick that's gone falls back silently."""
        import voxscribe.providers as providers

        local_default = self._local_default()
        items = [(model_display_name(m), m) for m in local_models(sys.platform, local_default)]
        for p in providers.list_providers():
            items.append((f"{p['name']} (server)", f"{REMOTE_MODEL_PREFIX}{p['id']}"))
        ids = [model_id for _display, model_id in items]

        default_provider = providers.get_default_provider()
        candidates = [
            self._settings.value(MODEL_SETTING, "", type=str),
            f"{REMOTE_MODEL_PREFIX}{default_provider['id']}" if default_provider else "",
            local_default or "",
        ]
        selected = next((c for c in candidates if c and c in ids), ids[0])

        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        for display, model_id in items:
            self.model_combo.addItem(display, model_id)
        self.model_combo.setCurrentIndex(ids.index(selected))
        self.model_combo.blockSignals(False)
        self._update_pipeline_info()

    def _on_model_picked(self, _index):
        """The user changed the dropdown: that's their preference (#59).
        Rebuilds set the selection with signals blocked, so only real picks
        land here."""
        self._settings.setValue(MODEL_SETTING, self._current_model_id())
        self._update_pipeline_info()

    def _wire(self):
        self.browse_btn.clicked.connect(self._browse_file)
        self.start_btn.clicked.connect(self.start_transcription)
        self.model_combo.currentIndexChanged.connect(self._on_model_picked)
        self.speaker_list.renameRequested.connect(self._rename_speaker)
        self.new_btn.clicked.connect(self._show_settings)
        self.speaker_list.confirmRequested.connect(self._confirm_speaker)
        self.speaker_list.resetRequested.connect(self._reset_speaker)
        self.speaker_list.playRequested.connect(self._play_speaker)
        self.timeline.seekRequested.connect(self.playback.play_from)
        self.playback.positionChanged.connect(self._on_playback_position)
        # Space toggles play/pause in the transcript; a click plays its block.
        self.transcript_view.installEventFilter(self)
        self.transcript_view.viewport().installEventFilter(self)
        self.save_btn.clicked.connect(self._save_transcript)
        self.copy_btn.clicked.connect(self._copy_transcript)

        tc = self.window_.transcribe_controller
        tc.progressUpdated.connect(self._on_progress)
        tc.finished.connect(self._on_finished)
        tc.stepStarted.connect(self._on_step)

    # --------------------------------------------------------------- file
    def set_audio_file(self, path: str):
        """Called externally (RecordPage, after a finished recording) -
        replaces the selection with exactly this one file."""
        self._selected_files = [path] if path else []
        self._update_file_display()

    def _browse_file(self):
        start_dir = self.window_.settings.get("output_dir") or "recordings"
        # One file only; several files are merged by the CLI (`-i` repeated).
        path, _ = QFileDialog.getOpenFileName(
            self, "Select audio or video file", start_dir,
            "Audio & video (*.wav *.mp3 *.m4a *.flac *.ogg *.mkv *.mp4 *.mov *.webm *.avi);;"
            "All files (*.*)")
        if path:
            from voxscribe.tracks import recording_for

            # A Call's track file stands for its recording (.wav), so the
            # page shows, plays and transcribes that one.
            self._selected_files = [recording_for(path)]
            self._update_file_display()

    def _update_file_display(self):
        files = self._selected_files
        if not files:
            self.file_label.setText("No file selected")
            self.file_label.setToolTip("")
        else:
            self.file_label.setText(files[0])
            self.file_label.setToolTip(files[0])
        self._on_files_changed()

    def _on_files_changed(self):
        valid = bool(self._selected_files) and all(os.path.isfile(p) for p in self._selected_files)
        self.start_btn.setEnabled(valid)
        self.status_label.hide()
        self.file_label.setStyleSheet("" if valid else f"color: {theme.TEXT_MUTED};")

    # --------------------------------------------------------- transcribe
    def start_transcription(self):
        files = self._selected_files
        if not files or not all(os.path.isfile(p) for p in files):
            self.status_label.show()
            self.status_label.setText("Please select an audio file.")
            self.status_label.setStyleSheet(f"color: {theme.DANGER};")
            return

        self.start_btn.hide()
        # Indeterminate until the first real percentage: model/engine load
        # time (whisperx/torch import, model weights) can take 1-3 minutes on
        # the first run, during which there's no progress value yet.
        self._step = ""
        self.progress_bar.setRange(0, 0)
        self.progress_bar.show()
        self.timeline.hide()
        self.realtime_label.hide()
        self.status_label.show()
        self.status_label.setStyleSheet(f"color: {theme.ACCENT};")
        self.status_label.setText("Initializing transcription engine... (can take 1-2 minutes on first run)")
        self.transcript_view.clear()
        self._turns, self._playing_turn = [], None
        self.playback.unload()
        self.timeline.set_seekable(False)
        self.timeline.set_playhead(None)
        self.speaker_frame.hide()
        self.save_btn.setEnabled(False)
        self.copy_btn.setEnabled(False)

        model = self._current_model_id()
        settings = self.window_.settings
        hf_token = settings.get("hf_token") or None
        compute = settings.get("compute", "auto")
        device = compute if compute in ("cuda", "xpu", "mps", "cpu") else None
        batch_size = self._parse_int(str(settings.get("batch_size", 16))) or 16

        # Language auto-detect, diarization, and speaker count auto-guessing
        # are no longer user-configurable here - see _update_pipeline_info()'s
        # docstring for why.
        common_kwargs = dict(
            language=None,
            model_size=model,
            diarize=True,
            hf_token=hf_token,
            min_speakers=None,
            max_speakers=None,
            batch_size=batch_size,
            device=device,
        )

        self.window_.transcribe_controller.start(audio_path=files[0], **common_kwargs)

    @staticmethod
    def _parse_int(text):
        try:
            return int(text)
        except (TypeError, ValueError):
            return None

    def _on_step(self, step):
        self._step = STEP_NAMES.get(step, "")

    def _on_progress(self, pct, message):
        if self.progress_bar.maximum() == 0:
            self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(int(pct * 1000))
        self.status_label.setText(f"{self._step}: {message}" if self._step else message)

    def _on_finished(self, result, error):
        self.progress_bar.hide()
        self.start_btn.show()

        if error:
            self.status_label.setStyleSheet(f"color: {theme.DANGER};")
            self.status_label.setText(f"Error: {error}")
            return

        self.status_label.setStyleSheet(f"color: {theme.SUCCESS};")
        self.status_label.setText("Transcription complete!")
        self._transcription_result = result
        self._speaker_view = SpeakerView(result, theme.SPEAKER_COLOR_PALETTE)
        self._enrollments = None  # an EnrollmentJournal once a name is learned
        self.save_btn.setEnabled(True)
        self.copy_btn.setEnabled(True)
        self._render_transcript()
        self._populate_speaker_list()
        self._show_result_header()
        self.realtime_label.setText(realtime_line(result))
        self.realtime_label.setVisible(bool(self.realtime_label.text()))
        if self._selected_files:
            self.playback.load(self._selected_files[0], result.get("duration") or 0.0)
            self.timeline.set_seekable(True)

    # ------------------------------------------------------------- header
    def _show_result_header(self):
        """Shrinks the settings card to: file name · N speakers · length."""
        name = os.path.basename(self._selected_files[0]) if self._selected_files else ""
        count = len(self._speaker_view.speakers())
        parts = [name, f"{count} speaker{'s' if count != 1 else ''}",
                 format_time_short(self._transcription_result.get("duration") or 0.0)]
        self.result_summary.setText("  ·  ".join(p for p in parts if p))
        self.result_summary.setToolTip(self._selected_files[0] if self._selected_files else "")
        self.opts_card.hide()
        self.start_btn.hide()
        self.status_label.hide()
        self.result_header.show()

    def _show_settings(self):
        """"New transcription": brings the settings card back; the last
        result stays visible until the next one starts."""
        self.result_header.hide()
        self.opts_card.show()
        self.start_btn.show()

    # ------------------------------------------------------------- render
    def _render_transcript(self):
        """Rebuilds Timeline and transcript entirely from
        self._transcription_result. Deliberately no targeted text replacement
        on rename - the result dict is the single source of truth here, both
        are pure read-only displays."""
        result = self._transcription_result
        if not result:
            return

        view = self._speaker_view
        # The pipeline says why there are no speakers (no token, failed, off).
        note = "" if view.speakers() else result.get("speakers_missing") or "No speakers identified"
        self.timeline.set_timeline(timeline_from_result(result, view, theme.TEXT_MUTED, note))
        self.timeline.show()
        self.transcript_view.setHtml(transcript_html(result, view))
        self._turns = speaker_turns(result.get("segments", []))
        # setHtml() built a new document; the highlight went with the old one.
        playing, self._playing_turn = self._playing_turn, None
        self._highlight_turn(playing, scroll=False)

    # ----------------------------------------------------------- playback
    def eventFilter(self, obj, event):  # noqa: N802 - Qt override
        if (obj is self.transcript_view and event.type() == QEvent.KeyPress
                and event.key() == Qt.Key_Space and self.playback.is_loaded()):
            self.playback.toggle()
            return True
        if (obj is self.transcript_view.viewport() and event.type() == QEvent.MouseButtonRelease
                and event.button() == Qt.LeftButton
                and not self.transcript_view.textCursor().hasSelection()):
            self._play_block_at(event.position().toPoint())
        return super().eventFilter(obj, event)

    def _transcript_table(self):
        frames = self.transcript_view.document().rootFrame().childFrames()
        return frames[0] if frames else None

    def _play_block_at(self, pos):
        """A click in the transcript plays the block under it from its start."""
        table = self._transcript_table()
        if table is None or not self._turns:
            return
        position = self.transcript_view.cursorForPosition(pos).position()
        # Checked first: QTextTable.cellAt() crashes on a position outside it.
        if not table.firstPosition() <= position <= table.lastPosition():
            return
        cell = table.cellAt(position)
        if not cell.isValid():
            return
        index = turn_of_row(cell.row())
        if index < len(self._turns):
            self.playback.play_from(self._turns[index].start)

    def _play_speaker(self, label):
        turn = longest_turn(self._turns, label)
        if turn is not None:
            self.playback.play_from(turn.start, until=turn.end)

    def _on_playback_position(self, seconds):
        self.timeline.set_playhead(seconds)
        index = turn_at(self._turns, seconds)
        if index != self._playing_turn:
            self._highlight_turn(index, scroll=True)

    def _highlight_turn(self, index, scroll):
        """Highlights the block of turn `index` (None: none) through the cell
        backgrounds of its table row; the colour bar keeps its colour."""
        table = self._transcript_table()
        if table is None:
            self._playing_turn = None
            return
        for turn, background in ((self._playing_turn, QBrush()),
                                 (index, QBrush(QColor(theme.SURFACE_ALT)))):
            if turn is None or row_of_turn(turn) >= table.rows():
                continue
            for column in range(1, table.columns()):
                cell = table.cellAt(row_of_turn(turn), column)
                fmt = cell.format().toTableCellFormat()
                fmt.setBackground(background)
                cell.setFormat(fmt)
        self._playing_turn = index
        if scroll and index is not None and row_of_turn(index) < table.rows():
            cursor = table.cellAt(row_of_turn(index), table.columns() - 1).firstCursorPosition()
            self.transcript_view.setTextCursor(cursor)
            self.transcript_view.ensureCursorVisible()

    def _copy_transcript(self):
        text = transcript_text(self._transcription_result) if self._transcription_result else ""
        if text:
            QApplication.clipboard().setText(text)
            self.status_label.show()
            self.status_label.setStyleSheet(f"color: {theme.SUCCESS};")
            self.status_label.setText("Copied to clipboard!")

    def _save_transcript(self):
        if not self._transcription_result:
            return

        from voxscribe.transcriber import save_transcript
        formats = [fmt for fmt, cb in self.format_checks.items() if cb.isChecked()] or ["txt"]
        first_file = self._selected_files[0] if self._selected_files else "transcript"
        base = os.path.splitext(first_file)[0]
        saved = save_transcript(self._transcription_result, base, formats=formats)
        if saved:
            self.status_label.show()
            self.status_label.setStyleSheet(f"color: {theme.SUCCESS};")
            self.status_label.setText(f"Saved: {', '.join(saved)}")

    # -------------------------------------------------------- speaker list
    def _populate_speaker_list(self):
        view = self._speaker_view
        if view is None or not view.speakers():
            self.speaker_frame.hide()
            return
        import voxscribe.speaker_profiles as speaker_profiles

        self.speaker_list.show_view(view, speaker_profiles.load_profiles().keys())
        self.speaker_frame.show()

    def _rename_speaker(self, label, name):
        """Applies a name typed in the speaker list: relabels the result (a
        name another speaker already has merges the two, see
        SpeakerView.rename()), remembers the voice unless it is too short or
        has no embedding, and re-renders Timeline, transcript and list right away.
        A name this transcript taught is taken back first (a corrected typo
        must not stay a Known speaker); an emptied field removes the name."""
        name = name.strip()
        if not name:
            self._reset_speaker(label)
            return
        if name != label:
            self._journal().undo(label)
            self._journal().enroll(self._speaker_view.apply_name(label, name))
            self._render_transcript()
        self._populate_speaker_list()

    def _reset_speaker(self, label):
        """The cross (or an emptied name field): `label` becomes an Unnamed
        speaker again, merged speakers split, and what naming it taught the
        Known speakers is taken back. A recognized name's profile stays."""
        if not self._speaker_view.is_named(label):
            self._populate_speaker_list()
            return
        print(f"     Speaker name removed: {label}")
        self._journal().undo(label)
        self._speaker_view.reset(label)
        self._render_transcript()
        self._populate_speaker_list()

    def _confirm_speaker(self, label):
        """The check mark of a Tentative match: "Jonas?" becomes "Jonas"
        and the voice is remembered like for a typed name."""
        self._journal().enroll(self._speaker_view.confirm(label))
        self._render_transcript()
        self._populate_speaker_list()

    def _journal(self):
        import voxscribe.speaker_profiles as speaker_profiles

        if self._enrollments is None:
            self._enrollments = speaker_profiles.EnrollmentJournal()
        return self._enrollments

    def on_page_shown(self):
        self._refresh_model_choices()
