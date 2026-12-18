"""Settings page: providers, HuggingFace token, recording folder, performance,
Known speakers (rename, merge, delete, merge suggestions by spelling), and (as its own section at the bottom) the Info content (models/licenses) -
deliberately not its own tab."""

import os
import sys
import threading

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from qt_app import theme
from qt_app.pages.common import PAGE_MARGINS, PAGE_SPACING
from qt_app.pages.info_content import INFO_TEXT


class ProviderDialog(QDialog):
    """Add/edit dialog for a single transcription provider (OpenAI-compatible
    endpoint: name, base URL, API key, model)."""

    # Runs on a background thread (network call) - Qt auto-marshals a signal
    # emitted off the GUI thread to the connected slot, same pattern as
    # qt_app/controllers.py.
    _test_finished = Signal(bool, str)

    def __init__(self, parent=None, provider=None):
        super().__init__(parent)
        self.setWindowTitle("Edit Provider" if provider else "Add Provider")
        self.setMinimumWidth(420)

        form = QFormLayout(self)

        # Presets only pre-fill the fields below, so they're only offered
        # when adding - editing an existing provider keeps its values.
        if provider is None:
            from voxscribe.providers import PROVIDER_PRESETS
            self._presets = PROVIDER_PRESETS
            self.preset_combo = QComboBox()
            self.preset_combo.addItem("Custom")
            for preset in PROVIDER_PRESETS:
                self.preset_combo.addItem(preset["name"])
            self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
            form.addRow("Preset:", self.preset_combo)

        self.name_entry = QLineEdit(provider["name"] if provider else "")
        self.name_entry.setPlaceholderText("e.g. My Whisper Server")
        form.addRow("Name:", self.name_entry)

        self.base_url_entry = QLineEdit(provider["base_url"] if provider else "")
        self.base_url_entry.setPlaceholderText("https://example.com/api/v1")
        form.addRow("Base URL:", self.base_url_entry)

        self.api_key_entry = QLineEdit(provider["api_key"] if provider else "")
        self.api_key_entry.setEchoMode(QLineEdit.Password)
        form.addRow("API key:", self.api_key_entry)

        show_key = QCheckBox("Show API key")
        show_key.toggled.connect(
            lambda checked: self.api_key_entry.setEchoMode(
                QLineEdit.Normal if checked else QLineEdit.Password))
        form.addRow("", show_key)

        self.model_entry = QLineEdit(provider["model"] if provider else "")
        self.model_entry.setPlaceholderText("e.g. whisper-large-v3")
        form.addRow("Model:", self.model_entry)

        test_row = QWidget()
        test_row_layout = QHBoxLayout(test_row)
        test_row_layout.setContentsMargins(0, 0, 0, 0)
        self.test_btn = QPushButton("Test")
        self.test_btn.setToolTip(
            "Sends a tiny silent test clip to the endpoint above to check "
            "the URL/API key/model actually work")
        test_row_layout.addWidget(self.test_btn)
        self.test_status = QLabel("")
        self.test_status.setWordWrap(True)
        test_row_layout.addWidget(self.test_status, 1)
        form.addRow("", test_row)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

        self.test_btn.clicked.connect(self._on_test)
        self._test_finished.connect(self._on_test_finished)

    def _on_preset_changed(self, index: int):
        if index <= 0:
            return  # "Custom" - leave whatever the user typed
        preset = self._presets[index - 1]
        self.name_entry.setText(preset["name"])
        self.base_url_entry.setText(preset["base_url"])
        self.model_entry.setText(preset["model"])
        self.api_key_entry.setFocus()

    def _on_test(self):
        base_url = self.base_url_entry.text().strip()
        api_key = self.api_key_entry.text().strip()
        model = self.model_entry.text().strip()

        self.test_btn.setEnabled(False)
        self.test_status.setStyleSheet(f"color: {theme.TEXT_MUTED};")
        self.test_status.setText("Testing...")

        def _run():
            import voxscribe.providers as providers
            ok, msg = providers.test_provider(base_url, api_key, model)
            self._test_finished.emit(ok, msg)

        threading.Thread(target=_run, daemon=True).start()

    def _on_test_finished(self, ok: bool, message: str):
        self.test_btn.setEnabled(True)
        self.test_status.setStyleSheet(f"color: {theme.SUCCESS if ok else theme.DANGER};")
        self.test_status.setText(message)

    def _on_accept(self):
        if not self.name_entry.text().strip() or not self.base_url_entry.text().strip():
            QMessageBox.warning(self, "Missing information", "Name and Base URL are required.")
            return
        self.accept()

    def values(self) -> dict:
        return {
            "name": self.name_entry.text().strip(),
            "base_url": self.base_url_entry.text().strip(),
            "api_key": self.api_key_entry.text().strip(),
            "model": self.model_entry.text().strip(),
        }


class SettingsPage(QWidget):
    # Emitted from a background thread, auto-marshalled to the GUI thread
    # (same pattern as ProviderDialog._test_finished).
    _version_ready = Signal(str)

    def __init__(self, window):
        super().__init__()
        self.window_ = window
        self._build_ui()
        self._reload_providers()
        self._version_ready.connect(
            lambda version: self.version_label.setText(f"Installed Release: {version}"))
        # A couple of git subprocess calls (~0.1s on Windows, longer if git
        # hangs) shouldn't delay the window, which is built before it's shown.
        threading.Thread(target=self._determine_version, daemon=True).start()

    @staticmethod
    def _last_checked_text(note: str = "") -> str:
        from qt_app.widgets.update_notice import last_update_check
        when, latest = last_update_check()
        text = (f"Last checked for Updates: {str(when).replace('T', ' ')} (newest Release: {latest})"
                if when else "Last checked for Updates: never")
        return text + (f" - {note}" if note else "")

    def show_update_check(self, result):
        """The result of this start's update check (updates.CheckResult)."""
        from voxscribe import updates
        note = {updates.FAILED: "this start's check failed, see the log",
                updates.NOT_ELIGIBLE: "this install isn't on a Release, so it gets no Updates"}.get(result.status, "")
        self.update_check_label.setText(self._last_checked_text(note))

    def _determine_version(self):
        from voxscribe import updates
        self._version_ready.emit(updates.installed_version())

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        outer.addWidget(scroll)

        content = QWidget()
        scroll.setWidget(content)
        root = QVBoxLayout(content)
        root.setContentsMargins(*PAGE_MARGINS)
        root.setSpacing(PAGE_SPACING)

        header = QLabel("Settings")
        header.setProperty("role", "title")
        root.addWidget(header)

        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        root.addLayout(grid)
        row = 0

        grid.addWidget(self._bold("HuggingFace token:"), row, 0)
        self.hf_entry = QLineEdit(self.window_.settings.get("hf_token", ""))
        self.hf_entry.setEchoMode(QLineEdit.Password)
        self.hf_entry.textChanged.connect(lambda v: self.window_.settings.__setitem__("hf_token", v))
        # Saved to .env (not just kept for this session) once editing ends,
        # so the token survives a restart and the CLI reads the same one.
        self.hf_entry.editingFinished.connect(self._save_hf_token)
        grid.addWidget(self.hf_entry, row, 1)
        row += 1

        show_hf = QCheckBox("Show token")
        show_hf.toggled.connect(
            lambda checked: self.hf_entry.setEchoMode(QLineEdit.Normal if checked else QLineEdit.Password))
        grid.addWidget(show_hf, row, 1)
        row += 1

        self.hf_hint_label = self._muted("Required for speaker diarization (checking...).")
        grid.addWidget(self.hf_hint_label, row, 0, 1, 2)
        row += 1

        grid.addWidget(self._bold("Recording folder:"), row, 0)
        self.output_dir_entry = QLineEdit(self.window_.settings.get("output_dir", "recordings"))
        self.output_dir_entry.textChanged.connect(lambda v: self.window_.settings.__setitem__("output_dir", v))
        grid.addWidget(self.output_dir_entry, row, 1)
        row += 1

        grid.addWidget(self._bold("Batch size:"), row, 0)
        self.batch_size_entry = QLineEdit(str(self.window_.settings.get("batch_size", 16)))
        self.batch_size_entry.setFixedWidth(80)
        self.batch_size_entry.textChanged.connect(self._on_batch_size_changed)
        grid.addWidget(self.batch_size_entry, row, 1)
        row += 1

        grid.addWidget(self._bold("Compute:"), row, 0)
        self.compute_combo = QComboBox()
        self.compute_combo.addItems(["Auto (CUDA/XPU/MPS if available)", "cuda", "xpu", "mps", "cpu"])
        self.compute_combo.currentTextChanged.connect(self._on_compute_changed)
        grid.addWidget(self.compute_combo, row, 1)
        row += 1

        self.hw_summary_label = self._muted("Hardware: checking...")
        root.addWidget(self.hw_summary_label)
        if sys.platform == "darwin":
            # The Mac's dropdown offers no Whisper sizes (see
            # constants.local_models()) - a "recommended model size"
            # doesn't make sense here.
            self.recommended_model_label = None
        else:
            self.recommended_model_label = self._muted("Recommended model: checking...")
            root.addWidget(self.recommended_model_label)

        root.addWidget(self._separator())

        # --- Providers ---------------------------------------------------
        prov_header = QLabel("Providers")
        prov_header.setProperty("role", "title")
        root.addWidget(prov_header)
        prov_sub = self._muted(
            "Add any OpenAI-compatible transcription endpoint (name, base URL, "
            "API key, model). Audio sent to a provider leaves this machine - "
            "the local models above never do. Mark one provider as default; "
            "if it fails at transcription time, the app automatically falls "
            "back to the best local model for your hardware."
        )
        root.addWidget(prov_sub)

        self.provider_list = QListWidget()
        self.provider_list.setMaximumHeight(140)
        root.addWidget(self.provider_list)

        prov_btn_row = QHBoxLayout()
        root.addLayout(prov_btn_row)
        self.add_provider_btn = QPushButton("Add...")
        self.edit_provider_btn = QPushButton("Edit...")
        self.delete_provider_btn = QPushButton("Delete")
        self.set_default_provider_btn = QPushButton("Set as default")
        prov_btn_row.addWidget(self.add_provider_btn)
        prov_btn_row.addWidget(self.edit_provider_btn)
        prov_btn_row.addWidget(self.delete_provider_btn)
        prov_btn_row.addWidget(self.set_default_provider_btn)
        prov_btn_row.addStretch(1)

        self.add_provider_btn.clicked.connect(self._add_provider)
        self.edit_provider_btn.clicked.connect(self._edit_provider)
        self.delete_provider_btn.clicked.connect(self._delete_provider)
        self.set_default_provider_btn.clicked.connect(self._set_default_provider)

        root.addWidget(self._separator())

        # --- Known speakers ---------------------------------------------
        known_header = QLabel("Known speakers")
        known_header.setProperty("role", "title")
        root.addWidget(known_header)
        root.addWidget(self._muted(
            "People whose voice VoxScribe has learned, so that it names them in "
            "new recordings. It learns a voice when you name or confirm a "
            "speaker. Renaming to a name that already exists merges the two."))

        self.known_list = QListWidget()
        self.known_list.setMaximumHeight(200)
        root.addWidget(self.known_list)

        known_btn_row = QHBoxLayout()
        root.addLayout(known_btn_row)
        self.rename_known_btn = QPushButton("Rename...")
        self.delete_known_btn = QPushButton("Delete")
        known_btn_row.addWidget(self.rename_known_btn)
        known_btn_row.addWidget(self.delete_known_btn)
        known_btn_row.addStretch(1)
        self.rename_known_btn.clicked.connect(self._rename_known)
        self.delete_known_btn.clicked.connect(self._delete_known)
        self.known_list.itemDoubleClicked.connect(lambda _item: self._rename_known())

        # One row per pair of names that look like one person spelled two ways.
        self.merge_box = QVBoxLayout()
        root.addLayout(self.merge_box)

        root.addWidget(self._separator())
        info_header = QLabel("Info")
        info_header.setProperty("role", "title")
        root.addWidget(info_header)
        info_sub = QLabel("Features, models used & licenses")
        info_sub.setProperty("role", "muted")
        root.addWidget(info_sub)
        # The Release this install is on, or "development" (a branch, local
        # edits, commits past the tag) - see voxscribe/updates.py.
        self.version_label = self._bold("Installed Release: checking...")
        root.addWidget(self.version_label)
        # When an update check last reached the remote (MainWindow stores it).
        self.update_check_label = QLabel(self._last_checked_text())
        self.update_check_label.setProperty("role", "muted")
        root.addWidget(self.update_check_label)

        info_text = QTextEdit()
        info_text.setReadOnly(True)
        info_text.setFontFamily("Consolas")
        info_text.setPlainText(INFO_TEXT)
        info_text.setMinimumHeight(320)
        root.addWidget(info_text)

    # ------------------------------------------------------------ providers
    def _reload_providers(self):
        import voxscribe.providers as providers

        providers.migrate_from_env()
        self._providers = providers.list_providers()
        default = providers.get_default_provider()
        default_id = default["id"] if default else None

        self.provider_list.clear()
        for p in self._providers:
            label = f"{p['name']} ({p['model'] or 'no model set'})"
            if p["id"] == default_id:
                label += "  [default]"
            item = QListWidgetItem(label)
            item.setData(1, p["id"])
            self.provider_list.addItem(item)

    def _selected_provider_id(self):
        item = self.provider_list.currentItem()
        return item.data(1) if item else None

    def _add_provider(self):
        import voxscribe.providers as providers

        dlg = ProviderDialog(self)
        if dlg.exec() == QDialog.Accepted:
            v = dlg.values()
            providers.add_provider(v["name"], v["base_url"], v["api_key"], v["model"])
            self._reload_providers()

    def _edit_provider(self):
        import voxscribe.providers as providers

        pid = self._selected_provider_id()
        if not pid:
            return
        provider = providers.get_provider(pid)
        dlg = ProviderDialog(self, provider=provider)
        if dlg.exec() == QDialog.Accepted:
            v = dlg.values()
            providers.update_provider(pid, **v)
            self._reload_providers()

    def _delete_provider(self):
        import voxscribe.providers as providers

        pid = self._selected_provider_id()
        if not pid:
            return
        providers.delete_provider(pid)
        self._reload_providers()

    def _set_default_provider(self):
        import voxscribe.providers as providers

        pid = self._selected_provider_id()
        if not pid:
            return
        providers.set_default_provider(pid)
        self._reload_providers()

    # ------------------------------------------------------- known speakers
    def _reload_known_speakers(self):
        import voxscribe.speaker_profiles as speaker_profiles

        profiles = speaker_profiles.load_profiles()
        self.known_list.clear()
        for name in sorted(profiles, key=str.casefold):
            n = profiles[name].get("samples", 1)
            item = QListWidgetItem(f"{name}   ({n} recording{'s' if n != 1 else ''})")
            item.setData(1, name)
            self.known_list.addItem(item)

        while self.merge_box.count():
            row = self.merge_box.takeAt(0)
            if row.layout():
                while row.layout().count():
                    widget = row.layout().takeAt(0).widget()
                    if widget:
                        widget.deleteLater()
        for a, b in speaker_profiles.merge_suggestions(profiles):
            row = QHBoxLayout()
            label = QLabel(f"Same person?  {a}  /  {b}")
            label.setProperty("role", "hint")
            row.addWidget(label, 1)
            for keep, drop in ((a, b), (b, a)):
                button = QPushButton(f"Keep \u201c{keep}\u201d")
                button.clicked.connect(lambda _=False, k=keep, d=drop: self._merge_known(d, k))
                row.addWidget(button)
            self.merge_box.addLayout(row)

    def _selected_known_name(self):
        item = self.known_list.currentItem()
        return item.data(1) if item else None

    def _rename_known(self):
        import voxscribe.speaker_profiles as speaker_profiles

        name = self._selected_known_name()
        if not name:
            return
        new, ok = QInputDialog.getText(self, "Rename known speaker", "Name:", text=name)
        new = new.strip()
        if not ok or not new or new == name:
            return
        if new in speaker_profiles.load_profiles():
            self._merge_known(name, new)
            return
        speaker_profiles.rename_profile(name, new)
        self._reload_known_speakers()

    def _merge_known(self, drop, keep):
        import voxscribe.speaker_profiles as speaker_profiles

        answer = QMessageBox.question(
            self, "Merge known speakers",
            f"Merge \u201c{drop}\u201d into \u201c{keep}\u201d? Both voices are kept "
            f"under \u201c{keep}\u201d; \u201c{drop}\u201d disappears.")
        if answer == QMessageBox.Yes:
            speaker_profiles.rename_profile(drop, keep)
            self._reload_known_speakers()

    def _delete_known(self):
        import voxscribe.speaker_profiles as speaker_profiles

        name = self._selected_known_name()
        if not name:
            return
        answer = QMessageBox.question(
            self, "Delete known speaker",
            f"Forget the voice of \u201c{name}\u201d? VoxScribe will no longer "
            "recognize this person until you name them again.")
        if answer == QMessageBox.Yes:
            speaker_profiles.delete_profile(name)
            self._reload_known_speakers()

    # ------------------------------------------------------------ hardware
    def apply_hardware_info(self, info: dict):
        """Slot for HardwareInfoController.infoReady - fills in the
        placeholders once the (background-thread-determined) hardware/
        bundled info is available."""
        if "error" in info:
            self.hw_summary_label.setText("Hardware: could not be determined")
            if self.recommended_model_label is not None:
                self.recommended_model_label.setText("Recommended model: ?")
            return

        self.hw_summary_label.setText(f"Hardware: {info['hw_summary']}")
        if self.recommended_model_label is not None:
            self.recommended_model_label.setText(f"Recommended model: {info['recommended_model']}")
        if info["diarize_bundled"]:
            self.hf_hint_label.setText("Diarization models are bundled - no token needed.")
        else:
            self.hf_hint_label.setText(
                "Required for speaker diarization.\nCreate a read token at huggingface.co/settings/tokens")

    def _save_hf_token(self):
        from voxscribe.env_file import set_env_value
        token = self.hf_entry.text().strip()
        try:
            set_env_value("HF_TOKEN", token)
        except OSError as e:
            self.hf_hint_label.setText(f"Could not save the token to .env: {e}")
            return
        if token:
            os.environ["HF_TOKEN"] = token
        else:
            os.environ.pop("HF_TOKEN", None)

    def _on_batch_size_changed(self, value):
        try:
            self.window_.settings["batch_size"] = int(value)
        except ValueError:
            pass

    def _on_compute_changed(self, value):
        self.window_.settings["compute"] = value if value in ("cuda", "xpu", "mps", "cpu") else "auto"

    @staticmethod
    def _bold(text):
        lbl = QLabel(text)
        lbl.setStyleSheet("font-weight: 600;")
        return lbl

    @staticmethod
    def _muted(text):
        lbl = QLabel(text)
        lbl.setProperty("role", "muted")
        lbl.setWordWrap(True)
        return lbl

    @staticmethod
    def _separator():
        sep = QFrame()
        sep.setProperty("role", "separator")
        return sep

    def on_page_shown(self):
        self._reload_providers()
        self._reload_known_speakers()
