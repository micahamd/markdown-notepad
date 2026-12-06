"""PySide6 Dictation Properties & Voice Cloning (.npz) configuration dialog."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import shutil
import threading
from typing import Any, Callable, Dict, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

try:
    from tts_manager import (
        DEFAULT_PRESET_VOICES,
        LANGUAGE_SAMPLES,
        REVERB_TTS_AVAILABLE,
        SUPPORTED_LANGUAGES,
        SUPPORTED_VARIANTS,
        VARIANT_LABELS,
        VOICES_DIR,
        ReverbTTSManager,
        TTSSettings,
        _sanitize_voice_id,
        format_preset_label,
        get_tts_manager,
        language_to_label,
        label_to_language,
        label_to_variant,
        variant_to_label,
    )

    TTS_MANAGER_AVAILABLE = True
except Exception as _tts_imp_err:  # pragma: no cover - guarded fallback
    TTS_MANAGER_AVAILABLE = False
    _TTS_IMPORT_ERROR = str(_tts_imp_err)
    REVERB_TTS_AVAILABLE = False
    SUPPORTED_VARIANTS = ("int8", "int4", "fp16", "fp32")
    VARIANT_LABELS = {
        "int8": "int8 (307 MB — Recommended)",
        "int4": "int4 (191 MB — Compact)",
        "fp16": "fp16 (594 MB — Half Precision)",
        "fp32": "fp32 (1.19 GB — Full Precision)",
    }
    SUPPORTED_LANGUAGES = {"en": "English"}
    LANGUAGE_SAMPLES = {"en": "Hello! This is local dictation powered by Reverb text to speech."}
    DEFAULT_PRESET_VOICES = ("en_female_narrator",)
    VOICES_DIR = Path.home() / ".markitdown_tts" / "voices"
    TTSSettings = None  # type: ignore[assignment,misc]
    ReverbTTSManager = None  # type: ignore[assignment,misc]

    def get_tts_manager() -> Any:
        return None

    def format_preset_label(voice_name: str) -> str:
        return voice_name

    def variant_to_label(variant: str) -> str:
        return VARIANT_LABELS.get(variant, variant)

    def label_to_variant(label: str) -> str:
        for code, lbl in VARIANT_LABELS.items():
            if label in (code, lbl):
                return code
        return "int8"

    def language_to_label(code: str) -> str:
        return f"{SUPPORTED_LANGUAGES.get(code, code)} ({code})"

    def label_to_language(label: str) -> str:
        return "en"

    def _sanitize_voice_id(name: str) -> str:
        return "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in (name or "custom").lower()).strip("_-") or "custom"


class DictationPropertiesQtDialog(QDialog):
    """Qt dialog for configuring Reverb-TTS variant, voice, .npz cloning, speed, and device."""

    settingsSaved = Signal(object)
    _statusSignal = Signal(str)
    _speakingSignal = Signal(bool)
    _trainFinishedSignal = Signal(object, str)

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        manager: Optional[Any] = None,
        on_save: Optional[Callable[[Any], None]] = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Dictation Properties — Reverb-TTS")
        self.resize(660, 610)
        self.setMinimumSize(560, 520)

        self.manager = manager if manager is not None else (get_tts_manager() if TTS_MANAGER_AVAILABLE else None)
        self.on_save = on_save
        self.result: Optional[Any] = None
        self._saved_committed = False
        self._busy_training = False
        self._closing = False

        self._initial_snapshot: Dict[str, Any] = {}
        if self.manager is not None and hasattr(self.manager, "settings"):
            with self.manager._settings_lock:
                self.manager.settings.normalize()
                self._initial_snapshot = {
                    k: v for k, v in asdict(self.manager.settings).items() if k != "custom_voices"
                }

        self._statusSignal.connect(self._on_status_ui)
        self._speakingSignal.connect(self._on_speaking_ui)
        self._trainFinishedSignal.connect(self._on_train_finished_ui)

        self._build_ui()
        self._load_settings_into_ui()

        if self.manager is not None:
            self.manager.add_status_listener(self._emit_status_threadsafe)
            self.manager.add_state_listener(self._emit_speaking_threadsafe)

    # ------------------------------------------------------------------ Thread-safe bridges

    def _emit_status_threadsafe(self, msg: str) -> None:
        if self._closing:
            return
        try:
            self._statusSignal.emit(str(msg))
        except RuntimeError:
            pass

    def _emit_speaking_threadsafe(self, speaking: bool) -> None:
        if self._closing:
            return
        try:
            self._speakingSignal.emit(bool(speaking))
        except RuntimeError:
            pass

    def _on_status_ui(self, msg: str) -> None:
        self._status_lbl.setText(msg)

    def _on_speaking_ui(self, speaking: bool) -> None:
        self._test_btn.setEnabled((not speaking) and self.manager is not None)
        self._stop_btn.setEnabled(speaking and self.manager is not None)

    # ------------------------------------------------------------------ UI Construction

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # Header banner
        banner = QLabel(
            "<b>Local Neural Dictation (Reverb-TTS)</b> — Select model precision, speaker voice, "
            "cloned .npz profile, speed, and compute device.",
            self,
        )
        banner.setWordWrap(True)
        root.addWidget(banner)

        is_dark = self.palette().color(self.backgroundRole()).lightness() < 128
        if not TTS_MANAGER_AVAILABLE:
            warn = QLabel(f"TTS engine unavailable: {_TTS_IMPORT_ERROR}", self)
            err_col = "#f87171" if is_dark else "#dc2626"
            warn.setStyleSheet(f"color: {err_col}; font-weight: 600;")
            warn.setWordWrap(True)
            root.addWidget(warn)
        elif not REVERB_TTS_AVAILABLE:
            warn = QLabel(
                "Note: 'reverb-tts' package is not installed yet. Settings can still be edited and saved.",
                self,
            )
            warn_col = "#fbbf24" if is_dark else "#d97706"
            warn.setStyleSheet(f"color: {warn_col};")
            warn.setWordWrap(True)
            root.addWidget(warn)

        self._tabs = QTabWidget(self)
        self._tabs.addTab(self._build_general_tab(), "Dictation && Voice")
        self._tabs.addTab(self._build_cloning_tab(), "Voice Cloning (.npz)")
        root.addWidget(self._tabs, 1)

        # Status + Action Buttons
        self._status_lbl = QLabel("Ready", self)
        self._status_lbl.setWordWrap(True)
        root.addWidget(self._status_lbl)

        btn_row = QHBoxLayout()
        self._reset_btn = QPushButton("Reset Defaults", self)
        self._reset_btn.clicked.connect(self._reset_defaults)
        btn_row.addWidget(self._reset_btn)

        btn_row.addStretch(1)

        self._cancel_btn = QPushButton("Cancel", self)
        self._cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(self._cancel_btn)

        self._save_btn = QPushButton("Save && Apply", self)
        self._save_btn.setObjectName("PrimaryButton")
        self._save_btn.setDefault(True)
        self._save_btn.clicked.connect(self._save_and_close)
        btn_row.addWidget(self._save_btn)

        root.addLayout(btn_row)

    def _build_general_tab(self) -> QWidget:
        tab = QWidget(self)
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(10)

        # Model & Device Group
        grp_engine = QGroupBox("Model & Hardware", tab)
        eng_form = QFormLayout(grp_engine)
        eng_form.setSpacing(8)

        self._variant_cb = QComboBox(grp_engine)
        for code in SUPPORTED_VARIANTS:
            self._variant_cb.addItem(variant_to_label(code), code)
        eng_form.addRow("Model Variant:", self._variant_cb)

        self._device_cb = QComboBox(grp_engine)
        for dev, label in (("auto", "Auto (CUDA if available, else CPU)"), ("cuda", "CUDA (GPU)"), ("cpu", "CPU")):
            self._device_cb.addItem(label, dev)
        eng_form.addRow("Compute Device:", self._device_cb)

        self._lang_cb = QComboBox(grp_engine)
        for code in SUPPORTED_LANGUAGES:
            self._lang_cb.addItem(language_to_label(code), code)
        self._lang_cb.currentIndexChanged.connect(self._on_language_changed)
        eng_form.addRow("Language:", self._lang_cb)

        lay.addWidget(grp_engine)

        # Voice Selection Group
        grp_voice = QGroupBox("Voice Selection", tab)
        v_form = QFormLayout(grp_voice)
        v_form.setSpacing(8)

        mode_row = QHBoxLayout()
        self._preset_radio = QRadioButton("Preset Speaker", grp_voice)
        self._custom_radio = QRadioButton("Custom Cloned Voice (.npz)", grp_voice)
        self._preset_radio.toggled.connect(self._on_voice_mode_toggled)
        mode_row.addWidget(self._preset_radio)
        mode_row.addWidget(self._custom_radio)
        mode_row.addStretch(1)
        v_form.addRow("Voice Mode:", mode_row)

        self._preset_cb = QComboBox(grp_voice)
        presets = self.manager.list_preset_voices() if self.manager is not None else list(DEFAULT_PRESET_VOICES)
        for p in presets:
            self._preset_cb.addItem(format_preset_label(p), p)
        v_form.addRow("Preset Voice:", self._preset_cb)

        custom_row = QHBoxLayout()
        self._custom_cb = QComboBox(grp_voice)
        custom_row.addWidget(self._custom_cb, 1)

        self._import_npz_btn = QPushButton("Browse .npz...", grp_voice)
        self._import_npz_btn.setToolTip("Select an existing Reverb-TTS .npz cloned voice file")
        self._import_npz_btn.clicked.connect(self._import_npz_file)
        custom_row.addWidget(self._import_npz_btn)
        v_form.addRow("Cloned Voice (.npz):", custom_row)

        lay.addWidget(grp_voice)

        # Speech Parameters Group
        grp_params = QGroupBox("Speech Parameters", tab)
        p_form = QFormLayout(grp_params)
        p_form.setSpacing(8)

        speed_row = QHBoxLayout()
        self._speed_slider = QSlider(Qt.Orientation.Horizontal, grp_params)
        self._speed_slider.setRange(60, 180)
        self._speed_slider.setSingleStep(5)
        self._speed_spin = QDoubleSpinBox(grp_params)
        self._speed_spin.setRange(0.60, 1.80)
        self._speed_spin.setSingleStep(0.05)
        self._speed_spin.setDecimals(2)
        self._speed_spin.setSuffix("x")
        def _sync_slider_to_spin(v: int) -> None:
            self._speed_spin.blockSignals(True)
            try:
                self._speed_spin.setValue(v / 100.0)
            finally:
                self._speed_spin.blockSignals(False)

        def _sync_spin_to_slider(v: float) -> None:
            self._speed_slider.blockSignals(True)
            try:
                self._speed_slider.setValue(round(v * 100))
            finally:
                self._speed_slider.blockSignals(False)

        self._speed_slider.valueChanged.connect(_sync_slider_to_spin)
        self._speed_spin.valueChanged.connect(_sync_spin_to_slider)
        speed_row.addWidget(self._speed_slider, 1)
        speed_row.addWidget(self._speed_spin)
        p_form.addRow("Speech Speed:", speed_row)

        adv_row = QHBoxLayout()
        self._pace_cb = QComboBox(grp_params)
        self._pace_cb.addItem("Speech (Conversational)", "speech")
        self._pace_cb.addItem("Recording (Measured)", "recording")
        adv_row.addWidget(self._pace_cb)

        adv_row.addWidget(QLabel("Steps:", grp_params))
        self._steps_spin = QSpinBox(grp_params)
        self._steps_spin.setRange(4, 16)
        adv_row.addWidget(self._steps_spin)
        adv_row.addStretch(1)
        p_form.addRow("Pace & Quality:", adv_row)

        self._skip_code_chk = QCheckBox("Skip fenced code blocks while reading documents", grp_params)
        self._auto_read_ai_chk = QCheckBox("Automatically read AI replies aloud", grp_params)
        p_form.addRow("", self._skip_code_chk)
        p_form.addRow("", self._auto_read_ai_chk)

        lay.addWidget(grp_params)

        # Audition Group
        grp_test = QGroupBox("Audition", tab)
        t_row = QHBoxLayout(grp_test)
        self._test_edit = QLineEdit(LANGUAGE_SAMPLES.get("en", ""), grp_test)
        self._test_btn = QPushButton("▶ Test Voice", grp_test)
        self._test_btn.clicked.connect(self._test_voice)
        self._stop_btn = QPushButton("⏹ Stop", grp_test)
        self._stop_btn.setEnabled(bool(self.manager is not None and self.manager.is_speaking()))
        self._stop_btn.clicked.connect(self._stop_voice)
        t_row.addWidget(self._test_edit, 1)
        t_row.addWidget(self._test_btn)
        t_row.addWidget(self._stop_btn)
        lay.addWidget(grp_test)

        lay.addStretch(1)
        return tab

    def _build_cloning_tab(self) -> QWidget:
        tab = QWidget(self)
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(10)

        # Existing custom voices
        grp_saved = QGroupBox("Saved Cloned Voices (.npz)", tab)
        s_lay = QVBoxLayout(grp_saved)
        self._voices_list = QListWidget(grp_saved)
        self._voices_list.setMinimumHeight(110)
        s_lay.addWidget(self._voices_list)

        s_btns = QHBoxLayout()
        btn_use = QPushButton("Set Active", grp_saved)
        btn_use.clicked.connect(self._activate_selected_custom_voice)
        btn_del = QPushButton("Delete Selected", grp_saved)
        btn_del.clicked.connect(self._delete_selected_custom_voice)
        s_btns.addWidget(btn_use)
        s_btns.addWidget(btn_del)
        s_btns.addStretch(1)
        s_lay.addLayout(s_btns)
        lay.addWidget(grp_saved)

        # Train new custom voice from audio
        grp_train = QGroupBox("Encode New Voice Clone (.npz) from Reference Audio", tab)
        t_form = QFormLayout(grp_train)
        t_form.setSpacing(8)

        self._clone_name_edit = QLineEdit(grp_train)
        self._clone_name_edit.setPlaceholderText("e.g., My Narrator Voice")
        t_form.addRow("Voice Name:", self._clone_name_edit)

        aud_row = QHBoxLayout()
        self._clone_audio_edit = QLineEdit(grp_train)
        self._clone_audio_edit.setPlaceholderText("Select 3–10 second clean speech WAV/MP3/FLAC/M4A...")
        btn_browse_aud = QPushButton("Browse Audio...", grp_train)
        btn_browse_aud.clicked.connect(self._browse_reference_audio)
        aud_row.addWidget(self._clone_audio_edit, 1)
        aud_row.addWidget(btn_browse_aud)
        t_form.addRow("Reference Audio:", aud_row)

        self._clone_lang_cb = QComboBox(grp_train)
        for code in SUPPORTED_LANGUAGES:
            self._clone_lang_cb.addItem(language_to_label(code), code)
        t_form.addRow("Audio Language:", self._clone_lang_cb)

        self._clone_transcript = QPlainTextEdit(grp_train)
        self._clone_transcript.setPlaceholderText("Enter the verbatim spoken transcript matching the audio clip...")
        self._clone_transcript.setFixedHeight(74)
        t_form.addRow("Transcript:", self._clone_transcript)

        self._train_btn = QPushButton("Encode && Save .npz Voice", grp_train)
        self._train_btn.clicked.connect(self._train_custom_voice)
        t_form.addRow("", self._train_btn)

        lay.addWidget(grp_train)
        lay.addStretch(1)
        return tab

    # ------------------------------------------------------------------ Load / Collect Settings

    def _load_settings_into_ui(self) -> None:
        if self.manager is not None:
            s = self.manager.settings
        elif TTSSettings is not None:
            s = TTSSettings.load()
        else:
            return

        idx_v = self._variant_cb.findData(s.variant)
        if idx_v >= 0:
            self._variant_cb.setCurrentIndex(idx_v)

        idx_d = self._device_cb.findData(s.device)
        if idx_d >= 0:
            self._device_cb.setCurrentIndex(idx_d)

        idx_l = self._lang_cb.findData(s.language)
        if idx_l >= 0:
            self._lang_cb.setCurrentIndex(idx_l)

        idx_p = self._preset_cb.findData(s.voice_id)
        if idx_p >= 0:
            self._preset_cb.setCurrentIndex(idx_p)

        self._speed_spin.setValue(float(s.speed))
        idx_pace = self._pace_cb.findData(s.pace)
        if idx_pace >= 0:
            self._pace_cb.setCurrentIndex(idx_pace)
        self._steps_spin.setValue(int(s.steps))
        self._skip_code_chk.setChecked(bool(s.skip_code_blocks))
        self._auto_read_ai_chk.setChecked(bool(s.auto_read_ai_replies))

        self._refresh_custom_voices_ui(selected_id=s.voice_id if s.voice_type == "custom" else None)

        if s.voice_type == "custom" and self._custom_cb.count() > 0:
            self._custom_radio.setChecked(True)
        else:
            self._preset_radio.setChecked(True)
        self._on_voice_mode_toggled()

    def _refresh_custom_voices_ui(self, selected_id: Optional[str] = None) -> None:
        self._custom_cb.clear()
        self._voices_list.clear()
        if self.manager is None:
            return

        customs = list(self.manager.settings.custom_voices)
        for rec in customs:
            vid = str(rec.get("id") or "")
            name = str(rec.get("name") or vid)
            npz = str(rec.get("npz_file") or "")
            lang = str(rec.get("language") or "en")
            label = f"{name} [{lang}] ({npz})"
            self._custom_cb.addItem(label, vid)

            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, vid)
            self._voices_list.addItem(item)

        if selected_id:
            idx = self._custom_cb.findData(selected_id)
            if idx >= 0:
                self._custom_cb.setCurrentIndex(idx)

    def _collect_settings(self) -> Any:
        if TTSSettings is None:
            return None
        current_customs = [dict(v) for v in self.manager.settings.custom_voices] if self.manager is not None else []
        is_custom = self._custom_radio.isChecked() and self._custom_cb.count() > 0
        voice_type = "custom" if is_custom else "preset"
        voice_id = (
            str(self._custom_cb.currentData() or "")
            if is_custom
            else str(self._preset_cb.currentData() or "en_female_narrator")
        )
        base_steps = int(self._steps_spin.value())
        settings_obj = TTSSettings(
            variant=str(self._variant_cb.currentData() or "int8"),
            device=str(self._device_cb.currentData() or "auto"),
            voice_type=voice_type,
            voice_id=voice_id or "en_female_narrator",
            language=str(self._lang_cb.currentData() or "en"),
            speed=float(self._speed_spin.value()),
            pace=str(self._pace_cb.currentData() or "speech"),
            steps=base_steps,
            seed=self.manager.settings.seed if self.manager is not None else None,
            max_chars_per_chunk=self.manager.settings.max_chars_per_chunk if self.manager is not None else 320,
            max_input_chars=self.manager.settings.max_input_chars if self.manager is not None else 0,
            skip_code_blocks=bool(self._skip_code_chk.isChecked()),
            auto_read_ai_replies=bool(self._auto_read_ai_chk.isChecked()),
            custom_voices=current_customs,
        )
        settings_obj.normalize()
        return settings_obj

    def _apply_to_manager(self) -> Any:
        new_settings = self._collect_settings()
        if new_settings is None:
            return None
        if self.manager is not None:
            with self.manager._settings_lock:
                new_settings.custom_voices = [dict(v) for v in self.manager.settings.custom_voices]
                new_settings.normalize()
                self.manager.settings = new_settings
                new_settings.save(self.manager.settings_file)
        else:
            new_settings.save()
        return new_settings

    # ------------------------------------------------------------------ Actions

    def _on_voice_mode_toggled(self) -> None:
        is_custom = self._custom_radio.isChecked()
        self._preset_cb.setEnabled(not is_custom)
        self._custom_cb.setEnabled(is_custom and self._custom_cb.count() > 0)

    def _on_language_changed(self) -> None:
        code = str(self._lang_cb.currentData() or "en")
        cur = self._test_edit.text().strip()
        if not cur or cur in LANGUAGE_SAMPLES.values():
            self._test_edit.setText(LANGUAGE_SAMPLES.get(code, LANGUAGE_SAMPLES.get("en", "")))

    def _import_npz_file(self) -> None:
        if self.manager is None:
            return
        fp, _ = QFileDialog.getOpenFileName(
            self,
            "Select Cloned Voice Codec (.npz)",
            str(self.manager.voices_dir if self.manager.voices_dir.exists() else Path.home()),
            "NumPy Voice Files (*.npz);;All Files (*.*)",
        )
        if not fp:
            return
        src = Path(fp)
        if not src.is_file():
            return

        voices_dir = Path(self.manager.voices_dir)
        voices_dir.mkdir(parents=True, exist_ok=True)
        vid = _sanitize_voice_id(src.stem)
        dest_name = f"{vid}.npz"
        dest_path = (voices_dir / dest_name).resolve()

        try:
            if src.resolve() != dest_path:
                shutil.copy2(src, dest_path)
        except Exception as exc:
            QMessageBox.critical(self, "Import Failed", f"Could not copy .npz file:\n{exc}")
            return

        lang = str(self._lang_cb.currentData() or "en")
        record = {
            "id": vid,
            "name": src.stem.replace("_", " ").title(),
            "language": lang if lang in SUPPORTED_LANGUAGES else "en",
            "transcript": "",
            "npz_file": dest_name,
            "source_audio": str(src),
            "duration_sec": 0.0,
            "created_at": datetime.utcnow().isoformat(timespec="seconds"),
        }
        with self.manager._settings_lock:
            self.manager.settings.add_or_update_custom_voice(record)
            self.manager.settings.voice_type = "custom"
            self.manager.settings.voice_id = vid
            self.manager.settings.save(self.manager.settings_file)

        self._refresh_custom_voices_ui(selected_id=vid)
        self._custom_radio.setChecked(True)
        self._on_voice_mode_toggled()
        self._status_lbl.setText(f"Loaded custom .npz voice '{record['name']}' ({dest_name}).")

    def _browse_reference_audio(self) -> None:
        fp, _ = QFileDialog.getOpenFileName(
            self,
            "Select Reference Speech Audio (3–10 seconds)",
            str(Path.home()),
            "Audio Files (*.wav *.mp3 *.flac *.ogg *.m4a);;All Files (*.*)",
        )
        if fp:
            self._clone_audio_edit.setText(fp)
            if not self._clone_name_edit.text().strip():
                self._clone_name_edit.setText(Path(fp).stem.replace("_", " ").title())

    def _train_custom_voice(self) -> None:
        if self.manager is None or self._busy_training:
            return
        name = self._clone_name_edit.text().strip()
        audio_path = self._clone_audio_edit.text().strip()
        transcript = self._clone_transcript.toPlainText().strip()
        lang = str(self._clone_lang_cb.currentData() or "en")

        if not name or not audio_path or not transcript:
            QMessageBox.warning(
                self,
                "Missing Information",
                "Please provide a voice name, reference audio file, and verbatim transcript.",
            )
            return

        self._apply_to_manager()
        self._busy_training = True
        self._train_btn.setEnabled(False)
        self._status_lbl.setText(f"Encoding custom voice '{name}'...")

        def _worker() -> None:
            rec = None
            err = ""
            try:
                rec = self.manager.train_custom_voice(
                    name=name,
                    audio_path=audio_path,
                    transcript=transcript,
                    language=lang,
                    set_active=True,
                )
            except Exception as exc:
                err = str(exc)
                if self.manager is not None and hasattr(self.manager, "_emit_status"):
                    try:
                        self.manager._emit_status(f"TTS error: {err}")
                    except Exception:
                        pass
            if not self._closing:
                try:
                    self._trainFinishedSignal.emit(rec, err)
                except RuntimeError:
                    pass

        threading.Thread(target=_worker, daemon=True).start()

    def _on_train_finished_ui(self, record: Any, err: str) -> None:
        self._busy_training = False
        if self._closing:
            return
        self._train_btn.setEnabled(True)
        if err:
            self._status_lbl.setText("Voice cloning failed.")
            QMessageBox.critical(self, "Voice Cloning Error", err)
            return
        if isinstance(record, dict):
            vid = str(record.get("id") or "")
            self._refresh_custom_voices_ui(selected_id=vid)
            self._custom_radio.setChecked(True)
            self._on_voice_mode_toggled()
            self._status_lbl.setText(f"Encoded and saved custom voice '{record.get('name', vid)}'.")

    def _activate_selected_custom_voice(self) -> None:
        if self.manager is None:
            return
        item = self._voices_list.currentItem()
        if item is None:
            return
        vid = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if not vid:
            return
        with self.manager._settings_lock:
            rec = self.manager.settings.get_custom_voice(vid)
            if not rec:
                return
            self.manager.settings.voice_type = "custom"
            self.manager.settings.voice_id = vid
            self.manager.settings.save(self.manager.settings_file)
        self._refresh_custom_voices_ui(selected_id=vid)
        self._custom_radio.setChecked(True)
        self._on_voice_mode_toggled()
        self._status_lbl.setText(f"Active voice set to '{rec.get('name', vid)}'.")

    def _delete_selected_custom_voice(self) -> None:
        if self.manager is None:
            return
        item = self._voices_list.currentItem()
        if item is None:
            return
        vid = str(item.data(Qt.ItemDataRole.UserRole) or "")
        rec = self.manager.settings.get_custom_voice(vid)
        if not rec:
            return
        ans = QMessageBox.question(
            self,
            "Delete Custom Voice",
            f"Permanently delete custom voice '{rec.get('name', vid)}' from disk?",
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        if self.manager.delete_custom_voice(vid):
            self._refresh_custom_voices_ui(
                selected_id=self.manager.settings.voice_id if self.manager.settings.voice_type == "custom" else None
            )
            if self.manager.settings.voice_type != "custom":
                self._preset_radio.setChecked(True)
            self._on_voice_mode_toggled()
            self._status_lbl.setText(f"Deleted custom voice '{rec.get('name', vid)}'.")

    def _test_voice(self) -> None:
        if self.manager is None:
            return
        self._apply_to_manager()
        sample = self._test_edit.text().strip()
        if not self.manager.speak_preview(sample_text=sample):
            QMessageBox.information(self, "Audition", "Enter sample text to test voice.")

    def _stop_voice(self) -> None:
        if self.manager is not None:
            self.manager.stop()

    def _reset_defaults(self) -> None:
        if TTSSettings is None:
            return
        if self.manager is not None:
            with self.manager._settings_lock:
                kept = [dict(v) for v in self.manager.settings.custom_voices]
                self.manager.settings = TTSSettings(custom_voices=kept)
                self.manager.settings.save(self.manager.settings_file)
        self._load_settings_into_ui()
        self._status_lbl.setText("Restored default Dictation Properties (custom voices kept).")

    def _save_and_close(self) -> None:
        saved = self._apply_to_manager()
        self._saved_committed = True
        self.result = saved
        self.settingsSaved.emit(saved)
        if self.on_save is not None and saved is not None:
            try:
                self.on_save(saved)
            except Exception:
                pass
        self.accept()

    def _cleanup(self) -> None:
        self._closing = True
        if self.manager is not None:
            try:
                self.manager.remove_status_listener(self._emit_status_threadsafe)
                self.manager.remove_state_listener(self._emit_speaking_threadsafe)
            except Exception:
                pass
            if getattr(self.manager, "current_tag", None) == "preview":
                try:
                    self.manager.stop()
                except Exception:
                    pass
            if not self._saved_committed and self._initial_snapshot and not self._busy_training:
                try:
                    with self.manager._settings_lock:
                        for k, v in self._initial_snapshot.items():
                            setattr(self.manager.settings, k, v)
                        self.manager.settings.normalize()
                        self.manager.settings.save(self.manager.settings_file)
                except Exception:
                    pass

    def done(self, result: int) -> None:
        self._cleanup()
        super().done(result)
