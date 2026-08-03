"""
recording_v5.py  –  Python/PyQt6 port of the MATLAB recording_v5 app

Requirements:
    pip install PyQt6 sounddevice soundfile numpy scipy matplotlib
"""

import sys
import re
import time
import csv
import threading
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

from PyQt6.QtCore import Qt, QTimer, QEvent, pyqtSignal, QObject
from PyQt6.QtGui import QKeyEvent, QFont
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QTextEdit, QLineEdit, QSlider, QSpinBox, QDoubleSpinBox,
    QFileDialog, QMessageBox, QHBoxLayout, QVBoxLayout,
    QGridLayout, QFrame, QSizePolicy
)

# matplotlib を PyQt6 バックエンドで使用
import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


# ---------------------------------------------------------------------------
# 定数
# ---------------------------------------------------------------------------
SAMPLE_RATE = 44100   # Hz
N_CHANNELS  = 1
DTYPE       = "float32"


# ---------------------------------------------------------------------------
# 録音スレッド用シグナルブリッジ
# ---------------------------------------------------------------------------
class RecorderSignals(QObject):
    finished = pyqtSignal(np.ndarray, int)   # (audio_data, sample_rate)


class AudioRecorder:
    """sounddevice を使った非ブロッキング録音"""

    def __init__(self):
        self.signals   = RecorderSignals()
        self._frames   = []
        self._stream   = None
        self._running  = False

    def start(self):
        self._frames  = []
        self._running = True
        self._stream  = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=N_CHANNELS,
            dtype=DTYPE,
            callback=self._callback
        )
        self._stream.start()

    def stop(self):
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream  = None
        self._running = False
        if self._frames:
            data = np.concatenate(self._frames, axis=0).flatten()
        else:
            data = np.zeros(0, dtype=np.float32)
        self.signals.finished.emit(data, SAMPLE_RATE)

    def _callback(self, indata, frames, time_info, status):
        self._frames.append(indata.copy())


# ---------------------------------------------------------------------------
# Matplotlib キャンバス
# ---------------------------------------------------------------------------
class WaveformCanvas(FigureCanvas):
    def __init__(self, parent=None):
        self.fig = Figure(facecolor="#1e1e1e")
        super().__init__(self.fig)
        self.setParent(parent)
        self.ax = self.fig.add_subplot(111)
        self._style_ax()
        self.fig.tight_layout(pad=1.5)

    def _style_ax(self):
        ax = self.ax
        ax.set_facecolor("#1e1e1e")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#555")
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
        ax.title.set_color("white")
        ax.set_title("Recorded Audio")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")

    def plot_waveform(self, signal, sample_rate, key_log, offset_sec,
                      plot_duration, segment_length, limit=True):
        """
        Parameters
        ----------
        signal        : np.ndarray  録音波形
        sample_rate   : int
        key_log       : list of (elapsed_time, key_name)
        offset_sec    : float       キーマーカーのオフセット（秒）
        plot_duration : float       表示する秒数
        segment_length: int         セグメント長（サンプル数）
        limit         : bool        True なら先頭 plot_duration 秒に x 軸を制限
        """
        self.ax.cla()
        self._style_ax()

        if signal is None or len(signal) == 0:
            self.draw()
            return

        t = np.arange(len(signal)) / sample_rate
        total_length = len(signal) / sample_rate

        self.ax.plot(t, signal, color="#4fc3f7", linewidth=0.6)

        if limit:
            self.ax.set_xlim(0, min(total_length, plot_duration))

        # キーマーカー・セグメントハイライトを描画
        if key_log:
            y_range = self.ax.get_ylim()
            seg_sec  = segment_length / sample_rate
            half_seg = seg_sec / 2

            for elapsed, key in key_log:
                x = elapsed + offset_sec
                if x < 0 or x > t[-1]:
                    continue
                if limit and x > plot_duration:
                    break

                # 赤破線
                self.ax.axvline(x=x, color="red", linestyle="--", linewidth=1)

                # キー名テキスト
                idx = int(np.clip(round(x * sample_rate), 0, len(signal) - 1))
                yval = signal[idx]
                self.ax.text(
                    x + 0.05, yval + 0.05, key,
                    color="green", fontsize=14, ha="center"
                )

                # セグメントハイライト
                x_start = x - half_seg
                x_end   = x + half_seg
                if x_end > 0 and x_start < t[-1]:
                    self.ax.axvspan(
                        x_start, x_end,
                        color="#8080ff", alpha=0.25
                    )

        self.fig.tight_layout(pad=1.5)
        self.draw()


# ---------------------------------------------------------------------------
# メインウィンドウ
# ---------------------------------------------------------------------------
class RecordingApp(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Recording App")
        self.resize(1392, 757)
        self.setStyleSheet("""
            QMainWindow, QWidget { background-color: #2b2b2b; color: #eeeeee; }
            QPushButton {
                background-color: #3c3f41; color: #eeeeee;
                border: 1px solid #555; border-radius: 4px; padding: 4px 8px;
            }
            QPushButton:hover    { background-color: #4e5254; }
            QPushButton:pressed  { background-color: #5a8a5a; }
            QPushButton:checked  { background-color: #8b2020; color: white; }
            QTextEdit, QLineEdit {
                background-color: #1e1e1e; color: #eeeeee;
                border: 1px solid #555; border-radius: 3px;
            }
            QSpinBox, QDoubleSpinBox {
                background-color: #3c3f41; color: #eeeeee;
                border: 1px solid #555;
            }
            QSlider::groove:horizontal { height: 4px; background: #555; }
            QSlider::handle:horizontal {
                background: #4fc3f7; width: 14px; height: 14px;
                margin: -5px 0; border-radius: 7px;
            }
            QLabel { color: #eeeeee; }
        """)

        # --- アプリ状態 ---
        self._signal      = None          # np.ndarray
        self._sample_rate = SAMPLE_RATE
        self._key_log     = []            # list of [elapsed, key]
        self._key_count   = 0
        self._start_time  = None          # time.perf_counter() 基点
        self._is_recording = True        # 録音中フラグ
        self._input_text   = ""           # Input欄の内部バッファ
        self._recorder    = AudioRecorder()
        self._recorder.signals.finished.connect(self._on_recording_finished)

        self._full_text          = ""
        self._word_list          = []
        self._current_word_index = 0   # 0-based

        self._build_ui()

        # 録音中にスペースキーなどが子ウィジェットに消費されないよう
        # アプリケーション全体のイベントフィルタとして登録する
        QApplication.instance().installEventFilter(self)

    # -----------------------------------------------------------------------
    # UI 構築
    # -----------------------------------------------------------------------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # ===== 左パネル =====
        left = QVBoxLayout()
        left.setSpacing(8)

        # REC + ランプ
        rec_row = QHBoxLayout()
        self.btn_rec = QPushButton("REC")
        self.btn_rec.setCheckable(True)
        self.btn_rec.setFixedSize(83, 80)
        font_rec = QFont()
        font_rec.setPointSize(14)
        font_rec.setBold(True)
        self.btn_rec.setFont(font_rec)
        self.btn_rec.toggled.connect(self._on_rec_toggled)
        rec_row.addWidget(self.btn_rec)

        self.lamp = QLabel()
        self.lamp.setFixedSize(26, 26)
        self._set_lamp_color("#888888")
        rec_row.addWidget(self.lamp, alignment=Qt.AlignmentFlag.AlignVCenter)
        rec_row.addStretch()
        left.addLayout(rec_row)

        left.addStretch(1)

        # Plot Duration
        pd_row = QHBoxLayout()
        pd_row.addWidget(QLabel("Plot Duration"))
        self.spin_plot_dur = QDoubleSpinBox()
        self.spin_plot_dur.setRange(0.1, 3600)
        self.spin_plot_dur.setValue(5.0)
        self.spin_plot_dur.setSingleStep(1.0)
        self.spin_plot_dur.valueChanged.connect(self._on_plot_duration_changed)
        pd_row.addWidget(self.spin_plot_dur)
        left.addLayout(pd_row)

        # Offset Limit
        ol_row = QHBoxLayout()
        ol_row.addWidget(QLabel("Offset Limit"))
        self.spin_offset_limit = QDoubleSpinBox()
        self.spin_offset_limit.setRange(0.001, 9999)
        self.spin_offset_limit.setValue(1.0)
        self.spin_offset_limit.setSingleStep(0.1)
        self.spin_offset_limit.valueChanged.connect(self._on_offset_limit_changed)
        ol_row.addWidget(self.spin_offset_limit)
        left.addLayout(ol_row)

        # Segment Length
        sl_row = QHBoxLayout()
        sl_row.addWidget(QLabel("Segment Length"))
        self.edit_seg_len = QLineEdit("12000")
        self.edit_seg_len.setFixedWidth(90)
        self.edit_seg_len.editingFinished.connect(self._on_segment_length_changed)
        sl_row.addWidget(self.edit_seg_len)
        left.addLayout(sl_row)

        left.addStretch(1)

        # Load Waveform / Load Key Log
        self.btn_load_wav = QPushButton("Load Waveform")
        self.btn_load_wav.clicked.connect(self._on_load_waveform)
        left.addWidget(self.btn_load_wav)

        self.btn_load_log = QPushButton("Load Key Log")
        self.btn_load_log.clicked.connect(self._on_load_keylog)
        left.addWidget(self.btn_load_log)

        left.addStretch(1)

        # Segment / Reset
        self.btn_segment = QPushButton("Segment")
        self.btn_segment.clicked.connect(self._on_segment)
        left.addWidget(self.btn_segment)

        self.btn_reset = QPushButton("Reset")
        self.btn_reset.clicked.connect(self._on_reset)
        left.addWidget(self.btn_reset)

        left.addStretch(2)
        root.addLayout(left)

        # ===== 右パネル =====
        right = QVBoxLayout()
        right.setSpacing(6)

        # 波形キャンバス
        self.canvas = WaveformCanvas()
        self.canvas.setMinimumHeight(260)
        right.addWidget(self.canvas)

        # オフセットスライダー
        offset_row = QHBoxLayout()
        offset_row.addWidget(QLabel("Offset"))
        self.slider_offset = QSlider(Qt.Orientation.Horizontal)
        self.slider_offset.setMinimum(-1000)
        self.slider_offset.setMaximum(1000)
        self.slider_offset.setValue(0)
        self.slider_offset.setTickInterval(100)
        self.slider_offset.valueChanged.connect(self._on_offset_changed)
        offset_row.addWidget(self.slider_offset)
        right.addLayout(offset_row)

        # Set Text ボタン + Current Word 表示エリア
        word_row = QHBoxLayout()
        self.btn_set_text = QPushButton("Set Text")
        self.btn_set_text.setFixedWidth(100)
        self.btn_set_text.clicked.connect(self._on_set_text)
        word_row.addWidget(self.btn_set_text)

        self.lbl_current_word = QLabel("Current Word")
        font_cw = QFont()
        font_cw.setPointSize(28)
        self.lbl_current_word.setFont(font_cw)
        self.lbl_current_word.setAlignment(Qt.AlignmentFlag.AlignCenter)
        word_row.addWidget(self.lbl_current_word, stretch=1)

        self.lbl_word_count = QLabel("1/100")
        font_wc = QFont()
        font_wc.setPointSize(18)
        self.lbl_word_count.setFont(font_wc)
        self.lbl_word_count.setAlignment(Qt.AlignmentFlag.AlignCenter)
        word_row.addWidget(self.lbl_word_count)
        right.addLayout(word_row)

        # 下段：Input + Key Log
        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(8)

        input_col = QVBoxLayout()
        input_col.addWidget(QLabel("Input"))
        self.text_input = QTextEdit()
        self.text_input.setReadOnly(True)
        input_col.addWidget(self.text_input)
        bottom_row.addLayout(input_col, stretch=3)

        keylog_col = QVBoxLayout()
        keylog_col.addWidget(QLabel("Key Log"))
        self.text_keylog = QTextEdit()
        self.text_keylog.setReadOnly(True)
        keylog_col.addWidget(self.text_keylog)
        bottom_row.addLayout(keylog_col, stretch=1)

        right.addLayout(bottom_row)
        root.addLayout(right, stretch=1)

    # -----------------------------------------------------------------------
    # ユーティリティ
    # -----------------------------------------------------------------------
    def _set_lamp_color(self, css_color: str):
        self.lamp.setStyleSheet(
            f"background-color: {css_color}; border-radius: 13px;"
        )

    def _segment_length(self) -> int:
        try:
            v = int(self.edit_seg_len.text())
            return max(1, v)
        except ValueError:
            return 12000

    def _offset_sec(self) -> float:
        limit = self.spin_offset_limit.value()
        return self.slider_offset.value() / 1000.0 * limit

    def _redraw(self, limit=True):
        self.canvas.plot_waveform(
            signal        = self._signal,
            sample_rate   = self._sample_rate,
            key_log       = self._key_log,
            offset_sec    = self._offset_sec(),
            plot_duration = self.spin_plot_dur.value(),
            segment_length= self._segment_length(),
            limit         = limit
        )

    # -----------------------------------------------------------------------
    # キーボードイベント
    # -----------------------------------------------------------------------
    def eventFilter(self, obj, event):
        """アプリ全体のイベントフィルタ。
        録音中はどのウィジェットにフォーカスがあっても
        キーイベントをここで捕捉し、子ウィジェットへの伝播を遮断する。
        """
        if self._is_recording and event.type() == QEvent.Type.KeyPress:
            self._handle_key(event)
            return True   # イベントを消費（子ウィジェットには渡さない）
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event: QKeyEvent):
        # メインウィンドウ自体にフォーカスがある場合のフォールバック
        # （eventFilter が登録済みなので通常はここには来ない）
        if not self._is_recording:
            super().keyPressEvent(event)
            return
        self._handle_key(event)

    def _handle_key(self, event: QKeyEvent):
        """録音中のキー入力を処理する共通ロジック"""
        key_name = self._qt_key_to_str(event)
        key_char = self._qt_key_to_char(event)
        elapsed  = time.perf_counter() - self._start_time

        self._key_count += 1
        cnt = self._key_count

        # キーログに追加
        self._key_log.append([elapsed, key_name])

        # Key Log TextArea に追記
        log_entry = f"{cnt}\t{key_name}\t[{elapsed:.3f} sec]"
        self.text_keylog.append(log_entry)
        self.text_keylog.verticalScrollBar().setValue(
            self.text_keylog.verticalScrollBar().maximum()
        )

        # Input エリア更新（内部バッファ経由でスペースも確実に反映）
        if key_name == "backspace":
            self._input_text = self._input_text[:-1]
        elif key_char:
            self._input_text += key_char
        self.text_input.setPlainText(self._input_text)

        # スペースキーで次の単語へ
        if key_name == "space" and self._word_list:
            self._current_word_index += 1
            total = len(self._word_list)
            if self._current_word_index < total:
                self.lbl_current_word.setText(self._word_list[self._current_word_index])
                self.lbl_word_count.setText(
                    f"{self._current_word_index + 1}/{total}"
                )
            else:
                self.lbl_current_word.setText("Completed!")
                self.lbl_word_count.setText(f"{total}/{total}")

    @staticmethod
    def _qt_key_to_str(event: QKeyEvent) -> str:
        """Qt キーイベント → ログ・ファイル名に使う安全なキー名を返す"""
        # 特殊キー
        special = {
            Qt.Key.Key_Space:     "space",
            Qt.Key.Key_Return:    "return",
            Qt.Key.Key_Enter:     "return",
            Qt.Key.Key_Backspace: "backspace",
            Qt.Key.Key_Delete:    "delete",
            Qt.Key.Key_Tab:       "tab",
            Qt.Key.Key_Escape:    "escape",
            Qt.Key.Key_Shift:     "shift",
            Qt.Key.Key_Control:   "control",
            Qt.Key.Key_Alt:       "alt",
            Qt.Key.Key_Meta:      "meta",
            Qt.Key.Key_CapsLock:  "capslock",
            Qt.Key.Key_Left:      "left",
            Qt.Key.Key_Right:     "right",
            Qt.Key.Key_Up:        "up",
            Qt.Key.Key_Down:      "down",
        }
        key = event.key()
        if key in special:
            return special[key]

        # 記号キー → 名前マッピング（ファイル名に使えない文字を回避）
        symbol_names = {
            "!":  "exclam",
            '"':  "quotedbl",
            "#":  "numbersign",
            "$":  "dollar",
            "%":  "percent",
            "&":  "ampersand",
            "'":  "apostrophe",
            "(":  "parenleft",
            ")":  "parenright",
            "*":  "asterisk",
            "+":  "plus",
            ",":  "comma",
            "-":  "minus",
            ".":  "period",
            "/":  "slash",
            ":":  "colon",
            ";":  "semicolon",
            "<":  "less",
            "=":  "equal",
            ">":  "greater",
            "?":  "question",
            "@":  "at",
            "[":  "bracketleft",
            "\\": "backslash",
            "]":  "bracketright",
            "^":  "asciicircum",
            "_":  "underscore",
            "`":  "grave",
            "{":  "braceleft",
            "|":  "bar",
            "}":  "braceright",
            "~":  "asciitilde",
        }
        text = event.text()
        if text:
            if text in symbol_names:
                return symbol_names[text]
            if text.isprintable():
                return text.lower()
        return f"key_{key}"

    @staticmethod
    def _qt_key_to_char(event: QKeyEvent) -> str:
        """Input欄に表示する文字を返す（記号はそのまま、スペースは空白文字）"""
        key = event.key()
        if key == Qt.Key.Key_Space:
            return " "
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            return "\n"
        if key == Qt.Key.Key_Backspace:
            return ""   # バックスペースは呼び出し元で処理
        text = event.text()
        if text and text.isprintable():
            return text
        return ""

    # -----------------------------------------------------------------------
    # REC ボタン
    # -----------------------------------------------------------------------
    def _on_rec_toggled(self, checked: bool):
        if checked:
            # 録音開始
            self._set_lamp_color("#cc0000")
            self._start_time   = time.perf_counter()
            self._is_recording = True
            self._recorder.start()
        else:
            # 録音停止（キー受付を先に止める）
            self._is_recording = False
            self._recorder.stop()   # finished シグナルで _on_recording_finished が呼ばれる

    def _on_recording_finished(self, data: np.ndarray, fs: int):
        self._signal      = data
        self._sample_rate = fs
        self._set_lamp_color("#888888")
        self._redraw(limit=True)
        QMessageBox.information(self, "info", "Completed")

    # -----------------------------------------------------------------------
    # コントロール変更
    # -----------------------------------------------------------------------
    def _on_plot_duration_changed(self):
        self._redraw(limit=True)

    def _on_offset_limit_changed(self):
        self._redraw(limit=True)

    def _on_segment_length_changed(self):
        self._redraw(limit=True)

    def _on_offset_changed(self):
        self._redraw(limit=True)

    # -----------------------------------------------------------------------
    # Reset
    # -----------------------------------------------------------------------
    def _on_reset(self):
        self._signal             = None
        self._sample_rate        = SAMPLE_RATE
        self._key_log            = []
        self._key_count          = 0
        self._start_time         = None
        self._is_recording       = False
        self._input_text         = ""
        self._full_text          = ""
        self._word_list          = []
        self._current_word_index = 0
        self.text_input.clear()
        self.text_keylog.clear()
        self.lbl_current_word.setText("")
        self.lbl_word_count.setText("0/0")
        # ランプも消灯
        if self.btn_rec.isChecked():
            self.btn_rec.setChecked(False)
        self._set_lamp_color("#888888")
        # 波形クリア
        self.canvas.ax.cla()
        self.canvas.ax.set_title("Waveform")
        self.canvas.ax.set_xlabel("Time (s)")
        self.canvas.ax.set_ylabel("Amplitude")
        self.canvas.draw()

    # -----------------------------------------------------------------------
    # Segment（セグメント保存）
    # -----------------------------------------------------------------------
    def _on_segment(self):
        if self._signal is None or len(self._signal) == 0:
            QMessageBox.warning(self, "エラー", "録音が存在しません。")
            return

        save_dir = QFileDialog.getExistingDirectory(self, "保存先フォルダを選択")
        if not save_dir:
            return

        save_path    = Path(save_dir)
        #segment_path = save_path / "segment"
        #segment_path.mkdir(parents=True, exist_ok=True)

        y   = self._signal
        fs  = self._sample_rate
        offset_sec = self._offset_sec()
        seg_len    = self._segment_length()
        half_len   = seg_len // 2

        # 全体 WAV 保存
        sf.write(str(save_path / "all.wav"), y, fs, subtype="PCM_16")

        # キーログ CSV 保存
        with open(save_path / "keylog.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["ElapsedTime", "Key"])
            for elapsed, key in self._key_log:
                writer.writerow([elapsed, key])

        # Backspace 処理 → 有効インデックスを決定
        valid_indices = []
        for i, (elapsed, key) in enumerate(self._key_log):
            if key == "backspace":
                if valid_indices:
                    valid_indices.pop()
            else:
                valid_indices.append(i)

        # 各セグメントを保存
        '''saved = 0
        for j, orig_idx in enumerate(valid_indices, start=1):
            elapsed, key = self._key_log[orig_idx]
            t_adj        = elapsed + offset_sec
            center       = round(t_adj * fs)
            start_idx    = center - half_len
            end_idx      = center + half_len  # exclusive → +1 で half_len*2 サンプル

            # 範囲チェック
            if start_idx < 0 or end_idx > len(y):
                continue
            segment = y[start_idx:end_idx]
            if len(segment) != seg_len:
                continue
            if not np.all(np.isfinite(segment)):
                continue

            # ファイル名：4桁連番_キー名.wav
            safe_key  = re.sub(r'[\\/:*?"<>|]', "_", key)
            filename  = f"{j:04d}_{safe_key}.wav"
            filepath  = segment_path / filename
            try:
                sf.write(str(filepath), segment, fs, subtype="PCM_16")
                saved += 1
            except Exception as e:
                print(f"書き込み失敗: {filepath} ({e})")

        QMessageBox.information(
            self, "完了", f"{saved} 個のセグメントを保存しました。"
        )'''

    # -----------------------------------------------------------------------
    # Load Waveform
    # -----------------------------------------------------------------------
    def _on_load_waveform(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "波形ファイルを選択", "", "WAV files (*.wav)"
        )
        if not path:
            return
        try:
            y, fs = sf.read(path, dtype="float32", always_2d=False)
        except Exception as e:
            QMessageBox.critical(self, "エラー", f"読み込みエラー: {e}")
            return
        if y.ndim == 2:
            y = y[:, 0]
        self._signal      = y
        self._sample_rate = fs
        self._redraw(limit=True)

    # -----------------------------------------------------------------------
    # Load Key Log
    # -----------------------------------------------------------------------
    def _on_load_keylog(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "キーログファイルを選択", "", "CSV files (*.csv)"
        )
        if not path:
            return
        try:
            with open(path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
        except Exception as e:
            QMessageBox.critical(self, "エラー", f"読み込みエラー: {e}")
            return

        if not rows or not {"ElapsedTime", "Key"}.issubset(rows[0].keys()):
            QMessageBox.warning(
                self, "形式エラー",
                "正しいキーログ形式（ElapsedTime, Key）が必要です。"
            )
            return

        self._key_log = [
            [float(r["ElapsedTime"]), r["Key"]] for r in rows
        ]

        # TextArea に表示
        self.text_keylog.clear()
        for elapsed, key in self._key_log:
            self.text_keylog.append(f"{key} [{elapsed:.3f} sec]")

        self._redraw(limit=True)

    # -----------------------------------------------------------------------
    # Set Text
    # -----------------------------------------------------------------------
    def _on_set_text(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "テキストファイルを選択", "", "Text files (*.txt)"
        )
        if not path:
            return

        try:
            text = Path(path).read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            QMessageBox.critical(self, "エラー", f"読み込みエラー: {e}")
            return

        # 正規化：小文字、a-z・スペース・.,以外を削除、連続空白を1つに
        text = text.lower()
        text = re.sub(r"[^a-z .,]", "", text)
        text = re.sub(r"\s+", " ", text).strip()

        self._full_text          = text
        self._word_list          = text.split(" ")
        self._current_word_index = 0

        if self._word_list:
            self.lbl_current_word.setText(self._word_list[0])
        total = len(self._word_list)
        self.lbl_word_count.setText(f"1/{total}")


# ---------------------------------------------------------------------------
# エントリポイント
# ---------------------------------------------------------------------------
def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Recording App")
    win = RecordingApp()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
