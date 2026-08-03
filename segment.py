"""
Audio + Keystroke ROI Cutter (PyQt5 + pyqtgraph)

Key specs
- Default: fs=44100Hz, mono, float32
- ROI: fixed length 16384 samples. Key down is placed 5000 samples from ROI start.
- Global ROI offset (slider, in samples)
- UI: waveform, ROI slider, save, load wav, load key log, reset
- Save: full wav, ROI wavs, key log csv (choose output folder)
- Load: wav and csv for the same processing

Dependencies:
  pip install PyQt5 pyqtgraph soundfile numpy scipy
(If soundfile is unavailable, falls back to scipy.io.wavfile with int16 output)
"""
import sys
import os
import csv
from dataclasses import dataclass
from typing import List, Tuple, Optional
from functools import partial
import numpy as np

from config import *

# PyQt5 UI
from PyQt5 import QtWidgets, QtGui
from PyQt5.QtCore import Qt
from PyQt5 import QtCore

# Plot
import pyqtgraph as pg

import librosa

# Wav IO pref
try:
    import soundfile as sf
    HAS_SF = True
except Exception:
    HAS_SF = False
    from scipy.io import wavfile





@dataclass
class KeyEvent:
    t: float            # perf_counter time
    sample_idx: int     # mapped sample index
    key: str            # display label
    event_type: str     # 'down' or 'up'

class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(WINDOW_TITLE)
        self.resize(*WINDOW_SIZE)

        # State
        self.fs = FS_DEFAULT
        self.audio_buf = np.zeros((0, 1), dtype=np.float32)
        self.key_events: List[KeyEvent] = []
        self.loaded_labels: List[str] = []
        self.roi_offset = 0  # in samples (applies to all events)
        self._spec_cache = None  # (image, levels, rect, ticks)
        self.last_wav_path: Optional[str] = None

        self._build_ui()

    # ---------- UI ----------
    def _build_ui(self):
        central = QtWidgets.QWidget(self)
        self.setCentralWidget(central)
        v = QtWidgets.QVBoxLayout(central)

        # Plot
        self.plot = pg.PlotWidget()
        self.plot.setBackground(PLOT_BG_COLOR)
        self.plot.setContextMenuPolicy(Qt.CustomContextMenu)
        self.plot.customContextMenuRequested.connect(self.on_plot_context_menu)
        self.plot.showGrid(x=True, y=True, alpha=PLOT_GRID_ALPHA)
        self.plot.getAxis('bottom').setPen(PLOT_AXIS_PEN_COLOR)
        self.plot.getAxis('left').setPen(PLOT_AXIS_PEN_COLOR)
        self.plot.getAxis('bottom').setTextPen(PLOT_AXIS_TEXT_COLOR)
        self.plot.getAxis('left').setTextPen(PLOT_AXIS_TEXT_COLOR)
        self.plot.getAxis('bottom').setGrid(PLOT_GRID_ALPHA)
        self.plot.getAxis('left').setGrid(PLOT_GRID_ALPHA)
        self.plot.setLabel('bottom', 'Time (s)')
        self.wave_item = self.plot.plot(
            [],
            pen=pg.mkPen(PLOT_WAVE_PEN_COLOR, width=PLOT_WAVE_PEN_WIDTH),
        )
        self.markers: List[pg.InfiniteLine] = []
        self.roi_patches = []
        self.roi_patches_spec = []
        self.roi_labels: List[pg.TextItem] = []
        v.addWidget(self.plot, 1)

        # Spectrogram plot
        self.spec_plot = pg.PlotWidget()
        self.spec_plot.setBackground(PLOT_BG_COLOR)
        self.spec_plot.getAxis('bottom').setPen(PLOT_AXIS_PEN_COLOR)
        self.spec_plot.getAxis('left').setPen(PLOT_AXIS_PEN_COLOR)
        self.spec_plot.getAxis('bottom').setTextPen(PLOT_AXIS_TEXT_COLOR)
        self.spec_plot.getAxis('left').setTextPen(PLOT_AXIS_TEXT_COLOR)
        self.spec_plot.getAxis('bottom').setGrid(PLOT_GRID_ALPHA)
        self.spec_plot.getAxis('left').setGrid(PLOT_GRID_ALPHA)
        self.spec_plot.setLabel('bottom', 'Time (s)')
        self.spec_img = pg.ImageItem()
        self.spec_plot.addItem(self.spec_img)
        self.cbar = pg.ColorBarItem(values=SPEC_COLORBAR_INIT, colorMap=pg.colormap.get(SPEC_COLORMAP))
        self.cbar.setImageItem(self.spec_img, insert_in=self.spec_plot.getPlotItem())
        v.addWidget(self.spec_plot, 1)
        self.plot.setXLink(self.spec_plot)

        # ROI slider
        h_roi = QtWidgets.QHBoxLayout()
        h_roi.addWidget(QtWidgets.QLabel("ROI offset (samples):"))
        self.slider = QtWidgets.QSlider(Qt.Horizontal)
        self.slider.setMinimum(ROI_OFFSET_MIN)
        self.slider.setMaximum(ROI_OFFSET_MAX)
        self.slider.setSingleStep(1)
        self.slider.setValue(0)
        self.slider.valueChanged.connect(self.on_slider)
        h_roi.addWidget(self.slider, 1)
        self.lbl_offset = QtWidgets.QLabel("0")
        h_roi.addWidget(self.lbl_offset)
        v.addLayout(h_roi)

        # Buttons
        grid = QtWidgets.QGridLayout()
        self.btn_save = QtWidgets.QPushButton("Save")
        self.btn_load_wav = QtWidgets.QPushButton("Load waveform (wav)")
        self.btn_load_csv = QtWidgets.QPushButton("Load key log (csv)")
        self.btn_load_label = QtWidgets.QPushButton("Load label")
        self.btn_adjust_rois = QtWidgets.QPushButton("Adjust ROIs")
        self.btn_reset = QtWidgets.QPushButton("Reset")
        self.btn_detect = QtWidgets.QPushButton("Auto-detect keystrokes")

        grid.addWidget(self.btn_load_wav, 0, 0)
        grid.addWidget(self.btn_load_csv, 0, 1)
        grid.addWidget(self.btn_load_label, 1, 0, 1, 2)
        grid.addWidget(self.btn_save, 2, 0)
        grid.addWidget(self.btn_reset, 2, 1)
        grid.addWidget(self.btn_adjust_rois, 3, 0, 1, 2)
        grid.addWidget(self.btn_detect, 4, 0, 1, 2)

        self.spin_target_count = QtWidgets.QSpinBox()
        self.spin_target_count.setRange(TARGET_KEYSTROKES_MIN, TARGET_KEYSTROKES_MAX)
        self.spin_target_count.setValue(TARGET_KEYSTROKES_DEFAULT)
        grid.addWidget(QtWidgets.QLabel("Target keystrokes:"), 5, 0)
        grid.addWidget(self.spin_target_count, 5, 1)

        self.spin_min_interval = QtWidgets.QDoubleSpinBox()
        self.spin_min_interval.setRange(MIN_INTERVAL_MIN_MS, MIN_INTERVAL_MAX_MS)
        self.spin_min_interval.setValue(MIN_INTERVAL_DEFAULT_MS)
        self.spin_min_interval.setDecimals(MIN_INTERVAL_DECIMALS)
        grid.addWidget(QtWidgets.QLabel("Min interval (ms):"), 6, 0)
        grid.addWidget(self.spin_min_interval, 6, 1)

        self.spin_fmin = QtWidgets.QDoubleSpinBox()
        self.spin_fmin.setRange(AUTO_DETECT_FREQ_RANGE_MIN, AUTO_DETECT_FREQ_RANGE_MAX)
        self.spin_fmin.setValue(AUTO_DETECT_MIN_FREQ)
        self.spin_fmin.setDecimals(0)
        grid.addWidget(QtWidgets.QLabel("Detect fmin (Hz):"), 7, 0)
        grid.addWidget(self.spin_fmin, 7, 1)

        self.spin_fmax = QtWidgets.QDoubleSpinBox()
        self.spin_fmax.setRange(AUTO_DETECT_FREQ_RANGE_MIN, AUTO_DETECT_FREQ_RANGE_MAX)
        self.spin_fmax.setValue(AUTO_DETECT_MAX_FREQ)
        self.spin_fmax.setDecimals(0)
        grid.addWidget(QtWidgets.QLabel("Detect fmax (Hz):"), 8, 0)
        grid.addWidget(self.spin_fmax, 8, 1)

        v.addLayout(grid)

        # Status
        self.status = QtWidgets.QTextEdit()
        self.status.setReadOnly(True)
        self.status.setFixedHeight(120)
        v.addWidget(self.status)

        # Connect
        self.btn_save.clicked.connect(self.save_all)
        self.btn_load_wav.clicked.connect(self.load_wav)
        self.btn_load_csv.clicked.connect(self.load_csv)
        self.btn_load_label.clicked.connect(self.load_label)
        self.btn_adjust_rois.clicked.connect(self.adjust_rois)
        self.btn_reset.clicked.connect(self.reset_all)
        self.btn_detect.clicked.connect(self.auto_detect_keystrokes)

        self._log("Ready: load a wav to create ROIs")
    def on_plot_context_menu(self, pos):
        try:
            x = self._map_plot_pos_to_time(pos)
        except ValueError:
            return
        # Determine if click is on existing ROI
        target_roi = None
        for region in self.roi_patches:
            r0, r1 = region.getRegion()
            if r0 <= x <= r1:
                target_roi = region
                break
        menu = QtWidgets.QMenu(self)
        global_pos = self.plot.mapToGlobal(pos)
        if target_roi is not None:
            act_remove = menu.addAction("Remove ROI")
            chosen = menu.exec_(global_pos)
            if chosen == act_remove:
                ke = getattr(target_roi, "_key_event", None)
                if ke is not None:
                    self._remove_key_event(ke)
                else:
                    self.draw_rois()
            return
        else:
            act_add = menu.addAction("Add ROI")
            chosen = menu.exec_(global_pos)
            if chosen == act_add:
                self._add_manual_roi_at_time(x)

    class EnergyPlotWindow(QtWidgets.QMainWindow):
        def __init__(self, t, energy, peaks):
            super().__init__()
            self.setWindowTitle("FFT Energy & Peaks")
            w = pg.PlotWidget()
            self.setCentralWidget(w)
            w.plot(t, energy, pen=ENERGY_PEN_COLOR)
            for p in peaks:
                w.addItem(pg.InfiniteLine(pos=t[p], angle=90, pen=pg.mkPen(ENERGY_PEAK_COLOR)))

    def auto_detect_keystrokes(self):
        if self.audio_buf.size == 0:
            self._log("No audio loaded.")
            return
        ret = QtWidgets.QMessageBox.warning(self, "Confirm",
                                            "Remove existing ROIs and re-detect?",
                                            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No)
        if ret != QtWidgets.QMessageBox.Yes:
            return
        fmin = float(self.spin_fmin.value())
        fmax = float(self.spin_fmax.value())
        if fmin >= fmax:
            self._log(f"Invalid frequency band: fmin={fmin} >= fmax={fmax}")
            return
        self.key_events = []
        self._clear_markers()
        self.draw_rois()
        self._spec_cache = None
        y = self.audio_buf[:,0]
        fs = self.fs
        n_fft = AUTO_DETECT_N_FFT
        hop = AUTO_DETECT_HOP
        D = librosa.stft(y, n_fft=n_fft, hop_length=hop, window='hann', center=True)
        S = np.abs(D**2)
        freqs = librosa.fft_frequencies(sr=fs, n_fft=n_fft)
        idx = np.where((freqs >= fmin) & (freqs <= fmax))[0]   # band-pass filter
        hf = S[idx,:].mean(axis=0)
        t = (np.arange(len(hf)) * hop) / float(fs)
        from scipy.signal import find_peaks
        min_interval_ms = float(self.spin_min_interval.value())
        min_interval_samples = max(0.0, min_interval_ms / 1000.0 * fs)
        min_distance_frames = max(1, int(round(min_interval_samples / hop))) if min_interval_samples > 0 else 1
        target = int(self.spin_target_count.value())

        def detect_with_prom(p):
            return find_peaks(hf, prominence=float(p), distance=min_distance_frames)[0]

        base_prom = float(PROMINENCE_BASE)
        factor = 1.0
        best_peaks = detect_with_prom(base_prom)
        best_diff = abs(len(best_peaks) - target)
        best_prom_used = base_prom
        max_iter = MAX_ITER
        for _ in range(max_iter):
            if len(best_peaks) == target:
                break
            if len(best_peaks) < target:
                factor *= 0.9  # too few -> lower threshold
            else:
                factor *= 1.1  # too many -> raise threshold
            prom_try = max(1e-6, base_prom * factor)
            peaks_try = detect_with_prom(prom_try)
            diff = abs(len(peaks_try) - target)
            if diff < best_diff:
                best_diff = diff
                best_peaks = peaks_try
                best_prom_used = prom_try
            # Prefer prominence closer to base when diffs are equal
            elif diff == best_diff and abs(prom_try - base_prom) < abs(best_prom_used - base_prom):
                best_peaks = peaks_try
                best_prom_used = prom_try
        peaks = best_peaks

        win = self.EnergyPlotWindow(t, hf, peaks)
        win.show()
        self.energy_plot_win = win
        for p in peaks:
            samp = int(round(t[p] * fs))
            ke = KeyEvent(t=t[p], sample_idx=samp, key='auto', event_type='down')
            self.key_events.append(ke)
            self._add_marker(ke)
        self._apply_loaded_labels()
        self.draw_rois()
        self._log(f"Detected {len(peaks)} peaks (target {target}, prominence={best_prom_used:.6f})")
        self._log_roi_count()

    # ---------- Logging ----------
    def _log(self, msg: str):
        self.status.append(msg)
        self.status.ensureCursorVisible()

    def _log_roi_count(self):
        count = sum(1 for ke in self.key_events if ke.event_type == 'down')
        self._log(f"ROI count: {count}")
        
    def _downsample_time_axis(self, N: int) -> np.ndarray:
        max_points = MAX_POINTS
        if N <= max_points:
            return np.arange(N) / float(self.fs)
        step = int(np.ceil(N / max_points))
        idx = np.arange(0, N, step)
        return idx / float(self.fs)

    def _downsample_signal(self, y: np.ndarray) -> np.ndarray:
        max_points = MAX_POINTS
        N = len(y)
        if N <= max_points:
            return y
        step = int(np.ceil(N / max_points))
        return y[::step]

    def _compute_spectrogram_cache(self, y: np.ndarray):
        if y.size == 0:
            return None
        hop = SPEC_HOP
        S = librosa.feature.melspectrogram(y=y.astype(float), n_fft=SPEC_N_FFT, hop_length=hop)
        S_db = librosa.power_to_db(S, ref=np.max)
        mn = float(S_db.min())
        mx = float(S_db.max())
        S_db32 = S_db.astype(np.float32, copy=False).T
        frames = S_db32.shape[0]
        freq_bins = S_db32.shape[1]
        duration = (frames - 1) * hop / float(self.fs)
        rect = QtCore.QRectF(0, 0, duration, freq_bins)
        # メルビンごとの中心周波数（画像のy軸は 0..freq_bins-1 のメルビン index なので、
        # 目盛りの位置もメルビン index に合わせる必要がある）
        mel_freqs = librosa.mel_frequencies(n_mels=freq_bins, fmin=0.0, fmax=self.fs / 2.0)
        num_ticks = SPEC_TICKS
        idxs = np.linspace(0, freq_bins - 1, num_ticks, dtype=int)
        tick_vals = [(int(i), f"{int(mel_freqs[i])} Hz") for i in idxs]
        return (S_db32, (mn, mx), rect, tick_vals)

    def _map_plot_pos_to_time(self, pos: QtCore.QPoint) -> float:
        scene_pos = self.plot.mapToScene(pos)
        view_pos = self.plot.plotItem.vb.mapSceneToView(scene_pos)
        x = float(view_pos.x())
        if not np.isfinite(x):
            raise ValueError("invalid position")
        return x

    def _add_manual_roi_at_time(self, time_sec: float):
        if self.audio_buf.size == 0:
            QtWidgets.QMessageBox.information(self, "Add ROI", "Load a wav file first.")
            return
        time_sec = max(0.0, min(time_sec, (len(self.audio_buf) - 1) / float(self.fs)))
        samp = int(round(time_sec * self.fs))
        ke = KeyEvent(t=time_sec, sample_idx=samp, key='manual', event_type='down')
        self.key_events.append(ke)
        self._apply_loaded_labels()
        self._add_marker(ke)
        self.draw_rois()
        self._log(f"Added ROI: {time_sec:.3f}s")
        self._log_roi_count()

    def _add_marker(self, ke: KeyEvent):
        time_sec = ke.sample_idx / float(self.fs)
        line = pg.InfiniteLine(
            pos=time_sec,
            angle=90,
            pen=pg.mkPen(MARKER_PEN_COLOR, width=MARKER_PEN_WIDTH),
        )
        line._key_event = ke  # type: ignore[attr-defined]
        self.plot.addItem(line)
        self.markers.append(line)

    def _clear_markers(self):
        for m in self.markers:
            try:
                self.plot.removeItem(m)
            except Exception:
                pass
        self.markers.clear()

    def _clear_roi_labels(self):
        for item in self.roi_labels:
            try:
                self.plot.removeItem(item)
            except Exception:
                pass
        self.roi_labels.clear()

    def _label_text(self, key: str) -> str:
        if key == ' ':
            return "_"
        return key

    def _apply_loaded_labels(self):
        down_events = sorted(
            (ke for ke in self.key_events if ke.event_type == 'down'),
            key=lambda ke: ke.sample_idx,
        )
        if not self.loaded_labels:
            return
        for ke in down_events:
            ke.key = ''
        assigned = min(len(self.loaded_labels), len(down_events))
        for idx in range(assigned):
            down_events[idx].key = self.loaded_labels[idx]

    def _add_roi_label(self, x0: float, x1: float, text: str):
        if not text:
            return
        y_min, y_max = self.plot.getViewBox().viewRange()[1]
        y = y_max - (y_max - y_min) * 0.08

        item = QtWidgets.QGraphicsSimpleTextItem(text)
        font = QtGui.QFont()
        font.setPointSize(30)
        font.setBold(True)
        item.setFont(font)
        item.setBrush(pg.mkBrush(0, 255, 0))
        item.setFlag(QtWidgets.QGraphicsItem.ItemIgnoresTransformations, True)
        item.setZValue(1000)
        br = item.boundingRect()
        item.setPos((x0 + x1) * 0.5 , 0)
        self.plot.addItem(item)
        self.roi_labels.append(item)

    def _remove_key_event(self, ke: KeyEvent):
        try:
            self.key_events.remove(ke)
        except ValueError:
            pass
        for line in list(self.markers):
            if getattr(line, "_key_event", None) is ke:
                try:
                    self.plot.removeItem(line)
                except Exception:
                    pass
                self.markers.remove(line)
        self._apply_loaded_labels()
        self.draw_rois()
        self._log_roi_count()

    def _refresh_markers_positions(self):
        for line in list(self.markers):
            ke = getattr(line, "_key_event", None)
            if ke is None:
                continue
            line.setValue(ke.sample_idx / float(self.fs))

    def _on_roi_region_changed(self, region: pg.LinearRegionItem):
        ke = getattr(region, "_key_event", None)
        if ke is None or self.audio_buf.size == 0:
            return
        r0, _ = region.getRegion()
        new_start = int(round(r0 * self.fs))
        new_sample = new_start + ROI_ANCHOR - self.roi_offset
        total = len(self.audio_buf)
        new_sample = max(0, min(total - 1, new_sample)) if total > 0 else 0
        ke.sample_idx = new_sample
        ke.t = ke.sample_idx / float(self.fs)
        self._apply_loaded_labels()
        self._refresh_markers_positions()
        self.draw_rois()

    def adjust_rois(self):
        if self.audio_buf.size == 0:
            self._log("No audio loaded.")
            return
        down_events = [ke for ke in self.key_events if ke.event_type == 'down']
        if not down_events:
            self._log("No ROIs to adjust.")
            return

        y = self.audio_buf[:, 0]
        total = len(y)
        adjusted = 0

        for start_idx, seg, ke in self.compute_rois():
            abs_seg = np.abs(seg)
            peak_offset = int(np.argmax(abs_seg))
            new_start = start_idx + peak_offset - ROI_ANCHOR
            new_sample = new_start + ROI_ANCHOR - self.roi_offset
            if total > 0:
                new_sample = max(0, min(total - 1, new_sample))
            if new_sample != ke.sample_idx:
                ke.sample_idx = new_sample
                ke.t = ke.sample_idx / float(self.fs)
                adjusted += 1

        self._apply_loaded_labels()
        self._refresh_markers_positions()
        self.draw_rois()
        self._log(f"Adjusted {adjusted}/{len(down_events)} ROIs to local waveform peaks.")

    def draw_rois(self):
        # Remove existing markers
        for item in getattr(self, 'roi_patches', []):
            try:
                self.plot.removeItem(item)
            except Exception:
                pass
        self.roi_patches = []
        for item in getattr(self, 'roi_patches_spec', []):
            try:
                self.spec_plot.removeItem(item)
            except Exception:
                pass
        self.roi_patches_spec = []
        self._clear_roi_labels()


        rois = sorted(
            self.compute_rois(),
            key=lambda roi: (roi[2].sample_idx, roi[0]),
        )
        if len(rois) == 0:
            return


        for start_idx, seg, ke in rois:
            x0 = start_idx / float(self.fs)
            x1 = (start_idx + len(seg)) / float(self.fs)
            # ROI shaded region (time [s] based)
            region = pg.LinearRegionItem(values=(x0, x1), brush=ROI_BRUSH_RGBA, movable=True)
            region.lines[0].setPen(pg.mkPen(ROI_EDGE_COLOR, width=ROI_EDGE_WIDTH))
            region.lines[1].setPen(pg.mkPen(ROI_EDGE_COLOR, width=ROI_EDGE_WIDTH))
            region._key_event = ke  # type: ignore[attr-defined]
            region.sigRegionChangeFinished.connect(partial(self._on_roi_region_changed, region))
            self.plot.addItem(region)
            self.roi_patches.append(region)
            self._add_roi_label(x0, x1, self._label_text(ke.key))

            # Mirror the same ROI region onto the spectrogram plot (display only)
            region_spec = pg.LinearRegionItem(values=(x0, x1), brush=ROI_BRUSH_RGBA, movable=False)
            region_spec.lines[0].setPen(pg.mkPen(ROI_EDGE_COLOR, width=ROI_EDGE_WIDTH))
            region_spec.lines[1].setPen(pg.mkPen(ROI_EDGE_COLOR, width=ROI_EDGE_WIDTH))
            self.spec_plot.addItem(region_spec)
            self.roi_patches_spec.append(region_spec)

    # ---------- Plot ----------
    def update_plot(self):
        """Render full waveform"""
        if self.audio_buf.size == 0:
            self.wave_item.setData([])
            # Avoid clearing to a float image without levels, which triggers pyqtgraph fallback error
            self.spec_img.setImage(np.zeros((1,1), dtype=np.uint8))
            self._spec_cache = None
            return

        y = self.audio_buf[:, 0]
        N = len(y)
        x = self._downsample_time_axis(N)
        y_ds = self._downsample_signal(y)
        self.wave_item.setData(x, y_ds)
        if len(x) > 0:
            self.plot.setXRange(0, x[-1], padding=0.02)

        if self._spec_cache is None:
            self._spec_cache = self._compute_spectrogram_cache(y)

        if self._spec_cache is not None:
            img, levels, rect, tick_vals = self._spec_cache
            self.spec_img.setImage(img, levels=levels)
            self.cbar.setLevels(levels)
            self.spec_img.setRect(rect)
            self.spec_plot.setXRange(rect.left(), rect.right(), padding=0.02)
            self.spec_plot.setYRange(rect.top(), rect.bottom(), padding=0.02)
            yaxis = self.spec_plot.getPlotItem().getAxis('left')
            yaxis.setTicks([tick_vals])

    # ---------- Slider ----------
    def on_slider(self, val: int):
        self.roi_offset = int(val)
        self.lbl_offset.setText(str(self.roi_offset))
        self.draw_rois()

    # ---------- ROI extraction ----------
    def compute_rois(self) -> List[Tuple[int, np.ndarray, KeyEvent]]:
        rois = []
        if self.audio_buf.size == 0:
            return rois
        y = self.audio_buf[:, 0]
        N = len(y)
        for ke in self.key_events:
            if ke.event_type != 'down':
                continue
            center = ke.sample_idx  # down sample
            start = center - ROI_ANCHOR + self.roi_offset
            end = start + ROI_LEN
            # zero-padding
            seg = np.zeros(ROI_LEN, dtype=np.float32)
            s0 = max(start, 0)
            s1 = min(end, N)
            if s1 > s0:
                seg_start = s0 - start
                seg_end = seg_start + (s1 - s0)
                seg[seg_start:seg_end] = y[s0:s1]
            rois.append((start, seg, ke))
        return rois

    # ---------- Save/Load/Reset ----------
    def save_all(self):
        if self.audio_buf.size == 0 and len(self.key_events) == 0:
            QtWidgets.QMessageBox.warning(self, "Save", "No data to save.")
            return
        if self.last_wav_path:
            base = os.path.splitext(os.path.basename(self.last_wav_path))[0]
            dirpath = os.path.join(os.path.dirname(self.last_wav_path), base)
            os.makedirs(dirpath, exist_ok=True)
        else:
            dirpath = QtWidgets.QFileDialog.getExistingDirectory(self, "Select output folder")
            if not dirpath:
                return
        # 1) Full wav
        wav_path = os.path.join(dirpath, "full.wav")
        audio = self.audio_buf[:, 0] if self.audio_buf.size else np.zeros(0, dtype=np.float32)
        try:
            if HAS_SF:
                sf.write(wav_path, audio, self.fs, subtype='FLOAT')
            else:
                # Save as int16
                a16 = np.clip(audio, -1.0, 1.0)
                a16 = (a16 * 32767.0).astype(np.int16)
                wavfile.write(wav_path, self.fs, a16)
            self._log(f"Saved: {wav_path}")
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Save error", f"Failed to save full wav: {e}")
            return

        rois = sorted(
            self.compute_rois(),
            key=lambda roi: (roi[2].sample_idx, roi[0]),
        )

        # 2) ROI state csv
        csv_path = os.path.join(dirpath, "rois.csv")
        try:
            with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    "roi_start_time", "roi_start_sample",
                    "roi_anchor_time", "roi_anchor_sample",
                    "roi_end_time", "roi_end_sample",
                ])
                for start_idx, seg, _ in rois:
                    start_sample = start_idx
                    anchor_sample = start_idx + ROI_ANCHOR
                    end_sample = start_idx + len(seg)
                    writer.writerow([
                        f"{start_sample / float(self.fs):.6f}", start_sample,
                        f"{anchor_sample / float(self.fs):.6f}", anchor_sample,
                        f"{end_sample / float(self.fs):.6f}", end_sample,
                    ])
            self._log(f"Saved: {csv_path} (ROIs={len(rois)})")
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Save error", f"Failed to save ROI csv: {e}")
            return

        # 3) ROI clips
        '''clips_dir = os.path.join(dirpath, "clips")
        os.makedirs(clips_dir, exist_ok=True)
        if len(rois) == 0:
            self._log("No down events; no ROI clips were saved.")
        for i, (_, seg, _) in enumerate(rois, start=1):
            fname = f"{i:04d}.wav"
            p = os.path.join(clips_dir, fname)
            try:
                if HAS_SF:
                    sf.write(p, seg, self.fs, subtype='FLOAT')
                else:
                    a16 = np.clip(seg, -1.0, 1.0)
                    a16 = (a16 * 32767.0).astype(np.int16)
                    wavfile.write(p, self.fs, a16)
                self._log(f"Saved: {p}")
            except Exception as e:
                self._log(f"Failed to save clip: {p} : {e}")'''

        QtWidgets.QMessageBox.information(self, "Save", "Save completed.")

    def load_wav(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Select a wav file", filter="WAV (*.wav)")
        if not path:
            return
        try:
            if HAS_SF:
                y, fs = sf.read(path, dtype='float32')
                if y.ndim > 1:
                    y = y.mean(axis=1)
            else:
                fs, y = wavfile.read(path)
                if y.dtype != np.float32:
                    # Convert to float32
                    if y.dtype == np.int16:
                        y = (y.astype(np.float32) / 32767.0)
                    else:
                        y = y.astype(np.float32)
                if y.ndim > 1:
                    y = y.mean(axis=1)
            if fs != self.fs:
                ret = QtWidgets.QMessageBox.question(
                    self,
                    "Sample rate mismatch",
                    f"Wav fs={fs} differs from current fs={self.fs}. Load anyway?",
                )
                if ret != QtWidgets.QMessageBox.Yes:
                    return
                self.fs = fs
            self.audio_buf = y.astype(np.float32)[:, None]
            self._spec_cache = None
            self.update_plot()
            self._log(f"Loaded: {path} (fs={self.fs}, len={len(y)})")
            self.draw_rois()
            self.last_wav_path = path
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Load error", f"Failed to load wav: {e}")

    def load_csv(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Select a CSV file", filter="CSV (*.csv)")
        if not path:
            return
        events: List[KeyEvent] = []
        try:
            with open(path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                fieldnames = reader.fieldnames or []
                is_roi_csv = 'roi_anchor_sample' in fieldnames or 'roi_start_sample' in fieldnames
                for row in reader:
                    if is_roi_csv:
                        anchor_str = row.get('roi_anchor_sample', '') or row.get('roi_start_sample', '')
                        if anchor_str == '':
                            continue
                        try:
                            anchor_sample = int(round(float(anchor_str)))
                        except Exception:
                            continue
                        t = anchor_sample / float(self.fs)
                        events.append(KeyEvent(t=t, sample_idx=anchor_sample, key='', event_type='down'))
                    else:
                        # Flexible parsing: prefer sample_idx, fall back to time
                        key = row.get('key', '')
                        et = row.get('event_type', 'down')
                        t_str = row.get('time', None)
                        idx_str = row.get('sample_idx', None)
                        if idx_str is not None and len(idx_str) > 0:
                            idx = int(round(float(idx_str)))
                            t = 0.0 if t_str is None or t_str == '' else float(t_str)
                        elif t_str is not None and t_str != '':
                            t = float(t_str)
                            idx = int(round(t * self.fs))
                        else:
                            continue
                        events.append(KeyEvent(t=t, sample_idx=idx, key=key, event_type=et))
            self.key_events = events
            self._apply_loaded_labels()
            self._spec_cache = None
            # Clear existing markers
            self._clear_markers()
            # Add new markers
            for ke in self.key_events:
                if ke.event_type == 'down':
                    self._add_marker(ke)
            self._log(f"Loaded: {path} (events={len(events)})")
            self.draw_rois()
            self._log_roi_count()
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Load error", f"Failed to load CSV: {e}")

    def load_label(self):
        if not self.key_events:
            QtWidgets.QMessageBox.information(self, "Load label", "Load ROI data first.")
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Select a label text file", filter="Text (*.txt)")
        if not path:
            return

        try:
            with open(path, 'r', encoding='utf-8') as f:
                text = f.read()
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Load error", f"Failed to load label text: {e}")
            return

        normalized = text.replace('\r\n', '\n').replace('\r', '\n').replace('\n', ' ')
        self.loaded_labels = list(normalized)
        down_events = [ke for ke in self.key_events if ke.event_type == 'down']
        self._apply_loaded_labels()

        self.draw_rois()
        assigned = min(len(self.loaded_labels), len(down_events))
        self._log(f"Loaded labels: {path} (assigned {assigned}/{len(down_events)})")
        if len(self.loaded_labels) > len(down_events):
            self._log(f"Ignored extra labels: {len(self.loaded_labels) - len(down_events)}")

    def reset_all(self):
        self.audio_buf = np.zeros((0, 1), dtype=np.float32)
        self.key_events = []
        self.loaded_labels = []
        self.roi_offset = 0
        self.slider.setValue(0)
        self.last_wav_path = None
        # Clear markers
        self._clear_markers()
        self._clear_roi_labels()
        self._spec_cache = None
        self.draw_rois()
        self.update_plot()
        self._log("Reset complete.")


if __name__ == '__main__':
    app = QtWidgets.QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())
