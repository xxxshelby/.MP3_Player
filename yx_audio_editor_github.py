#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YX168A 音频剪辑工具
- 载入音频显示进度条
- 双指针选择区间（最小 0.5s）
- 声波图可视化
- 选择扬声器、播放/暂停、导出（≤3.8MB）
"""

import os
import threading
from pathlib import Path

import customtkinter as ctk
from tkinter import filedialog, messagebox
import numpy as np
import sounddevice as sd
from pydub import AudioSegment
from pydub.utils import which

def get_ffmpeg_path():
    if getattr(sys, 'frozen', False):
        base_path = Path(sys._MEIPASS)
    else:
        base_path = Path(__file__).parent

    if sys.platform == "win32":
        ffmpeg = base_path / "ffmpeg.exe"
        ffprobe = base_path / "ffprobe.exe"
    else:
        ffmpeg = base_path / "ffmpeg"
        ffprobe = base_path / "ffprobe"

    return (
        str(ffmpeg) if ffmpeg.exists() else "ffmpeg",
        str(ffprobe) if ffprobe.exists() else "ffprobe"
    )

# 尝试导入 CTkRangeSlider
try:
    from CTkRangeSlider import CTkRangeSlider
except ImportError:
    CTkRangeSlider = None

# matplotlib 用于波形图
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

# ---------------------- 常量 ----------------------
MAX_EXPORT_SIZE_MB = 3.8
MAX_EXPORT_BYTES = int(MAX_EXPORT_SIZE_MB * 1024 * 1024)
MIN_DURATION_SEC = 0.5
SUPPORTED_FORMATS = [".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".wma"]

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


class AudioTrimmerApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("快门声音编辑器")
        self.geometry("980x820")
        self.minsize(860, 700)

        # 状态
        self.audio: AudioSegment | None = None
        self.audio_path: str | None = None
        self.duration_sec: float = 0.0
        self.is_playing = False
        self.start_sec = 0.0
        self.end_sec = 0.0
        self.sample_rate = 44100
        self.channels = 2
        self.waveform_data = None          # 降采样后的波形数据
        self.waveform_times = None

        self._build_ui()
        self._refresh_devices()

    def _build_ui(self):
        # 标题
        title = ctk.CTkLabel(self, text="🎵 快门声音编辑器", font=ctk.CTkFont(size=22, weight="bold"))
        title.pack(pady=(12, 4))

        # ---------- 文件操作区 ----------
        file_frame = ctk.CTkFrame(self)
        file_frame.pack(fill="x", padx=20, pady=6)

        self.btn_load = ctk.CTkButton(file_frame, text="📂 载入音频", command=self.load_audio, width=120)
        self.btn_load.pack(side="left", padx=10, pady=8)

        self.lbl_file = ctk.CTkLabel(file_frame, text="未选择文件", anchor="w")
        self.lbl_file.pack(side="left", fill="x", expand=True, padx=10)

        self.progress_load = ctk.CTkProgressBar(file_frame, width=160)
        self.progress_load.pack(side="right", padx=10, pady=8)
        self.progress_load.set(0)

        # 信息栏
        info_frame = ctk.CTkFrame(self)
        info_frame.pack(fill="x", padx=20, pady=3)
        self.lbl_info = ctk.CTkLabel(info_frame, text="时长: -- | 采样率: -- | 声道: --", anchor="w")
        self.lbl_info.pack(side="left", padx=12, pady=5)

        # ---------- 选择区间 + 声波图 ----------
        range_frame = ctk.CTkFrame(self)
        range_frame.pack(fill="x", padx=20, pady=8)

        ctk.CTkLabel(range_frame, text="选择区间（左右指针最小间隔 0.5 秒）",
                     font=ctk.CTkFont(size=14)).pack(pady=(8, 2))

        self.lbl_range = ctk.CTkLabel(range_frame, text="开始: 0.00s   结束: 0.00s   长度: 0.00s")
        self.lbl_range.pack(pady=2)

        # 双指针滑块
        slider_container = ctk.CTkFrame(range_frame, fg_color="transparent")
        slider_container.pack(fill="x", padx=15, pady=4)

        if CTkRangeSlider is not None:
            self.range_slider = CTkRangeSlider(
                slider_container, from_=0, to=100, number_of_steps=1000,
                command=self._on_range_change, height=20
            )
            self.range_slider.pack(fill="x", padx=5, pady=4)
            self.range_slider.set([0, 100])
            self.start_slider = self.end_slider = None
        else:
            self.start_slider = ctk.CTkSlider(slider_container, from_=0, to=100, command=self._on_start_change)
            self.start_slider.pack(fill="x", padx=5, pady=2)
            self.end_slider = ctk.CTkSlider(slider_container, from_=0, to=100, command=self._on_end_change)
            self.end_slider.pack(fill="x", padx=5, pady=2)
            self.start_slider.set(0)
            self.end_slider.set(100)
            self.range_slider = None

        # 精确时间输入
        time_frame = ctk.CTkFrame(range_frame, fg_color="transparent")
        time_frame.pack(fill="x", padx=15, pady=2)
        ctk.CTkLabel(time_frame, text="开始(秒):").pack(side="left", padx=(0, 4))
        self.entry_start = ctk.CTkEntry(time_frame, width=80)
        self.entry_start.pack(side="left", padx=4)
        self.entry_start.bind("<Return>", lambda e: self._apply_time_entries())
        ctk.CTkLabel(time_frame, text="结束(秒):").pack(side="left", padx=(12, 4))
        self.entry_end = ctk.CTkEntry(time_frame, width=80)
        self.entry_end.pack(side="left", padx=4)
        self.entry_end.bind("<Return>", lambda e: self._apply_time_entries())
        ctk.CTkButton(time_frame, text="应用", width=60, command=self._apply_time_entries).pack(side="left", padx=8)

        # ========== 声波图区域（新增） ==========
        wave_label = ctk.CTkLabel(range_frame, text="声波图（选中区间高亮）", font=ctk.CTkFont(size=13))
        wave_label.pack(pady=(10, 2))

        self.wave_frame = ctk.CTkFrame(range_frame, height=160)
        self.wave_frame.pack(fill="x", padx=12, pady=(0, 10))
        self.wave_frame.pack_propagate(False)

        # 创建 matplotlib 图形
        self.fig = Figure(figsize=(9, 1.6), dpi=100, facecolor="#2b2b2b")
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor("#1e1e1e")
        self.ax.tick_params(colors="#aaaaaa", labelsize=8)
        self.ax.spines["bottom"].set_color("#555555")
        self.ax.spines["top"].set_color("#555555")
        self.ax.spines["left"].set_color("#555555")
        self.ax.spines["right"].set_color("#555555")
        self.ax.set_xlabel("")
        self.ax.set_ylabel("")
        self.fig.tight_layout(pad=1.0)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.wave_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)

        # 初始空波形
        self._draw_empty_waveform()

        # ---------- 播放控制 + 扬声器 ----------
        control_frame = ctk.CTkFrame(self)
        control_frame.pack(fill="x", padx=20, pady=6)

        self.btn_play = ctk.CTkButton(control_frame, text="▶ 播放选中段", command=self.toggle_play, width=130)
        self.btn_play.pack(side="left", padx=10, pady=8)
        self.btn_stop = ctk.CTkButton(control_frame, text="⏹ 停止", command=self.stop_play, width=80, state="disabled")
        self.btn_stop.pack(side="left", padx=5, pady=8)

        ctk.CTkLabel(control_frame, text="扬声器:").pack(side="left", padx=(18, 6))
        self.device_combo = ctk.CTkComboBox(control_frame, width=260, state="readonly")
        self.device_combo.pack(side="left", padx=4, pady=8)
        ctk.CTkButton(control_frame, text="刷新设备", width=80, command=self._refresh_devices).pack(side="left", padx=6)

        # ---------- 导出设置 ----------
        export_frame = ctk.CTkFrame(self)
        export_frame.pack(fill="both", expand=True, padx=20, pady=8)

        ctk.CTkLabel(export_frame, text="导出设置", font=ctk.CTkFont(size=15, weight="bold")).pack(pady=(8, 4))

        param_grid = ctk.CTkFrame(export_frame, fg_color="transparent")
        param_grid.pack(fill="x", padx=15)

        ctk.CTkLabel(param_grid, text="格式:").grid(row=0, column=0, sticky="w", padx=5, pady=5)
        self.format_var = ctk.StringVar(value="mp3")
        self.format_combo = ctk.CTkComboBox(param_grid, values=["mp3", "wav", "ogg", "flac"],
                                            variable=self.format_var, width=100, command=self._update_size_preview)
        self.format_combo.grid(row=0, column=1, sticky="w", padx=5, pady=5)

        ctk.CTkLabel(param_grid, text="比特率 (kbps):").grid(row=0, column=2, sticky="w", padx=(18, 5), pady=5)
        self.bitrate_var = ctk.StringVar(value="128")
        self.bitrate_combo = ctk.CTkComboBox(param_grid, values=["64", "96", "128", "160", "192", "256", "320"],
                                             variable=self.bitrate_var, width=90, command=self._update_size_preview)
        self.bitrate_combo.grid(row=0, column=3, sticky="w", padx=5, pady=5)

        ctk.CTkLabel(param_grid, text="采样率:").grid(row=1, column=0, sticky="w", padx=5, pady=5)
        self.sr_var = ctk.StringVar(value="44100")
        self.sr_combo = ctk.CTkComboBox(param_grid, values=["22050", "44100", "48000"],
                                        variable=self.sr_var, width=100, command=self._update_size_preview)
        self.sr_combo.grid(row=1, column=1, sticky="w", padx=5, pady=5)

        ctk.CTkLabel(param_grid, text="声道:").grid(row=1, column=2, sticky="w", padx=(18, 5), pady=5)
        self.ch_var = ctk.StringVar(value="stereo")
        self.ch_combo = ctk.CTkComboBox(param_grid, values=["mono", "stereo"],
                                        variable=self.ch_var, width=90, command=self._update_size_preview)
        self.ch_combo.grid(row=1, column=3, sticky="w", padx=5, pady=5)

        self.lbl_size = ctk.CTkLabel(export_frame, text=f"预估大小: -- / 限制 {MAX_EXPORT_SIZE_MB} MB",
                                     font=ctk.CTkFont(size=14))
        self.lbl_size.pack(pady=6)

        self.size_bar = ctk.CTkProgressBar(export_frame, width=400, height=12)
        self.size_bar.pack(pady=3)
        self.size_bar.set(0)

        btn_export_frame = ctk.CTkFrame(export_frame, fg_color="transparent")
        btn_export_frame.pack(pady=10)
        self.btn_export = ctk.CTkButton(btn_export_frame, text="💾 导出选中音频", command=self.export_audio,
                                        width=180, height=38, font=ctk.CTkFont(size=14, weight="bold"))
        self.btn_export.pack(side="left", padx=10)
        self.export_progress = ctk.CTkProgressBar(btn_export_frame, width=200)
        self.export_progress.pack(side="left", padx=10)
        self.export_progress.set(0)

        # 状态栏
        self.status = ctk.CTkLabel(self, text="就绪", anchor="w", height=26)
        self.status.pack(fill="x", padx=20, pady=(0, 6))

    # ---------------------- 波形相关 ----------------------
    def _draw_empty_waveform(self):
        self.ax.clear()
        self.ax.set_facecolor("#1e1e1e")
        self.ax.text(0.5, 0.5, "请先载入音频文件", ha="center", va="center",
                     color="#888888", fontsize=12, transform=self.ax.transAxes)
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.canvas.draw()

    def _compute_waveform(self, audio: AudioSegment, max_points: int = 2000):
        """把音频降采样成适合显示的波形数据"""
        samples = np.array(audio.get_array_of_samples(), dtype=np.float32)
        if audio.channels == 2:
            samples = samples.reshape((-1, 2)).mean(axis=1)  # 转单声道取平均
        samples /= (1 << (8 * audio.sample_width - 1))

        total = len(samples)
        if total > max_points:
            # 按块取最大绝对值（包络）
            step = total // max_points
            waveform = np.array([
                np.max(np.abs(samples[i:i+step])) for i in range(0, total, step)
            ][:max_points])
        else:
            waveform = np.abs(samples)

        times = np.linspace(0, self.duration_sec, len(waveform))
        return times, waveform

    def _update_waveform(self):
        """根据当前 start/end 重绘波形，并高亮选中区间"""
        if self.waveform_data is None or self.waveform_times is None:
            return

        self.ax.clear()
        self.ax.set_facecolor("#1e1e1e")

        times = self.waveform_times
        data = self.waveform_data

        # 整体波形（灰色）
        self.ax.fill_between(times, data, -data, color="#555555", alpha=0.6, linewidth=0)

        # 选中区间高亮（蓝色）
        mask = (times >= self.start_sec) & (times <= self.end_sec)
        if np.any(mask):
            self.ax.fill_between(times[mask], data[mask], -data[mask],
                                 color="#1f77b4", alpha=0.85, linewidth=0)

        # 画左右边界线
        self.ax.axvline(self.start_sec, color="#00ff88", linewidth=1.5, alpha=0.9)
        self.ax.axvline(self.end_sec, color="#ff5555", linewidth=1.5, alpha=0.9)

        self.ax.set_xlim(0, self.duration_sec)
        self.ax.set_ylim(-1.05, 1.05)
        self.ax.set_yticks([])
        self.ax.tick_params(colors="#aaaaaa", labelsize=8)
        for spine in self.ax.spines.values():
            spine.set_color("#555555")

        self.fig.tight_layout(pad=1.0)
        self.canvas.draw_idle()

    # ---------------------- 设备 ----------------------
    def _refresh_devices(self):
        try:
            devices = sd.query_devices()
            output_devices = [f"{i}: {d['name']}" for i, d in enumerate(devices) if d["max_output_channels"] > 0]
            if not output_devices:
                output_devices = ["默认设备"]
            self.device_combo.configure(values=output_devices)
            default = sd.default.device[1] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
            for name in output_devices:
                if name.startswith(f"{default}:"):
                    self.device_combo.set(name)
                    break
            else:
                self.device_combo.set(output_devices[0])
        except Exception as e:
            self.device_combo.configure(values=["默认设备"])
            self.device_combo.set("默认设备")
            self._set_status(f"设备列表获取失败: {e}")

    def _get_selected_device_id(self):
        val = self.device_combo.get()
        if val.startswith("默认") or ":" not in val:
            return None
        try:
            return int(val.split(":")[0])
        except Exception:
            return None

    # ---------------------- 载入音频 ----------------------
    def load_audio(self):
        path = filedialog.askopenfilename(
            title="选择音频文件",
            filetypes=[("音频文件", " ".join(f"*{ext}" for ext in SUPPORTED_FORMATS)), ("所有文件", "*.*")]
        )
        if not path:
            return

        self.btn_load.configure(state="disabled")
        self.progress_load.set(0)
        self._set_status("正在载入音频...")

        def worker():
            try:
                if which("ffmpeg") is None:
                    self.after(0, lambda: messagebox.showwarning(
                        "提示", "未检测到 ffmpeg，部分格式可能无法加载。请安装并加入 PATH。"
                    ))
                self.after(0, lambda: self.progress_load.set(0.25))
                audio = AudioSegment.from_file(path)
                self.after(0, lambda: self.progress_load.set(0.6))

                self.audio = audio
                self.audio_path = path
                self.duration_sec = len(audio) / 1000.0
                self.sample_rate = audio.frame_rate
                self.channels = audio.channels
                self.start_sec = 0.0
                self.end_sec = self.duration_sec

                # 计算波形
                times, data = self._compute_waveform(audio)
                self.waveform_times = times
                self.waveform_data = data

                self.after(0, self._on_audio_loaded)
            except Exception as e:
                self.after(0, lambda: self._load_failed(str(e)))
            finally:
                self.after(0, lambda: self.btn_load.configure(state="normal"))

        threading.Thread(target=worker, daemon=True).start()

    def _on_audio_loaded(self):
        self.progress_load.set(1.0)
        name = Path(self.audio_path).name
        self.lbl_file.configure(text=name)
        self.lbl_info.configure(
            text=f"时长: {self.duration_sec:.2f}s | 采样率: {self.sample_rate} Hz | 声道: {self.channels}"
        )
        self._update_range_ui(0.0, self.duration_sec)
        self._update_waveform()          # 画波形
        self._update_size_preview()
        self._set_status(f"已载入: {name}")
        self.after(600, lambda: self.progress_load.set(0))

    def _load_failed(self, err: str):
        self.progress_load.set(0)
        messagebox.showerror("载入失败", err)
        self._set_status("载入失败")

    # ---------------------- 区间选择 ----------------------
    def _on_range_change(self, values):
        if self.duration_sec <= 0:
            return
        start = values[0] / 100.0 * self.duration_sec
        end = values[1] / 100.0 * self.duration_sec
        self._enforce_min_distance(start, end)

    def _on_start_change(self, val):
        if self.duration_sec <= 0:
            return
        self._enforce_min_distance(val / 100.0 * self.duration_sec, self.end_sec)

    def _on_end_change(self, val):
        if self.duration_sec <= 0:
            return
        self._enforce_min_distance(self.start_sec, val / 100.0 * self.duration_sec)

    def _enforce_min_distance(self, start: float, end: float):
        if end < start:
            start, end = end, start
        if end - start < MIN_DURATION_SEC:
            mid = (start + end) / 2
            half = MIN_DURATION_SEC / 2
            start = max(0.0, mid - half)
            end = min(self.duration_sec, mid + half)
            if end - start < MIN_DURATION_SEC:
                if start <= 0.01:
                    end = min(self.duration_sec, MIN_DURATION_SEC)
                else:
                    start = max(0.0, self.duration_sec - MIN_DURATION_SEC)

        start = max(0.0, min(start, self.duration_sec - MIN_DURATION_SEC))
        end = max(start + MIN_DURATION_SEC, min(end, self.duration_sec))

        self.start_sec = start
        self.end_sec = end
        self._update_range_ui(start, end)
        self._update_waveform()          # 实时更新高亮
        self._update_size_preview()

    def _update_range_ui(self, start: float, end: float):
        length = end - start
        self.lbl_range.configure(text=f"开始: {start:.2f}s   结束: {end:.2f}s   长度: {length:.2f}s")
        self.entry_start.delete(0, "end")
        self.entry_start.insert(0, f"{start:.2f}")
        self.entry_end.delete(0, "end")
        self.entry_end.insert(0, f"{end:.2f}")

        if self.duration_sec > 0:
            start_pct = start / self.duration_sec * 100
            end_pct = end / self.duration_sec * 100
            if self.range_slider is not None:
                self.range_slider.set([start_pct, end_pct])
            else:
                self.start_slider.set(start_pct)
                self.end_slider.set(end_pct)

    def _apply_time_entries(self):
        try:
            start = float(self.entry_start.get())
            end = float(self.entry_end.get())
            self._enforce_min_distance(start, end)
        except ValueError:
            messagebox.showwarning("输入错误", "请输入有效的数字时间（秒）")

    # ---------------------- 播放 ----------------------
    def toggle_play(self):
        if self.audio is None:
            messagebox.showinfo("提示", "请先载入音频文件")
            return
        if self.is_playing:
            self.stop_play()
        else:
            self.start_play()

    def start_play(self):
        if self.audio is None:
            return
        self.stop_play()

        segment = self.audio[int(self.start_sec * 1000): int(self.end_sec * 1000)]
        samples = np.array(segment.get_array_of_samples(), dtype=np.float32)
        if segment.channels == 2:
            samples = samples.reshape((-1, 2))
        samples /= (1 << (8 * segment.sample_width - 1))

        device = self._get_selected_device_id()
        self.is_playing = True
        self.btn_play.configure(text="⏸ 暂停")
        self.btn_stop.configure(state="normal")
        self._set_status(f"正在播放 {self.start_sec:.2f}s ~ {self.end_sec:.2f}s")

        def play_worker():
            try:
                sd.play(samples, samplerate=segment.frame_rate, device=device, blocking=True)
            except Exception as e:
                self.after(0, lambda: self._set_status(f"播放错误: {e}"))
            finally:
                self.after(0, self._play_finished)

        threading.Thread(target=play_worker, daemon=True).start()

    def stop_play(self):
        sd.stop()
        self.is_playing = False
        self.btn_play.configure(text="▶ 播放选中段")
        self.btn_stop.configure(state="disabled")
        self._set_status("已停止")

    def _play_finished(self):
        self.is_playing = False
        self.btn_play.configure(text="▶ 播放选中段")
        self.btn_stop.configure(state="disabled")
        self._set_status("播放完成")

    # ---------------------- 大小预估 ----------------------
    def _estimate_size_bytes(self) -> int:
        if self.audio is None or self.end_sec <= self.start_sec:
            return 0
        duration = self.end_sec - self.start_sec
        fmt = self.format_var.get()
        bitrate = int(self.bitrate_var.get())
        sr = int(self.sr_var.get())
        ch = 1 if self.ch_var.get() == "mono" else 2
        if fmt == "wav":
            return int(duration * sr * ch * 2)
        elif fmt == "flac":
            return int(duration * sr * ch * 2 * 0.55)
        else:
            return int(duration * bitrate * 1000 / 8)

    def _update_size_preview(self, *args):
        size_b = self._estimate_size_bytes()
        size_mb = size_b / (1024 * 1024)
        ratio = min(1.0, size_b / MAX_EXPORT_BYTES) if MAX_EXPORT_BYTES > 0 else 0
        color = "#2ecc71" if size_mb <= MAX_EXPORT_SIZE_MB else "#e74c3c"
        self.lbl_size.configure(text=f"预估大小: {size_mb:.2f} MB  /  限制 {MAX_EXPORT_SIZE_MB} MB",
                                text_color=color)
        self.size_bar.set(ratio)

    # ---------------------- 导出 ----------------------
    def export_audio(self):
        if self.audio is None:
            messagebox.showinfo("提示", "请先载入音频")
            return
        if self.end_sec - self.start_sec < MIN_DURATION_SEC:
            messagebox.showwarning("区间过短", f"选中区间至少需要 {MIN_DURATION_SEC} 秒")
            return

        size_b = self._estimate_size_bytes()
        if size_b > MAX_EXPORT_BYTES:
            messagebox.showerror("超过大小限制",
                                 f"预估文件大小 {size_b/1024/1024:.2f} MB 已超过 {MAX_EXPORT_SIZE_MB} MB 限制。\n请缩短区间或降低比特率。")
            return

        fmt = self.format_var.get()
        default_name = f"{Path(self.audio_path).stem}_trim.{fmt}"
        save_path = filedialog.asksaveasfilename(
            title="导出音频", defaultextension=f".{fmt}", initialfile=default_name,
            filetypes=[(f"{fmt.upper()} 文件", f"*.{fmt}"), ("所有文件", "*.*")]
        )
        if not save_path:
            return

        self.btn_export.configure(state="disabled")
        self.export_progress.set(0)
        self._set_status("正在导出...")

        def worker():
            try:
                self.after(0, lambda: self.export_progress.set(0.2))
                segment = self.audio[int(self.start_sec * 1000): int(self.end_sec * 1000)]
                if self.ch_var.get() == "mono" and segment.channels > 1:
                    segment = segment.set_channels(1)
                elif self.ch_var.get() == "stereo" and segment.channels == 1:
                    segment = segment.set_channels(2)
                target_sr = int(self.sr_var.get())
                if segment.frame_rate != target_sr:
                    segment = segment.set_frame_rate(target_sr)

                self.after(0, lambda: self.export_progress.set(0.5))
                export_params = {}
                if fmt in ("mp3", "ogg"):
                    export_params["bitrate"] = f"{self.bitrate_var.get()}k"
                segment.export(save_path, format=fmt, **export_params)

                self.after(0, lambda: self.export_progress.set(1.0))
                final_size = os.path.getsize(save_path)
                self.after(0, lambda: self._export_done(save_path, final_size))
            except Exception as e:
                self.after(0, lambda: self._export_failed(str(e)))
            finally:
                self.after(0, lambda: self.btn_export.configure(state="normal"))

        threading.Thread(target=worker, daemon=True).start()

    def _export_done(self, path: str, size: int):
        mb = size / 1024 / 1024
        self._set_status(f"导出成功: {Path(path).name} ({mb:.2f} MB)")
        messagebox.showinfo("导出成功", f"已保存到:\n{path}\n\n实际大小: {mb:.2f} MB")
        self.after(1000, lambda: self.export_progress.set(0))

    def _export_failed(self, err: str):
        self.export_progress.set(0)
        messagebox.showerror("导出失败", err)
        self._set_status("导出失败")

    def _set_status(self, text: str):
        self.status.configure(text=text)

    def on_closing(self):
        self.stop_play()
        self.destroy()


def main():
    if which("ffmpeg") is None:
        print("警告: 未找到 ffmpeg，建议安装后重新运行。")
    app = AudioTrimmerApp()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()


if __name__ == "__main__":
    main()