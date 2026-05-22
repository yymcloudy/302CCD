"""Andor SDK2 控制界面（PyQt5 + pyqtgraph）。运行：python ccd_ui.py"""

from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PyQt5 import QtWidgets
from PyQt5.QtCore import QEventLoop, Qt, QThread, QTimer, pyqtSignal

from pylablib.devices import Andor

from basic_ccd import _configure_dll_path

CCD_PRESET_DIR = Path(r"D:\yangyuanming\ccd_new\config")
CCD_RAW_DATA_ROOT = Path(r"D:\yangyuanming\ccd_new\raw_data")
PRESET_SCHEMA_VERSION = 1

# 界面浅色主题（Fusion + 自定义 QSS）
YOMI_STYLESHEET = """
QMainWindow, QWidget { background-color: #f0f3f7; color: #1f2933; }
QScrollArea { border: none; background: transparent; }
QGroupBox {
    font-weight: 600;
    border: 1px solid #c8d3e0;
    border-radius: 8px;
    margin-top: 14px;
    padding: 12px 10px 10px 10px;
    background-color: #fafcfe;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
    color: #3d5a80;
}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background-color: #ffffff;
    border: 1px solid #c5d0dc;
    border-radius: 5px;
    padding: 3px 6px;
    min-height: 22px;
}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
    border: 1px solid #6ba3d6;
}
QPushButton {
    background-color: #e8f0f8;
    border: 1px solid #b8c9dc;
    border-radius: 6px;
    padding: 6px 12px;
    color: #1f2933;
}
QPushButton:hover { background-color: #d6e6f5; }
QPushButton:pressed { background-color: #c5d9ec; }
QPushButton:checked {
    background-color: #4a7ab8;
    color: #ffffff;
    border-color: #3d6a9e;
}
QPushButton:disabled { background-color: #eceff3; color: #9aa5b1; }
QStatusBar { background: #e8edf3; color: #334155; }
"""

# 连接时若未通过预设指定 amp_mode：自动选水平读出频率最接近下列 MHz 的档位（pylablib 的 hsspeed_MHz）
INITIAL_READOUT_MHZ_TARGETS = (40.0, 35.0, 30.0)

_FORBIDDEN_RID_CHARS = frozenset('\\/*?:"<>|\n\r\t')


def _parse_hsspeed_mhz_value(v: object) -> float | None:
    """从 get_all_amp_modes 条目里的 hsspeed_MHz（数字或描述字符串）解析出 MHz。"""
    if v is None:
        return None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    s = str(v).strip()
    if not s:
        return None
    m = re.search(r"([\d.]+(?:e[-+]?\d+)?)", s, re.I)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def _amp_mode_readout_mhz(mode: object) -> float | None:
    if mode is None:
        return None
    if isinstance(mode, (tuple, list)) and len(mode) > 5:
        return _parse_hsspeed_mhz_value(mode[5])
    if hasattr(mode, "hsspeed_MHz"):
        return _parse_hsspeed_mhz_value(getattr(mode, "hsspeed_MHz"))
    return None


def _pick_amp_mode_nearest_mhz(
    modes: list,
    targets: tuple[float, ...] = INITIAL_READOUT_MHZ_TARGETS,
) -> object | None:
    """在可解析出 MHz 的档位中选与 targets 最近者；距离相同则优先更高 MHz（更快读出）。"""
    scored: list[tuple[float, float, object]] = []
    for m in modes:
        mhz = _amp_mode_readout_mhz(m)
        if mhz is None:
            continue
        dist = min(abs(mhz - t) for t in targets)
        scored.append((dist, -mhz, m))
    if not scored:
        return None
    scored.sort(key=lambda x: (x[0], x[1]))
    return scored[0][2]


def _no_combo_wheel(combo: QtWidgets.QComboBox) -> None:
    """避免鼠标在控件上滚轮误改「采集/触发」导致主线程频繁调 SDK 卡死。"""
    combo.setFocusPolicy(Qt.StrongFocus)
    combo.wheelEvent = lambda ev: ev.ignore()


def _sanitize_exp_ext_rid(raw: str) -> str | None:
    """RID 用作 raw_data 子目录名，禁止路径分隔符与非法文件名字符。"""
    s = raw.strip()
    if not s or len(s) > 128:
        return None
    if s in (".", ".."):
        return None
    if any(c in s for c in _FORBIDDEN_RID_CHARS):
        return None
    return s


def _exception_user_message(exc: BaseException) -> str:
    """部分底层/SDK 异常的 str(exc) 为空， QMessageBox 会表现为无正文的警告框。"""
    msg = str(exc).strip()
    if msg:
        return msg
    r = repr(exc).strip()
    if r and not r.endswith("()"):
        return r
    name = type(exc).__qualname__
    args = getattr(exc, "args", None)
    if args:
        return f"{name}: {args!r}"
    return (
        f"{name}（无文本说明，常见于 Andor/SDK 超时或通信异常；"
        "触发间隔过长时也可能出现）"
    )


class ExpExtCaptureThread(QThread):
    """
    Kinetic + 外部触发 ext：一次 StartAcquisition，等满 N 次触发后
    用 read_multiple_images(0,N) 单次 GetImages 批量传到 PC，再写 stack .npy。
    """

    stack_saved = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(
        self,
        cam_getter,
        out_dir: Path,
        n_shots: int,
        roi_getter=None,
        trigger_getter=None,
        shutter_getter=None,
        exposure_getter=None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._cam_getter = cam_getter
        self._out_dir = Path(out_dir)
        self._n_shots = max(1, int(n_shots))
        self._roi_getter = roi_getter
        self._trigger_getter = trigger_getter
        self._shutter_getter = shutter_getter
        self._exposure_getter = exposure_getter
        self._stop = False
        self.last_nshots = 0
        self.last_n_done_peak = 0
        self.last_save_path: str | None = None

    def _print_stack_info(self, stack: np.ndarray, stage: str) -> None:
        """保存/读图前后在终端打印 shape，便于核对是否为 ROI 尺寸。"""
        mb = stack.nbytes / (1024 * 1024)
        print(
            f"[exp_ext] {stage}: shape={stack.shape} dtype={stack.dtype} "
            f"nbytes={stack.nbytes} ({mb:.2f} MiB)",
            flush=True,
        )
        if self._roi_getter is not None:
            try:
                roi = self._roi_getter()
                print(
                    f"[exp_ext] UI ROI (hstart,hend,vstart,vend,hbin,vbin)={roi}",
                    flush=True,
                )
            except Exception as e:
                print(f"[exp_ext] UI ROI 读取出错: {e}", flush=True)
        try:
            cam = self._cam_getter()
            if cam is not None:
                dim = cam.get_data_dimensions()
                print(f"[exp_ext] 相机 get_data_dimensions()={tuple(dim)}", flush=True)
        except Exception as e:
            print(f"[exp_ext] get_data_dimensions 出错: {e}", flush=True)

    def request_stop(self) -> None:
        """仅置位；stop/read 必须在采集线程内调用，主线程不得碰 SDK。"""
        self._stop = True

    def _frames_done(self, cam) -> int:
        try:
            return int(cam.get_acquisition_progress().frames_done)
        except Exception:
            return 0

    def _wait_kinetic_interruptible(self, cam, n: int) -> int:
        """
        替代 wait_for_frame(timeout=None)：后者在 Abort 后仍会一直轮询。
        不在 frames_done==0 时因短暂 not acquiring 就退出（否则会误判为 0 帧）。
        """
        print(
            f"[exp_ext] 等待 {n} 次外部触发（须先看到本行，再跑 Artiq TTL）…",
            flush=True,
        )
        t0 = 0
        not_acq_streak = 0
        post_stop_streak = 0
        max_done = 0
        # 序列已停但 frames_done 仍可能从 N-1 涨到 N；勿在 max_done<n 时立刻退出
        post_stop_grace_ticks = 80  # 50ms × 80 ≈ 4s
        while True:
            if self._stop:
                try:
                    cam.stop_acquisition()
                except Exception:
                    pass
                print("[exp_ext] 用户请求停止，退出等待", flush=True)
                break
            done = self._frames_done(cam)
            max_done = max(max_done, done)
            if done >= n:
                print(f"[exp_ext] 已采满 {done}/{n} 帧", flush=True)
                break
            try:
                in_prog = cam.acquisition_in_progress()
            except Exception:
                in_prog = False
            if not in_prog:
                not_acq_streak += 1
                if max_done >= n:
                    print(
                        f"[exp_ext] 已采满 {max_done}/{n} 帧（序列已停）",
                        flush=True,
                    )
                    break
                if max_done > 0:
                    post_stop_streak += 1
                    if post_stop_streak >= post_stop_grace_ticks:
                        print(
                            f"[exp_ext] 序列已停，末帧等待超时，进度 {max_done}/{n} 帧",
                            flush=True,
                        )
                        break
                elif self._stop:
                    break
                elif t0 < 60:
                    pass
                elif not_acq_streak >= 40:
                    print(
                        "[exp_ext] 长时间未处于 acquiring 且从未收到帧；"
                        "请检查：先点开始采集再发 TTL、ext、快门 open",
                        flush=True,
                    )
                    break
            else:
                not_acq_streak = 0
                post_stop_streak = 0
            t0 += 1
            if t0 % 40 == 0:
                print(
                    f"[exp_ext] 进度 acquiring={in_prog} frames_done={done}/{n} "
                    f"(峰值 {max_done})",
                    flush=True,
                )
            self.msleep(50)
        n_done = min(n, max_done)
        self.last_n_done_peak = max_done
        print(f"[exp_ext] 等待结束，将读出 n_done={n_done}（峰值 frames_done={max_done}）", flush=True)
        return n_done

    def _apply_acq_settings(self, cam) -> None:
        """Kinetic 开始前再次写入触发/快门/曝光/ROI，避免与界面状态不一致。"""
        if self._trigger_getter is not None:
            trig = self._trigger_getter()
            cam.set_trigger_mode(str(trig))
            print(f"[exp_ext] 触发模式 → {trig}", flush=True)
        if self._shutter_getter is not None:
            sh = self._shutter_getter()
            cam.setup_shutter(str(sh))
            print(f"[exp_ext] 快门 → {sh}", flush=True)
        if self._exposure_getter is not None:
            exp = float(self._exposure_getter())
            cam.set_exposure(exp)
            print(f"[exp_ext] 曝光 → {exp} s", flush=True)
        if self._roi_getter is not None:
            cam.setup_image_mode(*self._roi_getter())
            print(f"[exp_ext] ROI → {self._roi_getter()}", flush=True)

    def _sync_frame_counter(self, cam, n_done: int) -> None:
        """Abort 后 GetAcquisitionProgress 常为 0，须用等待阶段的 n_done 同步 pylablib 帧计数。"""
        if n_done <= 0:
            return
        try:
            fc = cam._frame_counter
            if fc.buffer_size is not None:
                fc.update_acquired_frames(n_done)
        except Exception as e:
            print(f"[exp_ext] 同步帧计数失败（可忽略）: {e}", flush=True)

    def _read_kinetic_stack(
        self, cam, n_read: int, *, n_requested: int | None = None
    ) -> np.ndarray:
        """
        Kinetic 结束后 GetAcquisitionProgress 常清零；read_multiple_images 会先读 SDK 进度
        并覆盖 _sync_frame_counter，导致 rng 被裁成空。sync 后直接 _read_frames 读缓冲。
        """
        n_sync = max(1, int(n_read))
        if n_requested is not None:
            n_sync = max(n_sync, int(n_requested))
        self._sync_frame_counter(cam, n_sync)

        arr = np.asarray([])
        fc = getattr(cam, "_frame_counter", None)
        if fc is not None and fc.buffer_size is not None:
            for attempt in range(8):
                try:
                    trimmed = fc.trim_frames_range((0, n_sync))
                    if trimmed is None:
                        break
                    rng, _skipped = trimmed
                    if rng[0] >= rng[1]:
                        self.msleep(50)
                        continue
                    print(
                        f"[exp_ext] GetImages 直接读出 rng={rng}（第 {attempt + 1} 次）…",
                        flush=True,
                    )
                    frames, _ = cam._read_frames(rng, return_info=False)
                    fc.advance_read_frames(rng)
                    arr = np.asarray(frames)
                    if arr.ndim == 2:
                        arr = arr[np.newaxis, ...]
                    if arr.size > 0:
                        break
                except Exception as e:
                    print(
                        f"[exp_ext] GetImages 直接读出失败（第 {attempt + 1} 次）: {e}",
                        flush=True,
                    )
                self.msleep(50)

        if arr.size == 0:
            # SDK 进度尚未清零时，封装读仍可用
            prog = self._frames_done(cam)
            if prog > 0:
                self._sync_frame_counter(cam, max(n_sync, prog))
                print(
                    f"[exp_ext] 直接读出为空，改 read_multiple_images(0,{max(n_sync, prog)})…",
                    flush=True,
                )
                raw = cam.read_multiple_images(
                    rng=(0, max(n_sync, prog)), missing_frame="zero"
                )
                if raw is not None:
                    arr = np.asarray(raw)
                    if arr.ndim == 2:
                        arr = arr[np.newaxis, ...]
        if arr.size == 0:
            raise RuntimeError(
                "GetImages 未返回数据（序列结束后 frames_done 可能已清零，请重试或缩短收尾延迟）"
            )
        self._print_stack_info(arr, "相机批量读出后")
        return arr

    def _save_stack(self, stack: np.ndarray, *, requested_n: int) -> tuple[str | None, str | None]:
        if stack.size == 0 or stack.shape[0] == 0:
            return None, None
        self._print_stack_info(stack, "写入 npy 之前")
        self._out_dir.mkdir(parents=True, exist_ok=True)
        out_np = self._out_dir / "exp_ext_stack.npy"
        try:
            np.save(out_np, stack)
        except Exception as e:
            return None, f"写入 exp_ext_stack.npy 失败: {_exception_user_message(e)}"
        try:
            meta = {
                "acquisition_mode": "kinetic",
                "trigger": "ext",
                "requested_nshots": requested_n,
                "exposure_s": (
                    float(self._exposure_getter())
                    if self._exposure_getter is not None
                    else None
                ),
                "stack_file": out_np.name,
                "shape": list(stack.shape),
                "dtype": str(stack.dtype),
                "nshots": int(stack.shape[0]),
                "per_shot_shape": list(stack.shape[1:]),
                "saved_at": datetime.now(timezone.utc).isoformat(),
            }
            with open(self._out_dir / "exp_ext_meta.json", "w", encoding="utf-8") as mf:
                json.dump(meta, mf, ensure_ascii=False, indent=2)
        except Exception:
            pass
        return str(out_np.resolve()), None

    def run(self) -> None:
        cam = self._cam_getter()
        if cam is None:
            self.failed.emit("相机未连接")
            return

        n = self._n_shots
        err_msg: str | None = None
        stack: np.ndarray | None = None
        n_done = 0

        try:
            self._apply_acq_settings(cam)
            # cycle_time=0：外部触发时由 TTL 决定帧间隔（Andor SDK 说明）
            cam.setup_kinetic_mode(n, 0.0, 1, 0.0, 0)
            cam.setup_acquisition(mode="kinetic", nframes=n)
            cam.start_acquisition()
            print(
                f"[exp_ext] StartAcquisition 后 acquiring="
                f"{cam.acquisition_in_progress()}",
                flush=True,
            )
            n_done = self._wait_kinetic_interruptible(cam, n)
            self.last_n_done_peak = max(self.last_n_done_peak, n_done)
        except Exception as e:
            if not self._stop:
                err_msg = _exception_user_message(e)
            n_done = max(n_done, min(n, self._frames_done(cam)))
            print(f"[exp_ext] 采集异常，n_done={n_done}: {e}", flush=True)
        finally:
            # 必须先 GetImages 再 Abort：否则 frames_done 清零，pylablib 会读出 shape=(0,)
            print(
                f"[exp_ext] 收尾：n_done={n_done}，先 read 再 stop/clear",
                flush=True,
            )
            if n_done > 0:
                try:
                    print(
                        f"[exp_ext] 开始 GetImages 批量读出 {n_done} 帧…",
                        flush=True,
                    )
                    stack = self._read_kinetic_stack(cam, n_done, n_requested=n)
                except Exception as e:
                    if err_msg is None:
                        err_msg = _exception_user_message(e)
                    print(f"[exp_ext] 读出失败: {e}", flush=True)
            try:
                cam.stop_acquisition()
            except Exception:
                pass
            try:
                cam.clear_acquisition()
            except Exception:
                pass

        if stack is not None and stack.shape[0] > 0:
            self.last_nshots = int(stack.shape[0])
            path, save_err = self._save_stack(stack, requested_n=n)
            self.last_save_path = path
            if path:
                self.stack_saved.emit(path)
            if save_err:
                err_msg = save_err if err_msg is None else f"{err_msg}\n{save_err}"
        else:
            self.last_nshots = 0
            self.last_save_path = None
            if n_done > 0 and err_msg is None:
                err_msg = (
                    f"采集进度曾到 {n_done} 帧，但 GetImages 读出为空（{n_done} 帧未写入文件）"
                )

        if err_msg:
            self.failed.emit(err_msg)


class SnapWorker(QThread):
    """ext 等可能长时间阻塞的 snap，避免卡死 UI 主线程。"""

    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, cam_getter, timeout: float | None, parent=None) -> None:
        super().__init__(parent)
        self._cam_getter = cam_getter
        self._timeout = timeout

    def run(self) -> None:
        cam = self._cam_getter()
        if cam is None:
            self.failed.emit("相机未连接")
            return
        try:
            if self._timeout is None:
                img = cam.snap(timeout=None)
            else:
                img = cam.snap()
            self.done.emit(np.asarray(img))
        except Exception as e:
            self.failed.emit(_exception_user_message(e))


def _sanitize_for_json(obj):
    """保证 json.dump 不会因 numpy / None 等类型失败。"""
    if obj is None:
        return None
    if isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        return obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if hasattr(obj, "item") and callable(getattr(obj, "item")):
        try:
            return obj.item()
        except Exception:
            pass
    return str(obj)


def _safe_int(v, default: int = 0) -> int:
    if v is None:
        return default
    if isinstance(v, bool):
        return int(v)
    try:
        if isinstance(v, np.generic):
            return int(v.item())
        if isinstance(v, int):
            return v
        if isinstance(v, float):
            return int(round(v))
        return int(float(str(v).strip()))
    except (TypeError, ValueError):
        return default


def _optional_int(v) -> int | None:
    if v is None:
        return None
    try:
        if isinstance(v, np.generic):
            return int(v.item())
        if isinstance(v, bool):
            return int(v)
        if isinstance(v, int):
            return v
        if isinstance(v, float):
            return int(round(v))
        return int(float(str(v).strip()))
    except (TypeError, ValueError):
        return None


def _safe_float(v, default: float = 0.0) -> float:
    if v is None:
        return default
    try:
        if isinstance(v, np.generic):
            return float(v.item())
        return float(v)
    except (TypeError, ValueError):
        try:
            return float(str(v).strip())
        except (TypeError, ValueError):
            return default


def _format_amp_mode(mode: object) -> str:
    """列表展示用（get_all_amp_modes 返回的条目）。"""
    if mode is None:
        return ""
    if isinstance(mode, (tuple, list)):
        return " ".join(str(x) for x in mode[:8])
    parts = []
    for attr, lab in (
        ("channel", "ch"),
        ("channel_bitdepth", "bit"),
        ("oamp", "amp"),
        ("oamp_kind", ""),
        ("hsspeed", "hs"),
        ("hsspeed_MHz", "MHz"),
        ("preamp", "pre"),
        ("preamp_gain", "×"),
    ):
        if hasattr(mode, attr):
            v = getattr(mode, attr)
            if lab:
                parts.append(f"{lab}{v}")
            else:
                parts.append(str(v))
    return " ".join(parts) if parts else repr(mode)


def _mode_four_tuple(mode: object) -> tuple | None:
    if mode is None:
        return None
    if isinstance(mode, (tuple, list)) and len(mode) >= 4:
        return tuple(mode[:4])
    t = tuple(getattr(mode, k, None) for k in ("channel", "oamp", "hsspeed", "preamp"))
    return t if any(x is not None for x in t) else None


def _amp_mode_indices(mode: object) -> dict:
    if isinstance(mode, (tuple, list)) and len(mode) >= 4:
        raw = dict(zip(("channel", "oamp", "hsspeed", "preamp"), mode[:4]))
    else:
        raw = {
            "channel": getattr(mode, "channel", None),
            "oamp": getattr(mode, "oamp", None),
            "hsspeed": getattr(mode, "hsspeed", None),
            "preamp": getattr(mode, "preamp", None),
        }
    return {k: _optional_int(raw.get(k)) for k in ("channel", "oamp", "hsspeed", "preamp")}


def _spin_pair(
    label: str,
    vmin: int,
    vmax: int,
    value: int,
) -> tuple[QtWidgets.QLabel, QtWidgets.QSpinBox]:
    lb = QtWidgets.QLabel(label)
    sp = QtWidgets.QSpinBox()
    sp.setRange(vmin, vmax)
    sp.setValue(value)
    return lb, sp


def _double_row(label: str, vmin: float, vmax: float, value: float, step: float, callback):
    lb = QtWidgets.QLabel(label)
    sp = QtWidgets.QDoubleSpinBox()
    sp.setRange(vmin, vmax)
    sp.setDecimals(4)
    sp.setSingleStep(step)
    sp.setValue(value)
    sp.valueChanged.connect(callback)
    return lb, sp


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, pg) -> None:
        super().__init__()
        self._pg = pg
        self.setWindowTitle("yomiccd")
        self.resize(1420, 780)
        self.setMinimumSize(1200, 640)
        self.setStyleSheet(YOMI_STYLESHEET)

        self.cam = None
        self._video_timer = QTimer(self)
        self._video_timer.timeout.connect(self._on_video_tick)
        self._last_image: np.ndarray | None = None
        self._pending_amp_mode: dict | None = None
        self._exp_ext_thread: ExpExtCaptureThread | None = None
        self._snap_worker: SnapWorker | None = None
        self._ui_loading_preset = False
        self._restore_timer = QTimer(self)
        self._restore_timer.setSingleShot(True)
        self._restore_timer.timeout.connect(self._restore_live_preview_mode)

        self._build_controls()
        self._build_image_view()

        central = QtWidgets.QWidget()
        root = QtWidgets.QHBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(10)

        # 两列控制区固定宽度，仅纵向滚动，避免左右拖动
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)

        panel = QtWidgets.QWidget()
        panel.setMinimumWidth(740)
        panel_outer = QtWidgets.QVBoxLayout(panel)
        panel_outer.setContentsMargins(4, 4, 8, 4)
        panel_outer.setSpacing(8)

        cols = QtWidgets.QHBoxLayout()
        cols.setSpacing(12)
        col_left = QtWidgets.QVBoxLayout()
        col_left.setSpacing(8)
        col_right = QtWidgets.QVBoxLayout()
        col_right.setSpacing(8)
        for w in (
            self.grp_conn,
            self.grp_roi,
            self.grp_exp,
            self.grp_actions,
            self.grp_video,
        ):
            col_left.addWidget(w)
        col_left.addStretch()
        for w in (
            self.grp_exp_ext,
            self.grp_trig,
            self.grp_time,
            self.grp_display,
            self.grp_preset,
        ):
            col_right.addWidget(w)
        col_right.addStretch()
        cols.addLayout(col_left, stretch=1)
        cols.addLayout(col_right, stretch=1)
        panel_outer.addLayout(cols)

        scroll.setWidget(panel)
        scroll.setMinimumWidth(740)
        scroll.setMaximumWidth(740)
        root.addWidget(scroll, stretch=0)
        root.addWidget(self.image_view, stretch=1)

        self.setCentralWidget(central)
        self.statusBar().showMessage("未连接")

    def _build_controls(self) -> None:
        self.grp_conn = QtWidgets.QGroupBox("连接")
        gl = QtWidgets.QGridLayout(self.grp_conn)

        self.ed_dll = QtWidgets.QLineEdit(os.environ.get("ANDOR_SDK2_DLL_DIR", ""))
        self.ed_dll.setPlaceholderText("SDK2 DLL 目录（可空）")
        self.sp_idx = QtWidgets.QSpinBox()
        self.sp_idx.setRange(0, 7)
        self.sp_temp = QtWidgets.QDoubleSpinBox()
        self.sp_temp.setRange(-120, 25)
        self.sp_temp.setValue(-70)
        self.sp_temp.setDecimals(1)
        self.cb_fan = QtWidgets.QComboBox()
        self.cb_fan.addItems(["full", "low", "off"])
        self.cb_fan.setCurrentText("full")

        self.btn_connect = QtWidgets.QPushButton("连接")
        self.btn_disconnect = QtWidgets.QPushButton("断开")
        self.btn_disconnect.setEnabled(False)
        self.btn_connect.clicked.connect(self._on_connect)
        self.btn_disconnect.clicked.connect(self._on_disconnect)

        r = 0
        gl.addWidget(QtWidgets.QLabel("DLL 目录"), r, 0)
        gl.addWidget(self.ed_dll, r, 1, 1, 3)
        r += 1
        gl.addWidget(QtWidgets.QLabel("相机 idx"), r, 0)
        gl.addWidget(self.sp_idx, r, 1)
        gl.addWidget(QtWidgets.QLabel("制冷 °C"), r, 2)
        gl.addWidget(self.sp_temp, r, 3)
        r += 1
        gl.addWidget(QtWidgets.QLabel("风扇"), r, 0)
        gl.addWidget(self.cb_fan, r, 1)
        gl.addWidget(self.btn_connect, r, 2)
        gl.addWidget(self.btn_disconnect, r, 3)

        self.grp_roi = QtWidgets.QGroupBox("ROI / Bin（图像模式）")
        roi_l = QtWidgets.QGridLayout(self.grp_roi)
        for i, (key, lab, mn, mx, dv) in enumerate(
            [
                ("hstart", "H start", 1, 4096, 1),
                ("hend", "H end", 1, 4096, 512),
                ("vstart", "V start", 1, 4096, 1),
                ("vend", "V end", 1, 4096, 512),
                ("hbin", "H bin", 1, 64, 1),
                ("vbin", "V bin", 1, 64, 1),
            ]
        ):
            lb, sp = _spin_pair(lab, mn, mx, dv)
            roi_l.addWidget(lb, i // 3, (i % 3) * 2)
            roi_l.addWidget(sp, i // 3, (i % 3) * 2 + 1)
            setattr(self, f"_roi_{key}", sp)

        self.btn_apply_roi = QtWidgets.QPushButton("应用 ROI")
        self.btn_apply_roi.clicked.connect(self._apply_roi)
        roi_l.addWidget(self.btn_apply_roi, 3, 0, 1, 6)

        self.grp_roi.setEnabled(False)

        self.grp_exp = QtWidgets.QGroupBox("单帧 / 预览 · 曝光与增益")
        ex_l = QtWidgets.QGridLayout(self.grp_exp)
        lb_e, self.sp_exp = _double_row(
            "预览曝光 (s)", 1e-6, 3600.0, 0.05, 0.001, self._on_exposure
        )
        ex_l.addWidget(lb_e, 0, 0)
        ex_l.addWidget(self.sp_exp, 0, 1)

        ex_l.addWidget(QtWidgets.QLabel("放大器档位"), 1, 0)
        self.cb_amp_mode = QtWidgets.QComboBox()
        self.cb_amp_mode.setMinimumWidth(220)
        self.cb_amp_mode.currentIndexChanged.connect(self._on_amp_mode_changed)
        self.btn_amp_refresh = QtWidgets.QPushButton("刷新档位")
        self.btn_amp_refresh.clicked.connect(self._populate_amp_modes)
        row_amp = QtWidgets.QHBoxLayout()
        row_amp.addWidget(self.cb_amp_mode, stretch=1)
        row_amp.addWidget(self.btn_amp_refresh)
        wrap_amp = QtWidgets.QWidget()
        wrap_amp.setLayout(row_amp)
        ex_l.addWidget(wrap_amp, 1, 1)

        ex_l.addWidget(QtWidgets.QLabel("EMCCD gain"), 2, 0)
        row_em = QtWidgets.QHBoxLayout()
        self.sp_em = QtWidgets.QSpinBox()
        self.sp_em.setRange(1, 1000)
        self.sp_em.setValue(1)
        self.sp_em.valueChanged.connect(self._on_em)
        self.cb_em_advanced = QtWidgets.QCheckBox("advanced")
        self.cb_em_advanced.setToolTip(
            "对应 pylablib set_EMCCD_gain(gain, advanced=…)；"
            "部分机型校准时需勾选，详见相机手册。"
        )
        self.cb_em_advanced.toggled.connect(self._on_em_advanced_toggled)
        self.lbl_em_read = QtWidgets.QLabel("读回: —")
        self.lbl_em_read.setMinimumWidth(120)
        row_em.addWidget(self.sp_em)
        row_em.addWidget(self.cb_em_advanced)
        row_em.addWidget(self.lbl_em_read)
        row_em.addStretch()
        wrap_em = QtWidgets.QWidget()
        wrap_em.setLayout(row_em)
        ex_l.addWidget(wrap_em, 2, 1)

        em_tip = QtWidgets.QLabel(
            "EM 增益需在「EM」放大器档位下才生效；若设置失败请换一个档位。"
            "API: AndorSDK2Camera.set_EMCCD_gain(gain, advanced=None)。"
        )
        em_tip.setWordWrap(True)
        em_tip.setStyleSheet("color: gray; font-size: 9pt;")
        ex_l.addWidget(em_tip, 3, 0, 1, 2)

        self.grp_exp.setEnabled(False)

        self.grp_trig = QtWidgets.QGroupBox("快门 / 触发 / 采集模式")
        tr_l = QtWidgets.QGridLayout(self.grp_trig)
        self.cb_shutter = QtWidgets.QComboBox()
        self.cb_shutter.addItems(["open", "closed", "auto"])
        _no_combo_wheel(self.cb_shutter)
        self.cb_shutter.currentTextChanged.connect(self._on_shutter)
        tr_l.addWidget(QtWidgets.QLabel("快门"), 0, 0)
        tr_l.addWidget(self.cb_shutter, 0, 1)
        tr_l.addWidget(QtWidgets.QLabel("触发"), 1, 0)
        self.cb_trigger_src = QtWidgets.QComboBox()
        self.cb_trigger_src.addItems(["int", "ext"])
        self.cb_trigger_src.setToolTip("硬件触发来源：内部 int 或外部 TTL ext")
        _no_combo_wheel(self.cb_trigger_src)
        self.cb_trigger_src.currentTextChanged.connect(self._on_trigger_src_changed)
        tr_l.addWidget(self.cb_trigger_src, 1, 1)
        tr_l.addWidget(QtWidgets.QLabel("采集"), 2, 0)
        self.cb_acq_mode = QtWidgets.QComboBox()
        self.cb_acq_mode.addItems(["single", "kinetic"])
        self.cb_acq_mode.setToolTip(
            "single：单帧/视频预览（逐帧 snap）；kinetic：exp_ext 多帧序列（与视频互斥）"
        )
        _no_combo_wheel(self.cb_acq_mode)
        self.cb_acq_mode.currentTextChanged.connect(self._on_acq_mode_changed)
        tr_l.addWidget(self.cb_acq_mode, 2, 1)
        self.grp_trig.setEnabled(False)

        self.grp_exp_ext = QtWidgets.QGroupBox("Kinetic · 外部触发 (exp_ext)")
        ee_l = QtWidgets.QGridLayout(self.grp_exp_ext)
        lb_ke, self.sp_kinetic_exp = _double_row(
            "曝光 (s)", 1e-6, 3600.0, 0.001, 0.0001, self._on_kinetic_exposure
        )
        self.sp_kinetic_exp.setToolTip(
            "写入 Andor 的曝光时间；exp_ext 开始前会再次 set_exposure。"
            "外部触发 kinetic 下每帧曝光由此决定。"
        )
        self.btn_apply_kinetic_exp = QtWidgets.QPushButton("写入相机")
        self.btn_apply_kinetic_exp.setToolTip("将上方 Kinetic 曝光立即写入相机")
        self.btn_apply_kinetic_exp.clicked.connect(self._apply_kinetic_exposure_to_camera)
        row_ke = QtWidgets.QHBoxLayout()
        row_ke.addWidget(self.sp_kinetic_exp, stretch=1)
        row_ke.addWidget(self.btn_apply_kinetic_exp)
        wrap_ke = QtWidgets.QWidget()
        wrap_ke.setLayout(row_ke)
        ee_l.addWidget(lb_ke, 0, 0)
        ee_l.addWidget(wrap_ke, 0, 1)
        ee_l.addWidget(QtWidgets.QLabel("RID"), 1, 0)
        self.ed_exp_ext_rid = QtWidgets.QLineEdit()
        self.ed_exp_ext_rid.setPlaceholderText("如 05220100")
        self.ed_exp_ext_rid.textChanged.connect(self._update_exp_ext_dir_label)
        ee_l.addWidget(self.ed_exp_ext_rid, 1, 1)
        ee_l.addWidget(QtWidgets.QLabel("帧数 N"), 2, 0)
        self.sp_exp_ext_nshots = QtWidgets.QSpinBox()
        self.sp_exp_ext_nshots.setRange(1, 1_000_000)
        self.sp_exp_ext_nshots.setValue(100)
        self.sp_exp_ext_nshots.setToolTip(
            "Kinetic 序列总帧数；外部触发 ext 下需恰好 N 次 TTL，"
            "采满后一次性从相机缓冲读出。"
        )
        ee_l.addWidget(self.sp_exp_ext_nshots, 2, 1)
        self.btn_exp_ext = QtWidgets.QPushButton("开始 exp_ext 采集")
        self.btn_exp_ext.setCheckable(True)
        self.btn_exp_ext.toggled.connect(self._toggle_exp_ext)
        ee_l.addWidget(self.btn_exp_ext, 3, 0, 1, 2)
        self.lbl_exp_ext_dir = QtWidgets.QLabel()
        self.lbl_exp_ext_dir.setWordWrap(True)
        self.lbl_exp_ext_dir.setStyleSheet("color: #6b7c93; font-size: 9pt;")
        self.lbl_exp_ext_dir.setTextInteractionFlags(Qt.TextSelectableByMouse)
        ee_l.addWidget(self.lbl_exp_ext_dir, 4, 0, 1, 2)
        self._update_exp_ext_dir_label()
        ee_tip = QtWidgets.QLabel(
            "须：触发 ext + 采集 kinetic。先点「开始采集」，终端出现等待 N 次触发后再跑 Artiq TTL。"
        )
        ee_tip.setWordWrap(True)
        ee_tip.setStyleSheet("color: #6b7c93; font-size: 9pt;")
        ee_l.addWidget(ee_tip, 5, 0, 1, 2)
        self.grp_exp_ext.setEnabled(False)

        self.grp_time = QtWidgets.QGroupBox("时间信息（只读）")
        tl = QtWidgets.QGridLayout(self.grp_time)
        self.lbl_cycle = QtWidgets.QLabel("—")
        self.lbl_readout = QtWidgets.QLabel("—")
        self.lbl_clean = QtWidgets.QLabel("—")
        tl.addWidget(QtWidgets.QLabel("kinetic cycle"), 0, 0)
        tl.addWidget(self.lbl_cycle, 0, 1)
        tl.addWidget(QtWidgets.QLabel("readout"), 1, 0)
        tl.addWidget(self.lbl_readout, 1, 1)
        tl.addWidget(QtWidgets.QLabel("keepclean"), 2, 0)
        tl.addWidget(self.lbl_clean, 2, 1)
        self.grp_time.setEnabled(False)

        self.grp_actions = QtWidgets.QGroupBox("采集")
        al = QtWidgets.QVBoxLayout(self.grp_actions)
        self.btn_snap = QtWidgets.QPushButton("单帧采集")
        self.btn_snap.clicked.connect(self._on_snap)
        self.btn_save = QtWidgets.QPushButton("保存当前帧…")
        self.btn_save.clicked.connect(self._on_save)
        al.addWidget(self.btn_snap)
        al.addWidget(self.btn_save)
        self.grp_actions.setEnabled(False)

        self.grp_video = QtWidgets.QGroupBox("视频预览")
        vl = QtWidgets.QGridLayout(self.grp_video)
        self.sp_video_ms = QtWidgets.QSpinBox()
        self.sp_video_ms.setRange(20, 5000)
        self.sp_video_ms.setValue(100)
        self.sp_video_ms.setSuffix(" ms")
        self.btn_video = QtWidgets.QPushButton("开始视频")
        self.btn_video.setCheckable(True)
        self.btn_video.toggled.connect(self._toggle_video)
        self.sp_video_ms.valueChanged.connect(self._on_video_interval_changed)
        vl.addWidget(QtWidgets.QLabel("帧间隔"), 0, 0)
        vl.addWidget(self.sp_video_ms, 0, 1)
        vl.addWidget(self.btn_video, 1, 0, 1, 2)
        self.grp_video.setEnabled(False)

        self.grp_display = QtWidgets.QGroupBox("显示亮度（仅界面，不改原始数据）")
        dl = QtWidgets.QGridLayout(self.grp_display)
        self.cb_auto_levels = QtWidgets.QCheckBox("自动拉伸")
        self.cb_auto_levels.setChecked(True)
        self.cb_auto_levels.toggled.connect(self._on_auto_levels_toggled)
        self.sp_level_black = QtWidgets.QDoubleSpinBox()
        self.sp_level_white = QtWidgets.QDoubleSpinBox()
        for sp in (self.sp_level_black, self.sp_level_white):
            sp.setRange(-1e9, 1e9)
            sp.setDecimals(2)
            sp.setSingleStep(10)
        self.sp_level_black.setValue(0)
        self.sp_level_white.setValue(4096)
        self.sp_level_black.valueChanged.connect(lambda _: self._refresh_display_from_buffer())
        self.sp_level_white.valueChanged.connect(lambda _: self._refresh_display_from_buffer())
        self.sp_level_black.setEnabled(False)
        self.sp_level_white.setEnabled(False)
        dl.addWidget(self.cb_auto_levels, 0, 0, 1, 2)
        dl.addWidget(QtWidgets.QLabel("黑电平（基底）"), 1, 0)
        dl.addWidget(self.sp_level_black, 1, 1)
        dl.addWidget(QtWidgets.QLabel("白电平"), 2, 0)
        dl.addWidget(self.sp_level_white, 2, 1)
        dl.addWidget(QtWidgets.QLabel("显示 γ"), 3, 0)
        self.sp_gamma = QtWidgets.QDoubleSpinBox()
        self.sp_gamma.setRange(0.05, 5.0)
        self.sp_gamma.setDecimals(2)
        self.sp_gamma.setSingleStep(0.05)
        self.sp_gamma.setValue(1.0)
        self.sp_gamma.setToolTip(
            "仅手动模式下生效：先把计数线性映射到 [0,1]，再做 output=input^(1/γ)。"
            "γ>1 略抬中间灰；γ<1 压暗中间灰。"
        )
        self.sp_gamma.valueChanged.connect(lambda _: self._refresh_display_from_buffer())
        self.sp_gamma.setEnabled(False)
        dl.addWidget(self.sp_gamma, 3, 1)
        tip = QtWidgets.QLabel(
            "关掉「自动拉伸」后：计数先按黑/白电平线性映射到灰度，再用 γ 微调观感（不改保存的原始数据）。"
            "例：约 500 偏暗可设黑 400、白 600、γ≈1。"
        )
        tip.setWordWrap(True)
        tip.setStyleSheet("color: gray; font-size: 10pt;")
        dl.addWidget(tip, 4, 0, 1, 2)
        self.grp_display.setEnabled(True)

        self.grp_preset = QtWidgets.QGroupBox("预设 JSON")
        pl = QtWidgets.QHBoxLayout(self.grp_preset)
        self.btn_preset_save = QtWidgets.QPushButton("保存预设…")
        self.btn_preset_load = QtWidgets.QPushButton("加载预设…")
        self.btn_preset_save.clicked.connect(self._on_preset_save)
        self.btn_preset_load.clicked.connect(self._on_preset_load)
        pl.addWidget(self.btn_preset_save)
        pl.addWidget(self.btn_preset_load)

    def _build_image_view(self) -> None:
        pg = self._pg
        self.image_view = pg.ImageView(view=pg.PlotItem())
        self.image_view.ui.roiBtn.hide()
        self.image_view.ui.menuBtn.hide()

    def _set_connected(self, ok: bool) -> None:
        self.btn_connect.setEnabled(not ok)
        self.btn_disconnect.setEnabled(ok)
        self.ed_dll.setEnabled(not ok)
        self.sp_idx.setEnabled(not ok)
        self.sp_temp.setEnabled(not ok)
        self.cb_fan.setEnabled(not ok)
        for w in (
            self.grp_roi,
            self.grp_exp,
            self.grp_trig,
            self.grp_exp_ext,
            self.grp_time,
            self.grp_actions,
            self.grp_video,
        ):
            w.setEnabled(ok)

    def _amp_modes_equivalent(self, a: object, b: object) -> bool:
        if a is None or b is None:
            return False
        ta = _mode_four_tuple(a)
        tb = _mode_four_tuple(b)
        return ta is not None and tb is not None and ta == tb

    def _select_amp_combo_current(self) -> None:
        if self.cam is None:
            return
        try:
            cur = self.cam.get_amp_mode(full=True)
        except Exception:
            try:
                cur = self.cam.get_amp_mode(full=False)
            except Exception:
                return
        for i in range(self.cb_amp_mode.count()):
            m = self.cb_amp_mode.itemData(i)
            if m is not None and self._amp_modes_equivalent(m, cur):
                self.cb_amp_mode.setCurrentIndex(i)
                return

    def _populate_amp_modes(self) -> None:
        if self.cam is None or self._camera_busy_by_exp_ext():
            return
        self.cb_amp_mode.blockSignals(True)
        self.cb_amp_mode.clear()
        try:
            modes = list(self.cam.get_all_amp_modes())
        except Exception as e:
            self.cb_amp_mode.addItem(f"(无法枚举档位: {e})", None)
            self.cb_amp_mode.blockSignals(False)
            return
        if not modes:
            self.cb_amp_mode.addItem("(无档位列表)", None)
            self.cb_amp_mode.blockSignals(False)
            return
        for m in modes:
            self.cb_amp_mode.addItem(_format_amp_mode(m), m)
        self._select_amp_combo_current()
        self.cb_amp_mode.blockSignals(False)

    def _apply_initial_readout_speed_preference(self) -> str:
        """
        无预设 amp_mode 时：在枚举到的档位中选 hsspeed_MHz 最接近 INITIAL_READOUT_MHZ_TARGETS 的一条。
        返回简短说明供状态栏显示；失败或未选则返回空串。
        """
        if self.cam is None:
            return ""
        try:
            modes = list(self.cam.get_all_amp_modes())
        except Exception:
            return ""
        chosen = _pick_amp_mode_nearest_mhz(modes)
        if chosen is None:
            return ""
        try:
            kw = _amp_mode_indices(chosen)
        except Exception:
            return ""
        if any(kw.get(k) is None for k in ("channel", "oamp", "hsspeed", "preamp")):
            return ""
        try:
            self.cam.set_amp_mode(**kw)
        except Exception as e:
            self.statusBar().showMessage(f"初始化读出档位失败: {e}", 5000)
            return ""
        self._select_amp_combo_current()
        self._sync_em_spin_from_camera()
        mhz = _amp_mode_readout_mhz(chosen)
        if mhz is None:
            return "读出档位已按索引初始化"
        return (
            f"读出≈{mhz:g} MHz "
            f"(ch {kw['channel']}/oamp {kw['oamp']}/hs {kw['hsspeed']}/pre {kw['preamp']})"
        )

    def _on_amp_mode_changed(self, index: int) -> None:
        if self.cam is None or index < 0 or self._camera_busy_by_exp_ext():
            return
        mode = self.cb_amp_mode.itemData(index)
        if mode is None:
            return
        try:
            kw = _amp_mode_indices(mode)
            self.cam.set_amp_mode(**kw)
            self._sync_em_spin_from_camera()
            self.statusBar().showMessage("放大器档位已更新", 2000)
        except Exception as e:
            self.statusBar().showMessage(f"放大器档位失败: {e}")

    def _em_gain_tuple(self, raw: object) -> tuple[int, bool | None]:
        if isinstance(raw, tuple):
            g = raw[0]
            adv = raw[1] if len(raw) > 1 else None
            return int(round(float(g))), (
                bool(adv) if isinstance(adv, (bool, int)) else None
            )
        return int(round(float(raw))), None

    def _apply_em_gain_to_camera(self) -> None:
        if self.cam is None or self._camera_busy_by_exp_ext():
            return
        g = int(self.sp_em.value())
        adv = True if self.cb_em_advanced.isChecked() else None
        try:
            self.cam.set_EMCCD_gain(g, advanced=adv)
            self._update_em_readback()
        except Exception as e:
            self.statusBar().showMessage(f"EM gain: {e}")

    def _update_em_readback(self) -> None:
        if self.cam is None:
            self.lbl_em_read.setText("读回: —")
            return
        try:
            raw = self.cam.get_EMCCD_gain()
            g, adv = self._em_gain_tuple(raw)
            self.lbl_em_read.setText(f"读回: {g}" + (f" adv={adv}" if adv is not None else ""))
        except Exception:
            self.lbl_em_read.setText("读回: —")

    def _sync_em_spin_from_camera(self) -> None:
        if self.cam is None:
            return
        try:
            raw = self.cam.get_EMCCD_gain()
            g, adv = self._em_gain_tuple(raw)
            self.sp_em.blockSignals(True)
            self.sp_em.setValue(max(self.sp_em.minimum(), min(self.sp_em.maximum(), g)))
            self.sp_em.blockSignals(False)
            if adv is not None:
                self.cb_em_advanced.blockSignals(True)
                self.cb_em_advanced.setChecked(bool(adv))
                self.cb_em_advanced.blockSignals(False)
            self._update_em_readback()
        except Exception:
            self._update_em_readback()

    def _on_em_advanced_toggled(self, _on: bool) -> None:
        if self.cam is not None and not self._camera_busy_by_exp_ext():
            self._apply_em_gain_to_camera()

    def _on_auto_levels_toggled(self, _checked: bool) -> None:
        auto = self.cb_auto_levels.isChecked()
        self.sp_level_black.setEnabled(not auto)
        self.sp_level_white.setEnabled(not auto)
        self.sp_gamma.setEnabled(not auto)
        self._refresh_display_from_buffer()

    def _set_manual_levels(self, lo: float, hi: float) -> None:
        hi = max(hi, lo + 1e-9)
        try:
            item = self.image_view.getImageItem()
        except Exception:
            item = getattr(self.image_view, "imageItem", None)
        if item is None:
            return
        item.setLevels((lo, hi))

    def _refresh_display_from_buffer(self) -> None:
        if self._last_image is None:
            return
        self._show_image(self._last_image, update_times=False)

    def _show_image(
        self,
        img: np.ndarray,
        *,
        update_times: bool = False,
    ) -> None:
        self._last_image = np.asarray(img)
        auto = self.cb_auto_levels.isChecked()
        if auto:
            self.image_view.setImage(self._last_image, autoLevels=True)
        else:
            lo = float(self.sp_level_black.value())
            hi = float(self.sp_level_white.value())
            if hi <= lo:
                hi = lo + 1.0
                self.sp_level_white.blockSignals(True)
                self.sp_level_white.setValue(hi)
                self.sp_level_white.blockSignals(False)
            gamma = float(self.sp_gamma.value())
            raw = self._last_image.astype(np.float64, copy=False)
            denom = hi - lo
            if denom <= 1e-12:
                denom = 1e-12
            norm = np.clip((raw - lo) / denom, 0.0, 1.0)
            if abs(gamma - 1.0) > 1e-9:
                norm = np.power(norm, 1.0 / gamma)
            disp = norm.astype(np.float32)
            self.image_view.setImage(disp, autoLevels=False)
            self._set_manual_levels(0.0, 1.0)
        if update_times:
            self._refresh_times()

    def _trigger_hw_mode(self) -> str:
        return self.cb_trigger_src.currentText()

    def _is_ext_trigger(self) -> bool:
        return self._trigger_hw_mode() == "ext"

    def _is_kinetic_acq(self) -> bool:
        return self.cb_acq_mode.currentText() == "kinetic"

    def _exp_ext_running(self) -> bool:
        th = self._exp_ext_thread
        return th is not None and th.isRunning()

    def _camera_busy_by_exp_ext(self) -> bool:
        """exp_ext 线程占用相机时，主线程不得再调 SDK（否则易卡死）。"""
        return self._exp_ext_running()

    def _update_exp_ext_dir_label(self, _text: str = "") -> None:
        rid = _sanitize_exp_ext_rid(self.ed_exp_ext_rid.text())
        if rid:
            p = CCD_RAW_DATA_ROOT / rid
            self.lbl_exp_ext_dir.setText(f"保存目录: {p}")
        else:
            self.lbl_exp_ext_dir.setText(
                f"保存目录: {CCD_RAW_DATA_ROOT}\\<RID>\\"
                "（exp_ext_stack.npy + exp_ext_meta.json）"
            )

    def _schedule_restore_live_preview(self) -> None:
        if (
            self.cam is None
            or self._camera_busy_by_exp_ext()
            or self._snap_worker_busy()
        ):
            return
        self._restore_timer.start(80)

    def _snap_worker_busy(self) -> bool:
        w = self._snap_worker
        return w is not None and w.isRunning()

    def _stop_snap_worker(self, timeout_ms: int = 3000) -> None:
        w = self._snap_worker
        if w is None:
            return
        if w.isRunning():
            elapsed = 0
            step = 100
            app = QtWidgets.QApplication.instance()
            while w.isRunning() and elapsed < timeout_ms:
                w.wait(step)
                elapsed += step
                if app is not None:
                    app.processEvents(QEventLoop.AllEvents, 30)
        if not w.isRunning():
            w.deleteLater()
        self._snap_worker = None

    def _start_snap_async(self, *, for_video: bool) -> None:
        if self.cam is None or self._camera_busy_by_exp_ext():
            return
        if self._snap_worker_busy():
            return
        timeout = None if self._is_ext_trigger() else None
        w = SnapWorker(lambda: self.cam, timeout, parent=self)
        w.done.connect(lambda img: self._on_snap_worker_done(img, for_video))
        w.failed.connect(lambda msg: self._on_snap_worker_failed(msg, for_video))
        w.finished.connect(self._on_snap_worker_finished)
        self._snap_worker = w
        w.start()

    def _on_snap_worker_done(self, img: np.ndarray, for_video: bool) -> None:
        self._show_image(img, update_times=not for_video)
        if not for_video:
            self.statusBar().showMessage(f"采集 OK shape={img.shape}")

    def _on_snap_worker_failed(self, msg: str, for_video: bool) -> None:
        self.statusBar().showMessage(f"{'视频帧' if for_video else '采集'}失败: {msg}")
        if for_video:
            self._stop_video()

    def _on_snap_worker_finished(self) -> None:
        w = self._snap_worker
        if w is None or self.sender() is not w:
            return
        if not w.isRunning():
            w.deleteLater()
        if self._snap_worker is w:
            self._snap_worker = None

    def _restore_live_preview_mode(self) -> None:
        """视频/单帧前恢复：结束 Kinetic 长采集，避免 stop video 或 snap 报错。"""
        if (
            self.cam is None
            or self._camera_busy_by_exp_ext()
            or self._snap_worker_busy()
        ):
            return
        try:
            if self.cam.acquisition_in_progress():
                self.cam.stop_acquisition()
        except Exception:
            pass
        try:
            self.cam.clear_acquisition()
        except Exception:
            pass
        try:
            self.cam.set_acquisition_mode("single")
        except Exception:
            try:
                self.cam.setup_kinetic_mode(1, 0.0, 1, 0.0, 0)
            except Exception:
                pass

    def _kinetic_exposure_s(self) -> float:
        return float(self.sp_kinetic_exp.value())

    def _apply_kinetic_exposure_to_camera(self) -> None:
        if self.cam is None or self._camera_busy_by_exp_ext():
            return
        try:
            exp = self._kinetic_exposure_s()
            self.cam.set_exposure(exp)
            self._refresh_times()
            self.statusBar().showMessage(f"Kinetic 曝光已写入相机: {exp} s", 4000)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Kinetic 曝光", str(e))

    def _on_kinetic_exposure(self, v: float) -> None:
        if self.cam is None or self._camera_busy_by_exp_ext():
            return
        if not self._is_kinetic_acq():
            return
        try:
            self.cam.set_exposure(float(v))
            self._refresh_times()
        except Exception as e:
            self.statusBar().showMessage(str(e))

    def _update_acq_mode_ui(self) -> None:
        kinetic = self._is_kinetic_acq()
        ext = self._is_ext_trigger()
        running_ext = self._exp_ext_running()
        self.btn_video.setEnabled(not kinetic and not running_ext)
        self.btn_snap.setEnabled(not running_ext)
        exp_ext_ok = kinetic and ext and not running_ext
        self.btn_exp_ext.setEnabled(exp_ext_ok)
        self.sp_exp_ext_nshots.setEnabled(exp_ext_ok)
        self.ed_exp_ext_rid.setEnabled(exp_ext_ok)
        kin_exp_ok = kinetic and not running_ext and self.cam is not None
        self.sp_kinetic_exp.setEnabled(kin_exp_ok)
        self.btn_apply_kinetic_exp.setEnabled(kin_exp_ok)
        if kinetic:
            self.btn_video.setToolTip("Kinetic 模式下请用 exp_ext，不可用视频预览")
        else:
            self.btn_video.setToolTip("")
        if not kinetic:
            self.btn_exp_ext.setToolTip("请将「采集」设为 kinetic")
        elif not ext:
            self.btn_exp_ext.setToolTip("请将「触发」设为 ext")
        else:
            self.btn_exp_ext.setToolTip("")

    def _stop_video(self) -> None:
        self._video_timer.stop()
        self._stop_snap_worker()
        self.btn_video.blockSignals(True)
        self.btn_video.setChecked(False)
        self.btn_video.setText("开始视频")
        self.btn_video.blockSignals(False)
        self._schedule_restore_live_preview()

    def _toggle_video(self, on: bool) -> None:
        if self.cam is None:
            self.btn_video.blockSignals(True)
            self.btn_video.setChecked(False)
            self.btn_video.blockSignals(False)
            return
        if on:
            if self._is_kinetic_acq():
                QtWidgets.QMessageBox.information(
                    self,
                    "视频",
                    "当前为 Kinetic 多帧模式，请改用 exp_ext，或先将「采集」切回 single。",
                )
                self.btn_video.blockSignals(True)
                self.btn_video.setChecked(False)
                self.btn_video.blockSignals(False)
                return
            self._schedule_restore_live_preview()
            self.btn_video.setText("停止视频")
            self._video_timer.start(self.sp_video_ms.value())
            self.statusBar().showMessage("视频预览运行中（single + 逐帧 snap）")
        else:
            self.btn_video.setText("开始视频")
            self._video_timer.stop()
            self._schedule_restore_live_preview()
            self.statusBar().showMessage("视频预览已停止")

    def _on_video_interval_changed(self, _ms: int) -> None:
        if self.btn_video.isChecked():
            self._video_timer.stop()
            self._video_timer.start(self.sp_video_ms.value())

    def _on_video_tick(self) -> None:
        if self.cam is None or self._camera_busy_by_exp_ext():
            return
        if self._is_ext_trigger() or self._snap_worker_busy():
            if not self._snap_worker_busy():
                self._start_snap_async(for_video=True)
            return
        try:
            img = np.asarray(self.cam.snap())
            self._show_image(img, update_times=False)
        except Exception as e:
            self.statusBar().showMessage(f"视频帧失败: {e}")
            self._stop_video()

    def _exp_ext_ui_reset(self) -> None:
        self.btn_exp_ext.blockSignals(True)
        self.btn_exp_ext.setChecked(False)
        self.btn_exp_ext.setText("开始 exp_ext 采集")
        self.btn_exp_ext.setEnabled(True)
        self.btn_exp_ext.blockSignals(False)
        self._set_exp_ext_running(False)

    def _set_exp_ext_running(self, running: bool) -> None:
        self.ed_exp_ext_rid.setEnabled(not running)
        self.sp_exp_ext_nshots.setEnabled(not running)
        self.sp_kinetic_exp.setEnabled(not running)
        self.btn_apply_kinetic_exp.setEnabled(not running)
        self.cb_trigger_src.setEnabled(not running)
        self.cb_acq_mode.setEnabled(not running)
        for w in (
            self.grp_roi,
            self.grp_exp,
            self.grp_preset,
            self.btn_preset_save,
            self.btn_preset_load,
        ):
            w.setEnabled(not running)
        if running:
            self.btn_snap.setEnabled(False)
            self.btn_video.setEnabled(False)
            self.btn_exp_ext.setEnabled(True)
            self.sp_kinetic_exp.setEnabled(False)
            self.btn_apply_kinetic_exp.setEnabled(False)
            self.ed_exp_ext_rid.setEnabled(False)
            self.sp_exp_ext_nshots.setEnabled(False)
        else:
            self._update_acq_mode_ui()

    def _request_stop_exp_ext(self) -> None:
        """请求 exp_ext 线程退出（切换采集模式等；不重置按钮，由 finished 回调收尾）。"""
        th = self._exp_ext_thread
        if th is None or not th.isRunning():
            return
        th.request_stop()

    def _begin_exp_ext_stop(self) -> None:
        """用户提前结束：Abort 当前 Kinetic，已采帧仍批量读出并保存。"""
        th = self._exp_ext_thread
        if th is None or not th.isRunning():
            self._exp_ext_ui_reset()
            return
        th.request_stop()
        self.btn_exp_ext.blockSignals(True)
        self.btn_exp_ext.setChecked(False)
        self.btn_exp_ext.setText("正在结束并保存…")
        self.btn_exp_ext.setEnabled(False)
        self.btn_exp_ext.setEnabled(False)
        self.btn_exp_ext.blockSignals(False)
        self.statusBar().showMessage(
            "正在结束 Kinetic 采集：Abort 后读出已缓冲帧并写入 exp_ext_stack.npy…",
        )

    def _stop_exp_ext_blocking(self, timeout_ms: int = 120_000) -> None:
        """断开/关窗前结束 exp_ext；分片 wait + processEvents，避免界面假死。"""
        th = self._exp_ext_thread
        if th is None:
            self._exp_ext_ui_reset()
            return
        if th.isRunning():
            th.request_stop()
            elapsed = 0
            step = 200
            app = QtWidgets.QApplication.instance()
            while th.isRunning() and elapsed < timeout_ms:
                th.wait(step)
                elapsed += step
                if app is not None:
                    app.processEvents(QEventLoop.AllEvents, 50)
            if th.isRunning():
                self.statusBar().showMessage(
                    "exp_ext 线程在超时内未结束；仍将断开，请注意相机状态",
                    10000,
                )
        self._exp_ext_thread = None
        self._exp_ext_ui_reset()
        if not th.isRunning():
            th.deleteLater()

    def _toggle_exp_ext(self, on: bool) -> None:
        if self.cam is None:
            self.btn_exp_ext.blockSignals(True)
            self.btn_exp_ext.setChecked(False)
            self.btn_exp_ext.blockSignals(False)
            return
        if not on:
            self._begin_exp_ext_stop()
            return
        if not self._is_ext_trigger() or not self._is_kinetic_acq():
            QtWidgets.QMessageBox.warning(
                self,
                "exp_ext",
                "exp_ext 需要：触发 = ext，采集 = kinetic。\n"
                "单帧/视频请用：触发 int 或 ext + 采集 single。",
            )
            self.btn_exp_ext.blockSignals(True)
            self.btn_exp_ext.setChecked(False)
            self.btn_exp_ext.blockSignals(False)
            return
        rid = _sanitize_exp_ext_rid(self.ed_exp_ext_rid.text())
        if rid is None:
            QtWidgets.QMessageBox.warning(
                self,
                "exp_ext",
                "请填写有效的 RID（用作子目录名，勿含 \\ / : * ? \" < > | 等字符）。",
            )
            self.btn_exp_ext.blockSignals(True)
            self.btn_exp_ext.setChecked(False)
            self.btn_exp_ext.blockSignals(False)
            return
        if self._exp_ext_thread is not None and self._exp_ext_thread.isRunning():
            return
        n_shots = int(self.sp_exp_ext_nshots.value())
        self._stop_video()
        out_dir = CCD_RAW_DATA_ROOT / rid
        th = ExpExtCaptureThread(
            lambda: self.cam,
            out_dir,
            n_shots,
            roi_getter=self._roi_tuple,
            trigger_getter=lambda: "ext",
            shutter_getter=lambda: self.cb_shutter.currentText(),
            exposure_getter=self._kinetic_exposure_s,
            parent=self,
        )
        th.stack_saved.connect(self._on_exp_ext_stack_saved)
        th.failed.connect(self._on_exp_ext_failed)
        th.finished.connect(self._on_exp_ext_thread_finished)
        self._exp_ext_thread = th
        self._set_exp_ext_running(True)
        self._apply_kinetic_exposure_to_camera()
        self.btn_exp_ext.setText("提前结束 exp_ext")
        th.start()
        exp_s = self._kinetic_exposure_s()
        self.statusBar().showMessage(
            f"Kinetic 采集中：曝光 {exp_s} s，需 {n_shots} 次外部触发 → {out_dir}",
            15000,
        )

    def _on_exp_ext_stack_saved(self, path: str) -> None:
        self.statusBar().showMessage(f"exp_ext 已写入堆栈: {path}", 12000)

    def _on_exp_ext_failed(self, msg: str) -> None:
        text = msg.strip() or "未知错误（消息为空，可能来自底层 SDK）"
        self.statusBar().showMessage(f"exp_ext 失败: {text}", 15000)
        QtWidgets.QMessageBox.warning(self, "exp_ext", text)

    def _on_exp_ext_thread_finished(self) -> None:
        th = self._exp_ext_thread
        if th is None:
            return
        if self.sender() is not th:
            return
        nshots = getattr(th, "last_nshots", 0)
        save_path = getattr(th, "last_save_path", None)
        self._exp_ext_thread = None
        self._exp_ext_ui_reset()
        self._restore_live_preview_mode()
        th.deleteLater()
        if save_path:
            self.statusBar().showMessage(
                f"exp_ext 已保存 {nshots} 帧 → {save_path}",
                15000,
            )
        elif nshots > 0:
            self.statusBar().showMessage(
                f"exp_ext 已结束：内存中有 {nshots} 帧，但写入 exp_ext_stack.npy 失败",
                15000,
            )
        else:
            peak = getattr(th, "last_n_done_peak", 0)
            if peak > 0:
                self.statusBar().showMessage(
                    f"exp_ext 已结束：曾采 {peak} 帧但读出/保存失败，见终端 [exp_ext]",
                    12000,
                )
            else:
                self.statusBar().showMessage(
                    "exp_ext 已结束：未收到任何触发帧，未生成文件",
                    8000,
                )
                QtWidgets.QMessageBox.information(
                    self,
                    "exp_ext",
                    "本轮未收到有效触发帧，未生成 exp_ext_stack.npy。\n\n"
                    "常见原因：\n"
                    "1. 顺序错误：须先在 CCD 点「开始采集」，终端出现「等待 N 次外部触发」后，"
                    "再提交 Artiq（TTL 早于 StartAcquisition 的脉冲无效）。\n"
                    "2. UI 的 Kinetic 帧数 N 须与 Artiq 循环次数一致。\n"
                    "3. 触发须为 ext，快门建议 open。\n"
                    "请查看终端里 [exp_ext] 进度行。",
                )

    def _on_connect(self) -> None:
        dll = self.ed_dll.text().strip() or None
        try:
            _configure_dll_path(dll)
        except FileNotFoundError as e:
            QtWidgets.QMessageBox.warning(self, "DLL", str(e))
            return

        n = Andor.get_cameras_number_SDK2()
        idx = self.sp_idx.value()
        if idx >= n:
            QtWidgets.QMessageBox.warning(self, "相机", f"仅检测到 {n} 台相机")
            return

        try:
            self.cam = Andor.AndorSDK2Camera(
                idx=idx,
                temperature=float(self.sp_temp.value()),
                fan_mode=self.cb_fan.currentText(),
            )
            self.cam.setup_shutter(self.cb_shutter.currentText())
            self.cam.set_trigger_mode(self._trigger_hw_mode())
            self._restore_live_preview_mode()
            self._update_acq_mode_ui()
            self.cam.set_exposure(float(self.sp_exp.value()))
            self.sp_kinetic_exp.blockSignals(True)
            self.sp_kinetic_exp.setValue(float(self.sp_exp.value()))
            self.sp_kinetic_exp.blockSignals(False)
            if self._is_kinetic_acq():
                self._apply_kinetic_exposure_to_camera()
            self._sync_roi_limits()
            self._apply_roi()
            self._populate_amp_modes()
            if self._pending_amp_mode is not None:
                self._try_select_amp_mode_dict(
                    self._pending_amp_mode, apply_hardware=True
                )
                self._pending_amp_mode = None
                init_rd_note = ""
            else:
                init_rd_note = self._apply_initial_readout_speed_preference()
            self._apply_em_gain_to_camera()
            self._refresh_times()
            self._set_connected(True)
            base = f"已连接: {self.cam.get_device_info()}"
            if init_rd_note:
                base = f"{base} | {init_rd_note}"
            self.statusBar().showMessage(base)
        except Exception as e:
            self.cam = None
            QtWidgets.QMessageBox.critical(self, "连接失败", str(e))

    def _on_disconnect(self) -> None:
        self._stop_video()
        self._stop_snap_worker()
        self._stop_exp_ext_blocking()
        if self.cam is not None:
            try:
                self.cam.close()
            except Exception:
                pass
            self.cam = None
        self._set_connected(False)
        self.cb_amp_mode.blockSignals(True)
        self.cb_amp_mode.clear()
        self.cb_amp_mode.blockSignals(False)
        self.statusBar().showMessage("已断开")
        self.image_view.clear()

    def _sync_roi_limits(self) -> None:
        if self.cam is None:
            return
        w, h = self._detector_size_int()
        mx = max(w, h)
        for sp in (
            self._roi_hstart,
            self._roi_hend,
            self._roi_vstart,
            self._roi_vend,
        ):
            sp.setRange(1, mx)
        self._roi_hend.setValue(min(int(self._roi_hend.value()), mx))
        self._roi_vend.setValue(min(int(self._roi_vend.value()), mx))

    def _detector_size_int(self) -> tuple[int, int]:
        if self.cam is None:
            return 2048, 2048
        try:
            wh = self.cam.get_detector_size()
            if len(wh) < 2:
                return 2048, 2048
            w, h = wh[0], wh[1]
            return _safe_int(w, 2048), _safe_int(h, 2048)
        except Exception:
            return 2048, 2048

    def _roi_tuple(self) -> tuple[int, int, int, int, int, int]:
        return (
            int(self._roi_hstart.value()),
            int(self._roi_hend.value()),
            int(self._roi_vstart.value()),
            int(self._roi_vend.value()),
            int(self._roi_hbin.value()),
            int(self._roi_vbin.value()),
        )

    def _apply_roi(self) -> None:
        if self.cam is None:
            return
        if self._camera_busy_by_exp_ext():
            self.statusBar().showMessage("exp_ext 运行中，请勿改 ROI", 4000)
            return
        try:
            self.cam.setup_image_mode(*self._roi_tuple())
            self._refresh_times()
            self.statusBar().showMessage("ROI 已更新", 2000)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "ROI", str(e))

    def _on_exposure(self, v: float) -> None:
        if self.cam is None or self._camera_busy_by_exp_ext():
            return
        try:
            self.cam.set_exposure(float(v))
            self._refresh_times()
        except Exception as e:
            self.statusBar().showMessage(str(e))

    def _on_em(self, _v: int) -> None:
        self._apply_em_gain_to_camera()

    def _on_shutter(self, mode: str) -> None:
        if self.cam is None or self._camera_busy_by_exp_ext():
            return
        try:
            self.cam.setup_shutter(mode)
        except Exception as e:
            self.statusBar().showMessage(str(e))

    def _on_trigger_src_changed(self, mode: str) -> None:
        if self.cam is None or self._camera_busy_by_exp_ext():
            return
        try:
            self.cam.set_trigger_mode(mode)
        except Exception as e:
            self.statusBar().showMessage(str(e))
            return
        if self.btn_video.isChecked():
            self._stop_video()
        self._schedule_restore_live_preview()
        self._update_acq_mode_ui()

    def _on_acq_mode_changed(self, _mode: str) -> None:
        if self._ui_loading_preset:
            return
        if self._camera_busy_by_exp_ext():
            self._request_stop_exp_ext()
            return
        self._stop_video()
        self._schedule_restore_live_preview()
        self._update_acq_mode_ui()
        if self.cam is not None and self._is_kinetic_acq():
            self._apply_kinetic_exposure_to_camera()

    def _refresh_times(self) -> None:
        if self.cam is None or self._camera_busy_by_exp_ext():
            return
        try:
            ct = self.cam.get_cycle_timings()
            self.lbl_cycle.setText(f"{ct.kinetic_cycle_time:.6f} s")
        except Exception:
            self.lbl_cycle.setText("—")
        try:
            self.lbl_readout.setText(f"{self.cam.get_readout_time():.6f} s")
        except Exception:
            self.lbl_readout.setText("—")
        try:
            clean = self.cam.get_keepclean_time()
            self.lbl_clean.setText(f"{clean:.6f} s")
        except Exception:
            self.lbl_clean.setText("—")

    def _on_snap(self) -> None:
        if self.cam is None or self._camera_busy_by_exp_ext():
            return
        if self._is_kinetic_acq():
            QtWidgets.QMessageBox.information(
                self,
                "采集",
                "当前为 Kinetic 模式，请用 exp_ext；单帧请先将「采集」设为 single。",
            )
            return
        if self._is_ext_trigger():
            self._schedule_restore_live_preview()
            self._start_snap_async(for_video=False)
            self.statusBar().showMessage("等待外部触发…", 3000)
            return
        try:
            self._restore_live_preview_mode()
            img = np.asarray(self.cam.snap())
            self._show_image(img, update_times=True)
            self.statusBar().showMessage(f"采集 OK shape={self._last_image.shape}")
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "采集", str(e))

    def _on_save(self) -> None:
        if self._last_image is None:
            QtWidgets.QMessageBox.information(self, "保存", "尚无图像")
            return
        path, _filt = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "保存",
            str(Path.home() / "ccd_snap.npy"),
            "NumPy (*.npy);;PNG (*.png);;所有 (*.*)",
        )
        if not path:
            return
        p = Path(path)
        try:
            if p.suffix.lower() == ".npy":
                np.save(p, self._last_image)
            else:
                try:
                    import matplotlib.pyplot as plt

                    plt.imsave(p, self._last_image, cmap="gray")
                except ImportError:
                    np.save(p.with_suffix(".npy"), self._last_image)
                    p = p.with_suffix(".npy")
            self.statusBar().showMessage(f"已保存 {p}")
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "保存", str(e))

    @staticmethod
    def _combo_set_text(cb: QtWidgets.QComboBox, text: str, fallback_index: int = 0) -> None:
        idx = cb.findText(str(text))
        if idx >= 0:
            cb.setCurrentIndex(idx)
        else:
            cb.setCurrentIndex(min(fallback_index, cb.count() - 1))

    def _amp_dict_from_combo_selection(self) -> dict | None:
        i = self.cb_amp_mode.currentIndex()
        if i < 0:
            return None
        m = self.cb_amp_mode.itemData(i)
        if m is None:
            return None
        return _amp_mode_indices(m)

    def _collect_preset_dict(self) -> dict:
        amp = self._amp_dict_from_combo_selection()
        if amp:
            if any(amp.get(k) is None for k in ("channel", "oamp", "hsspeed", "preamp")):
                amp = None
            else:
                amp = {k: int(amp[k]) for k in ("channel", "oamp", "hsspeed", "preamp")}
        return {
            "version": PRESET_SCHEMA_VERSION,
            "connection": {
                "dll_dir": self.ed_dll.text().strip(),
                "camera_idx": int(self.sp_idx.value()),
                "temperature_c": float(self.sp_temp.value()),
                "fan": self.cb_fan.currentText(),
            },
            "roi": {
                "hstart": int(self._roi_hstart.value()),
                "hend": int(self._roi_hend.value()),
                "vstart": int(self._roi_vstart.value()),
                "vend": int(self._roi_vend.value()),
                "hbin": int(self._roi_hbin.value()),
                "vbin": int(self._roi_vbin.value()),
            },
            "acquisition": {
                "exposure_s": float(self.sp_exp.value()),
                "kinetic_exposure_s": float(self.sp_kinetic_exp.value()),
                "amp_mode": amp,
                "em_gain": int(self.sp_em.value()),
                "em_advanced": bool(self.cb_em_advanced.isChecked()),
                "shutter": self.cb_shutter.currentText(),
                "trigger_src": self._trigger_hw_mode(),
                "acq_mode": self.cb_acq_mode.currentText(),
                "trigger": self._trigger_hw_mode(),
            },
            "video": {"interval_ms": int(self.sp_video_ms.value())},
            "display": {
                "auto_levels": bool(self.cb_auto_levels.isChecked()),
                "level_black": float(self.sp_level_black.value()),
                "level_white": float(self.sp_level_white.value()),
                "gamma": float(self.sp_gamma.value()),
            },
        }

    def _try_select_amp_mode_dict(
        self, kw: dict | None, *, apply_hardware: bool = False
    ) -> bool:
        if not kw or self.cb_amp_mode.count() == 0:
            return False
        want_list = [_optional_int(kw.get(k)) for k in ("channel", "oamp", "hsspeed", "preamp")]
        if any(x is None for x in want_list):
            return False
        want = tuple(want_list)
        self.cb_amp_mode.blockSignals(True)
        found = False
        for i in range(self.cb_amp_mode.count()):
            m = self.cb_amp_mode.itemData(i)
            if m is None:
                continue
            t = _mode_four_tuple(m)
            if t is None or len(t) < 4:
                continue
            tnorm = tuple(_optional_int(t[j]) for j in range(4))
            if any(x is None for x in tnorm):
                continue
            if tnorm == want:
                self.cb_amp_mode.setCurrentIndex(i)
                found = True
                break
        self.cb_amp_mode.blockSignals(False)
        if found and apply_hardware and self.cam is not None:
            try:
                self.cam.set_amp_mode(
                    channel=want[0],
                    oamp=want[1],
                    hsspeed=want[2],
                    preamp=want[3],
                )
                self._sync_em_spin_from_camera()
            except Exception as e:
                self.statusBar().showMessage(f"放大器档位: {e}")
        return found

    def _push_preset_to_camera(self) -> None:
        if self.cam is None or self._camera_busy_by_exp_ext():
            return
        errs: list[str] = []
        try:
            self.cam.setup_shutter(str(self.cb_shutter.currentText()))
        except Exception as e:
            errs.append(f"快门: {e}")
        try:
            self.cam.set_trigger_mode(str(self._trigger_hw_mode()))
        except Exception as e:
            errs.append(f"触发: {e}")
        try:
            self.cam.set_exposure(float(self.sp_exp.value()))
        except Exception as e:
            errs.append(f"预览曝光: {e}")
        if self._is_kinetic_acq():
            try:
                self.cam.set_exposure(self._kinetic_exposure_s())
            except Exception as e:
                errs.append(f"Kinetic 曝光: {e}")
        try:
            self._sync_roi_limits()
            self._apply_roi()
        except Exception as e:
            errs.append(f"ROI: {e}")
        try:
            kw = self._amp_dict_from_combo_selection()
            if kw and all(kw.get(k) is not None for k in ("channel", "oamp", "hsspeed", "preamp")):
                self.cam.set_amp_mode(
                    channel=int(kw["channel"]),
                    oamp=int(kw["oamp"]),
                    hsspeed=int(kw["hsspeed"]),
                    preamp=int(kw["preamp"]),
                )
                self._sync_em_spin_from_camera()
        except Exception as e:
            errs.append(f"放大器: {e}")
        try:
            self._apply_em_gain_to_camera()
        except Exception as e:
            errs.append(f"EM gain: {e}")
        try:
            self._refresh_times()
        except Exception:
            pass
        if errs:
            QtWidgets.QMessageBox.warning(
                self,
                "预设",
                "写入相机时部分步骤失败（其余已尽量应用）：\n" + "\n".join(errs),
            )

    def _apply_preset_from_dict(self, d: dict, *, push_camera: bool) -> None:
        self._pending_amp_mode = None
        conn = d.get("connection", {})
        roi = d.get("roi", {})
        acq = d.get("acquisition", {})
        vid = d.get("video", {})
        disp = d.get("display", {})

        self.ed_dll.setText(str(conn.get("dll_dir", "")))
        self.sp_idx.setValue(_safe_int(conn.get("camera_idx"), self.sp_idx.value()))
        self.sp_temp.setValue(_safe_float(conn.get("temperature_c"), float(self.sp_temp.value())))
        self._combo_set_text(self.cb_fan, str(conn.get("fan", "full")))

        for sp in (
            self._roi_hstart,
            self._roi_hend,
            self._roi_vstart,
            self._roi_vend,
            self._roi_hbin,
            self._roi_vbin,
        ):
            sp.blockSignals(True)
        self._roi_hstart.setValue(
            _safe_int(roi.get("hstart"), self._roi_hstart.value())
        )
        self._roi_hend.setValue(_safe_int(roi.get("hend"), self._roi_hend.value()))
        self._roi_vstart.setValue(
            _safe_int(roi.get("vstart"), self._roi_vstart.value())
        )
        self._roi_vend.setValue(_safe_int(roi.get("vend"), self._roi_vend.value()))
        self._roi_hbin.setValue(_safe_int(roi.get("hbin"), self._roi_hbin.value()))
        self._roi_vbin.setValue(_safe_int(roi.get("vbin"), self._roi_vbin.value()))
        for sp in (
            self._roi_hstart,
            self._roi_hend,
            self._roi_vstart,
            self._roi_vend,
            self._roi_hbin,
            self._roi_vbin,
        ):
            sp.blockSignals(False)

        self.sp_exp.blockSignals(True)
        self.sp_exp.setValue(
            _safe_float(acq.get("exposure_s"), float(self.sp_exp.value()))
        )
        self.sp_exp.blockSignals(False)

        self.sp_kinetic_exp.blockSignals(True)
        self.sp_kinetic_exp.setValue(
            _safe_float(
                acq.get("kinetic_exposure_s"),
                _safe_float(acq.get("exposure_s"), float(self.sp_kinetic_exp.value())),
            )
        )
        self.sp_kinetic_exp.blockSignals(False)

        self.sp_em.blockSignals(True)
        self.sp_em.setValue(_safe_int(acq.get("em_gain"), self.sp_em.value()))
        self.sp_em.blockSignals(False)

        self.cb_em_advanced.blockSignals(True)
        self.cb_em_advanced.setChecked(bool(acq.get("em_advanced", False)))
        self.cb_em_advanced.blockSignals(False)

        self._combo_set_text(self.cb_shutter, str(acq.get("shutter", "open")))
        trig_src = str(acq.get("trigger_src", acq.get("trigger", "int")))
        acq_mode = str(acq.get("acq_mode", "single"))
        if trig_src not in ("int", "ext"):
            trig_src = "int"
        if acq_mode not in ("single", "kinetic"):
            acq_mode = "single"
        self._combo_set_text(self.cb_trigger_src, trig_src)
        self._combo_set_text(self.cb_acq_mode, acq_mode)

        self.sp_video_ms.setValue(
            _safe_int(vid.get("interval_ms"), self.sp_video_ms.value())
        )

        self.sp_level_black.blockSignals(True)
        self.sp_level_white.blockSignals(True)
        self.sp_gamma.blockSignals(True)
        self.sp_level_black.setValue(
            _safe_float(disp.get("level_black"), float(self.sp_level_black.value()))
        )
        self.sp_level_white.setValue(
            _safe_float(disp.get("level_white"), float(self.sp_level_white.value()))
        )
        self.sp_gamma.setValue(_safe_float(disp.get("gamma"), float(self.sp_gamma.value())))
        self.sp_level_black.blockSignals(False)
        self.sp_level_white.blockSignals(False)
        self.sp_gamma.blockSignals(False)

        self.cb_auto_levels.blockSignals(True)
        self.cb_auto_levels.setChecked(bool(disp.get("auto_levels", True)))
        self.cb_auto_levels.blockSignals(False)
        auto = self.cb_auto_levels.isChecked()
        self.sp_level_black.setEnabled(not auto)
        self.sp_level_white.setEnabled(not auto)
        self.sp_gamma.setEnabled(not auto)

        amp = acq.get("amp_mode")
        if isinstance(amp, dict):
            amp_n = {
                k: _optional_int(amp.get(k))
                for k in ("channel", "oamp", "hsspeed", "preamp")
            }
            if any(amp_n[k] is None for k in amp_n):
                amp = None
            else:
                amp = amp_n
        else:
            amp = None
        if amp is not None:
            self._pending_amp_mode = amp if self.cam is None else None
            if self.cam is not None and self.cb_amp_mode.count() > 0:
                self._try_select_amp_mode_dict(amp, apply_hardware=False)
        else:
            self._pending_amp_mode = None

        self._refresh_display_from_buffer()

        if push_camera and self.cam is not None:
            self._push_preset_to_camera()

    def _on_preset_save(self) -> None:
        CCD_PRESET_DIR.mkdir(parents=True, exist_ok=True)
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "保存预设",
            str(CCD_PRESET_DIR / "my_preset.json"),
            "JSON (*.json)",
        )
        if not path:
            return
        p = Path(path)
        if p.suffix.lower() != ".json":
            p = p.with_suffix(".json")
        try:
            data = _sanitize_for_json(self._collect_preset_dict())
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            self.statusBar().showMessage(f"已保存预设 {p}")
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "预设", str(e))

    def _on_preset_load(self) -> None:
        CCD_PRESET_DIR.mkdir(parents=True, exist_ok=True)
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "加载预设",
            str(CCD_PRESET_DIR),
            "JSON (*.json)",
        )
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "预设", f"无法读取 JSON:\n{e}")
            return
        ver = d.get("version", 0)
        if ver != PRESET_SCHEMA_VERSION:
            r = QtWidgets.QMessageBox.question(
                self,
                "预设",
                f"文件 version={ver}，当前程序为 {PRESET_SCHEMA_VERSION}，仍尝试加载？",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            )
            if r != QtWidgets.QMessageBox.Yes:
                return
        try:
            self._ui_loading_preset = True
            self._apply_preset_from_dict(d, push_camera=self.cam is not None)
            self.statusBar().showMessage(f"已加载预设 {path}")
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "预设", str(e))
        finally:
            self._ui_loading_preset = False
            self._update_acq_mode_ui()

    def closeEvent(self, event) -> None:
        self._stop_video()
        self._stop_snap_worker()
        self._stop_exp_ext_blocking()
        super().closeEvent(event)


def main() -> int:
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    import pyqtgraph as pg

    pg.setConfigOptions(imageAxisOrder="row-major")
    w = MainWindow(pg)
    w.show()
    rc = app.exec_()
    w._stop_video()
    w._stop_snap_worker()
    w._stop_exp_ext_blocking()
    if w.cam is not None:
        try:
            w.cam.close()
        except Exception:
            pass
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
