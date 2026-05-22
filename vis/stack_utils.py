"""Load CCD stacks and render grayscale PNGs."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


DEFAULT_RAW_DATA_ROOT = Path(r"D:\yangyuanming\ccd_new\raw_data")
DEFAULT_CONFIG_DIR = Path(r"D:\yangyuanming\ccd_new\config")


@dataclass
class DisplaySettings:
    auto_levels: bool = True
    level_black: float = 0.0
    level_white: float = 4096.0
    gamma: float = 1.0
    config_name: str = ""

    def to_dict(self) -> dict:
        return {
            "auto_levels": self.auto_levels,
            "level_black": self.level_black,
            "level_white": self.level_white,
            "gamma": self.gamma,
            "config_name": self.config_name,
        }


@dataclass
class StackBundle:
    data_dir: Path
    stack: np.ndarray
    meta: dict
    stats: dict


def list_configs(config_dir: Path) -> list[dict]:
    if not config_dir.is_dir():
        return []
    items: list[dict] = []
    for path in sorted(config_dir.glob("*.json"), key=lambda p: p.name.lower()):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        disp = data.get("display") if isinstance(data.get("display"), dict) else {}
        items.append(
            {
                "name": path.name,
                "path": str(path.resolve()),
                "display": {
                    "auto_levels": bool(disp.get("auto_levels", True)),
                    "level_black": float(disp.get("level_black", 0.0)),
                    "level_white": float(disp.get("level_white", 4096.0)),
                    "gamma": float(disp.get("gamma", 1.0)),
                },
            }
        )
    return items


def resolve_config_path(config_dir: Path, name: str) -> Path:
    if not name or name in (".", "..") or "/" in name or "\\" in name:
        raise ValueError("invalid config name")
    path = (config_dir / name).resolve()
    config_dir = config_dir.resolve()
    if path.parent != config_dir or path.suffix.lower() != ".json":
        raise ValueError("invalid config path")
    if not path.is_file():
        raise FileNotFoundError(f"config not found: {name}")
    return path


def load_config_display(config_dir: Path, name: str) -> DisplaySettings:
    path = resolve_config_path(config_dir, name)
    data = json.loads(path.read_text(encoding="utf-8"))
    disp = data.get("display") if isinstance(data.get("display"), dict) else {}
    lo = float(disp.get("level_black", 0.0))
    hi = float(disp.get("level_white", 4096.0))
    if hi <= lo:
        hi = lo + 1.0
    return DisplaySettings(
        auto_levels=bool(disp.get("auto_levels", True)),
        level_black=lo,
        level_white=hi,
        gamma=float(disp.get("gamma", 1.0)),
        config_name=path.name,
    )


def resolve_render_levels(arr: np.ndarray, display: DisplaySettings) -> tuple[float, float, float]:
    if display.auto_levels:
        lo = float(np.min(arr))
        hi = float(np.max(arr))
        if hi <= lo:
            hi = lo + 1.0
        return lo, hi, 1.0
    lo = display.level_black
    hi = display.level_white
    if hi <= lo:
        hi = lo + 1.0
    return lo, hi, display.gamma


def list_datasets(raw_root: Path) -> list[dict]:
    if not raw_root.is_dir():
        return []
    items: list[dict] = []
    for child in raw_root.iterdir():
        if not child.is_dir():
            continue
        stack_path = child / "exp_ext_stack.npy"
        if not stack_path.is_file():
            continue
        meta_path = child / "exp_ext_meta.json"
        meta: dict = {}
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                meta = {}
        items.append(
            {
                "name": child.name,
                "path": str(child.resolve()),
                "nshots": int(meta.get("nshots") or meta.get("requested_nshots") or 0),
                "shape": meta.get("shape"),
                "saved_at": meta.get("saved_at"),
                "mtime": stack_path.stat().st_mtime,
            }
        )
    items.sort(key=lambda x: x["mtime"], reverse=True)
    return items


def resolve_dataset_dir(raw_root: Path, name: str) -> Path:
    if not name or name in (".", "..") or "/" in name or "\\" in name:
        raise ValueError("invalid dataset name")
    data_dir = (raw_root / name).resolve()
    raw_root = raw_root.resolve()
    if data_dir.parent != raw_root:
        raise ValueError("dataset outside raw_data root")
    return data_dir


def load_stack(data_dir: Path) -> tuple[np.ndarray, dict]:
    stack_path = data_dir / "exp_ext_stack.npy"
    if not stack_path.is_file():
        raise FileNotFoundError(f"Missing stack file: {stack_path}")
    meta: dict = {}
    meta_path = data_dir / "exp_ext_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    stack = np.load(stack_path)
    if stack.ndim != 3:
        raise ValueError(f"Expected 3D stack (nshots, H, W), got shape={stack.shape}")
    return stack, meta


def compute_stats(stack: np.ndarray) -> dict:
    stack_f = stack.astype(np.float64)
    return {
        "per_shot_mean": stack_f.mean(axis=(1, 2)).tolist(),
        "per_shot_sum": stack_f.sum(axis=(1, 2)).tolist(),
        "per_shot_max": stack_f.max(axis=(1, 2)).tolist(),
        "global_min": float(stack_f.min()),
        "global_max": float(stack_f.max()),
        "global_mean": float(stack_f.mean()),
    }


def load_bundle(data_dir: Path) -> StackBundle:
    stack, meta = load_stack(data_dir)
    return StackBundle(data_dir=data_dir, stack=stack, meta=meta, stats=compute_stats(stack))


def bundle_info(bundle: StackBundle, display: DisplaySettings) -> dict:
    lo, hi, gamma = resolve_render_levels(bundle.stack, display)
    return {
        "name": bundle.data_dir.name,
        "data_dir": str(bundle.data_dir),
        "meta": bundle.meta,
        "nshots": int(bundle.stack.shape[0]),
        "shape": list(bundle.stack.shape),
        "per_shot_shape": list(bundle.stack.shape[1:]),
        "stats": bundle.stats,
        "display": display.to_dict(),
        "render_levels": {
            "level_black": lo,
            "level_white": hi,
            "gamma": gamma,
            "auto_levels": display.auto_levels,
        },
    }


def array_to_png(arr: np.ndarray, *, lo: float, hi: float, gamma: float = 1.0) -> bytes:
    arr_f = arr.astype(np.float64)
    denom = hi - lo
    if denom <= 1e-12:
        denom = 1e-12
    norm = np.clip((arr_f - lo) / denom, 0.0, 1.0)
    if abs(gamma - 1.0) > 1e-9:
        norm = np.power(norm, 1.0 / gamma)
    gray = (norm * 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(gray, mode="L").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def shot_png(bundle: StackBundle, index: int, display: DisplaySettings) -> bytes:
    if index < 0 or index >= bundle.stack.shape[0]:
        raise IndexError("shot index out of range")
    arr = bundle.stack[index]
    lo, hi, gamma = resolve_render_levels(arr, display)
    return array_to_png(arr, lo=lo, hi=hi, gamma=gamma)


def summary_png(bundle: StackBundle, kind: str, display: DisplaySettings) -> bytes:
    stack_f = bundle.stack.astype(np.float64)
    if kind == "mean":
        arr = stack_f.mean(axis=0)
        lo, hi, gamma = resolve_render_levels(arr, display)
    elif kind == "std":
        arr = stack_f.std(axis=0)
        lo, hi, gamma = float(arr.min()), float(arr.max()), 1.0
        if hi <= lo:
            hi = lo + 1.0
    else:
        raise ValueError(f"unknown summary kind: {kind}")
    return array_to_png(arr, lo=lo, hi=hi, gamma=gamma)
