"""Andor SDK2 相机示例（pylablib）。详见 readme / https://pylablib.readthedocs.io/en/stable/devices/Andor.html"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
from pylablib.devices import Andor


def _configure_dll_path(custom: Optional[str]) -> None:
    dll_dir = (custom or os.environ.get("ANDOR_SDK2_DLL_DIR", "")).strip()
    if not dll_dir:
        return
    path = Path(dll_dir)
    if not path.is_dir():
        raise FileNotFoundError(f"Andor SDK2 DLL 目录不存在: {path}")
    import pylablib as pll

    pll.par["devices/dlls/andor_sdk2"] = str(path.resolve())


def list_cameras() -> int:
    n = Andor.get_cameras_number_SDK2()
    print(f"检测到 Andor SDK2 相机数量: {n}")
    return n


def run_demo(
    idx: int,
    exposure_s: float,
    out_path: Optional[Path],
    temperature: Optional[float],
    fan_mode: str,
    skip_snap: bool,
) -> None:
    if Andor.get_cameras_number_SDK2() <= idx:
        raise RuntimeError(f"相机索引 {idx} 不可用")

    opts = dict(idx=idx, fan_mode=fan_mode)
    if temperature is not None:
        opts["temperature"] = temperature

    cam = Andor.AndorSDK2Camera(**opts)
    try:
        print("设备信息:", cam.get_device_info())
        cam.setup_shutter("open")
        cam.set_exposure(exposure_s)
        print(f"曝光 {exposure_s}s，快门 {cam.get_shutter()}")

        if skip_snap:
            print("已跳过采集")
            return

        img = cam.snap()
        print(f"采集完成 shape={img.shape} dtype={img.dtype}")

        if out_path is None:
            return
        out_path = Path(out_path)
        if out_path.suffix.lower() == ".npy":
            np.save(out_path, img)
        else:
            try:
                import matplotlib.pyplot as plt

                plt.imsave(out_path, img, cmap="gray")
            except ImportError:
                out_path = out_path.with_suffix(".npy")
                np.save(out_path, img)
                print(f"未安装 matplotlib，已保存为 {out_path}")
        print(f"已保存 {out_path.resolve()}")
    finally:
        cam.close()
        print("相机已关闭")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Andor SDK2（pylablib）")
    p.add_argument("--dll", help="SDK2 DLL 目录；亦可设 ANDOR_SDK2_DLL_DIR")
    p.add_argument("--idx", type=int, default=0, help="相机索引")
    p.add_argument("--exposure", type=float, default=0.05, help="曝光（秒）")
    p.add_argument("--out", default="ccd_snap.npy", help="输出路径（.npy / 图像扩展名）")
    p.add_argument("--temperature", type=float, default=None, help="制冷目标温度 °C")
    p.add_argument("--fan", default="full", choices=("full", "low", "off"))
    p.add_argument("--list-only", action="store_true")
    p.add_argument("--skip-snap", action="store_true")

    args = p.parse_args(argv)

    try:
        _configure_dll_path(args.dll)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 1

    list_cameras()
    if args.list_only:
        return 0

    try:
        run_demo(
            idx=args.idx,
            exposure_s=args.exposure,
            out_path=None if args.skip_snap else Path(args.out),
            temperature=args.temperature,
            fan_mode=args.fan,
            skip_snap=args.skip_snap,
        )
    except Exception as e:
        print(f"错误: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
