#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
本地人声 / 伴奏分离工具（离线，模型内置）

封装 UVR MDX-Net 的 ONNX 模型，用 onnxruntime 在本机 CPU 上推理，
把一首歌拆成「人声 vocals」和「伴奏 instrumental」两条音轨。

用法示例：
    python3 separate.py song.mp3
    python3 separate.py song.mp3 --out ./output
    python3 separate.py ./album_dir --model instrumental --format mp3
    python3 separate.py --check          # 自检：依赖 / 模型 / ffmpeg
"""

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# 路径与常量
# ---------------------------------------------------------------------------
SKILL_DIR = Path(__file__).resolve().parent.parent          # vocal-remover/
MODELS_DIR = SKILL_DIR / "models"

# 内置模型（preset 名 -> 模型文件名）
PRESETS = {
    "vocals": "Kim_Vocal_2.onnx",                  # 人声优先，默认
    "instrumental": "UVR-MDX-NET-Inst_HQ_4.onnx",  # 伴奏优先
}
DEFAULT_MODEL = "vocals"

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus",
              ".wma", ".aiff", ".aif", ".mp4", ".mkv", ".mov"}
OUTPUT_FORMATS = {"wav": "WAV", "flac": "FLAC", "mp3": "MP3"}

# ---------------------------------------------------------------------------
# 依赖检查
# ---------------------------------------------------------------------------


def _missing_deps():
    missing = []
    for mod, pkg in (("audio_separator", "audio-separator"), ("soundfile", "soundfile"),
                     ("audioread", "audioread")):
        try:
            __import__(mod)
        except Exception:
            missing.append(pkg)
    return missing


def install_deps():
    """安装运行依赖（需要联网，仅首次需要）。"""
    pkgs = ["audio-separator[cpu]", "audioread", "soundfile"]
    print(f"[setup] 正在安装依赖：{' '.join(pkgs)}", file=sys.stderr)
    cmd = [sys.executable, "-m", "pip", "install", "--upgrade"] + pkgs
    return subprocess.run(cmd).returncode == 0


def check_ffmpeg():
    return shutil.which("ffmpeg") is not None


def available_mem_mb():
    """当前可用内存（MB），读不到就返回 None。"""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except Exception:
        pass
    try:                                  # macOS / 其他系统
        out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True,
                             text=True, timeout=5).stdout.strip()
        if out.isdigit():
            return int(out) // 1024 // 1024 // 2      # 粗估一半可用
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# 输入收集
# ---------------------------------------------------------------------------


def collect_inputs(raw_paths):
    """把命令行里的文件 / 目录展开成音频文件列表。"""
    files = []
    for raw in raw_paths:
        p = Path(raw).expanduser()
        if not p.exists():
            raise SystemExit(f"[error] 路径不存在：{p}")
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and f.suffix.lower() in AUDIO_EXTS:
                    files.append(f)
        elif p.suffix.lower() in AUDIO_EXTS:
            files.append(p)
        else:
            print(f"[warn] 跳过非音频文件：{p}", file=sys.stderr)
    seen, uniq = set(), []
    for f in files:
        key = f.resolve()
        if key not in seen:
            seen.add(key)
            uniq.append(f)
    return uniq


# ---------------------------------------------------------------------------
# 音频统计
# ---------------------------------------------------------------------------


def audio_stats(path):
    """读取一条音轨的时长 / 峰值 / RMS（失败时对应字段为 None）。"""
    info = {"duration": None, "peak_dbfs": None, "rms_dbfs": None}
    try:
        import numpy as np
        import soundfile as sf

        if Path(path).suffix.lower() != ".mp3":
            data, sr = sf.read(str(path), always_2d=True)
            if data.size == 0:
                return info
            info["duration"] = round(data.shape[0] / sr, 3)
            peak = float(np.max(np.abs(data)))
            rms = float(np.sqrt(np.mean(data ** 2)))
            info["peak_dbfs"] = round(20 * np.log10(peak + 1e-12), 2)
            info["rms_dbfs"] = round(20 * np.log10(rms + 1e-12), 2)
            return info
    except Exception:
        pass
    # mp3 或无 soundfile 时的退路：ffprobe / ffmpeg volumedetect
    if check_ffmpeg():
        try:
            out = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=nw=1:nk=1", str(path)],
                capture_output=True, text=True, timeout=60).stdout.strip()
            if out:
                info["duration"] = round(float(out), 3)
        except Exception:
            pass
        try:
            out = subprocess.run(
                ["ffmpeg", "-hide_banner", "-i", str(path), "-af", "volumedetect",
                 "-f", "null", "-"],
                capture_output=True, text=True, timeout=600).stderr
            for line in out.splitlines():
                if "max_volume:" in line:
                    info["peak_dbfs"] = float(line.split("max_volume:")[1].split()[0])
                if "mean_volume:" in line:
                    info["rms_dbfs"] = float(line.split("mean_volume:")[1].split()[0])
        except Exception:
            pass
    return info


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def resolve_model(name):
    """把 preset / 文件名解析成 models 目录里的真实文件。"""
    key = (name or DEFAULT_MODEL).strip()
    filename = PRESETS.get(key.lower(), key)
    path = MODELS_DIR / filename
    if not path.exists():
        available = sorted(p.name for p in MODELS_DIR.glob("*"))
        raise SystemExit(
            f"[error] 模型不存在：{path}\n"
            f"        内置模型目录 {MODELS_DIR} 里有：{available}\n"
            f"        可用 preset：{list(PRESETS)}")
    return filename


def main():
    ap = argparse.ArgumentParser(
        description="本地人声/伴奏分离（UVR MDX-Net ONNX，离线运行）")
    ap.add_argument("inputs", nargs="*", help="音频文件或目录，可多个")
    ap.add_argument("-o", "--out", help="输出目录（默认与输入同目录）")
    ap.add_argument("-m", "--model", default=DEFAULT_MODEL,
                    help="模型：vocals（人声优先，默认）/ instrumental（伴奏优先）/ 具体 .onnx 文件名")
    ap.add_argument("-f", "--format", default="wav",
                    choices=sorted(OUTPUT_FORMATS), help="输出格式，默认 wav")
    ap.add_argument("--bitrate", default="320k", help="mp3 码率，默认 320k")
    ap.add_argument("--stems", default="both",
                    choices=["both", "vocals", "instrumental"],
                    help="只导出其中一条（默认两条都出）")
    ap.add_argument("--fast", action="store_true",
                    help="快速模式：降低分块重叠，速度更快、边缘略差")
    ap.add_argument("--segment-size", type=int, default=None,
                    help="MDX 分块长度（样本帧数），默认按可用内存自动选 256/128；内存吃紧时手动给 128")
    ap.add_argument("--chunk", type=float, default=0,
                    help="长音频按 N 秒切片处理（0=不分片），内存吃紧时设 120")
    ap.add_argument("--overwrite", action="store_true",
                    help="允许覆盖已存在的同名输出（默认跳过已存在的）")
    ap.add_argument("--dry-run", action="store_true", help="只打印计划，不执行")
    ap.add_argument("--json", action="store_true", help="以 JSON 输出结果")
    ap.add_argument("--check", action="store_true", help="自检环境与模型")
    ap.add_argument("--install-deps", action="store_true", help="安装缺失的运行依赖")
    ap.add_argument("-v", "--verbose", action="store_true", help="打印详细日志")
    args = ap.parse_args()

    # ---- 自检 ----
    if args.check:
        print(f"技能目录 : {SKILL_DIR}")
        print(f"模型目录 : {MODELS_DIR}")
        print(f"内置模型 : {sorted(p.name for p in MODELS_DIR.glob('*.onnx'))}")
        for k, v in PRESETS.items():
            ok = (MODELS_DIR / v).exists()
            print(f"  preset {k:14s} -> {v} {'OK' if ok else '缺失'}")
        missing = _missing_deps()
        print(f"Python 依赖: {'全部就绪' if not missing else '缺失 ' + ', '.join(missing)}")
        print(f"ffmpeg    : {'OK' if check_ffmpeg() else '缺失（读写 mp3/m4a 需要）'}")
        try:
            import onnxruntime
            print(f"onnxruntime: {onnxruntime.__version__}，可用 provider: "
                  f"{onnxruntime.get_available_providers()}")
        except Exception as e:
            print(f"onnxruntime: 不可用（{e}）")
        return 0 if not missing else 1

    # ---- 依赖 ----
    missing = _missing_deps()
    if missing:
        if args.install_deps:
            if not install_deps():
                raise SystemExit("[error] 依赖安装失败，请手动执行："
                                 f"{sys.executable} -m pip install 'audio-separator[cpu]' audioread soundfile")
            missing = _missing_deps()
        if missing:
            raise SystemExit(
                f"[error] 缺少依赖：{', '.join(missing)}\n"
                f"        请执行：{sys.executable} -m pip install 'audio-separator[cpu]' audioread soundfile\n"
                f"        或者加参数 --install-deps 让脚本自己装")

    if not args.inputs:
        ap.error("请至少给一个音频文件或目录（或用 --check 自检）")

    files = collect_inputs(args.inputs)
    if not files:
        raise SystemExit("[error] 没有找到可处理的音频文件")

    if args.format == "mp3" and not check_ffmpeg():
        raise SystemExit("[error] 输出 mp3 需要系统安装 ffmpeg")

    model_filename = resolve_model(args.model)

    outdir = Path(args.out).expanduser() if args.out else None
    if outdir:
        outdir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        plan = []
        for f in files:
            target = outdir if outdir else f.parent
            plan.append({
                "input": str(f),
                "model": model_filename,
                "outputs": [str(target / f"{f.stem}_{s}.{args.format}")
                            for s in (("vocals", "instrumental") if args.stems == "both"
                                      else (args.stems,))],
            })
        print(json.dumps({"dry_run": True, "model": model_filename, "files": plan},
                         ensure_ascii=False, indent=2))
        return 0

    # ---- 加载分离引擎（模型只加载一次，批量复用）----
    from audio_separator.separator import Separator

    log_level = logging.INFO if args.verbose else logging.ERROR
    segment_size = args.segment_size
    if segment_size is None:
        mem = available_mem_mb()
        # 256 分块推理峰值约 3.4GB，128 约 1.4GB；按可用内存自动降级避免 OOM
        segment_size = 128 if (mem is not None and mem < 4600) else 256
        if mem is not None:
            print(f"[info] 可用内存 {mem}MB -> 分块 {segment_size}", file=sys.stderr)

    mdx_params = {"hop_length": 1024, "segment_size": segment_size, "overlap": 0.25,
                  "batch_size": 1, "enable_denoise": False}
    if args.fast:
        mdx_params["overlap"] = 0.1

    engine = Separator(
        log_level=log_level,
        model_file_dir=str(MODELS_DIR),
        output_dir=str(outdir) if outdir else None,
        output_format=OUTPUT_FORMATS[args.format],
        output_bitrate=args.bitrate if args.format == "mp3" else None,
        chunk_duration=(args.chunk if args.chunk and args.chunk > 0 else None),
        mdx_params=mdx_params,
    )
    engine.load_model(model_filename)

    results, failures = [], []
    total = len(files)
    for idx, src in enumerate(files, 1):
        started = time.time()
        base = src.stem
        target_dir = outdir if outdir else src.parent
        target_dir.mkdir(parents=True, exist_ok=True)

        stems = [s for s in ("Vocals", "Instrumental")
                 if args.stems == "both"
                 or (args.stems == "vocals" and s == "Vocals")
                 or (args.stems == "instrumental" and s == "Instrumental")]
        wanted = {s: target_dir / f"{base}_{s.lower()}.{args.format}" for s in stems}

        if not args.overwrite and all(p.exists() for p in wanted.values()):
            print(f"[{idx}/{total}] 跳过（输出已存在）：{base}", file=sys.stderr)
            results.append({"input": str(src), "skipped": True,
                            "outputs": {k: str(v) for k, v in wanted.items()}})
            continue

        print(f"[{idx}/{total}] 正在分离：{src.name}（模型 {model_filename}）", file=sys.stderr)
        # 两个 stem 都先给规范名：模型本来就会同时算出两条，缺名字的那条会用默认命名落到磁盘
        all_names = {"Vocals": f"{base}_vocals", "Instrumental": f"{base}_instrumental"}
        try:
            produced = engine.separate(str(src), custom_output_names=all_names)
        except Exception as e:                      # 单文件失败不影响整批
            failures.append({"input": str(src), "error": f"{type(e).__name__}: {e}"})
            print(f"    [失败] {e}", file=sys.stderr)
            continue

        # audio-separator 可能返回相对路径，统一成绝对路径
        produced_abs = []
        for p in produced:
            pp = Path(p)
            if not pp.is_absolute():
                pp = (target_dir / pp.name).resolve()
            if not pp.exists():
                alt = target_dir / Path(p).name
                pp = alt if alt.exists() else pp
            produced_abs.append(pp)

        # 兜底重命名：确保文件名严格是 xxx_vocals / xxx_instrumental
        all_wanted = {s: target_dir / f"{base}_{s.lower()}.{args.format}"
                      for s in ("Vocals", "Instrumental")}
        for pp in produced_abs:
            low = pp.name.lower()
            for s, want in all_wanted.items():
                if s.lower() in low and pp.name != want.name and pp.exists():
                    if want.exists() and want != pp:
                        want.unlink()
                    pp.rename(want)

        # 只要其中一条时，把多算出来的那条删掉，避免输出目录里留垃圾
        for s, p in all_wanted.items():
            if s not in stems and p.exists():
                p.unlink()

        outputs = {s: (str(wanted[s]) if wanted[s].exists() else None) for s in stems}
        if not any(outputs.values()):
            failures.append({"input": str(src), "error": "分离完成但未找到输出文件"})
            continue

        elapsed = time.time() - started
        stats = {s: audio_stats(p) for s, p in outputs.items() if p}
        dur = next((v["duration"] for v in stats.values() if v.get("duration")), None)
        results.append({
            "input": str(src),
            "model": model_filename,
            "elapsed_sec": round(elapsed, 1),
            "speed": (round(dur / elapsed, 2) if dur and elapsed else None),
            "outputs": outputs,
            "stats": stats,
        })
        print(f"    done {elapsed:.1f}s -> {', '.join(p for p in outputs.values() if p)}",
              file=sys.stderr)

    summary = {
        "ok": len(failures) == 0,
        "model": model_filename,
        "count": len(results),
        "failed": failures,
        "results": results,
    }
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        done = sum(1 for r in results if not r.get("skipped"))
        print(f"\n完成 {done}/{total} 个文件，模型 {model_filename}")
        for r in results:
            if r.get("skipped"):
                print(f"  跳过（已存在）{Path(r['input']).name}")
                continue
            outs = ", ".join(Path(p).name for p in r["outputs"].values() if p)
            print(f"  {Path(r['input']).name} -> {outs}  ({r['elapsed_sec']}s)")
        for f in failures:
            print(f"  失败 {Path(f['input']).name}: {f['error']}")
    return 0 if not failures else 2


if __name__ == "__main__":
    sys.exit(main())
