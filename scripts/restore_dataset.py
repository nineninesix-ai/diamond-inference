"""Restore an entire Hugging Face audio dataset with Diamond.

    python scripts/restore_dataset.py KaniTTS-research-team/emolia_select \
        --split train --limit 20 --out_dir data/restored

Writes one 44.1 kHz wav per example plus a `manifest.jsonl` with per-clip
timings, and prints a throughput summary (realtime factor) at the end.
Gated/private datasets need `huggingface-cli login` or HF_TOKEN in the env.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from diamond import Diamond
from diamond.infer import SampleConfig

_AUDIO_KEYS = ("audio", "wav", "speech", "audio_file", "input_audio")


def pick_audio_column(features, override: str | None) -> str:
    if override:
        return override
    for k in _AUDIO_KEYS:
        if k in features:
            return k
    # fall back to the first column that decodes to an audio dict
    for k, v in features.items():
        if type(v).__name__ == "Audio":
            return k
    raise SystemExit(f"no audio column found; pass --audio_column (have: {list(features)})")


def to_mono(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    return arr.mean(axis=-1) if arr.ndim > 1 else arr


def main():
    p = argparse.ArgumentParser(description="Batch-restore a HF audio dataset.")
    p.add_argument("dataset", help="HF dataset id, e.g. KaniTTS-research-team/emolia_select")
    p.add_argument("--config", default=None, help="dataset config name")
    p.add_argument("--split", default="train")
    p.add_argument("--audio_column", default=None)
    p.add_argument("--limit", type=int, default=0, help="0 = whole split")
    p.add_argument("--start", type=int, default=0, help="skip the first N examples")
    p.add_argument("--out_dir", default="data/restored")
    p.add_argument("--streaming", action="store_true",
                   help="stream instead of downloading the whole split first")
    p.add_argument("--checkpoint", default="data/pretrained/diamond.safetensors")
    p.add_argument("--device", default=None)
    p.add_argument("--chunk_sec", type=float, default=2.5)
    p.add_argument("--overlap_sec", type=float, default=0.4)
    p.add_argument("--warmup_sec", type=float, default=1.0)
    p.add_argument("--tail_pad_sec", type=float, default=1.0)
    p.add_argument("--rep_penalty", type=float, default=1.3)
    p.add_argument("--rep_window", type=int, default=96)
    p.add_argument("--max_batch", type=int, default=16,
                   help="chunks decoded in parallel; step cost is flat in batch "
                        "size, so raise this until VRAM complains")
    p.add_argument("--clip_batch", type=int, default=8,
                   help="clips planned together so their chunks share batches "
                        "(1 = old per-clip behaviour)")
    p.add_argument("--no_normalize", action="store_true")
    p.add_argument("--no_trim_leadin", action="store_true")
    p.add_argument("--no_recover_collapse", action="store_true")
    p.add_argument("--align_chunks", action="store_true",
                   help="pad the tail chunk to full length so every chunk batches "
                        "(big speedup; shifts output very slightly)")
    p.add_argument("--compile", action="store_true",
                   help="CUDA-graph the AR decode loop — bit-exact, ~7x faster on "
                        "the decode. One-time ~60s compile, amortized over the run.")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    from datasets import load_dataset  # imported late: heavy, and optional

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    ds = load_dataset(args.dataset, args.config, split=args.split,
                      streaming=args.streaming)
    features = ds.features
    col = pick_audio_column(features, args.audio_column)

    it = iter(ds)
    for _ in range(args.start):
        next(it, None)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = (out_dir / "manifest.jsonl").open("w")

    t0 = time.perf_counter()
    dia = Diamond.from_pretrained(args.checkpoint, device=args.device,
                                  compile=args.compile)
    load_sec = time.perf_counter() - t0
    dev = next(dia.model.parameters()).device
    sample = SampleConfig(rep_penalty=args.rep_penalty, rep_window=args.rep_window)
    kw = dict(chunk_sec=args.chunk_sec, overlap_sec=args.overlap_sec,
              warmup_sec=args.warmup_sec, tail_pad_sec=args.tail_pad_sec,
              normalize=not args.no_normalize,
              trim_leadin=not args.no_trim_leadin,
              recover_collapse=not args.no_recover_collapse,
              align_chunks=args.align_chunks,
              max_batch=args.max_batch, sample=sample)
    print(f"Diamond on {dev} (load {load_sec:.1f}s)  |  {args.dataset}:{args.split}"
          f"  |  audio column '{col}'", flush=True)

    audio_sec = proc_sec = 0.0
    n = 0

    def flush_group(group):
        """Restore a group of clips in one pooled batch and write them out."""
        nonlocal audio_sec, proc_sec, n
        if not group:
            return
        t = time.perf_counter()
        outs = dia.restore_many([(w, s) for _, w, s in group], **kw)
        el = time.perf_counter() - t
        grp_audio = sum(len(w) / s for _, w, s in group)

        for (idx, wav, sr), (restored, out_sr) in zip(group, outs):
            dur = len(wav) / sr
            name = f"{idx:06d}.wav"
            sf.write(out_dir / name, restored, out_sr, subtype="PCM_16")
            manifest.write(json.dumps({
                "index": idx, "file": name, "in_sr": sr,
                "duration_sec": round(dur, 3),
                # wall time is per GROUP — clips in a batch share it, so charge
                # each one its pro-rata share rather than pretending it was solo
                "restore_sec": round(el * dur / max(grp_audio, 1e-6), 3),
                "group_sec": round(el, 3), "group_size": len(group),
            }) + "\n")
            n += 1
        manifest.flush()
        audio_sec += grp_audio
        proc_sec += el
        print(f"[{n}] {len(group)} clips  {grp_audio:6.2f}s audio  ->  {el:6.2f}s  "
              f"(x{el / max(grp_audio, 1e-6):.1f} realtime)", flush=True)

    group = []
    for i, ex in enumerate(it):
        if args.limit and n + len(group) >= args.limit:
            break
        a = ex[col]
        group.append((args.start + i, to_mono(a["array"]), int(a["sampling_rate"])))
        if len(group) >= args.clip_batch:
            flush_group(group)
            group = []
    flush_group(group)

    manifest.close()
    if n:
        print(f"\n{n} clips  |  {audio_sec / 60:.1f} min audio  |  "
              f"{proc_sec / 60:.1f} min compute  |  "
              f"mean {proc_sec / audio_sec:.1f}x realtime  |  "
              f"{audio_sec / proc_sec * 3600 / 60:.0f} min audio per GPU-hour")
        print(f"wrote {n} wavs + manifest.jsonl to {out_dir}")
    else:
        print("no examples processed")


if __name__ == "__main__":
    main()
