"""Diamond speech restoration — inference.

degraded audio (any sr/format) -> restored 44.1 kHz studio-quality wav.

High-level use:

    from diamond import Diamond
    model = Diamond.from_pretrained("data/pretrained/diamond.safetensors")
    model.restore_path("degraded.mp3", "restored.wav")

    # many clips at once — chunks batch ACROSS clips, several times faster:
    model.restore_many([(wav_a, sr_a), (wav_b, sr_b), ...], max_batch=16)

CLI:

    diamond-restore degraded.mp3 restored.wav

The pipeline is chunked autoregressive decoding with the defenses that make a
token-AR restorer robust on real degraded audio (see the technical report):
chunking + crossfade, per-chunk warmup, tail-padding, a repetition penalty on
every codebook, and selective silence-collapse recovery. Ship defaults below
are the validated configuration (chunk 2.5s, rep-penalty 1.3, recovery on).

Throughput note: the AR loop is CUDA-launch-bound, not FLOP-bound — one decode
step costs the same wall time at batch 1 as at batch 32. So the only thing that
buys throughput is filling the batch. Within a single clip you cannot: chunks
are grouped by equal length and the head/tail chunks are one-of-a-kind, so a
short clip decodes as a handful of batch-1 groups. `restore_many` pools chunks
from many clips into the same length groups and is the fast path for datasets.
"""
from __future__ import annotations

import argparse
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from .checkpoint_io import load_checkpoint
from .model.model import SpeechRestorationModel
from .tokenize import FrozenDAC, MelExtractor, resample_to

# Depth-transformer dims for checkpoints whose config stored `depth: null`
# (early v10 runs passed depth dims in code). Matches the released model.
_V10T_DEPTH_CFG = {
    "d_model": 384, "n_heads": 6, "n_layers": 4, "ff_dim": 1536,
    "dropout": 0.1, "qk_norm": True, "layer_scale_init": 0.05,
}


# ─────────────────────────── sampling ────────────────────────────────────────
@dataclass
class SampleConfig:
    """Per-codebook decoding policy. greedy_cb=9 + rep_penalty=1.0 → pure greedy."""
    greedy_cb: int = 9          # codebooks [0, greedy_cb) greedy; rest top-p sampled
    temperature: float = 1.0
    top_p: float = 0.95
    rep_penalty: float = 1.3    # applied to ALL codebooks before argmax/sample
    rep_window: int = 96        # how many recent frames the penalty looks back over


def top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """logits [.., V] -> -inf outside the top-p nucleus."""
    if top_p >= 1.0:
        return logits
    sl, si = torch.sort(logits, descending=True, dim=-1)
    cp = F.softmax(sl, dim=-1).cumsum(dim=-1)
    rm = cp > top_p
    rm[..., 0] = False
    scatter = torch.zeros_like(rm).scatter_(-1, si, rm)
    return logits.masked_fill(scatter, float("-inf"))


def make_sample_fn(cfg: SampleConfig):
    """Build a per-(frame, codebook) sample_fn for model.generate.

    Returns None for pure greedy with no repetition penalty (fastest path).
    Otherwise a stateful fn: repetition penalty on every codebook (breaks AR
    repetition loops), greedy for coarse cb < greedy_cb, temp+top-p for the rest.

    History (recent tokens) is per-codebook and per-batch-row, and lives on the
    GPU as a ring buffer [B, rep_window]. Empty slots hold the sentinel index
    `vocab` (one past the last real token), which the scatter below lands in a
    throwaway column. Keeping the history on-device is what makes batching pay
    off: the buffer is read and written without ever moving a token to the CPU,
    so the decode pipeline is never stalled by a sync.

    ONE instance serves a SINGLE generate() call (one batch of chunks) so
    history never leaks between calls — the decode driver makes a fresh fn per
    batch.
    """
    use_sampling = cfg.greedy_cb < 9
    use_rep = cfg.rep_penalty > 1.0
    if not use_sampling and not use_rep:
        return None

    state: dict[int, dict] = {}  # cb_idx -> {"hist": [B, W] long, "pos": int}

    def sample_fn(logits: torch.Tensor, cb_idx: int) -> torch.Tensor:
        B, V = logits.shape
        sl = logits.float()
        st = state.get(cb_idx)
        if st is None or st["hist"].shape[0] != B:
            st = {"hist": torch.full((B, cfg.rep_window), V, dtype=torch.long,
                                     device=logits.device),
                  "pos": 0}
            state[cb_idx] = st
        if use_rep:
            # One penalty per DISTINCT token in the window (not per occurrence),
            # matching the CTRL formulation: scale down positive logits, scale
            # up negative ones.
            seen = torch.zeros(B, V + 1, dtype=torch.bool, device=logits.device)
            seen.scatter_(1, st["hist"], True)
            seen = seen[:, :V]
            sl = torch.where(
                seen,
                torch.where(sl > 0, sl / cfg.rep_penalty, sl * cfg.rep_penalty),
                sl,
            )
        if cb_idx < cfg.greedy_cb:
            tok = sl.argmax(dim=-1)
        else:
            if cfg.temperature != 1.0:
                sl = sl / cfg.temperature
            sl = top_p_filter(sl, cfg.top_p)
            probs = F.softmax(sl, dim=-1).clamp(min=0)
            tok = torch.multinomial(probs, 1).squeeze(-1)
        st["hist"][:, st["pos"] % cfg.rep_window] = tok
        st["pos"] += 1
        return tok

    return sample_fn


# ─────────────────────────── core decode ─────────────────────────────────────
def _fit(r: np.ndarray, n: int) -> np.ndarray:
    """Trim or zero-pad a decoded chunk to exactly n samples."""
    if len(r) > n:
        return r[:n]
    if len(r) < n:
        return np.pad(r, (0, n - len(r)))
    return r


def restore_chunk(wav_24k, model, mel_extractor, dac, cfg, sample_fn) -> np.ndarray:
    """One chunk [1, samples@24k] -> restored np array @ dac.sample_rate."""
    mel = mel_extractor(wav_24k)
    duration = wav_24k.shape[-1] / cfg.mel.sample_rate
    samples_dac = int(round(duration * cfg.dac.sample_rate))
    n_tok = max(1, math.ceil(samples_dac / 512))
    tokens = model.generate(mel, n_tok_frames=n_tok, sample_fn=sample_fn)
    restored = dac.decode(tokens).squeeze(0).cpu().numpy()
    return _fit(restored, samples_dac)


def _ngram_diversity(codes_chunk, n: int = 4) -> float:
    """Unique-n-gram ratio of the content codebook (cb0). ~1.0 = healthy varied
    speech; low (<0.5) = repetition loop. 1.0 if too short. codes: [T, K] int."""
    if codes_chunk is None:
        return 1.0
    cb0 = np.asarray(codes_chunk)[:, 0]
    T = len(cb0)
    if T < n + 4:
        return 1.0
    grams = [tuple(cb0[i:i + n]) for i in range(T - n)]
    return len(set(grams)) / max(1, len(grams))


# ─────────────────────────── plan / decode / stitch ──────────────────────────
@dataclass
class _Plan:
    """How one clip is cut into chunks and put back together.

    Splitting planning from decoding is what lets chunks from DIFFERENT clips
    share a batch: plan every clip first, pool all the chunks, then decode.
    """
    items: list = field(default_factory=list)  # (ci, st, en, chunk[1,L], trim_out)
    chunked: bool = True
    sr24: int = 24000
    total: int = 0            # samples @24k after lead-in trim, incl. tail pad
    chunk_n: int = 0          # nominal chunk length @24k
    ov_out: int = 0           # crossfade length @out_sr
    total_out: int = 0        # padded length @out_sr
    real_total_out: int = 0   # length @out_sr of the real audio (tail pad gone)
    lead_in_out: int = 0      # silence @out_sr to prepend back


def _plan_clip(wav, sr, mel, cfg, out_sr, device, *,
               chunk_sec: float, overlap_sec: float, warmup_sec: float,
               tail_pad_sec: float, trim_leadin: bool,
               leadin_hi_thresh: float, align_chunks: bool = False) -> _Plan:
    """Resample, trim the lead-in, and cut the clip into decodable chunks."""
    sr24 = cfg.mel.sample_rate
    wav_t = torch.from_numpy(wav.astype(np.float32)).to(device)
    wav_24k = resample_to(wav_t, sr, sr24).unsqueeze(0)
    total = wav_24k.shape[-1]
    dur = total / sr24

    # ── Phone-recording lead-in trim: non-speech intro (handling noise / room
    # tone) is OOD; detect speech onset via 4-8kHz mel energy, trim, pad back.
    lead_in_out = 0
    if trim_leadin:
        full_mel = mel(wav_24k)
        hi_band = full_mel[0, :, 40:].mean(dim=-1)
        sf_idx = (hi_band > leadin_hi_thresh).nonzero(as_tuple=True)[0]
        if len(sf_idx) > 0 and sf_idx[0].item() > 0:
            lead_24k = int(sf_idx[0].item()) * cfg.mel.hop_length
            lead_sec = lead_24k / sr24
            if lead_sec > 0.1:
                wav_24k = wav_24k[:, lead_24k:]
                total = wav_24k.shape[-1]
                dur = total / sr24
                lead_in_out = int(round(lead_sec * out_sr))

    if chunk_sec <= 0 or dur <= chunk_sec:
        n_out = int(round(dur * out_sr))
        return _Plan(items=[(0, 0, total, wav_24k, 0)], chunked=False, sr24=sr24,
                     total=total, total_out=n_out, real_total_out=n_out,
                     lead_in_out=lead_in_out)

    # Tail padding: append silence so AR tail-degradation lands on throwaway
    # samples, not the real final words. Trimmed back off in _stitch.
    real_total = total
    tail_pad_n = int(round(max(0.0, tail_pad_sec) * sr24))
    if tail_pad_n > 0:
        wav_24k = torch.cat(
            [wav_24k, torch.zeros(1, tail_pad_n, device=wav_24k.device)], dim=-1)
        total = wav_24k.shape[-1]
        dur = total / sr24
    chunk_n = int(round(chunk_sec * sr24))
    ov_n = int(round(overlap_sec * sr24))
    step_n = chunk_n - ov_n
    min_n = int(0.3 * sr24)

    # Per-chunk warmup: prepend up to warmup_n samples of REAL preceding audio
    # so the decoder reaches this chunk's content already warm (no mid-stream
    # cold-start). The warm-up lead is trimmed from the output.
    warmup_n = int(round(max(0.0, warmup_sec) * sr24))
    starts = [st for st in range(0, total, step_n)
              if (min(st + chunk_n, total) - st) >= min_n]

    # Chunks are batched by exact equal length, so a chunk with a one-of-a-kind
    # length is a batch of one — and a batch of one costs a full batch's wall
    # time. Every chunk is already chunk_n long except the last, which stops at
    # the end of the audio. Extending the tail silence so it too is chunk_n
    # collapses a clip to just two distinct lengths (first chunk has no warmup
    # to prepend, the rest do), which is what lets batches actually fill up.
    # Off by default: the encoder is bidirectional, so a longer input shifts the
    # context for every frame — output changes slightly (see docs/INFERENCE.md).
    src = wav_24k
    if align_chunks and starts:
        need = starts[-1] + chunk_n
        if need > total:
            src = torch.cat(
                [src, torch.zeros(1, need - total, device=src.device)], dim=-1)

    items = []
    for ci, st in enumerate(starts):
        en = min(st + chunk_n, src.shape[-1])
        ws = max(0, st - warmup_n)
        items.append((ci, st, en, src[:, ws:en],
                      int(round((st - ws) / sr24 * out_sr))))

    return _Plan(items=items, chunked=True, sr24=sr24, total=total,
                 chunk_n=chunk_n, ov_out=int(round(overlap_sec * out_sr)),
                 total_out=int(round(dur * out_sr)),
                 real_total_out=int(round(real_total / sr24 * out_sr)),
                 lead_in_out=lead_in_out)


def _decode_items(tagged, model, mel, dac, cfg, max_batch, mk_sample_fn, fast=None):
    """Decode chunks, grouped by equal sample-length so no pad masks are needed.

    tagged: [(key, chunk[1,L], trim_out)] — keys may come from many clips.
    Returns {key: (restored np, codes np)}.

    Chunks are independent, so grouping them is free: greedy output is identical
    to decoding each one alone, just parallelized. Because one AR step costs the
    same at batch 1 as at batch 32, a full group is close to free throughput —
    which is the whole reason callers should pool chunks across clips.

    `fast` (a FastDecodeManager) routes the AR loop through the compiled
    CUDA-graph decoder — token-for-token identical, several times faster. It only
    serves the greedy + repetition-penalty config, so the sampling recovery pass
    passes fast=None and stays eager.
    """
    sr24 = cfg.mel.sample_rate
    results = {}
    bylen = defaultdict(list)
    for it in tagged:
        bylen[it[1].shape[-1]].append(it)

    for L, group in bylen.items():
        samples_dac = int(round(L / sr24 * cfg.dac.sample_rate))
        n_tok = max(1, math.ceil(samples_dac / 512))
        for i in range(0, len(group), max_batch):
            sub = group[i:i + max_batch]
            mel_b = mel(torch.cat([s[1] for s in sub], dim=0))
            if fast is not None:
                codes = fast.generate(mel_b, n_tok)
            else:
                codes = model.generate(mel_b, n_tok_frames=n_tok,
                                       sample_fn=mk_sample_fn())
            # DAC decode is batched too — one conv pass for the whole group.
            wav_b = dac.decode(codes).cpu().numpy()
            for j, s in enumerate(sub):
                r = _fit(wav_b[j], samples_dac)
                if s[2] > 0:
                    r = r[s[2]:]
                results[s[0]] = (r, codes[j].detach().cpu().numpy())
    return results


def _recover_items(tagged, results, model, mel, dac, cfg, *, sample, max_batch,
                   collapse_rms, collapse_in_rms, loop_div_thresh):
    """Selective collapse recovery, batched across every clip in flight.

    A chunk can (1) silence-collapse (out_rms ~0 while the input had speech) or
    (2) repetition-loop (normal RMS, low cb0 n-gram diversity). Both blow up
    CER. Re-decode ONLY those with a sampling fallback (cb6-8 top-p + stronger
    rep-penalty); healthy greedy chunks are untouched, and a re-decode is kept
    only when it measurably beats what it replaces. Mutates `results` in place.
    """
    fb = SampleConfig(greedy_cb=6, top_p=0.9, temperature=1.0,
                      rep_penalty=max(1.6, sample.rep_penalty),
                      rep_window=sample.rep_window)
    todo, before = [], {}
    for key, chunk, trim_out in tagged:
        r, codes = results[key]
        in_rms = float(np.sqrt(np.mean(
            chunk.squeeze(0).detach().cpu().numpy() ** 2)) + 1e-12)
        out_rms = float(np.sqrt(np.mean(r ** 2)) + 1e-12)
        div = _ngram_diversity(codes)
        silent = in_rms >= collapse_in_rms and out_rms < collapse_rms
        looped = in_rms >= collapse_in_rms and div < loop_div_thresh
        if silent or looped:
            todo.append((key, chunk, trim_out))
            before[key] = (out_rms, div, silent, looped)
    if not todo:
        return

    redo = _decode_items(todo, model, mel, dac, cfg, max_batch,
                         lambda: make_sample_fn(fb))
    for key, _chunk, _trim in todo:
        r2, codes2 = redo[key]
        out_rms, div, silent, looped = before[key]
        r2_rms = float(np.sqrt(np.mean(r2 ** 2)) + 1e-12)
        div2 = _ngram_diversity(codes2)
        if ((silent and r2_rms > out_rms) or
                (looped and div2 > div and r2_rms >= collapse_rms)):
            results[key] = (r2, codes2)


def _stitch(plan: _Plan, results, clip_id, out_sr: int, normalize: bool):
    """Crossfade the decoded chunks back into one waveform."""
    if not plan.chunked:
        restored = results[(clip_id, 0)][0]
    else:
        # Size the accumulator from where the chunks actually land: with
        # align_chunks the padded tail chunk reaches past the unpadded length.
        span = max(int(round(st / plan.sr24 * out_sr)) + len(results[(clip_id, ci)][0])
                   for ci, st, _en, _chunk, _trim in plan.items)
        acc = np.zeros(max(plan.total_out + out_sr, span), dtype=np.float64)
        wsum = np.zeros_like(acc)
        ov_out = plan.ov_out
        for ci, st, _en, _chunk, _trim in plan.items:
            r = results[(clip_id, ci)][0]
            out_st = int(round(st / plan.sr24 * out_sr))
            L = len(r)
            win = np.ones(L)
            if ci > 0 and L > ov_out:
                win[:ov_out] = np.linspace(0, 1, ov_out)
            if st + plan.chunk_n < plan.total and L > ov_out:
                win[-ov_out:] = np.linspace(1, 0, ov_out)
            seg = slice(out_st, out_st + L)
            acc[seg] += r * win
            wsum[seg] += win
        wsum[wsum < 1e-6] = 1.0
        restored = (acc / wsum)[:plan.real_total_out].astype(np.float32)

    if normalize:
        peak = np.abs(restored).max()
        if peak > 1e-6:
            restored = restored * (0.99 / peak)
    if plan.lead_in_out > 0:
        restored = np.concatenate(
            [np.zeros(plan.lead_in_out, dtype=np.float32), restored])
    return restored


def restore_many(clips, model, mel, dac, cfg, *,
                 chunk_sec: float = 2.5, overlap_sec: float = 0.4,
                 warmup_sec: float = 1.0, tail_pad_sec: float = 1.0,
                 normalize: bool = True, trim_leadin: bool = True,
                 leadin_hi_thresh: float = 0.05, max_batch: int = 4,
                 sample: SampleConfig | None = None, align_chunks: bool = False,
                 fast=None,
                 recover_collapse: bool = True, collapse_rms: float = 0.02,
                 collapse_in_rms: float = 0.02, loop_div_thresh: float = 0.0):
    """Restore several clips at once — the fast path for datasets.

    clips: sequence of (wav np, sr). Returns [(restored np, out_sr), ...] in the
    same order, each identical to what restore_file would have produced.

    The win is purely in batch occupancy. Every clip is planned first, then all
    their chunks are pooled into shared length groups, so the batch fills up
    even though no single clip has enough same-length chunks to fill it. Pass a
    `max_batch` well above the single-clip default (16-32) — decode step cost is
    flat in batch size, so the extra rows ride along for free.
    """
    device = next(model.parameters()).device
    sample = sample or SampleConfig()
    out_sr = dac.sample_rate

    plans = [_plan_clip(w, sr, mel, cfg, out_sr, device,
                        chunk_sec=chunk_sec, overlap_sec=overlap_sec,
                        warmup_sec=warmup_sec, tail_pad_sec=tail_pad_sec,
                        trim_leadin=trim_leadin,
                        leadin_hi_thresh=leadin_hi_thresh,
                        align_chunks=align_chunks)
             for w, sr in clips]

    tagged = [((i, ci), chunk, trim)
              for i, p in enumerate(plans)
              for ci, _st, _en, chunk, trim in p.items]
    # The compiled decoder only serves greedy + repetition-penalty (the default).
    # If the caller asked for per-codebook sampling, decode eager.
    fast_main = fast if (fast is not None and sample.greedy_cb >= 9) else None
    results = _decode_items(tagged, model, mel, dac, cfg, max_batch,
                            lambda: make_sample_fn(sample), fast=fast_main)

    if recover_collapse:
        # Recovery is a chunked-path defense; a clip short enough to decode in
        # one shot never had a seam to derail at.
        rec = [((i, ci), chunk, trim)
               for i, p in enumerate(plans) if p.chunked
               for ci, _st, _en, chunk, trim in p.items]
        if rec:
            _recover_items(rec, results, model, mel, dac, cfg, sample=sample,
                           max_batch=max_batch, collapse_rms=collapse_rms,
                           collapse_in_rms=collapse_in_rms,
                           loop_div_thresh=loop_div_thresh)

    return [(_stitch(p, results, i, out_sr, normalize), out_sr)
            for i, p in enumerate(plans)]


def restore_file(wav, sr, model, mel, dac, cfg, **kw):
    """Full restoration of one clip (numpy wav @ sr) -> (restored np, out_sr).

    Chunked AR decoding with crossfade stitching + per-chunk warmup + tail-pad +
    repetition penalty + selective silence-collapse recovery. See the module
    docstring. For more than one clip prefer restore_many, which fills the
    decode batch across clips instead of leaving it mostly empty.
    """
    return restore_many([(wav, sr)], model, mel, dac, cfg, **kw)[0]


# ─────────────────────────── high-level API ──────────────────────────────────
def _load_audio(path: str):
    try:
        wav, sr = sf.read(path, dtype="float32", always_2d=False)
    except Exception:
        import librosa
        wav, sr = librosa.load(path, sr=None, mono=False)
        wav = wav.astype(np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    return wav, sr


class Diamond:
    """Loaded Diamond model ready to restore audio."""

    def __init__(self, model, mel, dac, cfg, compile: bool = False):
        self.model = model
        self.mel = mel
        self.dac = dac
        self.cfg = cfg
        self.compile = compile
        self._fast = None          # FastDecodeManager, built on first use
        self._fast_key = None      # (rep_penalty, rep_window, max_batch)

    def _fast_manager(self, sample, max_batch):
        """Lazily build (and cache) the compiled decoder for this config."""
        if not self.compile:
            return None
        key = (sample.rep_penalty, sample.rep_window, max_batch)
        if self._fast is None or self._fast_key != key:
            from .model.fast_decode import FastDecodeManager
            self._fast = FastDecodeManager(
                self.model, rep_penalty=sample.rep_penalty,
                rep_window=sample.rep_window, max_batch=max_batch, compile=True)
            self._fast_key = key
        return self._fast

    @classmethod
    def from_pretrained(cls, checkpoint: str, device: str | None = None,
                        compile: bool = False) -> "Diamond":
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        dev = torch.device(device)
        ckpt = load_checkpoint(checkpoint, map_location=dev)
        if ckpt.get("config") is None:
            raise ValueError(
                f"{checkpoint}: no config found (need a sibling .json for a "
                ".safetensors, or a .pt with an embedded config).")
        cfg = OmegaConf.create(ckpt["config"])
        depth_cfg = (OmegaConf.to_container(cfg.depth, resolve=True)
                     if cfg.get("depth") else dict(_V10T_DEPTH_CFG))
        model = SpeechRestorationModel(
            encoder_cfg=OmegaConf.to_container(cfg.encoder, resolve=True),
            time_cfg=OmegaConf.to_container(cfg.decoder, resolve=True),
            depth_cfg=depth_cfg,
        ).to(dev).eval()
        model.load_state_dict(ckpt["model"])
        mel = MelExtractor(
            sample_rate=cfg.mel.sample_rate, n_fft=cfg.mel.n_fft,
            hop_length=cfg.mel.hop_length, win_length=cfg.mel.win_length,
            n_mels=cfg.mel.n_mels, fmin=cfg.mel.fmin, fmax=cfg.mel.fmax,
            log_clamp_db=cfg.mel.log_clamp_db,
        ).to(dev).eval()
        dac_path = cfg.dac.checkpoint_path
        dac = FrozenDAC(
            checkpoint_path=dac_path if dac_path and Path(dac_path).exists() else None,
            model_type=cfg.dac.model, device=str(dev),
        )
        return cls(model, mel, dac, cfg, compile=compile)

    def _with_fast(self, kw):
        """Inject the compiled decoder unless the caller opted out or is sampling."""
        if not self.compile or "fast" in kw:
            return kw
        sample = kw.get("sample") or SampleConfig()
        if sample.greedy_cb < 9:               # per-cb sampling: eager only
            return kw
        max_batch = kw.get("max_batch", 4)
        kw = dict(kw)
        kw["fast"] = self._fast_manager(sample, max_batch)
        return kw

    @torch.no_grad()
    def restore(self, wav: np.ndarray, sr: int, **kw):
        """Restore a numpy waveform. Returns (restored np.ndarray, out_sr)."""
        kw = self._with_fast(kw)
        return restore_file(wav, sr, self.model, self.mel, self.dac, self.cfg, **kw)

    @torch.no_grad()
    def restore_many(self, clips, **kw):
        """Restore many (wav, sr) clips together — batches chunks across clips.

        Returns [(restored np.ndarray, out_sr), ...]. Same output as calling
        restore() on each, several times the throughput. Raise max_batch (16-32)
        to actually cash that in.
        """
        kw = self._with_fast(kw)
        return restore_many(clips, self.model, self.mel, self.dac, self.cfg, **kw)

    def restore_path(self, in_path: str, out_path: str, **kw):
        """Restore an audio file and write a 44.1 kHz wav. Returns out_sr."""
        wav, sr = _load_audio(in_path)
        restored, out_sr = self.restore(wav, sr, **kw)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        sf.write(out_path, restored, out_sr, subtype="PCM_16")
        return out_sr


# ─────────────────────────── CLI ─────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(
        prog="diamond-restore",
        description="Restore degraded speech to 44.1 kHz studio quality.")
    p.add_argument("input", help="degraded audio (wav/mp3/flac/...)")
    p.add_argument("output", help="output wav path (44.1 kHz)")
    p.add_argument("--checkpoint", default="data/pretrained/diamond.safetensors",
                   help="model weights (.safetensors or .pt)")
    p.add_argument("--device", default=None, help="cuda | cpu (auto if unset)")
    p.add_argument("--chunk_sec", type=float, default=2.5)
    p.add_argument("--overlap_sec", type=float, default=0.4)
    p.add_argument("--warmup_sec", type=float, default=1.0)
    p.add_argument("--tail_pad_sec", type=float, default=1.0)
    p.add_argument("--rep_penalty", type=float, default=1.3)
    p.add_argument("--rep_window", type=int, default=96)
    p.add_argument("--max_batch", type=int, default=4)
    p.add_argument("--no_normalize", action="store_true")
    p.add_argument("--no_trim_leadin", action="store_true")
    p.add_argument("--no_recover_collapse", action="store_true")
    p.add_argument("--compile", action="store_true",
                   help="CUDA-graph the AR loop (bit-exact, ~7x on the decode; "
                        "one-time ~60s compile — worth it only for many/long files)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    dia = Diamond.from_pretrained(args.checkpoint, device=args.device,
                                  compile=args.compile)
    sample = SampleConfig(rep_penalty=args.rep_penalty, rep_window=args.rep_window)
    dev = next(dia.model.parameters()).device
    print(f"loaded Diamond on {dev}  |  input: {args.input}")
    out_sr = dia.restore_path(
        args.input, args.output,
        chunk_sec=args.chunk_sec, overlap_sec=args.overlap_sec,
        warmup_sec=args.warmup_sec, tail_pad_sec=args.tail_pad_sec,
        normalize=not args.no_normalize, trim_leadin=not args.no_trim_leadin,
        recover_collapse=not args.no_recover_collapse,
        max_batch=args.max_batch, sample=sample)
    print(f"wrote {args.output}  @ {out_sr} Hz")


if __name__ == "__main__":
    main()
