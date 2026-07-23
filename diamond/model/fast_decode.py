"""Compiled AR decode — the CUDA-graph fast path for generate().

The eager decode in `SpeechRestorationModel.generate` is CPU-dispatch-bound: one
frame costs the same wall-clock at batch 1 as at batch 32 (measured ~49 ms/frame
either way), because the time is spent launching ~a thousand tiny CUDA kernels
per frame, not running them. `torch.compile(mode="reduce-overhead")` captures the
per-frame step into a replayable CUDA graph and collapses those launches — on a
2.5 s chunk at batch 8 the AR loop drops from 0.57x realtime (eager) to 0.075x
(≈7.6x faster), token-for-token identical to eager.

Graph capture needs *static shapes and fixed buffer addresses* every step:

  • self-attn K/V live in pre-allocated `[B, H, T_cap, d_head]` buffers; each
    frame writes its key/value at slot `pos` and attends over the full buffer
    behind a boolean mask `arange(T_cap) <= pos` (positions past `pos` hold stale
    values but are masked out — mathematically identical to attending only 0..pos);
  • cross-attn K/V are the encoder output, padded to a fixed `T_kv_cap` and
    masked, so the graph shape is independent of chunk length;
  • every persistently-mutated buffer is `mark_static_address`'d so reduce-overhead
    captures the step instead of bailing to fusion-only ("mutated inputs");
  • RoPE angles are precomputed per layer and indexed by `pos`;
  • the repetition penalty runs inline on GPU-resident history ring buffers, so
    there is no Python callback to break the graph.

Because `T_cap` (self-attn/token length) and `T_kv_cap` (encoder length) are
fixed, ONE compile — keyed only by batch size — serves every chunk length in a
dataset. `FastDecodeManager` pads the batch and the encoder to those caps and
falls back to eager when a chunk exceeds them.

Nothing here mutates the model or its eager path — the module reaches into the
existing submodules (qkv/out/norm/rope/proj) and reruns their math against the
static buffers, so correctness is verifiable against the eager decode (and is:
token-for-token identical). Only the default greedy + optional repetition-penalty
configuration is supported; sampling (the collapse-recovery fallback) stays eager.
"""
from __future__ import annotations

import torch

from .rope import apply_rope


class CompiledDecoder:
    """Static-buffer, CUDA-graph-captured AR decoder bound to one model + shape.

    Built per (batch_size, T_cap, T_kv_cap); the per-frame step is compiled on
    first `decode`. `FastDecodeManager` owns the cache of these.
    """

    def __init__(self, model, B: int, T_cap: int, T_kv_cap: int,
                 rep_penalty: float, rep_window: int, device, dtype,
                 compile: bool = True):
        self.m = model
        self.tt = model.time_t
        self.dt = model.depth_t
        self.B = B
        self.T_cap = T_cap
        self.T_kv_cap = T_kv_cap
        self.K = model.n_codebooks
        self.V = model.vocab_size
        self.rp = rep_penalty
        self.W = rep_window
        self.device = device
        self.dtype = dtype

        H = self.tt.layers[0].self_attn.n_heads
        dh = self.tt.layers[0].self_attn.d_head
        self.H, self.dh = H, dh
        self.n_layers = len(self.tt.layers)

        self.k_buf = [torch.zeros(B, H, T_cap, dh, device=device, dtype=dtype)
                      for _ in range(self.n_layers)]
        self.v_buf = [torch.zeros(B, H, T_cap, dh, device=device, dtype=dtype)
                      for _ in range(self.n_layers)]
        # cross-attn K/V: fixed-capacity static buffers written in place per chunk
        self.cross_k = [torch.zeros(B, H, T_kv_cap, dh, device=device, dtype=dtype)
                        for _ in range(self.n_layers)]
        self.cross_v = [torch.zeros(B, H, T_kv_cap, dh, device=device, dtype=dtype)
                        for _ in range(self.n_layers)]
        self.cross_mask = torch.zeros(1, 1, 1, T_kv_cap, device=device,
                                      dtype=torch.bool)
        # per-layer RoPE tables (learnable-alpha differs per layer)
        self.cos, self.sin = [], []
        for layer in self.tt.layers:
            cos, sin = layer.rope(T_cap)            # [T_cap, dh/2]
            self.cos.append(cos.to(dtype))
            self.sin.append(sin.to(dtype))
        # repetition-penalty history: sentinel = V (dropped by the scatter)
        self.hist = torch.full((self.K, B, rep_window), self.V,
                               dtype=torch.long, device=device)
        self._arange = torch.arange(T_cap, device=device)
        self._kv_arange = torch.arange(T_kv_cap, device=device)
        self._compile = compile
        self._step = None

        if compile:
            for t in (*self.k_buf, *self.v_buf, *self.cross_k, *self.cross_v,
                      self.cross_mask, self.hist):
                torch._dynamo.mark_static_address(t)

    # ── one-time (per chunk) encoder-conditioned setup ────────────────────────
    def setup_encoder(self, encoder_out):
        """Write the (padded) cross-attention K/V into the static buffers.

        encoder_out: [B, T_kv, D] with B == self.B and T_kv <= T_kv_cap. The
        first T_kv slots get the real K/V; the rest stay stale but are masked.
        """
        T_kv = encoder_out.size(1)
        for L, layer in enumerate(self.tt.layers):
            cross = layer.cross_attn
            kv = cross.kv_proj(encoder_out).reshape(
                self.B, T_kv, 2, cross.n_heads, cross.d_head)
            k, v = kv.unbind(dim=2)
            k, v = k.transpose(1, 2), v.transpose(1, 2)     # [B,H,T_kv,dh]
            if cross.k_norm is not None:
                k = cross.k_norm(k)
            self.cross_k[L][:, :, :T_kv, :].copy_(k)
            self.cross_v[L][:, :, :T_kv, :].copy_(v)
        self.cross_mask.copy_((self._kv_arange < T_kv).view(1, 1, 1, self.T_kv_cap))
        self.hist.fill_(self.V)

    # ── static-buffer per-module math (mirrors the eager forward_step) ────────
    def _self_attn(self, attn, x_new, cos_p, sin_p, k_buf, v_buf, pos, mask):
        B = x_new.shape[0]
        qkv = attn.qkv(x_new).reshape(B, 1, 3, self.H, self.dh)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if attn.q_norm is not None:
            q = attn.q_norm(q)
            k = attn.k_norm(k)
        q = apply_rope(q, cos_p, sin_p)
        k = apply_rope(k, cos_p, sin_p)
        k_buf.index_copy_(2, pos, k)
        v_buf.index_copy_(2, pos, v)
        out = torch.nn.functional.scaled_dot_product_attention(
            q, k_buf, v_buf, attn_mask=mask)
        out = out.transpose(1, 2).reshape(B, 1, self.H * self.dh)
        return attn.out(out)

    def _cross_attn(self, cross, x_new, ck, cv, cmask):
        B = x_new.shape[0]
        q = cross.q_proj(x_new).reshape(
            B, 1, cross.n_heads, cross.d_head).transpose(1, 2)
        if cross.q_norm is not None:
            q = cross.q_norm(q)
        out = torch.nn.functional.scaled_dot_product_attention(
            q, ck, cv, attn_mask=cmask)
        out = out.transpose(1, 2).reshape(B, 1, cross.n_heads * cross.d_head)
        return cross.out(out)

    def _time_step(self, frame_tokens, pos, self_mask):
        """One time-T frame → hidden [B, 1, D]. Static buffers, no cat."""
        tt = self.tt
        x = sum(tt.embeddings[k](frame_tokens[..., k]) for k in range(self.K))
        for L, layer in enumerate(tt.layers):
            cos_p = self.cos[L].index_select(0, pos)
            sin_p = self.sin[L].index_select(0, pos)
            x = x + layer.ls1 * self._self_attn(
                layer.self_attn, layer.norm1(x), cos_p, sin_p,
                self.k_buf[L], self.v_buf[L], pos, self_mask)
            x = x + layer.ls2 * self._cross_attn(
                layer.cross_attn, layer.norm2(x),
                self.cross_k[L], self.cross_v[L], self.cross_mask)
            x = x + layer.ls3 * layer.ff(layer.norm3(x))
        return tt.norm_out(x)

    def _depth_frame(self, hidden, ring):
        """Walk the 9 codebooks for one frame → codes [B, 1, K]. Greedy, with
        the inline repetition penalty (mirrors make_sample_fn's vectorized form).
        """
        dt = self.dt
        seq = dt._build_depth_seq(hidden, gt_codes=None)     # [B,1,K,D]
        B = hidden.shape[0]
        cols = []
        for k in range(self.K):
            seq_step = dt._run_layers(seq)
            logits = dt.cb_output_head[k](seq_step[:, :, k, :]).reshape(B, self.V)
            if self.rp > 1.0:
                seen = torch.zeros(B, self.V + 1, dtype=torch.bool,
                                   device=logits.device)
                seen.scatter_(1, self.hist[k], True)
                seen = seen[:, :self.V]
                logits = torch.where(
                    seen,
                    torch.where(logits > 0, logits / self.rp, logits * self.rp),
                    logits)
            tok = logits.argmax(dim=-1)                       # [B]
            cols.append(tok)
            self.hist[k].index_copy_(1, ring, tok.unsqueeze(1))
            if k < self.K - 1:
                seq[:, :, k + 1, :] = dt.cb_input_embed[k](tok).unsqueeze(1)
        return torch.stack(cols, dim=-1).unsqueeze(1)         # [B,1,K]

    def _frame(self, frame_tokens, pos, ring):
        """The full per-frame step that gets compiled/graph-captured."""
        self_mask = (self._arange <= pos).view(1, 1, 1, self.T_cap)
        hidden = self._time_step(frame_tokens, pos, self_mask)
        return self._depth_frame(hidden, ring)

    # ── driver ────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def decode(self, encoder_out, n_tok_frames):
        self.setup_encoder(encoder_out)
        if self._step is None:
            self._step = (torch.compile(self._frame, mode="reduce-overhead")
                          if self._compile else self._frame)
        frame = torch.full((self.B, 1, self.K), self.tt.bos_token_id,
                           dtype=torch.long, device=self.device)
        out = []
        for i in range(n_tok_frames):
            pos = torch.tensor([i], device=self.device)
            ring = torch.tensor([i % self.W], device=self.device)
            frame = self._step(frame, pos, ring).clone()
            out.append(frame)
        return torch.cat(out, dim=1)                          # [B, n_tok, K]


class FastDecodeManager:
    """Owns compiled decoders and drives generate() with batch/encoder padding.

    One CompiledDecoder is built per batch size and reused across every chunk
    length (shapes are capped, not chunk-dependent), so a dataset run pays the
    ~60 s compile once. Chunks that exceed the caps fall back to eager decode.
    """

    def __init__(self, model, *, rep_penalty: float, rep_window: int,
                 max_batch: int, T_cap: int = 384, T_kv_cap: int = 384,
                 compile: bool = True):
        self.model = model
        self.rp = rep_penalty
        self.W = rep_window
        self.max_batch = max_batch
        self.T_cap = T_cap
        self.T_kv_cap = T_kv_cap
        self.compile = compile
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self._cache: dict[int, CompiledDecoder] = {}

    def _decoder(self, B: int) -> CompiledDecoder:
        d = self._cache.get(B)
        if d is None:
            d = CompiledDecoder(self.model, B, self.T_cap, self.T_kv_cap,
                                self.rp, self.W, self.device, self.dtype,
                                compile=self.compile)
            self._cache[B] = d
        return d

    @torch.no_grad()
    def generate(self, mel, n_tok_frames):
        """Drop-in for model.generate(mel, n_tok, sample_fn=greedy+rep).

        Returns codes [B, n_tok, K]. Falls back to eager when the chunk is longer
        than the compiled caps (rare: only very long chunks / chunking disabled).
        """
        enc = self.model.encoder(mel)
        B, T_kv = mel.size(0), enc.size(1)
        if n_tok_frames > self.T_cap or T_kv > self.T_kv_cap:
            from ..infer import SampleConfig, make_sample_fn
            fn = make_sample_fn(SampleConfig(rep_penalty=self.rp, rep_window=self.W))
            return self.model.generate(mel, n_tok_frames=n_tok_frames, sample_fn=fn)

        # Pad the batch up to max_batch so ONE compiled graph serves every
        # sub-batch (the last one is usually short). Dummy rows are free — the
        # step cost is flat in batch size. A rare B > max_batch keys its own graph.
        target_B = max(self.max_batch, B)
        dec = self._decoder(target_B)
        if B < target_B:
            pad = enc[-1:].expand(target_B - B, *enc.shape[1:])
            enc = torch.cat([enc, pad], dim=0)
        codes = dec.decode(enc, n_tok_frames)
        return codes[:B]
