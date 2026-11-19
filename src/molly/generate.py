"""Streaming full-duplex decoding.

Every 80 ms the generator receives one frame of user Mimi codes and emits one frame of agent
text + agent Mimi codes. Improvements over the reference `LMGen`:

* the system prompt (voice + text) is prefilled with ONE batched temporal-transformer pass
  instead of one full step (temporal + 16 depth steps) per prompt frame;
* only the 8 agent depth steps run per frame: user codebooks are always given, and depth
  steps are causal, so steps 8..15 can never influence the agent tokens;
* the *whole* frame (input placement, temporal step, text sampling, depth loop, output
  bookkeeping) is one CUDA graph: a step is three small copies and a graph replay.

Delay bookkeeping uses a small sliding window of token rows in the *step* domain: row `n` holds
what step `n` consumes as target, i.e. stream `s` of aligned frame `n - d_s`.

The text stream of each batch row can be steered per step (`text_mode`): sampled (`TEXT_FREE`),
forced (`TEXT_FORCE`), or `TEXT_SPEAK`: the model decides *when* to speak (it samples PAD, EPAD
or a word token as usual) and the caller decides *what*: a sampled word token is replaced by the
given one. That lets the model narrate a script at its own pace (`molly.simulate`).

A model with a speaker embedding (`molly.speaker_embedding`) streams it in the same graph: each
dialogue step feeds the newest complete user frame to its encoder, which keeps its own KV cache.

With `note_frames`, the cache has a slot for a note after the system prompt (`molly.notes`):
system text that `write_note` can give any batch row at any time, e.g. what a listener has made
of the user's voice. The frame graph does not change: it sees a note through the cache.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from .config import TEXT_EPAD, TEXT_PAD
from .lm import DuplexLM
from .modules.transformer import KVCache
from .notes import max_tokens, note_inputs
from .prompts import SILENCE_TOKENS
from .sampling import SamplingConfig, sample

TEXT_FREE, TEXT_FORCE, TEXT_SPEAK = 0, 1, 2


@dataclass
class StepOutput:
    text: Tensor  # [B] text token of the emitted frame
    audio: Tensor  # [B, 8] agent Mimi codes of the emitted frame
    frame: int  # aligned frame index (counted from the start, prompt included)


class DuplexGenerator:
    """Stateful streaming decoder for a `DuplexLM` (all batch rows advance in lockstep).

    Window column `c` holds step-domain row `n - M - 1 + c` for the current step `n`, where
    `M = max_delay`: column `M` is the transformer input (row `n - 1`), column `M + 1` the row
    being generated. `forced` marks entries that are known (prompt, user input, past output).

    `capacity` is the KV-cache length in frames (default: the model's context, 3000 = 4 min);
    a smaller one saves memory (0.5 MB per frame for the 7B model) for shorter sessions.
    `note_frames` more are set aside for a note (default: what the model was trained with).
    """

    def __init__(
        self,
        lm: DuplexLM,
        batch_size: int = 1,
        sampling: SamplingConfig = SamplingConfig(),
        capacity: int | None = None,
        cuda_graph: bool | None = None,
        note_frames: int | None = None,
    ) -> None:
        self.lm = lm.eval()
        cfg = lm.cfg
        self.cfg, self.batch_size, self.sampling = cfg, batch_size, sampling
        self.device = dev = lm.device
        self.M = M = cfg.max_delay
        self.W = 2 * M + 2
        self.G = G = 1 + cfg.codebooks_per_speaker  # generated streams: text + agent audio
        K = cfg.num_streams
        delays = lm.delays
        self.note_frames = N = getattr(lm, "note_frames", 0) if note_frames is None else note_frames
        self.capacity = capacity or cfg.temporal.context  # frames of prompt + conversation
        with torch.no_grad():
            self.cache = lm.init_cache(batch_size, self.capacity + N)
            if N:
                self.cache.keep = torch.ones(batch_size, self.capacity + N, dtype=torch.bool, device=dev)
            self.depth_cache = lm.depth.init_cache(batch_size, G - 1)
            self.speaker_cache = None if lm.speaker is None else lm.speaker.init_cache(batch_size, capacity)
        long = {"dtype": torch.long, "device": dev}
        self.window = torch.zeros(batch_size, K, self.W, **long)
        self.forced = torch.zeros(batch_size, K, self.W, dtype=torch.bool, device=dev)

        # Flat window positions (stream * W + column) where frame n of each input lands.
        def landing(streams: range) -> Tensor:
            s = torch.tensor(list(streams), **long)
            return s * self.W + M + 1 + delays[s]

        self._user_idx = landing(cfg.user_streams)
        self._agent_idx = landing(range(1, G))
        self._text_idx = landing(range(1))
        # Emitted frame n - M: stream s sits in column 1 + d_s.
        self._emit_idx = torch.arange(G, **long) * self.W + 1 + delays[:G]
        # The newest complete user frame, n - 1 - M, sits in column d_s (the speaker encoder's input).
        self._speaker_streams = torch.tensor(list(cfg.user_streams), **long)
        self._speaker_cols = delays[self._speaker_streams]
        self._speaker_active = torch.zeros((), dtype=torch.bool, device=dev)
        # Static step inputs / outputs (the CUDA graph reads and writes exactly these).
        self._silence = torch.tensor(SILENCE_TOKENS, **long).expand(batch_size, -1)
        self._user = self._silence.clone()
        self._text = torch.zeros(batch_size, 1, **long)
        self._agent = torch.zeros(batch_size, G - 1, **long)
        self._text_mode = torch.zeros(batch_size, 1, **long)
        self._force_agent = torch.zeros(batch_size, 1, dtype=torch.bool, device=dev)
        self._out = torch.zeros(batch_size, G, **long)

        self.step_idx = 0
        self.prompt_frames = 0
        self._graph: torch.cuda.CUDAGraph | None = None
        self.reset()
        if (dev.type == "cuda") if cuda_graph is None else cuda_graph:
            self._capture()

    # ------------------------------------------------------------------------------ lifecycle
    @torch.no_grad()
    def reset(self) -> None:
        """Start a new conversation (keeps allocations, so a captured graph stays valid)."""
        self.cache.reset()
        if self.note_frames:
            self.cache.keep.fill_(True)
        self._slot: int | None = None  # where the note slot starts, once the prompt is in
        if self.speaker_cache is not None:
            self.speaker_cache.reset()
        K, M = self.cfg.num_streams, self.M
        self.window.copy_(self.lm.initial.view(1, K, 1).expand_as(self.window))
        self.forced.zero_()
        self.forced[:, :, : M + 1] = True  # rows < 0: initial tokens
        for t in range(M + 1):  # rows 0..M: streams delayed past row t still hold the initial token
            self.forced[:, :, M + 1 + t] = self.lm.delays > t
        self.step_idx = 0
        self.prompt_frames = 0

    # -------------------------------------------------------------------------------- prompts
    @torch.no_grad()
    def prefill(self, frames: Tensor) -> None:
        """Teacher-force aligned `frames[(B,) K, P]` (every stream known, e.g. the system prompt)
        with a single transformer pass. Frames prefilled this way are never emitted."""
        B, K, M, W = self.batch_size, self.cfg.num_streams, self.M, self.W
        frames = frames.to(self.device).long().expand(B, K, -1)
        P = frames.shape[-1]
        if P == 0:
            return
        if self._slot is not None:
            raise ValueError("prefill the prompt before the first step and the first note")
        ext = torch.cat((self.window, self.lm.initial.view(1, K, 1).expand(B, K, P)), dim=2)
        ext_forced = torch.cat((self.forced, self.forced.new_zeros(B, K, P)), dim=2)
        cols = (M + 1 + torch.arange(P, device=self.device))[None, :] + self.lm.delays[:, None]
        cols = cols.expand(B, K, P)
        ext.scatter_(2, cols, frames)
        ext_forced.scatter_(2, cols, True)
        if not bool(ext_forced[:, :, M : M + P].all()):
            raise ValueError(
                "prefill needs every stream of the rows it feeds; a previous step left "
                "delayed agent tokens pending (prefill before streaming instead)"
            )
        self.lm.temporal_step(ext[:, :, M : M + P].transpose(1, 2), self.cache)
        self.window.copy_(ext[:, :, P : P + W])
        self.forced.copy_(ext_forced[:, :, P : P + W])
        self.step_idx += P
        self.prompt_frames = self.step_idx

    @torch.no_grad()
    def prefill_embeddings(
        self, embeddings: Tensor, input_row: Tensor, target_row: Tensor, target_forced: Tensor
    ) -> None:
        """Replay precomputed input embeddings `[(B,) N, D]` (PersonaPlex `voices/*.pt`) and set
        the token rows the next step reads (see `molly.checkpoint.load_voice_embeddings`)."""
        B, M = self.batch_size, self.M
        emb = embeddings.to(self.device, self.lm.embed.weight.dtype)
        emb = emb.expand(B, *emb.shape[-2:])
        self.lm.temporal_step(None, self.cache, embeddings=emb)
        self.window[:, :, M] = input_row.to(self.device)
        self.forced[:, :, M] = True
        self.window[:, :, M + 1] = target_row.to(self.device)
        self.forced[:, :, M + 1] = target_forced.to(self.device)
        self.forced[:, :, M + 2 :] = False
        self.step_idx += emb.shape[1]
        self.prompt_frames = self.step_idx

    # ---------------------------------------------------------------------------------- notes
    def _set_slot(self) -> None:
        """Set the note slot aside, where the cache stands (after the prompt): the dialogue goes
        on behind it. Its positions hold no keys for any row until a note is written."""
        N, cache, M = self.note_frames, self.cache, self.M
        if not N or self._slot is not None:
            return
        self._slot = P = int(cache.offset)
        cache.pos[P : P + N] = torch.arange(P, P + N, device=self.device)
        cache.keep[:, P : P + N] = False
        cache.offset.add_(N)
        # What a note's first row reads, and the delayed streams of the row before it (as they
        # stand in the token window now): every row shares the prompt.
        self._note_first, self._note_before = self.window[0, :, M].clone(), self.window[0, :, M + 1].clone()

    @torch.no_grad()
    def write_note(self, tokens: Sequence[int] | None, row: int | None = None) -> None:
        """Give batch row `row` (default: every row) the note `tokens` (text token ids, see
        `molly.notes`), replacing the one it had; None takes it away. The steps from the next
        one on see it. One batched pass over the note, outside the frame graph."""
        N, cache = self.note_frames, self.cache
        if not N:
            raise ValueError("this generator has no note slot (`note_frames`)")
        if tokens and len(tokens) > max_tokens(self.cfg, N):
            raise ValueError(f"a note of {len(tokens)} tokens does not fit the slot of {N} frames (`note_frames`)")
        self._set_slot()
        P, rows = self._slot, slice(None) if row is None else slice(row, row + 1)
        cache.keep[rows, P : P + N] = False
        if not tokens:
            return
        x = note_inputs(self.lm, tokens, self._note_first, self._note_before)
        used = x.shape[1]
        x = x.expand(cache.k[:, rows].shape[1], -1, -1)
        # The note attends to the prompt before it and to itself. A view of the rows' cache
        # that holds only the prompt's positions computes just that, and stores the keys in place.
        prompt = torch.where(cache.pos < P, cache.pos, -1)
        view = KVCache(cache.k[:, rows], cache.v[:, rows], prompt, torch.full_like(cache.offset, P), cache.window)
        self.lm.transformer.step(x, view)
        cache.keep[rows, P : P + used] = True

    # ------------------------------------------------------------------------------ streaming
    @torch.no_grad()
    def step(
        self,
        user_codes: Tensor | None,
        text: Tensor | None = None,
        agent_codes: Tensor | None = None,
        text_mode: Tensor | None = None,
    ) -> StepOutput | None:
        """Consume user frame `n` (`[B, 8]`, None = silence) and return agent frame `n - max_delay`
        (None while that frame is still part of the prompt). `text` / `agent_codes` optionally
        force the agent side of frame `n` (teacher forcing, scripted text); `text_mode[B]`
        (`TEXT_FREE` / `TEXT_FORCE` / `TEXT_SPEAK`, default: force every row) applies `text` per row."""
        self._set_slot()
        self._user.copy_(self._silence if user_codes is None else user_codes)
        if text is not None:
            self._text.copy_(text.view(-1, 1))
        if text_mode is None:
            self._text_mode.fill_(TEXT_FREE if text is None else TEXT_FORCE)
        else:
            self._text_mode.copy_(text_mode.view(-1, 1))
        self._force_agent.fill_(agent_codes is not None)
        if agent_codes is not None:
            self._agent.copy_(agent_codes)
        self._speaker_active.fill_(self.step_idx - 1 - self.M >= self.prompt_frames)
        if self._graph is None:
            self._step()
        else:
            self._graph.replay()
        frame = self.step_idx - self.M
        self.step_idx += 1
        if frame < self.prompt_frames:
            return None
        out = self._out.clone()
        return StepOutput(text=out[:, 0], audio=out[:, 1:], frame=frame)

    @property
    def last_text(self) -> Tensor:
        """`[B]` text token of the frame the last `step` generated (`StepOutput` emits it together
        with its audio one step later; read this to react to the text without that delay)."""
        return self.window[:, 0, self.M]

    def _step(self) -> None:
        """One frame, entirely on device with static shapes (this is what the graph captures)."""
        M, G = self.M, self.G
        window, forced = self.window.view(self.batch_size, -1), self.forced.view(self.batch_size, -1)
        window[:, self._user_idx] = self._user
        forced.index_fill_(1, self._user_idx, True)
        for idx, value, on in (
            (self._text_idx, self._text, self._text_mode == TEXT_FORCE),
            (self._agent_idx, self._agent, self._force_agent),
        ):
            window[:, idx] = torch.where(on, value, window[:, idx])
            forced[:, idx] |= on
        tokens = self._core(self.window[:, :, M], self.window[:, :G, M + 1], self.forced[:, :G, M + 1])
        self.window[:, :G, M + 1] = tokens
        self.forced[:, :G, M + 1] = True
        self._out.copy_(window[:, self._emit_idx])
        # Slide the window by one row.
        self.window[:, :, :-1] = self.window[:, :, 1:].clone()
        self.forced[:, :, :-1] = self.forced[:, :, 1:].clone()
        self.forced[:, :, -1] = False

    def _core(self, in_row: Tensor, target: Tensor, target_forced: Tensor) -> Tensor:
        lm, s, G = self.lm, self.sampling, self.G
        speaker = None
        if self.speaker_cache is not None:
            frame = self.window[:, self._speaker_streams, self._speaker_cols]
            speaker = lm.speaker.step(frame, self._speaker_active, self.speaker_cache)
        h = lm.temporal_step(in_row[:, None], self.cache, speaker=speaker)[:, 0]
        tok = sample(lm.text_head(h), s.text_temperature, s.text_top_k)
        speak = (self._text_mode[:, 0] == TEXT_SPEAK) & (tok != TEXT_PAD) & (tok != TEXT_EPAD)
        tok = torch.where(speak, self._text[:, 0], tok)
        tok = torch.where(target_forced[:, 0], target[:, 0], tok)
        out = [tok]
        proj = lm.depth.project(h, G - 1)  # all agent steps' input projections in one GEMM
        for k in range(G - 1):
            logits = lm.depth.step(proj[k], tok, k, self.depth_cache)
            tok = torch.where(target_forced[:, k + 1], target[:, k + 1], sample(logits, s.temperature, s.top_k))
            out.append(tok)
        return torch.stack(out, dim=1)

    @torch.no_grad()
    def _capture(self) -> None:
        caches = [c for c in (self.cache, self.speaker_cache) if c is not None]
        state = [self.window, self.forced, *(t for c in caches for t in (c.pos, c.offset))]
        state += [self.cache.keep] if self.cache.keep is not None else []
        saved = [t.clone() for t in state]
        self._user.copy_(self.lm.initial[self.cfg.user_streams.start :])  # valid for any vocabulary
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):  # warm up kernels, autotuning and the allocator
            for _ in range(2):
                self._step()
        torch.cuda.current_stream().wait_stream(side)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._step()
        # Warm-up and capture advanced the state: restore it (the KV slots they wrote are masked).
        for dst, src in zip(state, saved, strict=True):
            dst.copy_(src)
