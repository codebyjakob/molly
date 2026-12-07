"""Streaming full-duplex decoding.

Every 80 ms the generator receives one frame of user Mimi codes and emits one frame of agent
text + agent Mimi codes. Compared with the reference `LMGen`:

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

A model with a voice embedding (`molly.voice.embedding`) streams it eagerly, before each graph
replay: every step gives it the user's frame (codes and 24 kHz PCM), its front end and encoder run on
the frames that make an update, and the graph reads the embedding z it returns from a static buffer.
`voice_override` pins the z of chosen rows (speaker-swap interventions).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from .config import TEXT_EPAD, TEXT_PAD
from .cuda_graph import capture
from .lm import DuplexLM
from .prompts import SILENCE_TOKENS
from .sampling import SamplingConfig, sample

TEXT_FREE, TEXT_FORCE, TEXT_SPEAK = 0, 1, 2


@dataclass
class StepOutput:
    text: Tensor  # [B] text token of the emitted frame
    audio: Tensor  # [B, 8] agent Mimi codes of the emitted frame
    frame: int  # aligned frame index (counted from the start, prompt included)


# ---------------------------------------------------------------------------- KV-cache sizing
def _free_gpu_bytes(lm: DuplexLM, reserve_gb: float) -> float:
    free, _ = torch.cuda.mem_get_info(lm.device)
    free += torch.cuda.memory_reserved(lm.device) - torch.cuda.memory_allocated(lm.device)  # cached, unused
    return free - reserve_gb * 2**30


def _kv_bytes_per_frame(lm: DuplexLM) -> int:
    cfg = lm.cfg.temporal
    return 2 * cfg.num_layers * cfg.dim * lm.dtype.itemsize  # keys and values of every layer


def fit_capacity(lm: DuplexLM, batch_size: int = 1, reserve_gb: float = 0.75) -> int:
    """Longest KV cache (in frames, at most the model context) that fits in free GPU memory."""
    context = lm.cfg.temporal.context
    if lm.device.type != "cuda":
        return context
    return max(64, min(context, int(_free_gpu_bytes(lm, reserve_gb) // (batch_size * _kv_bytes_per_frame(lm)))))


def fit_batch(lm: DuplexLM, capacity: int, reserve_gb: float = 1.25, limit: int = 32) -> int:
    """Largest batch (at most `limit`) whose KV caches of `capacity` frames fit in free GPU memory."""
    if lm.device.type != "cuda":
        return limit
    return max(1, min(limit, int(_free_gpu_bytes(lm, reserve_gb) // (capacity * _kv_bytes_per_frame(lm)))))


# ---------------------------------------------------------------------------------- generator
class DuplexGenerator:
    """Stateful streaming decoder for a `DuplexLM` (all batch rows advance in lockstep).

    Window column `c` holds step-domain row `n - M - 1 + c` for the current step `n`, where
    `M = max_delay`: column `M` is the transformer input (row `n - 1`), column `M + 1` the row
    being generated. `forced` marks entries that are known (prompt, user input, past output).

    `capacity` is the KV-cache length in frames (default: the model's context, 3000 = 4 min);
    a smaller one saves memory (0.5 MB per frame for the 7B model) for shorter sessions.
    """

    def __init__(
        self,
        lm: DuplexLM,
        batch_size: int = 1,
        sampling: SamplingConfig = SamplingConfig(),
        capacity: int | None = None,
        cuda_graph: bool | None = None,
    ) -> None:
        self.lm = lm.eval()
        cfg = lm.cfg
        self.cfg, self.batch_size, self.sampling = cfg, batch_size, sampling
        self.device = dev = lm.device
        self.capacity = capacity or cfg.temporal.context  # frames of prompt + conversation
        self.M = M = cfg.max_delay
        self.W = 2 * M + 2
        self.G = G = 1 + cfg.codebooks_per_speaker  # generated streams: text + agent audio
        K, delays = cfg.num_streams, lm.delays
        with torch.no_grad():
            self.cache = lm.init_cache(batch_size, self.capacity)
            self.depth_cache = lm.depth.init_cache(batch_size, G - 1)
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
        # Static step inputs / outputs (the CUDA graph reads and writes exactly these).
        self._silence = torch.tensor(SILENCE_TOKENS, **long).expand(batch_size, -1)
        self._user = self._silence.clone()
        self._text = torch.zeros(batch_size, 1, **long)
        self._agent = torch.zeros(batch_size, G - 1, **long)
        self._text_mode = torch.zeros(batch_size, 1, **long)
        self._force_agent = torch.zeros(batch_size, 1, dtype=torch.bool, device=dev)
        self._out = torch.zeros(batch_size, G, **long)
        self.voice_state = None  # (`reset`)
        self._voice = None if lm.voice is None else torch.zeros(batch_size, *lm.voice.embed_shape, device=dev)
        # [B, dim] z heard instead of the embedding's own (where `voice_override_rows`), e.g. another
        # speaker's: the model then hears this voice whenever it would hear the user's
        self.voice_override: Tensor | None = None
        self.voice_override_rows: Tensor | None = None

        self.step_idx = 0
        self.prompt_frames = 0
        self._graph: torch.cuda.CUDAGraph | None = None
        self.reset()
        if (dev.type == "cuda") if cuda_graph is None else cuda_graph:
            self._user.copy_(lm.initial[cfg.user_streams.start :])  # valid tokens for the warm-up runs
            state = [self.window, self.forced, self.cache.pos, self.cache.offset]
            # (the KV slots written while capturing are invisible once the positions are restored)
            self._graph, _ = capture(self._step, state)

    # ------------------------------------------------------------------------------ lifecycle
    @torch.no_grad()
    def reset(self) -> None:
        """Start a new conversation (keeps the graph's allocations, so a captured graph stays valid)."""
        self.cache.reset()
        if self.lm.voice is not None:
            self.voice_state = self.lm.voice.init_state(self.batch_size)
            self._voice.zero_()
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

    # ------------------------------------------------------------------------------ streaming
    @torch.no_grad()
    def step(
        self,
        user_codes: Tensor | None,
        text: Tensor | None = None,
        agent_codes: Tensor | None = None,
        text_mode: Tensor | None = None,
        user_pcm: np.ndarray | Tensor | None = None,
    ) -> StepOutput | None:
        """Consume user frame `n` (`[B, 8]`, None = silence) and return agent frame `n - max_delay`
        (None while that frame is still part of the prompt). `text` / `agent_codes` optionally
        force the agent side of frame `n` (teacher forcing, scripted text); `text_mode[B]`
        (`TEXT_FREE` / `TEXT_FORCE` / `TEXT_SPEAK`, default: force every row) applies `text` per row.
        `user_pcm[B, 1920]`, the 24 kHz audio of the user frame, feeds a voice embedding (it needs it
        whenever `user_codes` is given)."""
        self._user.copy_(self._silence if user_codes is None else user_codes)
        if self.voice_state is not None:
            if user_pcm is None and user_codes is not None:
                raise ValueError("this model's voice embedding reads audio: pass the user's PCM")
            z = self.lm.voice.step(self._user, user_pcm, self.voice_state)
            if self.voice_override is not None:
                rows = self.voice_override_rows & (z.flatten(1) != 0).any(-1)  # (heard only when the user's would be)
                mask = rows.view(-1, *(1,) * (z.dim() - 1))
                z = torch.where(mask, self.voice_override.to(z.device), z)
            self._voice.copy_(z)
        if text is not None:
            self._text.copy_(text.view(-1, 1))
        if text_mode is None:
            self._text_mode.fill_(TEXT_FREE if text is None else TEXT_FORCE)
        else:
            self._text_mode.copy_(text_mode.view(-1, 1))
        self._force_agent.fill_(agent_codes is not None)
        if agent_codes is not None:
            self._agent.copy_(agent_codes)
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
        tokens = self._generate(self.window[:, :, M], self.window[:, :G, M + 1], self.forced[:, :G, M + 1])
        self.window[:, :G, M + 1] = tokens
        self.forced[:, :G, M + 1] = True
        self._out.copy_(window[:, self._emit_idx])
        # Slide the window by one row.
        self.window[:, :, :-1] = self.window[:, :, 1:].clone()
        self.forced[:, :, :-1] = self.forced[:, :, 1:].clone()
        self.forced[:, :, -1] = False

    def _generate(self, in_row: Tensor, target: Tensor, target_forced: Tensor) -> Tensor:
        """The generated streams `[B, G]` of the next row from the row before it, `in_row[B, K]`:
        sampled, except where `target_forced[B, G]` keeps the given `target`."""
        lm, s, G = self.lm, self.sampling, self.G
        h = lm.temporal_step(in_row[:, None], self.cache, voice=self._voice)[:, 0]
        tok = sample(lm.text_head(h), s.text_temperature, s.text_top_k)
        speak = (self._text_mode[:, 0] == TEXT_SPEAK) & (tok != TEXT_PAD) & (tok != TEXT_EPAD)
        tok = torch.where(speak, self._text[:, 0], tok)
        tok = torch.where(target_forced[:, 0], target[:, 0], tok)
        out = [tok]
        proj = lm.depth_project(h, G - 1, self._voice)  # all agent steps' input projections in one GEMM
        for k in range(G - 1):
            logits = lm.depth.step(proj[k], tok, k, self.depth_cache)
            tok = torch.where(target_forced[:, k + 1], target[:, k + 1], sample(logits, s.temperature, s.top_k))
            out.append(tok)
        return torch.stack(out, dim=1)
