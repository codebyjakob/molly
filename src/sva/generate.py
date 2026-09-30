"""Streaming full-duplex decoding.

Every 80 ms the generator receives one frame of user Mimi codes and emits one frame of agent
text + agent Mimi codes. Improvements over the reference `LMGen`:

* the system prompt (voice + text) is prefilled with ONE batched temporal-transformer pass
  instead of one full step (temporal + 16 depth steps) per prompt frame;
* only the 8 agent depth steps run per frame: user codebooks are always given, and depth
  steps are causal, so steps 8..15 can never influence the agent tokens;
* the whole per-frame compute (temporal step, text sampling, depth loop) is one CUDA graph.

Delay bookkeeping uses a small sliding window of token rows in the *step* domain: row `n` holds
what step `n` consumes as target, i.e. stream `s` of aligned frame `n - d_s`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .lm import DuplexLM
from .prompts import SILENCE_TOKENS
from .sampling import SamplingConfig, sample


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
    """

    def __init__(
        self,
        lm: DuplexLM,
        batch_size: int = 1,
        sampling: SamplingConfig = SamplingConfig(),
        cuda_graph: bool | None = None,
    ) -> None:
        self.lm = lm.eval()
        cfg = lm.cfg
        self.cfg, self.batch_size, self.sampling = cfg, batch_size, sampling
        self.device = lm.text_head.weight.device
        self.M = cfg.max_delay
        self.W = 2 * self.M + 2
        self.G = 1 + cfg.codebooks_per_speaker  # generated streams: text + agent audio
        self.delays = torch.tensor(cfg.delays, device=self.device)
        self.user_streams = torch.tensor(list(cfg.user_streams), device=self.device)
        self.agent_streams = torch.tensor(list(cfg.agent_streams), device=self.device)
        self._silence = torch.tensor(SILENCE_TOKENS, device=self.device).expand(
            batch_size, -1
        )
        K = cfg.num_streams
        with torch.no_grad():
            self.state = lm.init_state(batch_size)
            self.depth_cache = lm.depth.init_cache(batch_size)
        self.window = torch.zeros(
            batch_size, K, self.W, dtype=torch.long, device=self.device
        )
        self.forced = torch.zeros(
            batch_size, K, self.W, dtype=torch.bool, device=self.device
        )
        self.step_idx = 0
        self.prompt_frames = 0
        self._graph: torch.cuda.CUDAGraph | None = None
        self.reset()
        if (self.device.type == "cuda") if cuda_graph is None else cuda_graph:
            self._capture()

    # ------------------------------------------------------------------------------ lifecycle
    @torch.no_grad()
    def reset(self) -> None:
        """Start a new conversation (keeps allocations, so a captured graph stays valid)."""
        self.state.reset()
        K, M = self.cfg.num_streams, self.M
        self.window.copy_(self.lm.initial.view(1, K, 1).expand_as(self.window))
        self.forced.zero_()
        self.forced[:, :, : M + 1] = True  # rows < 0: initial tokens
        for t in range(
            M + 1
        ):  # rows 0..M: streams delayed past row t still hold the initial token
            self.forced[:, :, M + 1 + t] = self.delays > t
        self.step_idx = 0
        self.prompt_frames = 0

    # -------------------------------------------------------------------------------- prompts
    @torch.no_grad()
    def prefill(self, frames: Tensor) -> None:
        """Teacher-force aligned `frames[(B,) K, P]` (every stream known, e.g. the system prompt)
        with a single transformer pass. Frames prefilled this way are never emitted."""
        B, K, M, W = self.batch_size, self.cfg.num_streams, self.M, self.W
        frames = frames.to(self.device).long().expand(B, K, -1).contiguous()
        P = frames.shape[-1]
        if P == 0:
            return
        ext = torch.cat(
            (self.window, self.lm.initial.view(1, K, 1).expand(B, K, P)), dim=2
        )
        ext_forced = torch.cat((self.forced, self.forced.new_zeros(B, K, P)), dim=2)
        cols = (M + 1 + torch.arange(P, device=self.device))[None, :] + self.delays[
            :, None
        ]
        cols = cols.expand(B, K, P).contiguous()
        ext.scatter_(2, cols, frames)
        ext_forced.scatter_(2, cols, True)
        if not bool(ext_forced[:, :, M : M + P].all()):
            raise ValueError(
                "prefill needs every stream of the rows it feeds; a previous step left "
                "delayed agent tokens pending (prefill before streaming instead)"
            )
        self.lm.temporal_step(ext[:, :, M : M + P].transpose(1, 2), self.state)
        self.window.copy_(ext[:, :, P : P + W])
        self.forced.copy_(ext_forced[:, :, P : P + W])
        self.step_idx += P
        self.prompt_frames = self.step_idx

    @torch.no_grad()
    def prefill_embeddings(
        self,
        embeddings: Tensor,
        input_row: Tensor,
        target_row: Tensor,
        target_forced: Tensor,
    ) -> None:
        """Replay precomputed input embeddings `[(B,) N, D]` (PersonaPlex `voices/*.pt`) and set
        the token rows the next step reads (see `sva.loaders.load_voice_embeddings`)."""
        B, M = self.batch_size, self.M
        emb = embeddings.to(self.device, self.lm.text_head.weight.dtype)
        emb = emb.expand(B, *emb.shape[-2:])
        self.lm.temporal_step(None, self.state, embeddings=emb)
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
    ) -> StepOutput | None:
        """Consume user frame `n` (`[B, 8]`, None = silence) and return agent frame `n - max_delay`
        (None while that frame is still part of the prompt). `text` / `agent_codes` optionally
        force the agent side of frame `n` (teacher forcing, scripted text)."""
        M, G = self.M, self.G
        self._write(
            self.user_streams, self._silence if user_codes is None else user_codes
        )
        if text is not None:
            self._write(self.delays.new_zeros(1), text.view(-1, 1))
        if agent_codes is not None:
            self._write(self.agent_streams, agent_codes)
        out = self._run_core(
            self.window[:, :, M], self.window[:, :G, M + 1], self.forced[:, :G, M + 1]
        )
        self.window[:, :G, M + 1] = out
        self.forced[:, :G, M + 1] = True

        frame = self.step_idx - M
        result = None
        if frame >= self.prompt_frames:
            tokens = self.window[
                :, torch.arange(G, device=self.device), 1 + self.delays[:G]
            ]
            result = StepOutput(text=tokens[:, 0], audio=tokens[:, 1:], frame=frame)
        # Slide the window by one row.
        self.window[:, :, :-1] = self.window[:, :, 1:].clone()
        self.forced[:, :, :-1] = self.forced[:, :, 1:].clone()
        self.forced[:, :, -1] = False
        self.step_idx += 1
        return result

    def _write(self, streams: Tensor, values: Tensor) -> None:
        """Place aligned frame `n` of `streams` at their delayed rows."""
        cols = self.M + 1 + self.delays[streams]
        self.window[:, streams, cols] = values.to(self.device).long()
        self.forced[:, streams, cols] = True

    # ------------------------------------------------------------------------ per-frame core
    def _core(self, in_row: Tensor, target: Tensor, target_forced: Tensor) -> Tensor:
        lm, s = self.lm, self.sampling
        h = lm.temporal_step(in_row[:, None], self.state)[:, 0]
        tok = sample(lm.text_head(h), s.text_temperature, s.text_top_k)
        tok = torch.where(target_forced[:, 0], target[:, 0], tok)
        out = [tok]
        for k in range(self.G - 1):
            logits = lm.depth.step(h, tok, k, self.depth_cache)
            tok = torch.where(
                target_forced[:, k + 1],
                target[:, k + 1],
                sample(logits, s.temperature, s.top_k),
            )
            out.append(tok)
        return torch.stack(out, dim=1)

    def _run_core(self, *inputs: Tensor) -> Tensor:
        if self._graph is None:
            return self._core(*inputs)
        for dst, src in zip(self._static_in, inputs):
            dst.copy_(src)
        self._graph.replay()
        return self._static_out.clone()

    @torch.no_grad()
    def _capture(self) -> None:
        M, G = self.M, self.G
        self._static_in = (
            self.window[:, :, M].clone(),
            self.window[:, :G, M + 1].clone(),
            self.forced[:, :G, M + 1].clone(),
        )
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):  # warm up kernels / allocator outside the graph
            for _ in range(2):
                self._core(*self._static_in)
        torch.cuda.current_stream().wait_stream(side)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._static_out = self._core(*self._static_in)
        self.reset()  # the warm-up advanced the KV state
