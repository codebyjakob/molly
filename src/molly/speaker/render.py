"""Plans -> simulated conversations with a PersonaPlex model (dataset building and evaluation).

Plans sharing a system prompt (agent voice + role) are batched together, longest-first within the
group so a batch's rows end at about the same time; their user channels are assembled on worker
threads while the GPU plays the previous batch. A `listener` (`molly.ear`) hears every user
channel and writes the model notes about it; `context(plan)` is what it is told of each plan.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch import Tensor

from ..checkpoint import PERSONAPLEX_REPO, personaplex_voices, preset_voice_codes
from ..config import FRAME_RATE
from ..lm import DuplexLM
from ..mimi import Mimi
from ..prompts import build_system_prompt, wrap_system_tags
from ..sampling import SamplingConfig
from ..simulate import Simulated, Simulator, Timing
from ..tts import TTSJob
from .channel import conversation

PROMPT_FRAMES = 192  # KV-cache allowance for the system prompt (voice ~50 + role text + spacers)


class Renderer:
    def __init__(
        self,
        lm: DuplexLM,
        mimi: Mimi,
        tokenizer,
        root: str | Path,
        transcripts: dict[str, str],  # TEARS clip -> transcript
        tts: dict[TTSJob, Path],
        batch_size: int | None = None,  # None: as many conversations as fit in GPU memory
        max_seconds: float = 60.0,
        sampling: SamplingConfig = SamplingConfig(),
        timing: Timing = Timing(),
        repo: str = PERSONAPLEX_REPO,
        listener=None,
        context: Callable[[dict], object] | None = None,
    ) -> None:
        self.tokenizer, self.root = tokenizer, root
        self.transcripts, self.tts = transcripts, tts
        self.context = context or (lambda plan: None)
        # Every preset as codes, before the KV cache takes the GPU memory the inversion needs.
        presets = sorted(personaplex_voices(repo).glob("*.pt"))
        self.voices: dict[str, Tensor] = {p.stem: preset_voice_codes(lm, p) for p in presets}
        torch.cuda.empty_cache()
        capacity = PROMPT_FRAMES + int(max_seconds * FRAME_RATE)
        self.sim = Simulator(lm, mimi, batch_size, capacity, sampling, timing, listener=listener)
        self.batch_size = self.sim.batch_size

    def prompt(self, voice: str, role: str) -> Tensor:
        """Aligned system prompt: the PersonaPlex preset `voice` (as codes) and the `role` text."""
        return build_system_prompt(self.voices[voice], self.tokenizer.encode(wrap_system_tags(role)))

    def _conversation(self, plan: dict):
        return conversation(plan, self.root, self.transcripts.get(plan["clip"], ""), self.tts, self.tokenizer)

    def __call__(self, plans: list[dict], seed: int = 0) -> Iterator[list[tuple[dict, Tensor, Simulated]]]:
        """Yields one list of `(plan, prompt, simulated)` per batch."""
        groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for p in plans:
            groups[p["voice"], p["role"]].append(p)
        batches = []
        for (voice, role), group in sorted(groups.items()):
            group.sort(key=lambda p: -sum(len(t.get("say") or "") + len(t.get("reply") or "") for t in p["turns"]))
            batches += [(voice, role, group[i : i + self.batch_size]) for i in range(0, len(group), self.batch_size)]
        with ThreadPoolExecutor(4) as pool:
            pending = [pool.map(self._conversation, b) for _, _, b in batches[:2]]
            for i, (voice, role, batch) in enumerate(batches):
                conversations = list(pending[i])
                if i + 2 < len(batches):
                    pending.append(pool.map(self._conversation, batches[i + 2][2]))
                torch.manual_seed(seed + i)
                prompt = self.prompt(voice, role)
                played = self.sim.run(prompt, conversations, [self.context(p) for p in batch])
                yield [(p, prompt, s) for p, s in zip(batch, played, strict=True)]
