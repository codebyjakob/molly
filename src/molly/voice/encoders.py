"""The frozen pretrained models of the voice front end. None of them is ever trained or saved: the
front end runs them on its speech buffer (`molly.voice.frontend`), and training reads their outputs
from the update cache (`molly.voice.cache`).

SSL backbones (`BACKBONES`): every hidden state of a WavLM, whose per-layer statistics the voice
embedding mixes with learned weights (SUPERB-style):

    wavlm-base-plus   12 layers x 768 (the 8 GB GPU choice: 12-19 ms per update in fp16)
    wavlm-large       24 layers x 1024
    tiny              a random 2-layer WavLM, for tests
    none              no backbone

Utterance encoders (`IDENTITY`): one unit-length embedding of a whole clip. Speaker-verification
models, trained for identity and against everything else, so they carry timbre, gender, age and
accent but little of the delivery:

    redimnet2   ReDimNet2-b2 (VoxCeleb2, 192-d). Needs the `redimnet2` extra (torchaudio, scipy)
    ecapa       ECAPA-TDNN (SpeechBrain, VoxCeleb, 192-d). Needs the `ecapa` extra (speechbrain)
    wavlm-sv    WavLM x-vectors (512-d): the evaluation's speaker similarity, not a front-end branch
"""

from __future__ import annotations

import functools
from typing import ClassVar

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .vad import FRAME

# name -> (HF repo, pinned revision, transformer layers, width, per-clip input normalization)
BACKBONES: dict[str, tuple[str | None, str | None, int, int, bool]] = {
    "wavlm-base-plus": ("microsoft/wavlm-base-plus", "4c66d4806a428f2e922ccfa1a962776e232d487b", 12, 768, False),
    "wavlm-large": ("microsoft/wavlm-large", "c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c", 24, 1024, True),
    "tiny": (None, None, 2, 32, False),
    "none": (None, None, -1, 0, False),
}


@functools.cache
def _tiny_wavlm():
    from transformers import WavLMConfig, WavLMModel

    torch.manual_seed(0)
    cfg = WavLMConfig(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
        conv_dim=(32,) * 7, num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=4,
        num_buckets=32, max_bucket_distance=100,
    )  # fmt: skip
    return WavLMModel(cfg).eval()


def load_backbone(name: str) -> nn.Module:
    """The frozen SSL model `name` (float32, CPU)."""
    from transformers import WavLMModel

    if name == "tiny":
        return _tiny_wavlm()
    repo, revision, *_ = BACKBONES[name]
    return WavLMModel.from_pretrained(repo, revision=revision)


# ------------------------------------------------------------------------------ utterance encoders
class UtteranceEncoder:
    """A frozen model that embeds whole 16 kHz clips. Subclasses give `dim`, `load` (the pretrained
    model, loaded on first use) and `embed`, and may run at a lower `precision` on the GPU (weights
    and autocast). The model is kept outside any module tree: never trained, saved or moved."""

    dim: ClassVar[int]
    min_frames: ClassVar[int] = 1  # the shortest clip (80 ms frames) it embeds
    precision: ClassVar[torch.dtype] = torch.float32

    def __init__(self) -> None:
        self._model: nn.Module | None = None

    def load(self) -> nn.Module:
        raise NotImplementedError

    def embed(self, model: nn.Module, wav: Tensor) -> Tensor:
        """`model`'s embeddings `[B, dim]` of the clips `wav[B, S]`."""
        raise NotImplementedError

    def prepare(self, device: torch.device | str) -> None:
        if self._model is None:
            device = torch.device(device)
            dtype = self.precision if device.type == "cuda" else torch.float32
            self._model = self.load().to(device, dtype).eval().requires_grad_(False)

    @torch.no_grad()
    def __call__(self, wav: Tensor) -> Tensor:
        """Unit embeddings `[B, dim]` (float32) of the clips `wav[B, S]` (zero-padded to `min_frames`)."""
        self.prepare(wav.device)
        if (missing := self.min_frames * FRAME - wav.shape[-1]) > 0:
            wav = F.pad(wav, (0, missing))
        with torch.autocast("cuda", self.precision, enabled=wav.is_cuda and self.precision != torch.float32):
            return F.normalize(self.embed(self._model, wav).float(), dim=-1)


class ReDimNet2(UtteranceEncoder):
    """ReDimNet2-b2 (`PalabraAI/redimnet2`, large-margin fine-tuned on VoxCeleb2). The repo is not a
    package: torch.hub loads its code at the pinned commit, and that code its weights from the repo's
    v1.0.0 release (a pickle). Both are cached in torch.hub's directory after the first load."""

    REPO, COMMIT = "PalabraAI/redimnet2", "c5bbe0b76e37df698c403f8844e41304ceab6307"
    dim = 192

    def load(self) -> nn.Module:
        repo = f"{self.REPO}:{self.COMMIT}"
        return torch.hub.load(
            repo, "redimnet2", model_name="b2", train_type="lm", skip_validation=True, trust_repo=True, verbose=False
        )

    def embed(self, model: nn.Module, wav: Tensor) -> Tensor:
        return model(wav)  # (its mel front end takes raw audio)


class ECAPA(UtteranceEncoder):
    """ECAPA-TDNN (`speechbrain/spkrec-ecapa-voxceleb`). Built from the pinned config's two parts that
    embedding needs (fbank, TDNN), with only the TDNN's weights downloaded at the pinned revision,
    instead of SpeechBrain's `from_hparams` (which guesses a device, fetches files at `main` and links
    them into the snapshot)."""

    CHECKPOINT, REVISION = "speechbrain/spkrec-ecapa-voxceleb", "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
    dim = 192

    def load(self) -> nn.Module:
        from huggingface_hub import hf_hub_download

        tf32 = torch.backends.cuda.matmul.allow_tf32
        from speechbrain.lobes.features import Fbank  # (importing SpeechBrain turns on TF32 globally)
        from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN

        torch.backends.cuda.matmul.allow_tf32 = tf32
        tdnn = ECAPA_TDNN(  # the pinned hyperparams.yaml
            80, channels=[1024, 1024, 1024, 1024, 3072], kernel_sizes=[5, 3, 3, 3, 1], dilations=[1, 2, 3, 4, 1],
            attention_channels=128, lin_neurons=192,
        )  # fmt: skip
        path = hf_hub_download(self.CHECKPOINT, "embedding_model.ckpt", revision=self.REVISION)
        tdnn.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return nn.ModuleDict({"fbank": Fbank(n_mels=80), "tdnn": tdnn})

    def embed(self, model: nn.Module, wav: Tensor) -> Tensor:
        feats = model.fbank(wav)
        return model.tdnn(feats - feats.mean(1, keepdim=True)).squeeze(1)  # (the config's mean normalization)


class WavLMSV(UtteranceEncoder):
    """WavLM x-vectors (`microsoft/wavlm-base-plus-sv`). fp16 runs 2.3x faster than fp32 at a cosine of
    at least 0.9999 to its embeddings; its pooling needs 0.4 s (shorter clips give NaN)."""

    CHECKPOINT, REVISION = "microsoft/wavlm-base-plus-sv", "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e"
    dim, min_frames, precision = 512, 5, torch.float16

    def load(self) -> nn.Module:
        from transformers import WavLMForXVector

        return WavLMForXVector.from_pretrained(self.CHECKPOINT, revision=self.REVISION)

    def embed(self, model: nn.Module, wav: Tensor) -> Tensor:
        return model(input_values=wav).embeddings


IDENTITY: dict[str, type[UtteranceEncoder]] = {"redimnet2": ReDimNet2, "ecapa": ECAPA}
