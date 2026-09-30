"""`sva` command: offline full-duplex inference on a user recording (like PersonaPlex's offline.py)."""

from __future__ import annotations

import argparse
import json

import torch


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run PersonaPlex/Moshi full-duplex inference on a WAV file."
    )
    parser.add_argument(
        "--input", required=True, help="user audio (any format soundfile reads)"
    )
    parser.add_argument(
        "--output",
        required=True,
        help="agent audio WAV to write (same length as input)",
    )
    parser.add_argument("--output-text", help="optional JSON file for the agent text")
    parser.add_argument(
        "--voice", default="NATF2.pt", help="preset name (e.g. NATM1.pt), .pt/.wav path"
    )
    parser.add_argument(
        "--role",
        default="You are a wise and friendly teacher. Answer questions or provide advice in a clear and engaging way.",
    )
    parser.add_argument(
        "--repo", default="nvidia/personaplex-7b-v1", help="HF repo or local directory"
    )
    parser.add_argument(
        "--lm-weights", help="local LM checkpoint (reference key layout)"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--no-cuda-graph", action="store_true")
    args = parser.parse_args()

    from pathlib import Path

    from .chat import DuplexChat, save_audio
    from .config import personaplex_7b
    from .loaders import load_lm, load_mimi, load_text_tokenizer, personaplex_voices
    from .sampling import SamplingConfig

    if args.seed is not None:
        torch.manual_seed(args.seed)
    # Inference never needs the user-stream depth steps: an 8-step model is ~0.7B params lighter.
    lm = load_lm(
        args.lm_weights or args.repo, cfg=personaplex_7b(dep_q=8), device=args.device
    )
    mimi = load_mimi(args.repo, device=args.device)
    tokenizer = load_text_tokenizer(args.repo)
    sampling = SamplingConfig.greedy() if args.greedy else SamplingConfig()
    chat = DuplexChat(
        lm, mimi, tokenizer, sampling, cuda_graph=False if args.no_cuda_graph else None
    )

    voice = Path(args.voice)
    if not voice.exists():
        voice = personaplex_voices(args.repo) / args.voice
    chat.start(voice=voice, role=args.role)
    wav, text = chat.respond(args.input)
    save_audio(args.output, wav)
    if args.output_text:
        Path(args.output_text).write_text(
            json.dumps({"text": text}, ensure_ascii=False)
        )
    print(text)
