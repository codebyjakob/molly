"""`molly` command line: live (voice chat), chat (offline), prepare, train, eval, speaker, voice, quantize, export."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import types
import typing
from pathlib import Path


# ----------------------------------------------------------------------------------- commands
def _start_chat(args, max_frames: int | None = None):
    """Load the LM (+ adapter), Mimi and tokenizer, and prefill the voice / role system prompt.
    `max_frames` caps the KV cache (default: as much of the context as fits in GPU memory)."""
    import torch

    from .chat import DuplexChat
    from .checkpoint import load_inference_lm, load_mimi, load_text_tokenizer, personaplex_voices
    from .sampling import SamplingConfig

    if args.seed is not None:
        torch.manual_seed(args.seed)
    # int4 when asked, or automatically when the dense model would not fit (< 24 GB).
    quant = None if args.quant == "auto" else args.quant == "int4"
    lm = load_inference_lm(args.lm_weights or args.repo, args.device, quant, args.adapter, not args.no_cache)
    sampling = SamplingConfig.greedy() if args.greedy else SamplingConfig()
    mimi, tokenizer = load_mimi(args.repo, device=args.device), load_text_tokenizer(args.repo)
    graphs = False if args.no_cuda_graph else None
    chat = DuplexChat(lm, mimi, tokenizer, sampling, capacity=max_frames, cuda_graph=graphs)
    voice = Path(args.voice)
    if not voice.exists():
        voice = personaplex_voices(args.repo) / args.voice
    chat.start(voice=voice, role=args.role)
    return chat


def chat(args) -> None:
    from .audio import load_audio, save_audio
    from .config import FRAME_SIZE

    user = load_audio(args.input)
    chat = _start_chat(args, max_frames=-(-len(user) // FRAME_SIZE) + 512)  # the file + prompt allowance
    wav, text = chat.respond(user)
    save_audio(args.output, wav)
    if args.output_text:
        Path(args.output_text).write_text(json.dumps({"text": text}, ensure_ascii=False))
    print(text)


def live(args) -> None:
    from .live import list_devices, run_live

    if args.list_devices:
        print(list_devices())
        return
    chat = _start_chat(args, max_frames=args.context)
    print(f"context: {chat.generator.capacity / 12.5:.0f} s")
    run_live(chat, args.input_device, args.output_device, args.record)


def prepare(args) -> None:
    from .checkpoint import load_mimi, load_text_tokenizer
    from .data import prepare_dataset

    mimi = load_mimi(args.repo, device=args.device)
    prepare_dataset(args.manifest, args.out, mimi, load_text_tokenizer(args.repo), args.max_frames)


def train(args) -> None:
    from .train import TrainConfig, train

    train(_from_dataclass(TrainConfig, args))


def _from_dataclass(cls, args):
    names = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in vars(args).items() if k in names})


def speaker_download(args) -> None:
    from .speaker.corpora import download

    download(args.root)


def speaker_build(args) -> None:
    from .speaker.build import BuildConfig, build

    build(_from_dataclass(BuildConfig, args))


def speaker_targets(args) -> None:
    from .speaker.targets import build_targets

    build_targets(args.data)


def speaker_audio(args) -> None:
    from .speaker.user_audio import write_user_audio

    write_user_audio(args.data, args.root, args.device)


def speaker_manifest(args) -> None:
    from .speaker.external import ADAPTERS, write_manifest

    kwargs = {}
    if args.corpus in ("commonvoice", "paraspeechcaps", "librittsp"):
        kwargs["max_clips"] = args.max_clips
    if args.corpus == "paraspeechcaps":
        kwargs["sources"] = dict(s.split("=", 1) for s in args.source)
    if args.corpus == "librittsp":
        if not args.audio:
            raise SystemExit("librittsp needs --audio (the LibriTTS-R root)")
        kwargs["audio"] = args.audio
    n = write_manifest(ADAPTERS[args.corpus](args.path, **kwargs), args.out)
    print(f"{n} clips -> {args.out}")


def speaker_import(args) -> None:
    from .speaker.external import import_corpus

    n = import_corpus(args.data, args.root, args.manifest, args.max_clips, args.test, args.dev, args.screen,
                      args.device, args.seed)  # fmt: skip
    print(f"{n} clips added to {args.data}")


def speaker_audit(args) -> None:
    from .speaker.audit import export, score

    if args.score:
        print(json.dumps(score(args.out), indent=1))
    else:
        print(f"fill in the `human` column of {export(args.out, args.sample, args.seed)}, then rerun with --score")


def speaker_repair(args) -> None:
    from .speaker.repair import repair

    repair(args.data, args.out)


def speaker_eval(args) -> None:
    from .speaker.evaluate import SpeakerEvalConfig, evaluate_speaker

    report = evaluate_speaker(_from_dataclass(SpeakerEvalConfig, args))
    if not report:
        print(f"stopped after {args.stop_after}: rerun without --stop-after to continue")
        return
    heads = ("all", "acoustic", "metadata")  # (the per-attribute and per-condition tables are in the report)
    summary = {}
    for variant in ("majority", "finetuned", "base"):
        if r := report.get(variant):
            summary[variant] = {k: r[k] for k in ("replied", "consistency", "leakage", "latency_median_s") if k in r}
            summary[variant]["selective"] = {k: r["selective"][k] for k in heads if k in r.get("selective", {})}
    if "paired_finetuned_vs_base" in report:
        summary["paired_finetuned_vs_base"] = report["paired_finetuned_vs_base"]
    print(json.dumps(summary, indent=1))
    print(f"full report: {Path(args.out) / 'speaker.json'}")


def voice_embed(args) -> None:
    from .voice.cache import write_voice_caches

    write_voice_caches(args.data, args.voice, args.device, args.batch_size)


def voice_clips(args) -> None:
    from .voice.clips import ClipsConfig, build_clips

    build_clips(_from_dataclass(ClipsConfig, args))


def voice_prealign(args) -> None:
    from .voice.prealign import PrealignConfig, prealign

    print(json.dumps(prealign(_from_dataclass(PrealignConfig, args)), indent=1))


def voice_probe(args) -> None:
    from .voice.probe import print_report, probe

    report = probe(args.data, args.voice, tuple(float(s) for s in args.heard.split(",")), args.encoder)
    print_report(report)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))


def voice_vad_check(args) -> None:
    from .voice.checks import dump, vad_check

    thresholds = tuple(float(t) for t in args.thresholds.split(","))
    dump(vad_check(args.data, args.root, args.vad, thresholds, args.clips, args.seed, args.margin), args.out)


def voice_diagnose(args) -> None:
    import torch

    from .checkpoint import load_inference_lm, load_lm, load_text_tokenizer
    from .lora import load_lora
    from .voice.checks import diagnose, dump

    if getattr(args, "quant", False):
        lm = load_inference_lm(args.repo, device=args.device, quant=True, adapter=args.adapter).eval()
    else:
        lm = load_lm(args.repo, device=args.device, dtype=torch.bfloat16, dep_q=8).eval()
        load_lora(lm, args.adapter)
    tokenizer = load_text_tokenizer(args.repo)
    dump(diagnose(lm, args.data, args.batches, args.batch_size, args.seq_len, args.seed, tokenizer), args.out)


def voice_bench(args) -> None:
    from .voice.checks import bench, dump, frontend_bench

    if args.frontend_only:
        dump(frontend_bench(args.voice, args.device, args.seconds, args.audio), args.out)
    else:
        quant = None if args.quant == "auto" else args.quant == "int4"
        voice = None if args.adapter else args.voice
        dump(bench(args.adapter, args.repo, args.device, args.seconds, args.audio, quant, voice), args.out)


def evaluate(args) -> None:
    from .evaluate import EvalConfig, evaluate

    report = evaluate(_from_dataclass(EvalConfig, args))
    print(json.dumps({k: v for k, v in report.items() if k != "config"}, indent=1))


def quantize(args) -> None:
    import torch

    from .checkpoint import load_lm, save_lm
    from .config import PRESETS
    from .quant import QuantConfig

    cfg = PRESETS[args.model]() if args.model else None
    lm = load_lm(args.source, cfg, args.device, torch.bfloat16, QuantConfig(group_size=args.group_size), args.dep_q)
    save_lm(lm, args.out)


def export(args) -> None:
    import torch
    from safetensors.torch import save_file

    from .checkpoint import export_lm_state_dict, load_lm
    from .lora import load_lora, merge_lora_

    lm = load_lm(args.base, device=args.device, dtype=torch.bfloat16)
    load_lora(lm, args.adapter)
    merge_lora_(lm)
    save_file(export_lm_state_dict(lm), args.out)


# ------------------------------------------------------------------------------------- parser
def _add_dataclass_args(parser: argparse.ArgumentParser, cls) -> None:
    """One `--flag` per dataclass field (`--no-flag` for booleans), typed from the annotation."""
    hints = typing.get_type_hints(cls)
    for f in dataclasses.fields(cls):
        tp = hints[f.name]
        optional = isinstance(tp, types.UnionType) and type(None) in tp.__args__
        base = next(a for a in tp.__args__ if a is not type(None)) if optional else tp
        flag = "--" + f.name.replace("_", "-")
        required = f.default is dataclasses.MISSING
        if base is bool:
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
        else:
            convert = (lambda s, b=base: None if s.lower() == "none" else b(s)) if optional else base
            parser.add_argument(flag, type=convert, required=required, default=None if required else f.default)


def load_dotenv(path: str | Path = ".env") -> None:
    """`KEY=value` lines of `path` into the environment (API keys); set variables win."""
    path = Path(path)
    if path.is_file():
        for line in path.read_text().splitlines():
            key, sep, value = line.strip().partition("=")
            key = key.removeprefix("export ").strip()
            if sep and key and not key.startswith("#"):
                os.environ.setdefault(key, value.strip().strip("'\""))


def main() -> None:
    from .prompts import DEFAULT_ROLE

    # Fewer fragmentation OOMs on small GPUs; must be set before CUDA initializes.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    load_dotenv()
    parser = argparse.ArgumentParser(prog="molly", description="Full-duplex speech LM (Moshi / PersonaPlex).")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_model_args(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--voice", default="NATF2.pt", help="preset (NATF0-3, NATM0-3, VARF0-4, VARM0-4 .pt) or .pt/.wav path"
        )
        p.add_argument("--role", default=DEFAULT_ROLE, help="text prompt")
        p.add_argument("--repo", default="nvidia/personaplex-7b-v1", help="HF repo or local directory")
        p.add_argument("--lm-weights", help="local LM checkpoint (reference or molly layout)")
        p.add_argument("--adapter", help="LoRA adapter from `molly train`")
        p.add_argument("--quant", choices=("auto", "int4", "none"), default="auto")
        p.add_argument("--no-cache", action="store_true", help="do not keep an int4 copy in ~/.cache/molly")
        p.add_argument("--device", default="cuda")
        p.add_argument("--greedy", action="store_true")
        p.add_argument("--seed", type=int)
        p.add_argument("--no-cuda-graph", action="store_true")

    p = sub.add_parser("chat", help="run full-duplex inference on a recording of the user")
    p.add_argument("--input", required=True, help="user audio (any format soundfile reads)")
    p.add_argument("--output", required=True, help="agent audio WAV to write (same length as input)")
    p.add_argument("--output-text", help="optional JSON file for the agent text")
    add_model_args(p)
    p.set_defaults(fn=chat)

    p = sub.add_parser("live", help="talk to the model live through a microphone and headphones")
    add_model_args(p)
    p.add_argument("--input-device", help="microphone (index or name, see --list-devices)")
    p.add_argument("--output-device", help="headphones (index or name)")
    p.add_argument("--list-devices", action="store_true", help="print the sound devices and exit")
    p.add_argument("--context", type=int, help="KV-cache frames (default: as many as fit, up to 3000)")
    p.add_argument("--record", help="stereo WAV of the conversation (agent left, user right)")
    p.set_defaults(fn=live)

    p = sub.add_parser("prepare", help="tokenize a dialogue manifest into a training dataset")
    p.add_argument("--manifest", required=True, help="JSON lines, see `molly.data`")
    p.add_argument("--out", required=True)
    p.add_argument("--repo", default="nvidia/personaplex-7b-v1", help="source of Mimi + tokenizer")
    p.add_argument("--max-frames", type=int, help="crop examples to this many frames")
    p.add_argument("--device", default="cuda")
    p.set_defaults(fn=prepare)

    from .train import TrainConfig

    p = sub.add_parser("train", help="fine-tune (full / LoRA / QLoRA) or train from scratch")
    _add_dataclass_args(p, TrainConfig)
    p.set_defaults(fn=train)

    from .evaluate import EvalConfig
    from .speaker.build import BuildConfig
    from .speaker.evaluate import SpeakerEvalConfig

    p = sub.add_parser("eval", help="general capabilities: loss / KL drift, spoken QA, turn-taking, speech, roles")
    _add_dataclass_args(p, EvalConfig)
    p.set_defaults(fn=evaluate)

    p = sub.add_parser("speaker", help="speaker-aware fine-tuning data and evaluation (TEARS)")
    speaker = p.add_subparsers(dest="speaker_command", required=True)
    q = speaker.add_parser("download", help="fetch the EARS, TIMIT and VoxCeleb2 audio TEARS labels")
    q.add_argument("--root", required=True)
    q.set_defaults(fn=speaker_download)
    q = speaker.add_parser("build", help="profiles, questions, TTS, simulated dialogues -> token datasets")
    _add_dataclass_args(q, BuildConfig)
    q.set_defaults(fn=speaker_build)
    q = speaker.add_parser("targets", help="the user's labels in every example (`train --proxy-weight`)")
    q.add_argument("--data", required=True, help="`molly speaker build` directory")
    q.set_defaults(fn=speaker_targets)
    q = speaker.add_parser("audio", help="the user's 16 kHz audio of every example, rebuilt, checked on its codes")
    q.add_argument("--data", required=True, help="`molly speaker build` directory")
    q.add_argument("--root", required=True, help="TEARS corpora directory")
    q.add_argument("--device", default="cuda")
    q.set_defaults(fn=speaker_audio)
    q = speaker.add_parser("manifest", help="a manifest of another corpus (VCTK, L2-ARCTIC, Common Voice, ...)")
    q.add_argument("corpus", choices=("vctk", "l2arctic", "commonvoice", "paraspeechcaps", "librittsp"))
    q.add_argument("--path", required=True, help="the corpus directory (paraspeechcaps: its metadata file or dir)")
    q.add_argument("--out", required=True, help="manifest to write (JSON lines)")
    q.add_argument(
        "--max-clips", type=int, default=20, help="clips per speaker (commonvoice, paraspeechcaps, librittsp)"
    )
    q.add_argument("--source", action="append", default=[], help="paraspeechcaps: SOURCE=audio root (repeat)")
    q.add_argument("--audio", help="librittsp: the LibriTTS-R root")
    q.set_defaults(fn=speaker_manifest)
    q = speaker.add_parser("import", help="add a manifest's clips to a build (audited, measured, split, binned)")
    q.add_argument("--data", required=True, help="`molly speaker build` directory")
    q.add_argument("--root", required=True, help="TEARS corpora directory (the clips go to its clips/)")
    q.add_argument("--manifest", required=True)
    q.add_argument("--max-clips", type=int, default=20, help="clips per speaker")
    q.add_argument("--test", type=float, default=0.1, help="share of the new speakers held out for test")
    q.add_argument("--dev", type=float, default=0.05, help="share of the remaining ones for dev")
    q.add_argument("--screen", action=argparse.BooleanOptionalAction, default=True, help="ECAPA screen (`ecapa` extra)")
    q.add_argument("--device", default="cuda")
    q.add_argument("--quant", action="store_true", help="load int4 quantized base weights (for 8GB GPUs)")
    q.add_argument("--seed", type=int, default=0)
    q.set_defaults(fn=speaker_import)
    q = speaker.add_parser("audit", help="human audit of the answer parser: export a sample, then Cohen's kappa")
    q.add_argument("--out", required=True, help="a `molly speaker eval` report directory")
    q.add_argument("--sample", type=int, default=200, help="rows to export")
    q.add_argument("--score", action="store_true", help="score the filled-in audit.csv")
    q.add_argument("--seed", type=int, default=0)
    q.set_defaults(fn=speaker_audit)
    q = speaker.add_parser("repair", help="fix the token datasets of a build made by an older simulator")
    q.add_argument("--data", required=True, help="the `molly speaker build` directory to repair")
    q.add_argument("--out", required=True, help="the repaired build (shares all but the tokens with --data)")
    q.set_defaults(fn=speaker_repair)
    q = speaker.add_parser("eval", help="speaker-awareness metrics on held-out speakers")
    _add_dataclass_args(q, SpeakerEvalConfig)
    q.set_defaults(fn=speaker_eval)

    from .voice.clips import ClipsConfig
    from .voice.prealign import PrealignConfig

    p = sub.add_parser("voice", help="the voice embedding: front-end caches, pre-alignment, checks")
    voice = p.add_subparsers(dest="voice_command", required=True)
    spec_help = "voice options, e.g. branches=ssl+phys+redimnet2 (`molly.voice.embedding.VoiceConfig`; default: all)"
    q = voice.add_parser("embed", help="the voice front end's updates of every example (`train --voice`)")
    q.add_argument("--data", required=True, help="`molly speaker build` directory, or one token dataset")
    q.add_argument("--voice", default="", help=spec_help)
    q.add_argument("--batch-size", type=int, default=16, help="conversations streamed in lockstep")
    q.add_argument("--device", default="cuda")
    q.set_defaults(fn=voice_embed)
    q = voice.add_parser("clips", help="pre-alignment data: clip views through the front end, verified facts")
    _add_dataclass_args(q, ClipsConfig)
    q.set_defaults(fn=voice_clips)
    q = voice.add_parser("prealign", help="pre-align the voice encoder: descriptions, physics, identity, traits")
    _add_dataclass_args(q, PrealignConfig)
    q.set_defaults(fn=voice_prealign)
    q = voice.add_parser("probe", help="linear probes of the front end's branches (and z): attributes and identity")
    q.add_argument("--data", required=True, help="`molly speaker build` directory with the front end's caches")
    q.add_argument("--voice", default="", help=spec_help)
    q.add_argument("--encoder", help="a saved voice embedding (pre-alignment's or an adapter): probe its z too")
    q.add_argument("--heard", default="1,3,10", help="seconds of the user's speech heard, comma-separated")
    q.add_argument("--out", help="JSON report")
    q.set_defaults(fn=voice_probe)
    q = voice.add_parser("vad-check", help="speech-gate recall on quiet, noisy and whispered clips, per threshold")
    q.add_argument("--data", required=True, help="`molly speaker build` directory (profiles)")
    q.add_argument("--root", required=True, help="TEARS corpora directory")
    q.add_argument("--vad", default="hybrid", help="hybrid, silero, energy or none")
    q.add_argument("--margin", type=float, default=6.0, help="hybrid: dB above the noise floor of p = 0.5")
    q.add_argument("--thresholds", default="0.2,0.3,0.4,0.5,0.6")
    q.add_argument("--clips", type=int, default=200, help="clips per condition")
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--out", help="JSON report")
    q.set_defaults(fn=voice_vad_check)
    q = voice.add_parser("diagnose", help="teacher-forced zeroed / swapped / masked-codebook NLL and FiLM gates")
    q.add_argument("--adapter", required=True, help="adapter with a voice embedding")
    q.add_argument("--data", required=True, help="comma-separated token datasets, e.g. the dev voice,normal,replay")
    q.add_argument("--repo", default="nvidia/personaplex-7b-v1")
    q.add_argument("--batches", type=int, default=32)
    q.add_argument("--batch-size", type=int, default=4)
    q.add_argument("--seq-len", type=int, default=1024)
    q.add_argument("--device", default="cuda")
    q.add_argument("--quant", action="store_true", help="load int4 quantized base weights (for 8GB GPUs)")
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--out", help="JSON report")
    q.set_defaults(fn=voice_diagnose)
    q = voice.add_parser("bench", help="per-frame streaming latency (P50 / P95 / P99), incl. update frames")
    q.add_argument("--adapter", help="adapter with a voice embedding (else a fresh one of --voice)")
    q.add_argument("--voice", default="", help=spec_help + " (without --adapter)")
    q.add_argument("--frontend-only", action="store_true", help="time the front end alone")
    q.add_argument("--audio", help="user audio file (default: synthetic speech-like bursts)")
    q.add_argument("--seconds", type=float, default=60.0)
    q.add_argument("--repo", default="nvidia/personaplex-7b-v1")
    q.add_argument("--quant", choices=("auto", "int4", "none"), default="auto")
    q.add_argument("--device", default="cuda")
    q.add_argument("--out", help="JSON report")
    q.set_defaults(fn=voice_bench)

    p = sub.add_parser("quantize", help="save an int4 copy of an LM checkpoint (fast to load)")
    p.add_argument("--source", default="nvidia/personaplex-7b-v1")
    p.add_argument("--out", required=True)
    p.add_argument("--model", help="config preset (default: the checkpoint's own / PersonaPlex-7B)")
    p.add_argument("--dep-q", type=int, help="keep only this many depth steps (8 = inference)")
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--device", default="cuda")
    p.set_defaults(fn=quantize)

    p = sub.add_parser("export", help="merge a LoRA adapter and write a reference checkpoint")
    p.add_argument("--base", default="nvidia/personaplex-7b-v1")
    p.add_argument("--adapter", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cpu")
    p.set_defaults(fn=export)

    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
