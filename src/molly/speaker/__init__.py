"""Speaker-aware fine-tuning: teach the duplex model to describe the user's voice when asked.

    molly speaker download --root ~/datasets/tears                    # EARS, TIMIT, VoxCeleb2 (~75 GB)
    molly speaker build --root ~/datasets/tears --out data/speaker    # profiles -> ... -> tokens
    molly train --data data/speaker/tokens/train/voice:0.5,... --quant --lora-rank 16 --user-weight 0
    molly speaker eval --data data/speaker --adapter runs/x/adapter.safetensors --out runs/x/eval

Pipeline: `corpora` (TEARS metadata + audio) -> `profiles` (labels, measures, speaker-disjoint
split) -> `text` (questions, template answers) -> `plan` (conversation mix) -> `channel` (the
user's audio) -> `render` (PersonaPlex plays each plan, `molly.simulate`) -> `build` (token
datasets); `evaluate` scores a fine-tuned model against the held-out speakers.
"""
