"""Voice grounding: what the duplex model hears about *who* is speaking and *how*, as one embedding.

The user's audio reaches the LM as Mimi codes, which carry what was said far better than who said it.
A voice embedding `z` (512-d) of the user's speech so far conditions the LM next to them:

    vad         a causal speech gate: automatic gain control + Silero VAD, one probability per frame
    physics     exact signal descriptors per 80 ms frame (level, F0, voice quality, rhythm) and their
                statistics over a window (`u_phys`)
    encoders    the frozen pretrained models: a WavLM backbone and utterance encoders (ReDimNet2, ECAPA)
    frontend    the speech-gated buffer: only active user speech is kept (12 s), frozen in silence and
                during agent replies; every 12 active frames and at each utterance's end, one update:
                WavLM layer statistics, `u_phys` of the whole buffer and its last 3.5 s, the encoders'
                embeddings, and how much speech the buffer holds
    embedding   the trainable part: per-branch standardization, learned WavLM layer mixing, a fusion
                MLP -> z (`VoiceEncoder`); zero-initialized gated FiLM in upper temporal layers and a
                depth-decoder bias (`VoiceEmbedding`, attached to the LM as `lm.voice`)
    cache       every update of a token dataset (`molly voice embed`): training never runs the front end
    clips       single clips in several views with verified facts and physical targets (`molly voice clips`)
    prealign    the fusion MLP alone, contrastive to text descriptions of the clips (`molly voice prealign`)
    probe       linear probes of the branches and of z (`molly voice probe`)
    checks      causal checks of a trained adapter (`molly voice diagnose`) and streaming latency (`bench`)

The embedding is a fixed-size vector: it costs the LM a few small matrix products per layer it enters,
and with z = 0 (no speech heard yet) the model is exactly its base.
"""
