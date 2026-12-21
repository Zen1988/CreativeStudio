# Song timing analysis

The tested local environment contains stable-ts 2.19.1, openai-whisper 20250625,
Demucs 4.1.0, safetensors, soundfile and opencc-python-reimplemented 0.1.7.
No model weights are downloaded automatically. Defaults reuse
`~/.cache/whisper/large-v3.pt` and the vocals-specialist `04573f0d.safetensors`
in the cached `adefossez/HTDemucs-ft` snapshot. Model constructor arguments are
read from safetensors metadata and validated against HTDemucs; arbitrary classes
are not imported. Override paths in `music_analysis` in Studio configuration:

```json
{"music_analysis": {
  "python": "C:/path/to/ComfyUI/.venv/Scripts/python.exe",
  "demucs_model": "C:/path/to/04573f0d.safetensors",
  "whisper_model": "C:/path/to/large-v3.pt",
  "voice_gender_model": ""
}}
```

The isolated worker runs on the serialized Studio GPU queue and releases model
memory when it exits. Vocal stems and raw alignments are cached under the project
`audio_analysis` directory; logs and real phase progress are in each job folder.
Each aligned lyric line is also tagged with `vocal_gender` (`female`, `male`,
`duet`, or `uncertain`) using either a pinned local HuggingFace audio classifier
(`voice_gender_model`, offline only) or the built-in acoustic pitch/formant
analyzer on the isolated vocal stem. Ambiguous lines are flagged for review so
you can confirm or override the singer gender before planning.
Supplied timestamps split the song into anchored windows. Unreliable alignments
are checked against acoustic word transcription; reliable existing timing is
preserved across repeated refrains to avoid jumps into a later chorus.

Singing, quiet words and long held notes remain difficult. Vocal detection can
include spoken samples, humming or separation leakage. Section labels derived
from lyric repetition are proposals, not a trained musical-form classifier.
Listen, correct boundaries/labels as needed, then approve the map. Flagged lines
require explicit acknowledgement. Planning uses only the approved map; changing
that map makes existing shot timing stale and requires a reviewed storyline revision.

Sources: [HTDemucs-ft model metadata](https://huggingface.co/adefossez/HTDemucs-ft)
and [stable-ts alignment](https://github.com/jianfch/stable-ts#alignment).
