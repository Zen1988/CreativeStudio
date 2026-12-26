# Production guide

See [installation, models and testing](../README.md) to set up the standalone application.
The default [Studio address](http://127.0.0.1:8768/) uses port **8768**. ComfyUI usually uses **8188**.

## Film director

Open a production with published bibles and a locked song map or voice auditions
where applicable. In **Film director**, enter a brief and choose **Direct and
render full film**. A separate draft uses the existing shot plan where available.
For new sequences Studio builds a treatment, timeline and detailed shots. A local
vision model checks starting images against published references. The Director
can repair a localized defect and review the result while preserving the rest
of the frame. It scans every video frame and can keep a verified prefix when
only the later part needs another take. Independent scenes can continue while
a shot is held. See the [repair workflow](../README.md#director-repair-workflow)
and [model folders](../README.md#model-and-folder-checklist).

**Watch a take** defaults to current results. Choose **Review → Earlier versions**
to inspect replaced or withdrawn media, including a previously passed opening.
Use **Find installed models** to choose a replacement for that cut.
Review the assembled MP4, request a retake or sign off on that exact file.
The manual shot approval workflow has its own release checks.

For a draft physical character, save the design fields and choose **Direct
character views**. Local-only mode retries with a second installed image model
when available. Clear **Local only** before generation to get a prompt for a
failed view. Copy it manually, save the returned image and enter its path to
check it and resume the remaining angles.

## Included now

- Dialogue, silent-story and music-video intake. Music intake asks about lyrics
  and supplied/generated audio before visual planning.
- For supplied lyrics: local HTDemucs vocal separation, Whisper large-v3 forced
  alignment, acoustic-transcription refinement of weak lines, and editable line
  timestamps. Standalone/LRC timing cues constrain alignment windows. Traditional
  and simplified Chinese are normalized only for matching; the supplied text is
  kept verbatim. Repeated lyric blocks propose chorus sections; verse/bridge,
  intro/outro and vocal/instrumental regions are reviewable candidates.
  Song-map approval precedes lyric-aware planning. Shot slots follow lyric and
  section boundaries, use variable 1–8 second durations and carry the actual lyric
  text into storyline/detail prompts. Existing plots are retained as guides when
  the user requests a timing-aware revision; they are never silently labelled synced.
- Evidence-backed extraction and persisted clarification answers.
- Character, location, prop, mechanism and style records; imported/generated
  reference candidates; explicit approval and immutable approved snapshots.
- Locked voice auditions: exact installed Windows voice, a supplied sample with
  a local VoxCPM2 model, or a configured reference-speech ComfyUI graph. Source
  recordings are copied and hashed. Local speech weights and custom voice
  workflow fingerprints are checked before generation. Voice settings are frozen
  with the approved character; there is no substitute-voice fallback.
- Short-shot planning with cast, outfits, positions, held props, mechanism states,
  dialogue and incoming/outgoing continuity validation.
- Full-timeline storyline planning first: per-shot story summaries, fixed timeline
  slots, approved locations/cast, individual review, manual edits and AI replacement.
  Music timelines cover the supplied track to the nearest video frame. A constrained
  schema requires every shot ID in order; a single opening is rejected for a long track.
  Storyline generation checkpoints batches of eight instead of requesting a whole
  long video in one response. A retry can recover complete validated shots from a
  truncated response or saved checkpoint; blank descriptions are never accepted.
  After storyline approval, resumable batches of four build detailed production shots.
  Replacing an unaccepted beat preserves unaffected storyline approvals and earlier
  detailed shots; dependent later details are rebuilt. Individual production-shot
  approvals or whole-plan approval precede rendering.
- Klein image-reference conditioning and LTX I2V rendering. Continue shots use
  nine actual preceding clip frames through the native LTX I2V in-place input;
  repeated context is trimmed. This is an experimental multi-frame guide, not a
  claim of raw-latent or native audio-context continuation.
- Locked speech or source-music audio is used in the final clips. Automatic
  lip-sync verification is not implemented; review it with the clip.
- SQLite-backed jobs, one worker per data root, deterministic ComfyUI prompt IDs,
  reconciliation after lost responses, bounded render attempts and protected
  canonical assets. A browser timeout does not erase a submitted job.
- **Run automatically until review** advances through eligible jobs. It stops
  for unanswered questions, asset/voice approval, keyframe approval, clip review,
  uncertain submissions, or failed jobs. Review cannot be bypassed accidentally.
- The manual shot workflow checks duration and audio and provides start,
  middle and end review frames. Its optional vision workflow can request
  bounded retries. Published character identities and final approval remain
  under your control.
- Export of accepted clips and a production manifest. The manifest references
  managed local assets/jobs; it is not yet a portable project archive.

## Your own voice

Set `voxcpm_python` to the environment containing VoxCPM and `voxcpm_model` to a
complete local VoxCPM2 model directory. Automatic downloads are disabled by this
adapter. In the character card select **My sample · local VoxCPM2**, give the
reference recording path and optional exact transcript, and save. The app copies
and hashes the sample, fingerprints local model files, and creates a voice
audition. Approve the audition, then publish the character bible.

The same approved voice/profile is reused after restarting the app. Sampling and
delivery may still vary; a locked profile does not guarantee identical waveforms
or perfect pronunciation. Accents/language are reviewed against the audition;
they are not invented controls unsupported by the selected model.

## Optional workflow profiles

`profiles` entries point to exported **API prompt JSON**, not canvas workflow
JSON. Bindings are whole JSON values like `"${text}"`, never executable code.

| Profile | Available bindings | Required output |
| --- | --- | --- |
| `speech_reference` | `text`, `reference_audio`, `voice_id`, `language`, `seed` | Saved WAV/FLAC/MP3 descriptor |
| `music` | `music_prompt`, exact `lyrics`, `seed` | Saved WAV/FLAC/MP3 descriptor |
| `vision_review` | `reference_paths_json`, `frame_paths_json`, `video_path`, `shot_json`, `review_prompt` | Saved UI text containing validated review JSON |

Configure compatible local models/nodes and audition them before enabling a
profile. The application refuses an unconfigured profile. Supplied music and
Windows voices work without generated-music or cloning profiles. Sample-based
speech requires a real compatible model; the internal simulated clone test is
not evidence of its audio quality. A custom speech workflow should pin its model
files/revisions; graph fingerprints alone cannot detect externally overwritten
weights hidden behind an unchanged filename.

