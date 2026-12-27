# Creative Studio

Creative Studio is a local filmmaking app for turning a story, song and visual references into a sequence of reviewed shots. It builds FLUX and LTX graphs in Python and sends them straight to ComfyUI on the same machine. You can run it without VRGameDevGirl or Creative Vault.

**Start with a short test.** Download the [editable film bible](studio/web/film-bible.docx), add pictures under the matching headings, and open **New production**. For a writing partner, add the template to a ChatGPT Project and paste the [project instructions](studio/web/ChatGPT-Project-Instructions.md) into its instructions. Replace the example story with your own. Review the resulting DOCX and the import preview before publishing any reference.

Start with the [Director workflow](#director-workflow) and [nine film skills](#director-skills). See the [Director repair workflow](#director-repair-workflow) and [model and folder checklist](#model-and-folder-checklist) to enable local image corrections and video continuation.

## Prerequisites

| Component | What to prepare |
| --- | --- |
| Studio | Windows 11 is the primary test environment. Use Python 3.10 or newer, Pillow and psutil. The Windows launcher uses PowerShell. |
| Rendering | A local ComfyUI instance serving its API on 127.0.0.1, usually port 8188. Both processes need access to the same files. |
| Nodes | ComfyUI core with the FLUX and LTX nodes used below, ComfyUI-VideoHelperSuite and ComfyUI-KJNodes. Install these two node packs in ComfyUI and restart it when idle. |
| Media | FFmpeg and FFprobe on PATH or configured by full executable path. The build needs H.264 encoding with libx264 and AAC. |
| Planning | A local instruction-following GGUF model and a compatible llama-cpp-python build in the worker Python environment. |
| Director review | A vision-capable Gemma 4 GGUF, its matching mmproj GGUF and a llama-cpp-python build that exposes Gemma4ChatHandler. Set image_quality.enabled to true. |
| Hardware | The live FLUX 3 and LTX 2.5 tests ran on an NVIDIA RTX 5090 Laptop GPU with CUDA. Model size, system memory, offloading and storage speed affect startup and generation. No minimum VRAM guarantee is implied. |

Studio reads DOCX and basic RTF directly. You can edit the template in Microsoft Word. Office software is optional for the importer.

## Install and run

From the directory containing this file, use PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item -LiteralPath studio/config.example.json -Destination studio/config.local.json
```

Create the local configuration once. Keep it private. Install your preferred compatible llama-cpp-python build in the worker environment. If you already have a working ComfyUI Python environment with that package, set `llm_python` to its full executable path. An empty value uses Studio's Python. Set `llm_model`, `image_quality.model` and `image_quality.mmproj` to full local paths. JSON paths can use forward slashes.

The local text planner counts the formatted prompt with the GGUF vocabulary before loading the weights. It reserves the requested reply plus 512 tokens and grows from `llm_context` (default 16384) up to `llm_context_max` (default 32768 or the configured starting size if larger). It respects the model's declared training length and skips growth if that length is unknown. To conserve memory, set both values to the same size.

When a whole-film treatment cannot fit, the director plans consecutive shot ranges separately and combines their direction in order. Storyline and detailed shot batches also shrink automatically. Each completed part is saved in the current job. A single indivisible input that still exceeds capacity may require a larger context or a shorter brief.

Start ComfyUI, then double-click **Start Creative Studio.cmd**. For a manual launch with the example configuration and a new local library, run the following commands instead.

```powershell
.\.venv\Scripts\python.exe -m studio.preflight --config studio/config.local.json
.\.venv\Scripts\python.exe -m studio --config studio/config.local.json --data studio_data --port 8768
```

Open [Creative Studio at http://127.0.0.1:8768/](http://127.0.0.1:8768/). **8768** is the default Studio port for the desktop launchers, Python server and ComfyUI bridge. The ComfyUI API uses **8188** by default. Change `comfy_url` only when the ComfyUI address changes. The desktop launcher can start Comfy Desktop if installed.

For an existing production, use the launcher with your [local settings](#optional-comfyui-launcher). A direct `python -m studio` command needs your actual `--config` and `--data` paths. Pointing it at an empty library will hide your existing projects from that instance. Keep one Studio process per library and one active production per shared GPU.

### macOS (Apple Silicon M-series)

ComfyUI and Creative Studio both run natively on Apple Silicon Macs (M1/M2/M3/M4) using **PyTorch Metal (MPS)** and Unified Memory.

```bash
brew install ffmpeg python@3.12
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
cp studio/config.macos.example.json studio/config.local.json
```

Start **ComfyUI** (either `/Applications/ComfyUI.app` Desktop or standalone `PYTORCH_ENABLE_MPS_FALLBACK=1 python main.py --force-fp16`), then double-click **Start Creative Studio.command** in Finder (or run `./studio/launch.sh`).

Key macOS differences handled automatically by Creative Studio:

- **PyTorch MPS acceleration**: HTDemucs, Whisper, Wav2Vec2 vocal-gender classification, VoxCPM2 speech cloning, Seed-VC / RVC singing voice conversion, and LoRA training automatically select `mps` with `PYTORCH_ENABLE_MPS_FALLBACK=1`.
- **LLM & Vision Director (`llama.cpp` Metal)**: Set `llm_gpu_layers` and `image_quality.gpu_layers` to `-1` (already set in `studio/config.macos.example.json`) so GGUF planning and Gemma 4 vision review run on Apple Metal.
- **Model weight precision**: NVIDIA-specific `int8-convrot` and `fp8` quantized diffusion weights may fail or fall back to CPU on MPS. Use **BF16 / FP16** or **GGUF** diffusion weights on Mac (`studio/config.macos.example.json` pre-fills BF16 names; update them to match the exact files in your ComfyUI `models/` folder).
- **LoRA training**: On macOS Apple Silicon, `bitsandbytes` (`adamw8bit` / `qfloat8`) is CUDA-only, so Creative Studio automatically switches generated LoRA configs to `device: mps`, `optimizer: adamw`, `dtype: fp16`, `quantize: false`.
- **Built-in voices & CJK fonts**: Select `macOS built-in voice (say)` in the character voice dropdown (clicking **List installed voices** lists your macOS `say` voices such as `Tingting`, `Samantha`, `Daniel`), and exact title/label rendering automatically resolves macOS system fonts (`PingFang`, `Kaiti`, `STHeiti`).

### Optional ComfyUI launcher

Copy the contents of `studio/comfy_bridge` into `ComfyUI/custom_nodes/comfyui-creative-studio`. In that installed folder, create `bridge.json` containing `{"repo":"C:/Projects/CreativeStudio"}` with the actual standalone checkout path. Keep this file outside the `web` subfolder. The bridge runs Studio with ComfyUI's Python, which needs the Studio prerequisites.

The Windows and macOS launchers and ComfyUI bridge can share an external library. Create `studio/launch.local.json` in the checkout to override the defaults. This example uses a sibling folder and keeps the default port.

```json
{
  "config": "../CreativeStudio-local/config.local.json",
  "data": "../CreativeStudio-local/library",
  "port": 8768
}
```

Use absolute paths or paths relative to the repository root. Local settings override legacy bridge settings. Explicit launcher arguments take priority. To keep a previously configured port, set `port` to that number here.

Restart ComfyUI when idle and refresh its page. The bridge publishes the selected port in `web/launcher.json` for the Creative Studio button. It reuses a running Studio with the same library. Keep the private config and production data outside the web directory.

### Setup diagnostics

**Setup** runs on page load and after ComfyUI reconnects. **Check again** refreshes the results. It checks local tools and worker packages, inspects the node registry, validates graph connections and compares the requested filenames to each loader's choices. Missing items show the config setting, model folder or node pack. Offline models appear as unverified. The check never queues a prompt, downloads weights or substitutes a model. Restart Studio after editing the configuration.

### Model files

These are the filenames for the example configuration. Put them under the corresponding ComfyUI model folders or use existing registered paths. Subfolders must match the loader's displayed names. Obtain compatible weights from their publishers under their applicable terms. Weights are excluded from this project.

| Setting | ComfyUI models folder | Example filename |
| --- | --- | --- |
| image.unet_name | diffusion_models | flux-2-klein-4b-fp8.safetensors |
| image.clip_name | text_encoders | qwen_3_4b.safetensors |
| image.vae_name | vae | flux2-vae.safetensors |
| video.diffusion_model_name | diffusion_models | ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors |
| video.clip_name1 | text_encoders | gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors |
| video.vae_name | vae | ltx-2.5-video-vae-bf16.safetensors |
| video.audio_vae_name | vae | ltx-2.5-audio-vae-bf16.safetensors |
| video.upscale_model_name | latent_upscale_models | ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors |

For **FLUX 3**, select `flux3-image-klein-int8-convrot.safetensors` with `qwen3vl_4b_bf16.safetensors` and the FLUX 2 VAE. The built-in video path supports the LTX 2.5 diffusion model with separate video and audio VAEs, two sampling passes and a 2× latent upscaler.

## Director workflow

### Prepare the cast and locations

Use **Simple** or **Advanced** in the Creative Studio header. The choice follows you in this browser, including the new production form. Changing it while viewing a production also changes how Studio prepares that production. Switching modes keeps the current cut and queued work.

- **Simple** guides you from a story and soundtrack through design review, training, filming and the finished video. **Make video** hands planning, shot generation, continuity checks and assembly to the Director once the required reviews are complete. Simple uses supplied images as references. For a story or script without pictures it extracts the cast and locations, drafts their designs and stops for review. It also prepares missing angles and full-body views for published designs. Confirming a training dataset saves it and queues training. Review the selected images and captions before confirming. Simple does not publish designs or trained weights on your behalf.
- **Advanced** opens the full directing controls, including group size, scene and shot settings, custom references and individual retakes. Choose when to generate designs, prepare views, save datasets, train, evaluate and publish. Switching modes preserves existing jobs. Use **Return waiting sets to review** to remove waiting training jobs. The current job continues and the saved datasets remain available.
- Both modes offer **Start now** for one saved set and **Queue all reviewed sets** for the remaining eligible sets. Already running, queued and up-to-date runs stay out of the batch. Keep the page open until submission finishes. The local worker runs one job at a time and automatically picks up the next, even after you close the page. Leave Studio and ComfyUI running. See **Jobs** for progress, logs and errors.

New productions start with **Prepare and review cast, locations and LoRAs before filming** checked. In an existing project, open **Before filming** to see which subjects still need work. **Make preparation optional** allows a test film without waiting for every LoRA. The review requirement for saving a training dataset still applies.

1. **Choose the source.** Import a film Bible and check its pictures and labels before publishing. In Simple, publishing the imported references allows local study generation. In Advanced, choose **Prepare missing views for the cast and locations** when ready. With a story or script instead, answer the planning questions and use **Prepare until review**. The Director can expand the story into a Bible, then pause for you to review missing designs. Published references remain the source for subsequent views.
2. **Prepare voices and sound.** For dialogue, choose or supply the character voices, listen to the auditions and approve them. For an MV, supply the track and check the song map. A performer can sing along or stay silent. Silent productions skip voice preparation.
3. **Generate coverage.** Open **Cast and location views** and choose **Prepare missing views for the cast and locations**. Use **Prepare missing full-body views** for the separate body pass. The local worker checks for FLUX 2 Klein first, then FLUX 3. **Prepare until review** can queue both passes. It stops for design and dataset decisions.
4. **Screen the drafts.** Compare each image with the original at full size. Check actual camera direction, distinctive facial structure, costume, scale, light and fixed landmarks. Use **Generate another set of views** on a subject with gaps. A changed published source invalidates its earlier studies.
5. **Review each dataset.** In **Cast and location views**, eligible generated views start checked. **Select all eligible generated views** at either end of the gallery resets unsaved sets. Saved sets keep their choices. Use a subject’s controls to change only that set. **M** identifies a master and **D** a draft. Excluded views stay unchecked. **Use recommended views** follows a saved visual review for the current version and matching image hashes, which can include originals. Without a review, angle suggestions only flag coverage. Inspect thumbnails full size and remove inconsistent views. Open **Review for LoRA** to check captions and the unique trigger, then **Confirm review & save dataset**. For a single batch, uncheck **Include set in batch** for any subject you want to defer. Check the names and counts, then use **Confirm & save selected sets**. Characters need five unique images and locations need four. The batch skips undersized sets and previously saved datasets. All included datasets are validated together. A failure leaves the whole batch unchanged. In Advanced, saving leaves training off. In Simple, the confirmation button explicitly includes training.
6. **Train, evaluate and publish.** Start a saved set individually or queue the reviewed batch. Inspect all four evaluation images for identity, structure and consistency before publishing. Required preparation blocks filming and export until the current LoRAs are published. Saving drafts and training leave the current cut intact. Publishing a new binding changes production inputs and can require a fresh cut.

| Subject | Local study pass | What to keep separate |
| --- | --- | --- |
| Visible performer | Front, both profiles, three-quarter, back, high and low portraits. Five full-body views cover front, three-quarter, both sides and back. | Keep a bright identity reference. Group hair, glasses, qipao, ivory wrap, Latin costume and nightgown variations by look. Check the same proportions under each costume. |
| Approved projected shadow | A versioned, approved outline and projection reference can stand in for a trained LoRA. The Director reuses the saved contour on a registered wall. | Keep the original plate, contour and lighting study separate. Replacing the source invalidates the lock. |
| Animal or concealed figure | Animal studies use a second full-body reference when available to help preserve markings and scale. Check the tail and ears. For concealed figures, check silhouette and contact with the ground. | Keep exposed faces out of anonymous roles. A second lighting treatment of a pose adds no new angle. |
| Projected shadow | Front, left, right, wider, high and low projection studies. | A replacement design excludes the superseded master from new training. Compare the contour against real surfaces before generating more views. |
| Location | Front, left, right, reverse, high and low studies from the published set. | Treat unseen geometry in a reverse angle as a proposal. Check entrances, paths, fixtures, time and weather. |

**Dataset checks.** Each character needs 5–100 unique images. Locations and props need 4–100. Each side must measure at least 256 pixels. Excluded drafts and design sheets cannot be selected. Keep comparison boards, composites and lighting experiments outside the identity set. Linked performance roles use the original performer's dataset. Props can be trained separately.

**Trainer setup.** The [local trainer](studio/lora_training.py) checks the verified AI Toolkit environment under `lora_training` in the local configuration. Check `python`, `toolkit` and `model_paths.<family>` with files for `base`, `text_encoder` and `vae`. Supported training families are `flux2_klein_4b` and `flux3`. Evaluation must load the adapter on the matching configured generation model. Runs below 200 steps are for testing and cannot be published.

### Director skills

Open a shooting plan and find **Film skills**. The [selector](studio/film_skills.py) always includes the first three checks. It adds the others from the shot description, explicit skill list or performance settings. The [cue library](studio/film_skills.json) supplies separate planning and review instructions. Vision judgments can still miss defects. Check the actual footage before sign-off.

| Skill | What the Director should preserve | What to check in the result |
| --- | --- | --- |
| Identity · `identity` | Portrait geometry, body proportions and the intended face visibility | Compare the jaw, cheeks, eyes and relative size at a comparable angle. Hair and age alone are weak evidence. |
| Physical logic · `logic` | Weight, contact, attachment and motivated light | Trace a tether to both endpoints or an umbrella to its handle. Confirm that any impossible effect was scripted. |
| Surroundings · `surroundings` | Layout, weather, time, paths and scale | Check edges, reflections, background people and landmarks across the cut. |
| Projected shadow · `projection` | One outline falling across a textured surface | Follow the shadow over the wall and floor. Preserve surface detail and soften the legs into reflected light on wet paving. |
| Silhouette · `silhouette` | A readable pose in backlight | Check limb separation, hands, hair and reflections for an early reveal. |
| Selective light · `low_key` | A visible clue, a concealed detail and a plausible source | Keep enough of the room to establish depth. Reveal details in the intended order. |
| Solo performance · `solo` | One singer who also dances | Watch for an extra body, a misleading reflection or mouth movement out of time. |
| Feature-only reveal · `feature_reveal` | One performer's outline and a timed change of selected facial features | Preserve cheeks, jaw, hair, glasses and costume. Inspect the first visible frame and the end of the turn. |
| Calligraphic title · `ink_title` | A clean field for exact lettering in post | Check the characters, open spaces within strokes, splash placement and fade before the credits. |

For a worked example see [Direct Studio reveals](skills/direct-studio-reveals/SKILL.md). The [projection graph](studio/character_angles.py) accepts a measured wall and floor boundary and an optional lower-leg fade. The [feature compositor](studio/feature_reveal.py) requires registered source and destination regions for both eyes, nose and mouth. A still registration covers that pose only. Moving faces require tracking or new registration. A direction preview alone cannot supply those coordinates.

### Revise a cut in plain language

Open the floating **Director** chat from either mode. Press **Enter** to send and **Shift+Enter** for a line break. The panel stays over your current work. Named shortcuts run locally. For other requests, the local GGUF model proposes a supported Studio action and a subject. It cannot execute arbitrary commands. Configure an optional smaller `chat_model` GGUF path in your local configuration for CPU routing while the GPU is busy. Otherwise the router uses `llm_model`. A cold model load may take several minutes. Shot edits use the existing Director preview queue. Use one subject name, asset ID or saved alias. Try “Show me the yellow dog’s best views”, “Generate views for Wang Cai”, “Start training Wang Cai”, “Train all saved sets” or “Evaluate Wang Cai’s LoRA”. Training requires a saved, reviewed dataset and a ready local trainer. Check the named action before confirming it. Chat cannot approve a dataset or publish weights.

For shot changes, open the floating **Director** chat on a current directed cut. Describe the shots or section, what changes, what must stay fixed and when the reveal happens. Here is one example.

> In the final chorus, follow one singer-dancer from her feet to the sash, then the collar. Keep the face in shadow until the last word. Hold the close-up. Keep the song timing.

Choose **Preview changes**. Check the affected shots, cast, location, camera, light, movement, ending and any continuations that must be refilmed. **Discard preview** keeps the current plan. **Apply this preview** saves a new checkpoint, archives affected takes and keeps timing and audio. Resume separately to render. If the cut changed while you were reviewing, request a new preview.

Use **Continue** on a held opening for a narrower correction to its review. For a good composition with a small defect, follow the [repair workflow](#director-repair-workflow). A new chapter or time jump can start independently. A continuous move uses the preceding footage as described in [sequential production](#sequential-production).

### Title and credit review

Under **Opening & credits**, jump to a cue or download the current opening. When a comparison study exists, the second player keeps it separate from the selected opening. In the local configuration, set `ink_title_background` to `"embers"` and choose `ink_title_splash` for the ink card. Use `true` for white drops, `"left"` for dark oxblood on the lower left and larger white drops on the upper right, or `"right"` to reverse them. Leave the splash off for plain lettering. Check the final credit in the language of the work.

### Automatic film credits

Director cuts and manual film exports always include a short two-line software credit. Other credits are optional. It appears in the lower right near the end, within the existing running time. It leaves the soundtrack, shot timing and the creator's own credits intact. Raw takes do not show final lettering. An authored title that already credits Creative Studio and Zen CHAN suppresses the extra overlay.

English projects show **Made with Creative Studio** and **Software by Zen CHAN**. Simplified Chinese projects show **本片使用 Creative Studio 生成** and **软件开发：Zen CHAN**.

Use **Credit language** in Film director or Release quality gate to override Automatic. Automatic checks the declared project language, song alignment, then the script used in lyrics, dialogue, story or title. It recognizes Chinese, Japanese and Korean scripts and otherwise defaults to English. For languages sharing the Latin alphabet, select the language explicitly if the project has no language tag. Set `label_font` to a font supporting the chosen script. The software credit also applies to older saved cuts when exported again. Authored titles stay as written.

### Sequential production

New Director cuts default to groups of ten numbered shots. **Shots per group** sets the planning window. Extensions stay with their parent. The Director plans the outgoing cut into the next group. Within a group it batches up to three ready setups by render stage. Independent setups can proceed while a shot is held. A continuation, guided move, eyeline or shared surface waits for the actual preceding clip. The next group waits for every clip and internal cut to pass. A value of 0 restores independent render batches. Existing saved cuts keep their prior mode unless changed on resume.

In **Film director**, open **Opening & credits** to watch the reviewed title sequence before the rest of the film is ready. Jump to a cue or download the opening. A selected finished opening keeps its existing lettering, soundtrack timing and internal cuts.

When the preceding clip is ready, the Director checks its actual last two frames against the next proposed opening before rendering motion. A verdict that only names frame labels triggers one independent recheck, even on a pass. The recheck must describe visible details on both sides and explain the connection. If the evidence is still missing, the Director holds the saved opening for review. For a planned visual echo between locations, both checks look for the recurring cue and allow different architecture. An unreadable chain connection in the video blocks motion approval. Only a confirmed opening fault can invalidate the still on contact grounds. Independent clips made out of order still require a full cut check when both clips exist. Continuations use the original motion overlap. After motion review the Director checks the outgoing and incoming frames together before proceeding. Intentional changes of location, framing or light can motivate a cut. An unresolved boundary gets a second look on the saved pair. If it stays unresolved the Director reports the blocker and preserves later work. A render already submitted can finish its current step.

The working production Bible stores each approved clip’s final five displayed frames in order. For compatible views, a guided move or a forward arrival already visible on screen, the Director compares these frames with the next Bible beat before requesting a new still. When the landmarks and camera path agree, the previous final frame becomes the guide. A reflection can lead into a tilt up to the people under an awning. A planned detail can enter during the move. Time jumps, reverse angles, required new compositions and uncertain matches keep a separate opening.

If the next reviewed composition already exists before filming, the Director first checks whether the previous shot can reach it in time. It can use that image to guide the previous shot’s ending and then carry the actual motion forward without aiming for the same image twice. When a continuous camera move needs a precise arrival, the Director can request a still for the destination. Once the still clears review, it checks the route against the previous ending. LTXVAddGuide targets the last visible frame of the move, before any unused padding. The Director compares the five delivered exit frames with the intended composition. A missed or uncertain arrival preserves the approach for review. This guide is a target, not a guarantee of pixel identity. Manual starting images keep their assigned role.

**Planned time jumps.** A reviewed credit fade can cut directly to a reviewed daylight opening. A new timeline or chapter starts independently. Studio checks each shot on its own and skips comparisons with the preceding ending during planning, candidate selection and video review. A change of angle or cast alone still needs a continuity check. Other openings still receive a continuity check against the previous exit. An unclear result gets a second look. A transition hold keeps the approved image and its acting notes intact. **Recheck cut and continue** applies any new direction to that transition.

**Daylight into lantern light.** When a daylight street scene gives way to a night scene with a lantern, the Director can let the lane come into view after the action. The edit fades out the daylight, then reveals the recorded lantern highlights before bringing up the surroundings. This uses the existing shot durations and audio. The reviewed sources stay available. A change of source invalidates the lighting edit.

**Shot images.** Studio requests 2048 × 1152 pixels for new widescreen openings and destination stills, including single-person and empty scenes. LTX receives the destination again during its full-resolution pass. Portraits and other design references keep their own dimensions. A continuation uses the approved video frames at their recorded resolution. A close view taken from a wider still is an enlargement, so its detail depends on the original crop. Existing approved images and submitted jobs keep their original pixels.

**Full HD video.** New LTX and MiniMax H3 renders target 1920 × 1080 at 24 fps. The LTX first pass uses 960 × 544. The second pass works at 1920 × 1088 with tiled decoding, then crops four rows from each edge at the top and bottom. Full HD takes more GPU time and memory. Existing takes keep their original files. A repair using a 1024 × 576 prefix scales that prefix once, then checks the retained frames against the scaled copy. Mixed-resolution film exports scale older clips in the export directory.

**Camera movement across a gatepost.** When walkers pass a gatepost and the next beat follows a listener beside it, the Director waits for the outgoing video to pass before rechecking the listener’s still or filming the response. If the listener’s still already passed review, the Director frames two closer views from that still. It can use a view of the same post and lane as the ending guide only when the listener stays out of sight. The screening references show the ending image. The Director checks the last five displayed frames for the post, camera motion and the walkers clearing the view. A verified continuous path starts on the actual exit. The reviewed listener image can guide the reveal 0.75 seconds into the next clip. The Director checks any tether from the first exposed frame onward. A missing post or unresolved crossing holds the transition for review. Explicit cuts and time jumps stay independent.

For planned continuations and eligible camera moves, the Director asks LTX to reserve two additional frames beyond the edit. LTX uses nine frames of motion context. If the original render has two unused frames and its preceding seven frames match the approved ending, the next clip plays those two unused frames once. Otherwise LTX uses the approved last nine frames as context and excludes all nine from playback. The song timing stays fixed. Motion and cut reviews still apply.

For continuous action the Director checks movement on both sides of the join, including the first frame after the two reserved frames. A late fault can be repaired from the first verified bad frame. Any replacement ending invalidates the inherited opening tied to the old clip. Earlier frames are verified against the original before the new ending is reviewed.

Video review compares clear views around motion blur with each actor’s portrait and the matching approved opening when available. Repeated late face changes with an intact opening keep that opening for the next motion attempt.

For a single visible actor with a confirmed face defect, the Director can use SDXL Base, the face adapter and the approved portrait to correct a masked copy of that frame. A second portrait check must confirm identity and facial geometry before LTX uses it as a guide alongside the previous motion. This requires a reliable face location, at least nine good preceding frames and LTXVAddGuide. The preserved approach and new motion still go through review. Hidden faces and ambiguous readings do not qualify for this correction.

When the script pairs a storm-lit wall and a cast shadow with consecutive title and credit beats, the Director can plan four reveals on the existing timeline. Each flash exposes one element, starting with the surface, then a connected shadow, the title and the credits. The timing and direction go to shot planning and cut review. Lettering is added in post. For a single shadow character with a `silhouette_profile` and an established wall, automatic still selection can use FLUX 2 Klein to draw a separate silhouette. The Director checks that the shape connects to the edge, darkens the actual wall through that mask and sends the composition through the usual review. A floating shape fails the mask check.

To give ink titles a larger brush style, set `ink_title_font` in your local Studio configuration to the path of a licensed font that includes the title characters. Studio draws the text after rendering motion. White credits keep their original font and sizing. Set `ink_title_background` to `embers` to render white ink lettering on black with rising sparks. The Director selects this treatment automatically for a cast-free lightning title card that explicitly calls for sparks, black and lettering, with credits immediately following. It checks font coverage and prefers a configured ink font, then installed STXingkai for Chinese if available. No font is bundled. This leaves the song timing in place.

For a failed camera approach to the same empty wall, the Director can also use the next approved clip’s first displayed frame as a soft LTX guide. This requires a planned match to that surface, a complete frame scan and a failed exit. The resulting cut still needs review.

For fresh independent openings with a reusable model profile and caption, `image.opening_candidates` defaults to 2. Use 3 for more choices or 1 to disable comparison. The Director keeps the prompt, references and renderer and changes the seed within the existing attempt budget. It compares the compositions together, then checks the preferred still normally. A local defect goes to masked repair first. A structural failure can use another saved option. If every option fails, the Director restores the highest-ranked frame and its own review as the repair base. This never grants approval. Protected guides, continuations, active LoRA renders and pending edits skip sampling. Open **Compare opening options** in the shooting plan to see the alternatives.

A disputed animal tether gets a separate check of the collar, span, post and slack. The Director can mask a straight span when the endpoints and clearance are verified. If the dog and setting match but a safe patch cannot be isolated, the Director retains the frame for review. A chain rising under tension does not imply a hand pickup.

### Director repair workflow

The Director tries to keep a good composition. For example, if an actor looks at the camera during a handoff, the first repair can address the eyes. The next can separate the fingers from the cup. The Director reviews the whole frame after each change.

The Director reads the story and nearby beats when staging a shot. It records what the audience should suspect separately from the visible cue sent to the renderer. A gesture can hesitate, a light can reveal a detail, or an empty chair can suggest a recent departure. The reviewer looks for the cue in the clip and allows an equivalent performance. The Director keeps its explanation of later revelations out of the render caption.

| What the Director finds | What it does |
| --- | --- |
| Verdict contradicts visible evidence | Requests an independent visual check. When the subject is unambiguous it compares a face crop with the approved portrait and checks gaze separately against the scene. Both observations remain available for review. |
| A silhouette suggests a familiar performer | Compares the visible head and jaw contour, neck, shoulders, hair shape, posture and gesture with the linked performer. A matching ponytail alone cannot clear a conflicting profile. A disputed profile gets a separate check for facial detail inside the outline. A concealed rear view that turns into a readable profile triggers portrait comparison even if a prop also failed. |
| A light, shadow or moving object lacks a cause | Traces its source, support and movement in the candidate alone. A second check allows credible natural causes or a specific scripted effect. Exposure requirements apply to the current shot, so a later insert may reveal more. |
| Surroundings conflict with the action | Checks clearance, depth, scale, landmarks and background people across the frame. The clip scan also checks for brief collisions, duplication and sliding scenery. Intentional crops and shallow focus are valid. |
| A look leads to a new angle | An eyeline match waits for the filmed look. The next camera shows what the observer sees. Review checks the sightline, nearby landmarks and light source through the cut. An ordered reaction needs visible evidence of the cue before the response. |
| A detail leads the camera to the next subject | The planner can choose `guided_move` across two angles in the same place. It plans the shared landmark and camera path with the following beat in mind. The next angle waits for the filmed exit. Review follows the movement through the middle and end of the new shot. |
| A scene lacks a reason to change | Staging checks what a viewer needs to see, what to withhold and what changed since the last visit to this location. It gives the renderer a visible cue and keeps the planning explanation out of the caption. |
| The score reaches a chorus | Music projects use mapped chorus entrances and returns to plan both sides of the edit. A glance, shift in light or deliberate contrast can connect scenes. A chorus can also pass through one uninterrupted shot. It never requires a dance. Dialogue and silent films use story cues alone. |
| A prop returns in an empty close-up | Compares the prop with an earlier approved view in use when available. Nearby objects establish scale across lens changes. A loose end can change position while the links retain their gauge. |
| Rain continues across a cut | Adjacent rainy angles at the same location keep the weather unless the script changes time or conditions. People can stay dry under cover while rain or runoff remains visible outside. |
| A visible shot briefly goes dark | The Director scans decoded frames for a sustained near-black interval between readable views. It respects scripted blackouts, fades and credit holds. |
| A silent frame sample leaves the vocal check uncertain | A second visual check looks for visible singing, an obstructed mouth or an offscreen vocal. Audio verification runs separately. |
| A tether must tighten after movement | Checks for slack in the opening, follows both attachments and checks for later tension. If only the span is too short and there is clear space below it, the Director can try a bounded SDXL patch on a generated still. The collar and post stay outside the mask. The patch must pass review before motion starts. |
| A rear view gives contradictory face or umbrella readings | Rechecks the disputed source frames for visible facial landmarks. For an obscured umbrella grip the hand tracker and a separate inspection of canopy, shaft, wrist and hook must agree. An observed detachment or change of hand still blocks the take. |
| An empty insert misses an inferred mark | Rechecks the visible action, camera, continuity and ending against the authored direction. A suggested distance or destination cannot add a new script requirement. |
| A local defect in a generated opening | Selects one actor and one bounded region. A confirmed identity or age mismatch triggers a full-face portrait comparison. For a matched face with a gaze error, the Director keeps the repair around the eyes. SDXL can also repair a hand or clothing. |
| A patch changes protected pixels or breaks a passing check | Keeps the prior image. A failed visual check can get one alternate seed from that source. Accepted areas stay protected during subsequent steps. Up to six separate regions can be repaired. |
| The actor, mask or remaining defect cannot be resolved safely | Retains the composition for review. A held draft cannot advance to video. Independent work can continue within the active group. |
| The cast count, framing, layout or other structural checks fail | Allows a fresh composition and, when eligible, a different model. |
| A complete video scan confirms a later defect | Tries an LTX continuation using the verified prefix. It checks the complete joined clip again. |

**Example at 24 fps.** If the first confirmed defect is frame 21, Studio keeps frames 1–20. LTX 2.5 receives frames 12–20 as nine frames of motion context. The remaining soundtrack starts at 20/24 seconds. The assembled video plays the retained frames once, starts the replacement at frame 21 and copies the original audio stream. Studio compares decoded frames 1–20 and verifies the final frame count. The join still needs a fresh review.

This path supports up to three continuation attempts on generated 1024 × 576, 24 fps LTX 2.5 clips with the original 24 kHz mono WAV. An unclear boundary, a defect in the first nine frames, a finished exit effect or an incompatible source uses the existing review and retake logic. No additional video model is needed. Install ComfyUI-VideoHelperSuite for `VHS_LoadVideoPath` and make FFmpeg with libx264 and FFprobe available to Studio.

In **Watch a take → Shooting plan**, look for the repair sequence, the checks repeated and retained frame numbers. Use **Compare before repair** to inspect the previous image. The Director checks each detected eye pair separately. A sideways glance can be intentional. A cloudy patch replacing a pupil needs inspection even when the gaze points at the right target. Repairs never grant approval by themselves.

### Model and folder checklist

Start with the [baseline FLUX 2 and LTX 2.5 files](#model-files) and a working local vision reviewer. Add only the bundles you need. The paths below are relative to the ComfyUI models directory. For example, a model root of `D:\AI\models` puts SDXL Base at `D:\AI\models\checkpoints\sd_xl_base_1.0.safetensors`. Use the exact loader filenames shown here for automatic selection.

| Capability | Files under the ComfyUI models directory | Additional requirements |
| --- | --- | --- |
| Local gaze, hand and clothing repairs | `checkpoints/sd_xl_base_1.0.safetensors` | Studio landmark detector below, native ComfyUI crop, mask and composite nodes |
| Portrait-guided face patch | `ipadapter/ip-adapter-plus-face_sdxl_vit-h.safetensors`<br>`clip_vision/CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors`<br>`checkpoints/Juggernaut-XL_v9_RunDiffusionPhoto_v2.safetensors` | SDXL Base above and ComfyUI_IPAdapter_plus with `IPAdapterAdvanced`. The shared availability check also looks for Juggernaut. FaceID Plus and a trained LoRA are unnecessary. |
| SDXL alternate composition | `checkpoints/Juggernaut-XL_v9_RunDiffusionPhoto_v2.safetensors` | Empty settings can use just the checkpoint. Cast conditioning also uses the face adapter bundle. This route can redraw the full frame. |
| FLUX 3 Klein | `diffusion_models/flux3-image-klein-int8-convrot.safetensors`<br>`text_encoders/qwen3vl_4b_bf16.safetensors`<br>`vae/flux2-vae.safetensors` | Optional profile D adds `diffusion_models/flux3-image-klein-base-bf16.safetensors` |
| FLUX 2 texture pass | `diffusion_models/flux-2-klein-4b-fp8.safetensors`<br>`text_encoders/qwen_3_4b.safetensors`<br>`vae/flux2-vae.safetensors` | Reuses the baseline FLUX 2 bundle |
| [Asian Realism portrait comparison](https://huggingface.co/Stableyogi/Asian-Realism-Checkpoints) | `checkpoints/asianRealismByStable_v10FP16.safetensors`<br>`checkpoints/asianRealismByStable_v20FP16.safetensors` | These two specific Illustrious FP16 versions use the SDXL face adapter and CLIP Vision above. Use the matching names without PONY or DMD2. |
| [Krea 2 Realism INT8 ConvRot](https://huggingface.co/RudySen/Krea2-Realism-Checkpoint) | `diffusion_models/Krea2Realism_V1_INT8_ConvRot.safetensors`<br>`text_encoders/qwen3vl_4b_fp8_scaled.safetensors`<br>`vae/qwen_image_vae.safetensors` | Requires native Krea 2 and INT8 ConvRot support. Euler, simple, 6 steps, CFG 1. With references, FLUX 2 completes the still using the layout and all original references. |
| Z-Image Turbo layout | `diffusion_models/z_image_turbo_bf16.safetensors`<br>`text_encoders/qwen_3_4b.safetensors`<br>`vae/ae.safetensors` | FLUX 2 completes the reference-conditioned still |
| Qwen Image Edit 2511 | `diffusion_models/qwen-image-edit-2511-Q5_K_M.gguf`<br>`text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors`<br>`vae/qwen_image_vae.safetensors` | ComfyUI-GGUF and the [Qwen edit nodes](#optional-qwen-pass-before-video) |
| Optional MiniMax H3 dance retry | `diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors`<br>`text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`<br>`vae/minimax_h3_video_vae_fp16.safetensors`<br>`vae/minimax_h3_audio_vae_fp32.safetensors` | Native `MiniMaxH3ReferenceToVideo`, `MiniMaxH3AddGuide` and `res_multistep`. [Disabled by default](#optional-dance-retry-with-minimax-h3). |

**Studio landmark detector.** Install compatible PyTorch and TorchVision in the Python environment that runs Studio. Run this once in that environment to cache the detector.

```sh
python -c "from torchvision.models.detection import KeypointRCNN_ResNet50_FPN_Weights as W; W.COCO_V1.get_state_dict(progress=True, check_hash=True, weights_only=True)"
```

The default file is `~/.cache/torch/hub/checkpoints/keypointrcnn_resnet50_fpn_coco-fc266e95.pth`. With `TORCH_HOME` set, use `<TORCH_HOME>/hub/checkpoints/`. The Director checks the local cache during production and skips landmark-dependent patches when it cannot reliably locate the actors. The matching Gemma vision model and projector are configured separately under `image_quality` in [setup](#install-and-run).

**Configuration.** Merge the following keys into the existing sections of your private `studio/config.local.json`. Keep your model names, local paths and other settings. These values show the defaults.

```json
{
  "image": {
    "auto_still_models": true,
    "local_repair": true,
    "flux2_touch": true,
    "qwen_edit": true
  },
  "video": {
    "repair_tail": true,
    "h3_dance_retries": false,
    "h3_motion_retries": false
  }
}
```

Restart ComfyUI after adding custom nodes and refresh the loader lists after adding weights. Verify each filename appears in the corresponding loader. Restart Studio after changing its configuration. If a route is skipped, check the exact names, available nodes and the shot's eligibility. A supplied start, locked surface, continuation opening or bound character LoRA is protected from automatic still patches. The optional FLUX 2 texture and Qwen passes can change an entire initial candidate before review. They are separate from the masked repair steps.

### Director stills with FLUX 3

The Director expands the opening into a single caption before rendering. With local image review enabled and its model and projector configured, it sees the same ordered references as the image generator. Otherwise it uses the local text planner. The caption is cached by direction, model and reference hashes. Grouped jobs prepare captions together. Once a graph exists, retries of that job reuse it. See **Watch a take → Shooting plan** for the rendered caption and any automatic profile.

For new INT8 shots, the Director ranks Euler/simple schedules separately for environments, solo shots, ensembles and handoffs. Profiles A, B and C use 16, 24 and 32 steps at CFG 1. Optional D uses `flux3-image-klein-base-bf16.safetensors` at 50 steps and CFG 3.5 when ComfyUI lists it. Base can take substantially longer. A is the initial default without observations. Each category learns from up to 20 distinct reviewed stills per profile in this cut. Repairs try an untried setting when available. The normal review and retry limits still apply.

For a local calibration, optionally place `flux3_calibration.json` in the Studio data directory alongside the database. For example, `{"version":1,"scores":{"handoff":{"A":0.4,"C":0.7}}}` supplies one initial observation per listed profile, from 0 to 1. Other category keys are `solo`, `ensemble` and `environment`. A score affects selection only. No score approves a take.

Set `image.auto_flux3` to `false` to use the configured model's default schedule. Explicit `image.flux3_steps` (1–150) or `image.flux3_cfg` (greater than 0 and at most 30), a manual model selection or a custom LoRA also disable automatic switching. For handoffs the Director checks who supports the object, wrist and hand scale, and whether the receiver has turned toward the giver before reaching. Looking down toward an offered object is valid. Authored framing and eyelines take precedence.

### First choice by style and model changes after repeated failures

Opening reviews report the actor's likeness, gaze and hair length separately. Tying, pinning or releasing hair of a plausible length is allowed. A visible unexplained length change needs a styling correction. Hidden ends do not establish a haircut. A gaze failure still blocks the take while preserving a matched face.

The automatic Director reads the written project style for anime, fantasy, Asian live action or realism. Other directions use the default group. Without observations it tries SDXL for eligible single-location establishing shots in realistic or fantasy productions, FLUX 2 for anime and general photorealism, and the configured workflow otherwise. These are starting preferences. For each shot type it compares up to 20 distinct reviewed stills per model in the same cut, excluding the current shot. An alternative needs two passes and a higher adjusted pass rate to displace the configured model based on history. No model preference is inferred from portraits.

**Automatic full-face repairs.** With `auto_still_models` and `local_repair` enabled, the Director can repair a generated opening when the cast and framing pass and review identifies a specific actor with a different face or apparent age. It uses the approved identity photo or face close-up, verifies the actor's screen position and checks for obstructions. The mask uses the existing TorchVision keypoints, including ear and nose positions for a profile. A hidden face, uncertain location, overlapping mask or protected source blocks that repair.

Each available worker renders from the same original crop through the same feathered mask. FLUX 2 Klein and Qwen Image Edit are the default pair. An individually verified Asian Realism checkpoint can join the comparison. SDXL Base or compatible installed Asian Realism weights can fill a missing slot. The model table above lists the files. More models increase render time, especially when the GPU must reload weights. Finished candidates survive interruptions.

Two blind comparisons include the original, with the candidate order reversed on the second pass. The second pass uses the configured peer if available. Both must choose the same improvement and confirm identity, pose and natural anatomy. A relative win or a similar face alone is insufficient. The Director verifies that every pixel outside the mask is identical and checks the full still again. A regression restores the original. Screening shows the comparison result. This process leaves the approved portrait and global model preference unchanged.

**Tether checks.** A chain hanging in a U above ground can have both secure attachment and slack. When an opening review reports a floating span or unclear slack, the Director traces the collar, links, post and lowest point. Missing links, an unverified endpoint or a strained neck still block approval. On resume, an older held still with only disputed tether checks can be reviewed once without a redraw.

**Comparing portrait checkpoints.** The optional `studio.portrait_trial` comparison uses the same layout, masks, portraits, prompt, seed and sampling settings for both versions. Each reviewer sees the approved portrait and two unlabeled face crops. The second reviewer sees the candidates in reverse order. **Portrait comparison** in Screening shows the saved decisions for each actor. A version can win a relative comparison even when both versions lose the character. A single choice for the whole cast requires convincing, natural faces for everyone from both reviewers. An individual face repair can use a preferred version when both reviewers found that portrait convincing. The preference applies only to the same shot and approved portrait. A comparison never approves a take or changes the global default.

After verifying the checkpoint, set `image.krea2_realism` to `true` to enable Krea 2 Realism as a photographic alternative after repeated image defects. Set `image.style_models.realism` to `"krea2"` to prefer it for photographic openings. The automatic route checks for the FLUX 2 bundle so it can preserve portrait and set references. The standalone Krea stage only sees text. The INT8 file is a diffusion model and needs no separate Krea base or LoRA.

To specify the initial choice, set a map such as `"style_models": {"asian_live_action": "flux3", "realism": "flux2", "anime": "qwen", "fantasy": {"environment":"sdxl","solo":"qwen","ensemble":"flux2","handoff":"zimage"}}` under `image` in your local configuration. These are examples. An unavailable preference falls back to the configured workflow. Unlike a manual model lock, a preference still allows switching.

**SDXL Base 1.0** handles masked local repairs. **Juggernaut XL v9** provides a separate full-frame option when a new composition is needed. It can start an empty setting from one location view or use an earlier composition with separate portrait guidance for each actor. The latter can change pixels throughout the frame. It requires the face adapter bundle and unambiguous actor positions, a matching cast count and unchanged references. See the [model and folder checklist](#model-and-folder-checklist).

For a localized issue, see the [repair workflow](#director-repair-workflow). The model changes below apply when the Director needs a fresh composition.

After repeated defects, if the preceding Qwen edit passed cast and anatomy checks, the Director can try one fresh FLUX 3 still followed by a three-step low-noise FLUX 2 texture pass and a Qwen edit. Each stage uses its own saved image and job ID. The final edit covers the whole frame. If it fails review, the Director checks the immediate source independently. The shooting plan shows the original and the texture pass. Set `image.flux2_touch` to `false` to skip the middle stage.

Between batches the Director can reopen an older image hold once for up to two more attempts when it has a confirmed rejection and an untried model available. A composition explicitly retained for local repair stays on hold. Uncertain reviews, protected sources and video holds are left for review.

With automatic FLUX 3 enabled, two distinct rejected stills in the same shot with confirmed identity, face, proportion, hand or anatomy failures trigger a model change on the next fresh attempt. A passing still or superseded direction resets the count. Duplicate reviews, uncertain findings and video failures do not count. When the original and its edit were both reviewed, only the original contributes to the count.

The Director tries the least-used installed option for that shot, favoring the preferred starting model on ties. After repeated FLUX 3 failures, the other routes in default order are as follows.

1. FLUX 2 Klein with `flux-2-klein-4b-fp8.safetensors`, `qwen_3_4b.safetensors` and `flux2-vae.safetensors`.
2. Z-Image Turbo with `z_image_turbo_bf16.safetensors`, `qwen_3_4b.safetensors` and `ae.safetensors`. Its text-only composition guides a FLUX 2 render with all original references.
3. Qwen Image Edit 2511 with a blank canvas and the approved references. Three pictures can enter its vision encoder. Extra references condition the diffusion model directly.

The usual review and attempt limits apply. Locked surfaces, continuations, supplied starts, pinned models and LoRAs keep their original workflow. Use `image.auto_still_models: false` to keep automatic tuning within FLUX 3. Setting `image.qwen_edit` to `false` disables both Qwen paths. The shooting plan shows the model and the checks that triggered the switch.

### Optional dance retry with MiniMax H3

Set `"h3_dance_retries": true` in the local `video` configuration for dance shots only. Set `"h3_motion_retries": true` for broader motion retries including dance. Both options default to off and are independent of still model switching.

The Director can try the local Ref2VA model once after two distinct motion failures with the same approved opening. The broader option also allows a trial after one LTX 2.5 clip has confirmed failures in both physical contact and facial continuity or concealment. An uncertain grip alone cannot trigger that shortcut. A confirmed opening defect still requires an opening repair. H3 uses the approved opening as both a reference and a frame-zero guide, conditions on the existing soundtrack, and trims the result to the shot duration with the original audio.

Eligible music video shots are independent and 4–15 seconds long. Dialogue, linked continuations, pinned video models, custom video LoRAs and locked guides are excluded. The Director checks the local installation before switching. The normal review and attempt limits apply.

ComfyUI needs `minimax_h3_ref2va_pruned_int8_convrot.safetensors`, `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`, `minimax_h3_video_vae_fp16.safetensors`, `minimax_h3_audio_vae_fp32.safetensors`, and the native H3 reference and guide nodes.

### Optional Qwen pass before video

With automatic FLUX profiles, the Director can edit new starting images of visible actors before review. Install [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) and use ComfyUI with the [Qwen Image Edit 2511 nodes](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_qwen_image_edit_2511.json). Check the exact filenames in ComfyUI.

| Loader | File under the ComfyUI model directory |
|---|---|
| UnetLoaderGGUF | `diffusion_models/qwen-image-edit-2511-Q5_K_M.gguf` |
| CLIPLoader, type `qwen_image` | `text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors` |
| VAELoader | `vae/qwen_image_vae.safetensors` |

Set `image.qwen_edit` to `false` to disable the extra pass. When installed, Qwen takes the actual FLUX frame plus up to two published actor portraits in cast order. It runs a separate 40-step graph at the source dimensions. This can add several minutes per still. Grouped jobs finish FLUX rendering before Qwen edits and then switch to visual review. Inherited frames, supplied starts, empty sets, concealed faces and locked surfaces bypass this pass.

Use **Watch a take → Compare FLUX original** to compare the source with its edit. **Shooting plan** includes both prompts. If the optional components are unavailable or ComfyUI reports an edit failure, Studio records a notice and sends the original through normal review. Neither path can skip the Director's checks.

If the edit fails review, the Director separately checks the unedited FLUX image before spending another render. Only an independent pass can restore the original. For a one-time migration of older cuts, `studio.face_audit.queue(state, after, first)` schedules a saved list of earlier approvals at an idle checkpoint. The audit waits for the lead image to pass or reach its repair limit, skips hidden faces and superseded frames, and flags finished clips without withdrawing them.

### Optional features

- **Music with supplied lyrics** uses local HTDemucs and Whisper weights, stable-ts, openai-whisper, PyTorch, numpy, soundfile, safetensors and demucs. See [music analysis](studio/MUSIC_ANALYSIS.md). An instrumental track does not need lyric alignment.
- **Voice** supports installed Windows voices. A reference voice requires a separate local VoxCPM2 environment with torch, torchaudio, CUDA and a model directory. See [voice and production settings](studio/README.md).
- **Character LoRAs** use ComfyUI's LoraLoaderModelOnly and registered filenames in models/loras. Training needs a separate AI Toolkit installation with a verified revision and compatible base weights. The optional Studio bridge can refresh the model list. Leave refresh_bridge off unless you installed the bridge.
- **Chinese titles** use a font with the requested glyphs. Configure calligraphy_font or label_font if the Windows defaults are missing. Studio composites exact text on the exported film. It cannot guarantee correct lettering generated within scenery.

## Direct a film

1. Choose silent, dialogue or music mode. Import a bible or enter a story. Supply the audio in Studio for music mode. Check the timing map when lyrics are included.
2. Review each character and location. In a Character section with three inline pictures, add `Views: portrait, front, back` in the same order. Other supported views are `profile`, `three quarter` and `closeup`. Use one label per picture. Without this field Studio treats the first picture as the identity photo. A rear tracking shot uses the labelled back view first. Keep a projected shadow in its own section.
3. Complete the [preparation steps](#prepare-the-cast-and-locations) if required. Check the opening storyboard and selected references. An empty Cast field specifies an empty scene. For a tracking shot, name the character and specify “from behind”. A first-person observer is off camera.
4. Choose **Direct and render full film**. The director plans each shot, checks its opening image, then inspects every frame of the generated video and reviews the overall action. It changes staging or motion on retries. After three unsuccessful takes, the shot enters the repair queue for up to two more attempts per stage. Independent repairs can run alongside new work. Dependent cuts and continuations wait for their source. If a shot still fails, the director asks for help before assembly. Equipment and model errors can stop work earlier.
5. Use **Watch a take** to compare saved clips. Take 3 of 3 means the last attempt is being used. A review verdict is recorded separately. Review the assembled movie and sign off or request a retake.

**Continuing a held opening.** Continue reviews the saved frame, including a staged replacement, with the direction for that shot. Leaving the note blank keeps the previous direction. Entering a new note replaces it. For example, “Light contact is fine” allows a handoff to begin with fingertips at the object while the giver still supports it. The reviewer still checks the grip, physical support, identity and whether the next movement is possible. A failed or unverified check keeps the shot out of animation. To intentionally replace an independent opening, select **Render a new opening** or choose a different image model. Model changes also apply to the remaining cut.

Checkpoints and media live under the selected library. Keep the whole directory and its path stable. On restart, the director reconciles the saved ComfyUI prompt before retrying a missing render. **Resume saved take** is available after interruption. Resume older workflows with their original installation. A new standalone cut should use a separate library with the relevant source assets. Avoid sharing one mutable library between two servers.

## Reading a take’s shooting plan

**Watch a take** groups videos and starting images by shot number, with continuations beside their parent. Switch to descending order or **Newest first** to follow production activity. Search for `29`, `Shot 29`, `Scene 25` or a keyword. Combine **Media** and **Review** filters to find items such as rejected starting images. **Show latest match** respects your filters.

**Current results** shows the selected opening and video, or the latest failure while a retry is pending. **Passed** includes only media still approved in the current cut. Choose **Review → Earlier versions** to inspect replaced and withdrawn takes, including versions from before a split or change of direction. Each video keeps its own starting image.

Select **Preview starting image** on a linked video to inspect its guide, then **Back to video** to return at the same playback position. For older videos without a recorded link, search for the shot and select **Starting images** to browse the saved candidates.

Before animation, the local Director compares each expected visible face in the opening with its own Bible reference. It checks the starting pose, prop ownership and space for the planned movement. Scripted concealment and continuous overlap frames retain their framing. An unclear comparison blocks approval. These are visual model judgments and can miss defects.

Two confirmed failures of the same kind, or three across faces, contact and action, can retire a starting image. Only distinct video files made from that image count. The Director then separates gestures, replans the midpoint and keeps the shot timing. Linked continuations keep their actual overlap frames. Earlier clips and reviews stay available for comparison.

Video review scans every frame for readable background faces, including small ones. It revisits suspected defects with adjacent frames at source resolution. For named performers, separate portrait comparisons use selected frames around motion, obstructions and detected problems. They continue after another actor or a hand movement fails review, so the next repair can address multiple defects together.

For recurring performers, supply a portrait, a full-body view and a height such as `height: 173 cm` in each character Bible. The Director compares apparent age, gaze and visible build. When multiple heights are available, it carries the scale relationship into the staging, image and video prompts. Height comparisons need comparable depth, footing and posture. A cropped view alone cannot establish a height mismatch.

During production, select a video in **Watch a take** and expand **Shooting plan**. The story and emotional beat come from the shot plan. Before rendering, the director uses the film look, scene reference, music timing, neighboring cuts and previous review to choose the camera angle and movement, screen direction, lighting, atmosphere, opening pose, performance and exit. A retake can change those choices. An authored starting image still supplies the first frame.

Open **Production Bible addendum** to review the inferred set layout, discovered names and routes from starting mark to destination. These records live in this cut's checkpoint. They guide later shots and retries while the published cast and assets stay unchanged. An inferred position or description can be wrong. New character notes do not authorize changes to the cast.

For an uninterrupted take, Studio requests two extra frames and checks the source against seven already played frames. When they match, those two extra frames open the following clip once, with the original soundtrack timing. Older clips without usable handles use nine frames of previous context. The Director checks the outgoing and incoming frame pairs and the continuation's later movement. Chapter breaks, authored cuts and separate starting pictures can change the view.

**Scheduling and model reuse**

The live Director groups up to three independent shots that need the same renderer, plans the group, runs the image or LTX jobs back to back and reviews their results together. It can prepare soundtrack segments and neighboring frame pairs on the CPU during ComfyUI work. A single GPU runs one model task at a time. ComfyUI manages its own cache and can offload weights under memory pressure. Set `director_batch` to false to use sequential scheduling.

For a second opinion on disputed lighting, contact or surroundings, add `"peer": {"model":"D:/models/second-gemma4.gguf","mmproj":"D:/models/matching-mmproj.gguf"}` inside `image_quality`. Use different vision-capable weights and the projector matched to each checkpoint. The second reviewer sees the same candidate without the first verdict. The first reviewer can challenge the finding, then the second can respond once. A repair requires agreement on the defect, location and fix. Unresolved disagreements retain the take for review. Other checks still apply. Expand **Second opinion** in the screening view for the evidence. Loading a second model can take time. Leave `peer` unset for normal single-model review.

To reuse one Gemma 4 model, set `share_director_model` to true, point `llm_model` and `image_quality.model` to the same vision-compatible GGUF, and supply its matching `image_quality.mmproj`. The Director resets the conversation between tasks, keeps weights through scheduler waits and releases them for rendering, other Studio jobs, a manual pause or completion. A larger context can require a reload. The shared worker uses the reviewer's GPU layer budget. Separate model paths continue to use isolated workers.

The still prompt describes the opening. The video prompt adds the timed action and the landing for the cut. Expand **Exact LTX prompt** to read the text saved from the submitted video workflow. Takes made before this feature show only the direction recorded at the time. Camera and lighting instructions guide generation and do not guarantee an exact optical result.

## Face visibility in the film bible

For two distinct characters who should look familiar, add `Resembles: Xiaoyu` to the second character's section. Use the exact source name and label a full-body view of that character. The Director borrows silhouette and proportions while keeping the second character's wardrobe, identity and face rules. A hand insert or mouth detail keeps its own framing. Put a later reveal with a different likeness in a separate role.

For the same actor in another role, use `Performer: Xiaoyu` instead. List only the role in the scene cast. The Director uses the extra picture as a reference for one subject.

The director reads character descriptions and individual scene directions in English or Chinese. For example, “face always hidden in shadow” applies to subsequent appearances. “镜头不找脸” on a wrist close-up keeps the head outside the crop in every part of the scene. A mouth detail permits only the scripted fragment. A portrait supplies identity without granting permission to show a face.

For precise control add a separate `Face visibility: hidden` line under a character. In a scene, use the exact cast names, for example `Face visibility: Lin=hidden; Mei=visible`. A scene entry overrides that character's default. Choose `hidden` for an unreadable silhouette, `out` for a face outside the frame, `insert` for a hand detail, `mouth` for lips only or `visible` for a readable face. Use `Lin=reveal` in a scene that starts concealed, with a distinct Motion sentence such as “Lin turns to reveal her face.” For split scenes Studio uses the part containing the cue, falling back to the final part. Give subsequent scenes their own direction if visibility changes permanently.

The director checks the opening and video samples against these rules. A separate vision pass sees only candidate images. A mismatch or inconclusive result triggers the normal repair process. If OpenCV with Haar cascades is installed, Studio can select an extra video sample around a suspected face in solo silhouette and hand shots. Sampling can miss brief changes. Review the final cut before signing off.

## Scene timing and automatic repairs

Use the [18-second silent mirror example](examples/mirror-ending-18s.rtf) to test three six-second shots without audio. Add your own inline pictures in Word or prepare the designs in Studio. The included file contains direction only.

For automatic music timing, number scenes consecutively from 1. In each scene, include `Location`, `Cast` (empty for no visible characters), `Image prompt` and `Motion`. Leave times out. After song-map approval Studio places the scenes in order using lyric matches, numbered chorus groups, titles and detected beats. Use headings like `Chorus 1` or `第一轮 · 轮廓` for a chorus sequence. The last scene extends to the end of the song. An omitted scene number keeps the older sparse mode, where Shot points to an individual generated clip.

The director shows scene timing and lyrics under **View scenes, lyrics and timing**. Choose **Direct and render full film** to use the prepared shots together. If you change an existing project, use **Plan complete storyline · new revision** to retain the old plan and rebuild the sequence. Automatic matching uses text and timing cues and can miss a metaphor. Review the arrangement before a long render.

To lock timing, give each scene a `Duration` in seconds or contiguous `Start` and `End` fields in seconds or mm:ss. Cover the entire film or music track from zero. A 38-second scene becomes five connected clips at 24 fps. The next scene still starts at 38 seconds. The director uses the scene picture for the first clip and passes video context to the following clips. Lyrics and vocal sections are attached to each overlapping clip.

Studio reserves a picture slot for each primary reference and the scene guide, then uses free slots for alternate views of the same cast. For a solo human shot, the director also checks the starting image for additional people before animating. If a video fails a cast or appearance check, the director can rebuild its starting image. A motion-only failure reuses the guide. Retries are limited and unresolved shots stay available for review. A saved replacement still requires review before animation.

When a scene has its own picture of a wall detail, that framing takes priority over a wide location view. A locked wall projection uses an early visual guide when ComfyUI supports it. Studio samples five frames for these projections, object handoffs and shots with human characters. Animal characters need identity and anatomy checks, and their motion must pass review. A human wardrobe verdict is optional for an animal.

The director checks visible proportions in perspective, tracks joints and limb scale through movement, and compares visible faces with the original published portraits when available. Supply a portrait and a full-body view for each character. The reviewer can use both even when the image generator has filled its reference slots. For each video, the local vision model first describes the candidate frames without seeing the script. It then checks the action and ending against the planned shot. Missing evidence blocks approval. These are sampled visual judgments and can miss brief errors, so watch the assembled cut before sign-off.

Every named human gets a separate build check from the first keyframe through video review, including group shots. In Word, put height and proportions in **Body** or use individual **Age**, **Height**, **Stature** and **Build** fields. Explicit short stature and other distinctive proportions take priority. The director judges visible proportions in perspective and compares relative heights when people stand at similar depth. A single frame cannot verify exact height in centimetres.

When a build check fails and a full-body reference is available, the director can rebuild the pose using that reference in place of the scene picture. It retains the location and prop references. Continuations still use the preceding clip.

### Staging and automatic retakes

**Direct and render** completes missing shot details before generating the first take of a new cut. A music Bible with a cast list, opening picture and action still gets this pass. Studio preserves the timed action and fills gaps in the emotional beat, camera, lighting, atmosphere and continuity. The local planner works on up to five shots at a time, reduces the batch if the context is too small and saves each batch in the cut checkpoint. Progress shows the shot being planned. The passed count starts advancing after video review.

The Director checks how people fit the set as well as their body proportions. At a desk it compares visible torso, elbow, seat, tabletop and prop scale, allowing for the lens and intended perspective. Adjacent inserts can inform the cut without prescribing the current shot’s lens, props or action. Explicit Bible instructions remain authoritative. The separate **Expand Bible** command is for extracting new assets or enriching draft designs. Published references remain locked.

Before staging a shot, the Director plans the cut with the next shot and saves it in the production checkpoint. It works backwards from the next opening to decide when movement must start and what should be visible before the cut. For example, a camera approach should make progress by the middle frames, and a door must visibly open before a reveal. A locked establishing view can connect through a landmark or a light. Explicit hard cuts keep their contrast. The Director uses the existing shot durations to preserve music timing.

The Director sends every decoded frame of each generated take to the local vision reviewer, eight frames at a time. Each group also sees the previous frame for context. The dashboard reports frame progress and completed groups survive a restart. Each frame gets a verdict. Persistent props require visible support, including the grip and canopy of a held umbrella and the clasp, links and fixed anchor of a tether. Missing evidence blocks approval. The review records flagged frame numbers and the time of the first defect for repair.

When a whole group receives the same identity, lighting, stillness or uncertainty warning, the Director checks the suspected problem over a longer interval against the Bible and the actual ending. It also compares frames immediately before and at ambiguous hand changes to distinguish separate contacts from a switch. Each warning needs a specific visual finding and a passing verdict. A broken attachment, a scripted grip violation or a local glitch still blocks the take immediately. The second look uses the local reviewer and can still make mistakes.

When resuming an older cut, Studio rechecks eligible saved videos rejected by the earlier frame scanner before submitting new renders. It starts with the newest attempt for each independent shot and stops once one passes. The original verdict stays in the checkpoint. Rechecking uses the saved clip and guide, preserves the render count and sends a recovered take through adjacent cut review. Replaced shots, linked continuations, manual holds and approved takes are excluded from this recovery.

For explicit left and right screen positions, the current shot takes priority over generated opening cues and saved staging from a previous attempt. The reviewer checks the opening layout separately from anatomical hand use.

For simple placements such as “Mug on the right” or “空椅和热咖啡占右半”, Studio first asks which half of the opening contains each item, without showing the expected side. With optional OpenCV and NumPy installed in Studio's Python environment, the Director also tracks how widely spaced landmarks change scale. Strong consistent motion in the opposite direction can veto a pullback or push-in. Large scale changes can also contradict a locked shot or focus shift. Weak tracking leaves the decision to visual review.

For each actor the reviewer also inspects every frame for hand use, including gestures with no named prop. It traces visible arms without seeing the requested side, then compares the observed hand roles against the script, prior frames and linked continuations. A turn, a hidden wrist and an explicit change of hands require different treatment. The hand check can reject a take even when an unrelated visual problem is already flagged.

When several actors share a shot and the first review finds hand activity or a dispute, the Director checks each actor separately. With cached CPU pose weights and portraits, it matches the opening bodies to the cast using the portraits and Bible clothing descriptions. It follows each separated body and reviews its cropped frames. A body that narrows against the edge and leaves the frame ends that actor’s hand action. A hidden wrist alone preserves the previous action.

If the portrait match is inconclusive, distinct wardrobe descriptions can identify the cast. A disagreement about presence within a track gets a second look at the full frame and the actor crop together. Crossing bodies, re-entry, missing weights or an unresolved match trigger separate visual checks on the full frames. These checks cannot certify an exit. The saved frame review includes the method, actor IDs, evidence, hand labels and first confirmed absent frame in `hand_ownership`. The extra checks take time on multi-actor clips. A resolved hand dispute leaves other checks, including facial distortion, in force.

### Portrait review and recovery

**Cast portraits.** During opening review, automatic still selection and local repair use the existing FLUX 2 Klein bundle to prepare a side profile and a three-quarter view from each visible actor’s approved identity photo or face closeup. Studio caches the renders by source and workflow in the project’s `portrait_views` folder. Open **Cast portraits** in screening to compare them. Hidden roles stay hidden. Unverified angles are excluded from guidance. A changed master invalidates the old views. Set `image.portrait_views` to `false` to disable automatic preparation.

When a profile is declined, withdrawn or fails identity review in a side view, the Director tries the available FLUX 3, FLUX 2, Qwen Image Edit and Asian Realism v20/v10 workers. Each receives only the approved portrait. The SDXL workers need the face adapter and CLIP Vision encoder listed above. **Cast portraits → Compare side profiles** shows the candidates and each reviewer's observations. A comparison requires at least two models. The Director checks the viewing direction, complete outline, jaw and chin, cheek and nose, brow and eyelid. Studio uses the optional cached TorchVision pose detector to flag extra people, close crops and likely turns toward the camera. It rechecks ambiguous framing on the candidate alone and can make one extra landscape pair with FLUX 2 and FLUX 3. Age, hair and stubble alone cannot establish identity. All configured reviewers must agree on a usable profile. When no view qualifies, the disputed opening stays on hold. On a held opening, **Try fresh side profiles** requests new seeds for the disputed actor and archives earlier comparisons. A selected view supplements the original for a local repair, which still needs its own review. Withdrawals follow the original portrait across cuts in the project.

A checked view can supplement the master during opening and video identity checks. A failed face can receive an isolated repair using the corresponding angle. Approval still requires review of the repaired image. An identity failure during motion can reopen the independent starting still once before another retry. A selected movement reference can guide body motion at specified frames using the optional `attention_mask` input on ComfyUI’s `LTXVAddGuide`. This keeps the soundtrack and separate destination guide in place. The resulting motion can vary.

For actors with visible faces and published references, each frame records whose features are readable, obstructed, distorted or uncertain. After an obstruction the Director compares the last readable frame, the first returning frame and a later view with that actor’s portrait. It checks eyes and facial contours separately. Scripted silhouettes and inserts keep their own visibility rules.

For a short suspected distortion inside a clip (up to about 0.4 seconds), the Director compares each flagged frame with nearby views and the actor’s portrait. The reviewer looks for shared directional blur or a visible object covering the face. A visibly warped feature in even one frame still blocks approval. Unclear evidence, a missing endpoint or a sustained change cannot clear the flag. A confirmed blur clears only that facial finding. The original observations and second opinion remain in the review history, and the hand, prop, identity and action checks still apply. These are model judgments, so the final cut still needs creative review.

For a single actor, an optional CPU pose check helps resolve which wrist is near the face. It requires a matching PyTorch and TorchVision installation in the review environment. To cache the official weights once, run `python -c "from torchvision.models.detection import KeypointRCNN_ResNet50_FPN_Weights as W; W.COCO_V1.get_state_dict(progress=True, check_hash=True, weights_only=True)"` in that environment. Review uses the local Torch Hub cache and never downloads weights during production. Without the weights it uses visual observations alone. When a single actor appears to violate a scripted face contact and the initial wrist reading is missing, Studio can run the same CPU model on mirrored and padded views of that frame. Both must agree after correcting the mirror. No neighboring frame can clear a suspected switch.

Expand **Shooting plan** on a rejected clip to see **Keep for retake**. The director carries unaffected choices into the next plan and keeps the approved opening image and soundtrack for a motion repair. A confirmed opening defect can require a new still. LTX renders the shot again, so the original clip remains available but individual frames can differ.

When a shot is underspecified or contradictory before rendering—or fails two takes in a row—the Director diagnoses its own plan rather than blindly retrying the same prompt. For vague visual/framing/anatomy failures, it rewrites and enriches the shot's working prompts and `scene_plan` with concrete camera, lighting, pose and hand/prop details (preserving the original authored prompts). For overloaded shots of at least three seconds with repeated action, timing or contact failures, the Director can split the action into up to four clips. Together they keep the original frame count at 24 fps, soundtrack timing and Bible numbering.

The player, progress display and retake list use stable labels such as **Shot 15** and **Shot 15 · Continuation 1**. The shooting plan separately identifies the source, for example **Bible scene 14 · Part 2 of 2**. A continuation carries the story forward. Check **From Shot 15** for the planned continuous movement or cut. Open **Director plan refinements** to inspect the split and prompt changes.

Before generating another take, the Director rechecks eligible saved rejects with the original direction and records the previous verdict. A disputed wrist or prop reading needs evidence from the exact frames around the change. A disputed crop gets a full-frame check. Approving a still only clears the guide for animation. Overlapping clips, mismatched guide images and superseded takes are excluded from independent recovery.

If a recheck confirms an opening contact or entry failure, the Director rebuilds the starting image for an independent shot. The original Bible still remains available as a reference. A hand switch later in the take can keep the approved starting image. Retakes use recent distinct failures to choose a change in staging, contact, visibility, timing or camera movement. For example, a recurring handoff problem gets separate reach, contact and release beats. The review records the selected change in `retake`. The existing retry limits still apply.

For music and dialogue productions, Studio detects vocal gender (`female`, `male`, `duet` or `uncertain`) on the isolated vocal stem or rendered speech track—using either an optional pinned local audio classifier (`music_analysis.voice_gender_model`) or the built-in acoustic pitch/formant analyzer—and lets you confirm or override each lyric line in the Song Map. During planning, video conditioning and Director video review (`voice_gender_match`), a female singing/speaking voice requires a female character to sing/lip-sync (and male for male), keeping opposite-gender characters' lips closed for off-screen vocals, unless the script or Bible explicitly specifies an intentional voice contrast (such as a mustachioed male with a super soft voice).

For full movies and multi-episode series from a novel (in `dialogue` or `silent` mode), **Expand Bible** extracts character voice profiles (`gender`, `voice_style`) and recurring **OST Score Themes** alongside cast, locations, and props. The initial location design has five views (`establishing_wide`, `reverse_view`, `left_side`, `right_side`, `detail_angle`), and LoRA training + ComfyUI binding support **Characters, Locations, and Props** alike to help maintain consistency. Review new angles against the approved designs. Auditioned voices are checked against the character's Bible gender (`voice_casting`), OST themes can be imported or generated locally and automatically duck underneath spoken dialogue via sidechain compression during film assembly (`ost_score`), and the **Series Vault** saves and imports locked Character/Location/Prop LoRAs, voice samples, continuity rules, and OST themes across every chapter or episode.

For character-sung music videos and musical scenes, **Character Singing Voice Conversion (SVC)** (`singing_voice.py` + `svc_worker.py`) tunes the HTDemucs-isolated guide vocals to your main character's voice—using either zero-shot local **Seed-VC** (directly from the character's locked voice WAV), a permanent trained **RVC v2** model (`.pth` + optional `.index` persisted in the Bible and Series Vault), or a custom ComfyUI SVC profile—supports multi-character duet routing by detected `vocal_gender` (female lines → female lead, male lines → male lead) with automatic $F_0$ pitch-shift estimation, and remixes the converted vocals cleanly onto the HTDemucs instrumental stem while preserving the original track as a one-click backup.

The separate whole-shot review uses selected frames and Bible references to check identity, timing, action completion and tension. Adjacent clips are screened together once both pass. Older approved videos without full coverage are audited after first-pass rendering and before assembly. A failed audit reopens the affected take and its linked dependents. Original clips remain available. Full-frame review takes longer, and vision models can still misinterpret small details or occlusions. Review the assembled film before release.

For a full shot of clean black, write `Hold on black` or `保持全黑` as the complete action with an empty cast. Studio creates a black background directly and checks brightness and color across every decoded frame before adding titles. A credit-only continuation can also use this path after an explicit fade to black when the credits cover its entire duration. A dark scene, fading embers or a cut to black at the end of a visible shot keep their scripted action.

Write the story beats and any details you care about. The local planner fills gaps in the opening, movement and ending using the previous approved ending when available and the next scripted beat. For example, a hand pushing a door can finish the movement early enough for the light through the gap to lead into the next shot. An explicit hand, camera position, reveal or cut in the Bible takes priority. The saved cut keeps the staging for each reviewed attempt. On rejection the planner sees the failed staging and evidence and revises the next attempt.

Open **Production Bible addendum → Film edit** to see how the Director intends each shot to lead into the next. The local planner reads the story and an outline of the film, then considers each outgoing action alongside the next opening, lyrics, timing and title cues. It saves one decision per transition. This adds planning time before rendering. A restart can reuse completed decisions. Rewriting a shot prompts a fresh look at both neighboring edits.

**Planning a transition.** Describe what changes in the frame and what the viewer should follow. For example, let the light on a stairwell recede as the camera descends. Keep a faint shelf edge visible and let a small amber point grow at lower left. Open the next angle on a candle in that position, then shift focus to the figure beyond it. The Director can use the filmed exit to stage the next angle without copying the previous composition.

**Music videos.** The Director considers the last beat before a mapped chorus, the first and last beats within it, and the action that resumes afterward. A pre-chorus or a candidate label alone does not establish a chorus. If an action continues through a section change, the camera can stay with it. A later return to the same room can use the earlier framing to show what has disappeared. These planning checks use the existing timeline and require no additional models.

The reviewer inspects the opening separately for carried props and projected wall shadows. It checks visible support, changes of grip, scripted stops, door movement, eyes and facial motion. For a wall shadow it looks for a change in illumination across the same surface feature. A locked projection also requires a connected base and stable landmarks. Scripted contour changes need evidence of local changes in light before a final flash. A human silhouette in a doorway does not automatically require wall projection.

Once both clips pass, the Director normally checks three frames on each side of the cut. For an eyeline match, guided camera move, shared surface or continuous take, it also samples the middle and end of the incoming shot. A failed connection can trigger one automatic correction of the affected side and any dependent shots. The final assembly checks the exact clip pairs again against saved approvals. Unresolved edits block export. Sampling and model judgments can miss brief faults or reject plausible takes.

For local Gemma vision review, `image_quality.gpu_layers` defaults to `"auto"`. With NVIDIA memory reporting available, Studio estimates how many layers fit, leaving the rest in system memory. Set a layer count manually if needed. Zero uses CPU and -1 requests full GPU loading. This estimate cannot guarantee that a model will fit. Use a compatible vision model and projector with enough available system RAM. The optional `image_quality.fallback` takes its own `model` and `mmproj` paths. On a recognized refusal the first worker exits before the backup reviews the same media. If neither can assess it, Studio retains the candidate without spending another render attempt.

## Test and develop

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -q
node tests/studio_lora_ui.cjs
```

The Python suite uses temporary directories, local mock servers and real FFmpeg media fixtures. Node.js is needed only for the browser code test. For a live, GPU-consuming render test on an idle machine, use a fresh output folder. Supply an additional `--guard-library` for each other Studio library that might have queued work.

```powershell
.\.venv\Scripts\python.exe -B -m studio.smoke --output artifacts/live-test
```

The smoke test makes an original still, a reference-conditioned still, a short clip and a nine-frame continuation. A completed test writes verified.json. It does not certify actor identity or film quality. Review the actual output.

The main modules are [workflow construction](studio/workflows.py), [director](studio/director.py), [engine](studio/engine.py), [setup](studio/preflight.py), [bible importer](studio/bible.py) and [browser interface](studio/web). See the [production guide](studio/README.md) for more.

## Privacy and distribution

Keep local configuration, libraries, portraits, recordings, logs and weights outside public commits. The app binds to loopback. Sharing material with an external writing or image service is a separate manual step. This repository includes no model weights or third-party node packs. Choose a project license before offering reuse rights. Verify the permissions for your own media and any third-party material you add.
