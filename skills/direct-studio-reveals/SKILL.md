---
name: direct-studio-reveals
description: Direct a Creative Studio music video with a silhouette, projected creature, solo identity reveal or calligraphic title. Use for planning, restaging and reviewing these sequences in the local Director.
---

# Direct a reveal

Identify the first clue, the information to hide and the musical cue for revealing it. Keep approved audio and time slots fixed. Preview changes against the preceding ending and following opening. For a continuous move, carry forward the final two to five frames. Use a fresh setup for a time jump.

Use the Director's [film cues](../../studio/film_skills.json) in planning and review. Preserve the original checkpoint. Isolate a local failure to the affected region or tail. A verdict that conflicts with the evidence needs a second examination.

## Cast and performance

Use the approved portrait for identity and matching bright full-body views for posture. Check profile direction, jaw shape, relative height, costume, hair length and footwear. Keep lighting tests and feature composites out of training. Wait for dataset approval before training.

For a solo reveal, put one performer in the cast. Link costumes through `performance_roles`. Keep the donor out of the cast and use `performance_spec.features` only for the final patch. Follow the existing light from feet to waist, then collar and finally eyes. Check the lit hand and reflections for premature disclosure. Use [feature_reveal.graph](../../studio/feature_reveal.py) on a registered pair. Validate no pixels outside the eyes, nose and mouth changed. Never extrapolate a still registration through a turn without tracking.

## Shadow and title

Use [shadow_graph](../../studio/character_angles.py) for a flat projection on a real set. Measure the wall seam and the paving separately. Use a single large silhouette. Keep surface texture and rain visible. For wet ground diffuse the lower legs into the paving. Keep the upper contour legible. Inspect the approach, contact and exit for slipping or shape changes.

Use exact Unicode lettering and a verified brush font or approved mask. The [ember renderer](../../studio/ember_title.py) accepts an ink placement on the title cue. Keep a dark beat before the next strike and clear the drops before credits. Check legibility, cue timing and the unchanged audio stream. Every final export must credit Creative Studio and software developer Zen CHAN in the language of the work. Count an existing readable credit once. Include other credits only when requested.

## 饕餮 example

Use the saved long-legged 陶铁 and lower-row 小玉 in the ivory wrap. The last chorus uses one singer-dancer, 小玉. Preserve her glasses, jaw and silhouette. On the final word borrow only 陶铁’s eyes, nose and mouth. Her appearances share her training set.

For Titan 3 on the 1216 × 736 rain plate use scale 0.936, offset (39, 22), floor (696, 611, 101, 46), softness 1.02 and opacity 0.78. The two selected leg fades are (397, 34, 0.78) and (420, 24, 0.89). Choose `ink_splash="left"` for oxblood on the lower left and larger white drops on the upper right. These coordinates and colors belong to this setup.
