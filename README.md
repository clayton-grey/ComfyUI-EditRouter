# Edit Router for ComfyUI

Find the edits in a batch of video frames and work on each shot separately. Edit Router was made for frame interpolation. An interpolator asked to bridge a cut invents a morph between two unrelated pictures. Edit Router finds the cuts, so those frames can be replaced afterward or never created at all.

There is nothing to tune. Detection runs on small thumbnails, uses only PyTorch and needs no model weights.

## Quick start

Place this repository in `ComfyUI/custom_nodes/ComfyUI-EditRouter/` and restart ComfyUI. Look under `video/analysis`.

| Node | Use it to |
| --- | --- |
| **Restore Cuts** | Clean up after any interpolation node. It replaces the frames invented across each cut. |
| **Split Shots** | Split a batch at every edit, however many there are. The next node runs once per shot. |
| **Join Shots** | Put the shots back into one batch, in order. |
| **Edit Router** | Split a batch at its first edit into `before_edit` and `after_edit`. |

Each detecting node has a `report` output that lists what it found, with frame numbers starting at 0.

## Keep interpolation from crossing a cut

Pick the route by how your interpolation model works.

| Your model | Route |
| --- | --- |
| Works on two frames at a time, such as FILM, RIFE and GIMM-VFI | **Restore Cuts**, after interpolating |
| Reads the whole sequence at once, such as a video diffusion interpolator | **Split Shots** and **Join Shots**, around the interpolation node |

If you aren't sure, use Split Shots and Join Shots. That route suits both kinds.

### Restore Cuts

```text
frames → your interpolation node → Restore Cuts → video output
   └────────────── source ──────────────┘
```

Interpolate the whole clip as usual. Connect the same frames to the interpolation node and to `source`, and the result to `interpolated`. Restore Cuts finds the cuts in the source and replaces the frames invented across each one with the last real frame before it. The frame count and timing stay the same.

There is nothing to set. The multiplier is worked out from the two frame counts, so any interpolation node fits as long as it keeps the source frames at a fixed spacing. Use its multiplier setting. A target frame rate picks frames by time and breaks that spacing.

Open the [example workflow](examples/restore_cuts_after_interpolation.json), which uses ComfyUI's built-in **Run Frame Interpolation Model**.

### Split Shots and Join Shots

```text
Split Shots → your interpolation node → Join Shots → video output
```

A model that reads the whole sequence lets a cut influence frames well beyond it, so those frames cannot be repaired afterward. Split the batch first and the model never sees the other shot. The [example workflow](examples/interpolate_each_shot.json) shows the wiring. Any node with one IMAGE input and one IMAGE output can sit between the two.

**Set `hold_last_frame` on Join Shots to the multiplier minus 1.** Interpolating shots separately adds no frames across a cut, so each cut would shorten the result by that many frames. Join Shots repeats the last frame of the outgoing shot to fill the gap. Every cut then lands at its original time and the audio stays in sync. Leave it at 0 if your interpolation node returns exactly `frames × multiplier` for each shot.

Split Shots followed by Join Shots returns the original batch unchanged. Setting `blended_frames` to **remove** gives cleaner cuts where two shots overlap, and shortens the result by each frame removed.

This route is also the way to run any other per-shot step, such as color matching.

### Edit Router

For a single known edit, the [Edit Router example](examples/edit_router_first_edit.json) shows the two-output version. With no edit, every frame goes to `before_edit` and `after_edit` is empty.

## What counts as an edit

| In the footage | What happens |
| --- | --- |
| Hard cut | Split between the two frames. Every frame is kept. |
| Short dissolve, usually one or two blended frames | One edit. Split Shots keeps the blended frames at the end of the outgoing shot, or removes them if you set `blended_frames` to **remove**. Edit Router always removes them. |
| Flash that returns to the same shot | Left in place. The shot stays whole. Restore Cuts holds the frames on either side of it. |
| Slow dissolve or fade | Left in place. No single step is abrupt, and interpolation handles it well. |
| Pans, zooms and fast action | Left in place. |

Two changes with fewer than five frames between them count as one transition.

## How detection works

Each frame is reduced to a 96 × 64 thumbnail. For every step from one frame to the next, the detector measures how far brightness and color moved, how much of the picture changed, and how much is left unexplained after each small tile searches for itself a few pixels away. A pan changes nearly every pixel, yet each tile still finds its match nearby. Across a cut, most tiles find nothing.

A step counts as an edit when it stands out from the motion on both sides of it. Scores are never smoothed over time, so a cut is reported at its exact frame.

## What we saw in testing

We joined five generated 24 fps clips at known frames and checked what came back. Splits had to land on the exact frame.

| Test | Result |
| --- | --- |
| Hard cut between two clips, 12 positions per pair | 239 of 240 at the exact frame |
| Three cuts in one batch | 60 of 60 |
| The same cuts at double speed, for faster motion | 177 of 180 |
| Dissolve over one blended frame | 60 of 60 with the exact extent |
| Dissolve over two blended frames | 58 of 60 with the exact extent |
| Flash of one to four frames inside a shot | 53 of 60 left in place |
| Clips with no edit, at normal and double speed | No edit reported in any of 10 |

All missed cuts and dissolves were joins between two takes of the same scene. The other seven flashes, each two to four frames long in a fast pan, were treated as edits. The version 0.1 detector, at its defaults, found 3 of the same 240 hard cuts at the exact frame without dropping frames.

These clips also guided development, so the counts show what the detector was built to handle. They don't predict how it performs on other footage.

## Limits

- **Similar shots.** A cut between two takes with the same framing and colors can pass as continuous motion.
- **Sudden lighting changes.** A light switching on within a shot can register as a cut.
- **Dissolves of three or more blended frames.** These may be found in part, or left in place as a slow dissolve.
- **Flashes during fast motion.** If the picture cannot be matched across the flash, it is treated as an edit and its frames as blended.
- **Very short shots.** A shot of fewer than five frames is absorbed into the transition around it.

## Upgrading from 0.1

**Edit Router** no longer has `threshold` or `stable_frames`. Its node ID, the `images` input and the two image outputs are unchanged, and a `report` output follows them. Hard cuts now split at the exact frame and keep every frame.

## Development

Run the synthetic tests from this folder with PyTorch installed.

```sh
python -m unittest discover -s tests -t .
```

## License

[Apache License 2.0](LICENSE)
