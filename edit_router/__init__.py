"""Edit detection and shot routing for IMAGE batches."""

import torch

from .detection import detect

CATEGORY = "video/analysis"


def _batch(images):
    if not isinstance(images, torch.Tensor) or images.ndim not in (3, 4):
        raise ValueError("Connect an IMAGE batch shaped [frames, height, width, channels].")
    return images[None] if images.ndim == 3 else images


def _span(start, stop):
    count = stop - start
    frames = f"frame {start}" if count == 1 else f"frames {start}–{stop - 1}"
    return f"{frames} ({count})"


def _edit(edit, blended):
    """Describe one edit. Frame numbers start at 0."""
    if not edit.blended:
        return f"Cut after frame {edit.out}."
    frames = "1 blended frame" if edit.blended == 1 else f"{edit.blended} blended frames"
    return f"Transition from frame {edit.out} to {edit.into}, {frames} {blended}."


def _flashes(found):
    return [f"Flash at {_span(a, b + 1)}, left in place." for a, b in found.flashes]


class EditRouter:
    CATEGORY = CATEGORY
    FUNCTION = "split"
    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("before_edit", "after_edit", "report")
    DESCRIPTION = (
        "Split a batch at its first edit. A hard cut keeps every frame. Frames that blend "
        "both shots in a short dissolve are left out. With no edit, everything goes to "
        "before_edit and after_edit is empty. Use Split Shots for any number of edits."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",)}}

    # Workflows saved with version 0.1 may still send threshold and stable_frames.
    def split(self, images, **_):
        images = _batch(images)
        found = detect(images)
        if not found.edits:
            report = [f"No edit in {found.frames} frames. Everything went to before_edit."]
            return (images, images[:0], "\n".join(report + _flashes(found)))
        edit = found.edits[0]
        report = [
            f"before_edit {_span(0, edit.out + 1)}, after_edit {_span(edit.into, found.frames)}.",
            _edit(edit, "removed"),
        ]
        later = len(found.edits) - 1
        if later:
            edits = "1 more edit follows" if later == 1 else f"{later} more edits follow"
            report.append(f"{edits} in after_edit. Use Split Shots to separate them all.")
        return (images[: edit.out + 1], images[edit.into :], "\n".join(report + _flashes(found)))


class SplitShots:
    CATEGORY = CATEGORY
    FUNCTION = "split"
    RETURN_TYPES = ("IMAGE", "INT", "STRING")
    RETURN_NAMES = ("shots", "shot_count", "report")
    OUTPUT_IS_LIST = (True, False, False)
    DESCRIPTION = (
        "Split a batch at every edit, however many there are. The next node runs once per "
        "shot. Follow it with Join Shots to put the shots back in order."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "blended_frames": (
                    ["keep", "remove"],
                    {
                        "default": "keep",
                        "tooltip": "Frames that mix two shots in a short dissolve. Keep leaves "
                        "them at the end of the outgoing shot, so no frame is lost. Remove drops "
                        "them for a clean cut and a shorter result.",
                    },
                ),
            }
        }

    def split(self, images, blended_frames="keep"):
        images = _batch(images)
        found = detect(images)
        keep = blended_frames == "keep"
        ranges = found.shots(keep_blended=keep)
        total = "1 shot" if len(ranges) == 1 else f"{len(ranges)} shots"
        report = [f"{total} in {found.frames} frames."]
        if len(ranges) > 1:
            report += [f"Shot {n}: {_span(*r)}" for n, r in enumerate(ranges, 1)]
        blended = "kept with the outgoing shot" if keep else "removed"
        report += [_edit(edit, blended) for edit in found.edits] + _flashes(found)
        shots = [images] if len(ranges) == 1 else [images[a:b] for a, b in ranges]
        return (shots, len(ranges), "\n".join(report))


class JoinShots:
    CATEGORY = CATEGORY
    FUNCTION = "join"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    INPUT_IS_LIST = True
    DESCRIPTION = (
        "Put the shots from Split Shots back into one batch, in order. After frame "
        "interpolation, set hold_last_frame to the multiplier minus 1 to keep the timing."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "shots": ("IMAGE",),
                "hold_last_frame": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 64,
                        "tooltip": "Repeat the final frame of each shot this many times before "
                        "the next shot. Interpolating shots separately adds no frames across a "
                        "cut. Multiplier minus 1 fills that gap.",
                    },
                ),
            }
        }

    def join(self, shots, hold_last_frame=(0,)):
        hold = int(hold_last_frame[0])
        shots = [_batch(shot) for shot in shots]
        shots = [shot for shot in shots if len(shot)] or shots[:1]
        sizes = {tuple(shot.shape[1:]) for shot in shots}
        if len(sizes) > 1:
            raise ValueError(
                "Every shot needs the same height, width and channels to join. Got "
                + ", ".join("×".join(map(str, size)) for size in sorted(sizes))
                + "."
            )
        if len(shots) == 1:
            return (shots[0],)
        parts = []
        for shot in shots[:-1]:
            parts.append(shot)
            if hold:
                parts.append(shot[-1:].expand(hold, -1, -1, -1))
        return (torch.cat((*parts, shots[-1])),)


def _multiplier(source, interpolated):
    """Output frames per source step. Source frame k then sits at k * multiplier."""
    if source < 2 or interpolated == source:
        return 1
    if interpolated > source:
        # Most interpolators stop on the last source frame. Some pad to a full multiple.
        if (interpolated - 1) % (source - 1) == 0:
            return (interpolated - 1) // (source - 1)
        if interpolated % source == 0:
            return interpolated // source
    raise ValueError(
        f"Restore Cuts cannot line up {interpolated} interpolated frames with {source} source "
        "frames. Connect the same frames to source that went into the interpolation node, "
        "and set that node to a whole multiplier, not a target frame rate."
    )


class RestoreCuts:
    CATEGORY = CATEGORY
    FUNCTION = "restore"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "report")
    DESCRIPTION = (
        "Place after any frame interpolation node. Finds the cuts in the source frames and "
        "replaces the frames invented across each one with the last real frame before it. "
        "Frame count and timing stay the same. For models that read the whole sequence at "
        "once, use Split Shots before interpolating instead."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source": (
                    "IMAGE",
                    {"tooltip": "The frames that went into the interpolation node."},
                ),
                "interpolated": (
                    "IMAGE",
                    {"tooltip": "The frames that came out of it. The multiplier is worked out "
                     "from the two frame counts."},
                ),
            }
        }

    def restore(self, source, interpolated):
        source, interpolated = _batch(source), _batch(interpolated)
        multiplier = _multiplier(len(source), len(interpolated))
        report = [
            f"{multiplier}x interpolation, {len(source)} source frames, "
            f"{len(interpolated)} interpolated."
        ]
        found = detect(source) if multiplier > 1 else None
        if not found or not found.abrupt:
            report.append("Nothing to restore. Every frame passed through unchanged.")
            return (interpolated, "\n".join(report))
        # A model that works on pairs of frames invents only between two neighbours,
        # so the damage from an abrupt step stays between those two source frames.
        images = interpolated.clone()
        for step in found.abrupt:
            start = step * multiplier
            images[start + 1 : start + multiplier] = images[start]
        steps = "1 step" if len(found.abrupt) == 1 else f"{len(found.abrupt)} steps"
        report += [_edit(edit, "kept") for edit in found.edits] + [
            f"Flash at {_span(a, b + 1)}." for a, b in found.flashes
        ]
        report.append(
            f"Replaced {len(found.abrupt) * (multiplier - 1)} invented frames across {steps}."
        )
        return (images, "\n".join(report))


NODE_CLASS_MAPPINGS = {
    "CG_EditRouter": EditRouter,
    "CG_SplitShots": SplitShots,
    "CG_JoinShots": JoinShots,
    "CG_RestoreCuts": RestoreCuts,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "CG_EditRouter": "Edit Router",
    "CG_SplitShots": "Split Shots",
    "CG_JoinShots": "Join Shots",
    "CG_RestoreCuts": "Restore Cuts",
}
