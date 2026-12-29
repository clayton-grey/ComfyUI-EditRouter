"""Find edits in an IMAGE batch. Read-only: nothing is trimmed, blended or smoothed."""

from dataclasses import dataclass
from statistics import median

import torch
import torch.nn.functional as F

# Every measurement uses one small thumbnail per frame, so cost and thresholds
# are independent of the source resolution.
_ROWS, _COLS = 64, 96
_SERIES = ("changes", "colors", "chroma", "areas", "residuals", "widespread")
# Fewer frames than this between two changes cannot stand as a shot of their own.
_SHORTEST_SHOT = 5


def _luma(rgb):
    """BT.709 in limited-range units, so thresholds read as 8-bit video levels."""
    r, g, b = rgb.unbind(-1)
    return 16 + 219 * (0.2126 * r + 0.7152 * g + 0.0722 * b)


def _thumbnails(batch):
    """[n,H,W,C] -> [n,3,64,96] float32 in 0-1, long edge horizontal."""
    x = batch.to(torch.float32)
    x = x[..., :3] if x.shape[-1] >= 3 else x[..., :1].expand(-1, -1, -1, 3)
    x = x.permute(0, 3, 1, 2)
    if x.shape[2] > x.shape[3]:
        x = x.transpose(2, 3)
    return F.adaptive_avg_pool2d(x, (_ROWS, _COLS)).nan_to_num(0.0).clamp(0.0, 1.0)


def _widespread(error):
    return ((error > 12).float().mean((-2, -1)) >= 0.60) | (
        (error > 6).float().mean((-2, -1)) >= 0.90
    )


def _unmatched(source, target):
    """Luma error left after each 8x8 tile looks for its best nearby translation.

    A pan moves nearly every pixel, yet each tile still finds itself a few
    pixels away. Across a cut most tiles find nothing.
    """
    padded = F.pad(target[:, None], (5, 5, 3, 3), mode="replicate")[:, 0]
    candidates = padded.unfold(1, _ROWS, 1).unfold(2, _COLS, 1)
    error = (source[:, None, None] - candidates).abs().flatten(1, 2)
    best = F.avg_pool2d(error, 8).amin(1)
    return best.mean((1, 2)), _widespread(best)


def measure(images):
    """Per-interval change statistics. Interval t runs from frame t to t+1."""
    if len(images) < 2:
        return {name: [] for name in (*_SERIES, "alignments")}
    summaries, alignments = [], []
    prev = last_delta = None
    for batch in images.split(8):
        small = _thumbnails(batch)
        if prev is not None:
            small = torch.cat((prev, small))
        prev = small[-1:].clone()
        if len(small) < 2:
            continue
        delta = small.diff(dim=0) * 219
        y = _luma(small.permute(0, 2, 3, 1))
        errors, flags = _unmatched(y[:-1], y[1:])
        dy = y.diff(dim=0).abs()
        # RGB catches a scene change that preserves luminance. Pool the signed
        # differences first so moving detail within a tile mostly cancels.
        coarse = F.avg_pool2d(delta, 8)
        tiles = coarse.abs().mean(1)
        summaries.append(
            torch.stack(
                (
                    dy.mean((1, 2)),
                    tiles.mean((1, 2)),
                    (coarse - coarse.mean(1, keepdim=True)).abs().mean((1, 2, 3)),
                    (tiles > 6).float().mean((1, 2)),
                    errors,
                    flags.float(),
                )
            )
        )
        # Successive steps of a dissolve point the same way.
        if last_delta is not None:
            delta = torch.cat((last_delta, delta))
        last_delta = delta[-1:].clone()
        vectors = delta.flatten(1)
        alignments.append(F.cosine_similarity(vectors[1:], vectors[:-1]))
    series = dict(zip(_SERIES, torch.cat(summaries, 1).tolist()))
    series["alignments"] = torch.cat(alignments).tolist() if alignments else []
    return series


def _sides(series, t):
    """Up to four steps before t and four after, as separate groups.

    The frames beyond a cut belong to another shot. Pooling both sides would
    let a still shot make ordinary motion in its neighbour look abrupt.
    """
    return [side for side in (series[max(0, t - 4) : t], series[t + 1 : t + 5]) if side]


def _usual(series, t):
    return max((median(side) for side in _sides(series, t)), default=0)


def _outlier(series, t, floor):
    limit = floor
    for side in _sides(series, t):
        center = median(side)
        spread = median(abs(x - center) for x in side)
        limit = max(limit, 2.5 * center, center + 5 * spread)
    return series[t] > limit


def abrupt(series):
    """Steps that cannot be explained as motion within one shot."""
    changes, colors, chroma = series["changes"], series["colors"], series["chroma"]
    residuals = series["residuals"]
    found = set()
    for t, area in enumerate(series["areas"]):
        if changes[t] > max(12, 3.5 * _usual(changes, t)):
            found.add(t)
        elif area >= 0.25 and (_outlier(changes, t, 7) or _outlier(chroma, t, 6)):
            found.add(t)
        elif (area >= 0.75 and colors[t] > 28) or series["widespread"][t]:
            # A fast pan over fine texture stays hard to match on every frame.
            # Require disagreement that is new compared with the frames around it.
            if residuals[t] > (1.5 if area >= 0.55 else 2.5) * _usual(residuals, t):
                found.add(t)
    return found


def gradual(series):
    """Pairs of steps that point the same way, as successive steps of a dissolve do."""
    colors = series["colors"]
    found = set()
    for t, cosine in enumerate(series["alignments"]):
        if cosine > 0.96 and min(colors[t : t + 2]) > 2 and sum(colors[t : t + 2]) > 8:
            found.update((t, t + 1))
    return found


def _groups(steps):
    """[first, last] spans of steps with too few frames between them to hold a shot."""
    groups = []
    for t in sorted(steps):
        if groups and t - groups[-1][1] < _SHORTEST_SHOT:
            groups[-1][1] = t
        else:
            groups.append([t, t])
    return groups


def _carried(images, step, far):
    """Share of the change across an edit that the step from frame `step` already makes."""
    frames = _thumbnails(images[[step, step + 1, far]])
    # Compare fine detail. Broad shifts in brightness also occur within a shot.
    frames = frames - F.avg_pool2d(F.pad(frames, (2, 2, 2, 2), mode="replicate"), 5, stride=1)
    a, b, end = frames.flatten(1)
    # Measure from the middle of the step so its own motion does not bias the result.
    across = end - (a + b) / 2
    if far < step:
        across = -across
    return float((b - a) @ across) / max(float(across @ across), 1e-6)


def _complete(images, residuals, first, last, lo, hi):
    """Take in neighbouring steps that are the weaker ends of the same transition.

    The first and last steps of a dissolve are easy to miss beside the larger
    ones. Accept a neighbour only if it is harder to match than the shot beyond
    it and moves the picture toward the far side of the edit.
    """

    def joins(step, beyond, far):
        if not beyond or residuals[step] <= 1.5 * median(beyond) + 1:
            return False
        return _carried(images, step, far) > 0.1

    while first > lo and joins(first - 1, residuals[max(lo, first - 5) : first - 1], last + 1):
        first -= 1
    while last + 1 < hi and joins(last + 1, residuals[last + 2 : min(hi, last + 6)], first):
        last += 1
    return first, last


def _same_shot(images, out, into, lo, hi):
    """Would the picture carry straight on if the frames between out and into were deleted?

    Sample the surrounding frames at the same spacing, so every step in the
    comparison covers the same amount of time and ordinary motion cancels out.
    """
    gap = into - out
    left = list(range(out, max(lo, out - 4 * gap) - 1, -gap))[::-1]
    right = list(range(into, min(hi, into + 4 * gap) + 1, gap))
    series = measure(images[left + right])
    step = len(left) - 1
    # Ask for a positive match. Motion too fast to follow proves nothing.
    return step not in abrupt(series) and not series["widespread"][step]


@dataclass(frozen=True)
class Edit:
    """A change of shot. Frames strictly between out and into are blends of both."""

    out: int  # last frame of the outgoing shot
    into: int  # first frame of the incoming shot

    @property
    def blended(self):
        return self.into - self.out - 1


@dataclass(frozen=True)
class Detection:
    frames: int
    edits: tuple[Edit, ...]
    # First and last frame of each brief interruption that returns to the same shot.
    flashes: tuple[tuple[int, int], ...]
    # Steps that no interpolator should bridge, including those around flashes.
    # Step t joins frames t and t+1.
    abrupt: tuple[int, ...]

    def shots(self, keep_blended=False):
        """Half-open frame ranges. Blended frames stay with the outgoing shot or are left out."""
        ranges, start = [], 0
        for edit in self.edits:
            ranges.append((start, edit.into if keep_blended else edit.out + 1))
            start = edit.into
        ranges.append((start, self.frames))
        return ranges


@torch.no_grad()
def detect(images):
    """Locate every edit in [frames, height, width, channels] images."""
    count = len(images)
    series = measure(images)
    sudden = abrupt(series)
    groups = _groups(sudden | gradual(series))

    edits, flashes = [], []
    lo = 0
    for n, (first, last) in enumerate(groups):
        hi = groups[n + 1][0] if n + 1 < len(groups) else count - 1
        if last > first and _same_shot(images, first, last + 1, lo, hi):
            # The picture returns to where it was. A flash, not a change of shot.
            flashes.append((first + 1, last))
        else:
            first, last = _complete(images, series["residuals"], first, last, lo, hi)
            edits.append(Edit(first, last + 1))
        lo = last + 1
    return Detection(count, tuple(edits), tuple(flashes), tuple(sorted(sudden)))
