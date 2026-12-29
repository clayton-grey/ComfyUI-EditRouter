"""Synthetic detection tests. No media or ComfyUI installation required."""

import unittest

import torch
import torch.nn.functional as F

from edit_router.detection import Edit, detect


def texture(seed, height=64, width=96):
    """A picture with broad shapes and fine detail, like a photograph."""
    rng = torch.Generator().manual_seed(seed)
    coarse = torch.rand(1, 3, 6, 9, generator=rng)
    fine = torch.rand(1, 3, height // 2, width // 2, generator=rng)
    image = 0.7 * F.interpolate(coarse, (height, width), mode="bicubic") + 0.3 * F.interpolate(
        fine, (height, width), mode="bilinear"
    )
    return image[0].permute(1, 2, 0).clamp(0, 1)


def pan(image, count, speed=2, start=0):
    """Move the picture sideways by a steady amount per frame."""
    return torch.stack([image.roll(speed * (start + i), 1) for i in range(count)])


def edits(images):
    return [(edit.out, edit.into) for edit in detect(images).edits]


class CutTests(unittest.TestCase):
    def test_every_cut_is_found_at_its_frame(self):
        # Edits fall on the internal chunk edges. The first keeps luma constant.
        x = torch.zeros(24, 64, 96, 3)
        x[:8, ..., 0] = 1
        x[8:16, ..., 1] = 0.2126 / 0.7152
        x[16:] = 0.8
        found = detect(x)
        self.assertEqual(found.edits, (Edit(7, 8), Edit(15, 16)))
        self.assertEqual(found.abrupt, (7, 15))
        self.assertEqual(found.shots(), [(0, 8), (8, 16), (16, 24)])

    def test_cut_between_moving_shots(self):
        x = torch.cat((pan(texture(1), 9), pan(texture(2), 11, start=9)))
        self.assertEqual(edits(x), [(8, 9)])

    def test_motion_is_not_an_edit(self):
        self.assertEqual(edits(pan(texture(3), 20)), [])
        self.assertEqual(edits(pan(texture(3), 20, speed=5)), [])
        # Gradually increase travel, including a single duplicated frame.
        ramp = torch.linspace(0, 1, 96).expand(64, -1)
        base = torch.stack((ramp, 1 - ramp, ramp), -1)
        x = torch.stack([base.roll(i * i // 16, 1) for i in range(20)])
        self.assertEqual(edits(x), [])

    def test_first_and_last_frame(self):
        x = torch.zeros(23, 64, 96, 3)
        x[[0, -1]] = 0.8
        self.assertEqual(edits(x), [(0, 1), (21, 22)])

    def test_portrait_and_other_sizes(self):
        for height, width in ((96, 64), (240, 135), (37, 53)):
            with self.subTest(size=(height, width)):
                a, b = texture(4, height, width), texture(5, height, width)
                x = torch.cat((pan(a, 10, 1), pan(b, 10, 1, start=10)))
                self.assertEqual(edits(x), [(9, 10)])

    def test_channels_and_stray_values(self):
        x = torch.cat((pan(texture(6), 10), pan(texture(7), 10, start=10)))
        alpha = torch.cat((x, torch.ones_like(x[..., :1])), -1)
        self.assertEqual(edits(alpha), [(9, 10)])
        self.assertEqual(edits(x[..., :1]), [(9, 10)])
        x[3, 0, 0, 0] = float("nan")
        x[5] *= 1.02
        self.assertEqual(edits(x.half()), [(9, 10)])

    def test_too_short_to_hold_an_edit(self):
        for count in (0, 1):
            found = detect(torch.zeros(count, 64, 96, 3))
            self.assertEqual((found.edits, found.shots()), ((), [(0, count)]))
        x = torch.zeros(2, 64, 96, 3)
        x[1] = 1
        self.assertEqual(edits(x), [(0, 1)])


class TransitionTests(unittest.TestCase):
    def test_short_dissolve_between_moving_shots(self):
        a, b = pan(texture(8), 24, speed=1), pan(texture(9), 24, speed=1)
        for blended in (1, 2):
            with self.subTest(blended=blended):
                x = torch.cat((a[:10], b[10:])).clone()
                for i in range(blended):
                    w = (i + 1) / (blended + 1)
                    x[10 + i] = (1 - w) * a[10 + i] + w * b[10 + i]
                found = detect(x)
                self.assertEqual(found.edits, (Edit(9, 10 + blended),))
                self.assertEqual(found.edits[0].blended, blended)
                self.assertEqual(found.shots(), [(0, 10), (10 + blended, 24)])
                self.assertEqual(found.shots(keep_blended=True), [(0, 10 + blended), (10 + blended, 24)])

    def test_still_dissolve(self):
        x = torch.zeros(20, 64, 96, 3)
        x[7:11] = torch.linspace(0.1, 0.4, 4).reshape(-1, 1, 1, 1)
        x[11:] = 0.4
        self.assertEqual(edits(x), [(6, 10)])

    def test_slow_dissolve_is_left_alone(self):
        # Nothing here is abrupt, so frame interpolation can run straight through.
        a, b = pan(texture(8), 40, speed=1), pan(texture(9), 40, speed=1)
        weight = torch.linspace(0, 1, 14)[1:-1].reshape(-1, 1, 1, 1)
        x = torch.cat((a[:14], (1 - weight) * a[14:26] + weight * b[14:26], b[26:]))
        found = detect(x)
        self.assertEqual((found.edits, found.abrupt), ((), ()))

    def test_two_cuts_too_close_to_leave_a_shot(self):
        x = torch.cat((pan(texture(10), 10), pan(texture(11), 3), pan(texture(12), 10)))
        self.assertEqual(edits(x), [(9, 13)])
        x = torch.cat((pan(texture(10), 10), pan(texture(11), 5), pan(texture(12), 10)))
        self.assertEqual(edits(x), [(9, 10), (14, 15)])


class FlashTests(unittest.TestCase):
    def test_flash_keeps_the_shot_whole(self):
        # Across a longer gap, a moving shot can no longer be matched with confidence.
        for moving, lengths in ((False, (1, 2, 4)), (True, (1, 2))):
            for length in lengths:
                with self.subTest(moving=moving, length=length):
                    x = pan(texture(13), 24) if moving else torch.zeros(24, 64, 96, 3)
                    x[10 : 10 + length] = 1
                    found = detect(x)
                    self.assertEqual(found.edits, ())
                    self.assertEqual(found.flashes, ((10, 9 + length),))
                    # The steps into and out of the flash still cannot be interpolated.
                    self.assertEqual(found.abrupt, (9, 9 + length))

    def test_flash_beside_a_cut_is_part_of_the_edit(self):
        x = torch.cat((pan(texture(14), 10), pan(texture(15), 12)))
        x[10] = 1
        self.assertEqual(edits(x), [(9, 11)])


if __name__ == "__main__":
    unittest.main()
