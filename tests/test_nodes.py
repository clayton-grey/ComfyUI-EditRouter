"""Node behavior, the ComfyUI entry point and the example workflows."""

import importlib.util
import json
import sys
import unittest
from pathlib import Path

import torch

from edit_router import NODE_CLASS_MAPPINGS, EditRouter, JoinShots, RestoreCuts, SplitShots

from .test_detection import pan, texture

ROOT = Path(__file__).resolve().parents[1]


def clip(*shots):
    """Flat shots of the given lengths. Distinct levels make every boundary a cut."""
    levels = (0.1, 0.8, 0.4, 0.95, 0.25)
    parts = [torch.full((n, 64, 96, 3), levels[i % 5]) for i, n in enumerate(shots)]
    return torch.cat(parts)


def dissolve(before, blended, after):
    x = clip(before, blended + after)
    x[before : before + blended] = torch.linspace(0.1, 0.8, blended + 2)[1:-1].reshape(-1, 1, 1, 1)
    return x


class EditRouterTests(unittest.TestCase):
    def test_hard_cut_keeps_every_frame(self):
        x = clip(9, 15)
        before, after, report = EditRouter().split(x)
        self.assertTrue(torch.equal(before, x[:9]))
        self.assertTrue(torch.equal(after, x[9:]))
        self.assertIn("Cut after frame 8.", report)

    def test_no_edit_passes_the_batch_through(self):
        x = clip(20)
        before, after, report = EditRouter().split(x)
        self.assertIs(before, x)
        self.assertEqual(after.shape, (0, 64, 96, 3))
        self.assertIn("No edit", report)
        for short in (x[:1], x[:0]):
            self.assertIs(EditRouter().split(short)[0], short)

    def test_first_of_several_edits(self):
        before, after, report = EditRouter().split(clip(8, 8, 8))
        self.assertEqual((len(before), len(after)), (8, 16))
        self.assertIn("1 more edit follows", report)

    def test_blended_frames_are_removed(self):
        x = dissolve(8, 2, 10)
        before, after, report = EditRouter().split(x)
        self.assertTrue(torch.equal(before, x[:8]))
        self.assertTrue(torch.equal(after, x[10:]))
        self.assertIn("2 blended frames removed", report)

    def test_version_0_1_workflows(self):
        # Saved widgets are positional. With no widgets, old values have nowhere to land.
        self.assertEqual(EditRouter.INPUT_TYPES(), {"required": {"images": ("IMAGE",)}})
        self.assertEqual(EditRouter.RETURN_NAMES[:2], ("before_edit", "after_edit"))
        x = clip(9, 15)
        before, after, _ = EditRouter().split(x, threshold=0.09, stable_frames=3)
        self.assertEqual((len(before), len(after)), (9, 15))

    def test_single_image(self):
        image = torch.zeros(64, 96, 3)
        self.assertEqual(EditRouter().split(image)[0].shape, (1, 64, 96, 3))
        with self.assertRaises(ValueError):
            EditRouter().split(torch.zeros(4, 4))


class ShotTests(unittest.TestCase):
    def test_split_and_join_restore_the_batch(self):
        x = clip(8, 12, 5, 9)
        shots, count, report = SplitShots().split(x)
        self.assertEqual(([len(s) for s in shots], count), ([8, 12, 5, 9], 4))
        self.assertIn("Shot 3: frames 20–24 (5)", report)
        self.assertTrue(torch.equal(JoinShots().join(shots, [0])[0], x))

    def test_one_shot(self):
        x = clip(12)
        shots, count, report = SplitShots().split(x)
        self.assertEqual((len(shots), count), (1, 1))
        self.assertIs(shots[0], x)
        self.assertIs(JoinShots().join(shots, [3])[0], x)
        self.assertIn("1 shot in 12 frames.", report)

    def test_blended_frames(self):
        x = dissolve(8, 3, 10)
        removed, _, report = SplitShots().split(x, "remove")
        self.assertEqual([len(s) for s in removed], [8, 10])
        self.assertIn("3 blended frames removed", report)
        kept, _, report = SplitShots().split(x, "keep")
        self.assertEqual([len(s) for s in kept], [11, 10])
        self.assertIn("kept with the outgoing shot", report)
        self.assertTrue(torch.equal(JoinShots().join(kept, [0])[0], x))

    def test_hold_keeps_interpolated_timing(self):
        x = clip(8, 12, 6)
        shots, _, _ = SplitShots().split(x)
        for multiplier in (2, 4):
            with self.subTest(multiplier=multiplier):
                # What an interpolator returns for each shot: (frames - 1) * multiplier + 1.
                grown = [s[:1].expand((len(s) - 1) * multiplier + 1, -1, -1, -1) for s in shots]
                (joined,) = JoinShots().join(grown, [multiplier - 1])
                self.assertEqual(len(joined), (len(x) - 1) * multiplier + 1)
                # Each shot still starts where it did in the source.
                for start in (0, 8, 20):
                    self.assertTrue(torch.equal(joined[start * multiplier], x[start]))
                    if start:
                        self.assertFalse(torch.equal(joined[start * multiplier - 1], x[start]))

    def test_join_skips_empty_and_rejects_mixed_sizes(self):
        a, b = clip(4), clip(3)
        (joined,) = JoinShots().join([a, a[:0], b], [0])
        self.assertEqual(len(joined), 7)
        self.assertEqual(JoinShots().join([a[:0]], [2])[0].shape, (0, 64, 96, 3))
        with self.assertRaisesRegex(ValueError, "same height, width and channels"):
            JoinShots().join([a, torch.zeros(3, 32, 96, 3)], [0])

    def test_list_declarations(self):
        self.assertEqual(SplitShots.OUTPUT_IS_LIST, (True, False, False))
        self.assertIs(JoinShots.INPUT_IS_LIST, True)
        self.assertEqual(
            list(SplitShots.INPUT_TYPES()["required"]), ["images", "blended_frames"]
        )
        self.assertEqual(list(JoinShots.INPUT_TYPES()["required"]), ["shots", "hold_last_frame"])


def interpolate(x, multiplier, padded=False):
    """A stand-in interpolator: linear blends that keep source frame k at k * multiplier."""
    steps = [(1 - i / multiplier) * x[:-1] + (i / multiplier) * x[1:] for i in range(multiplier)]
    tail = x[-1:].expand(multiplier if padded else 1, -1, -1, -1)
    return torch.cat((torch.stack(steps, 1).flatten(0, 1), tail))


class RestoreCutsTests(unittest.TestCase):
    def test_invented_frames_across_cuts_become_holds(self):
        x = torch.cat((pan(texture(1), 8), pan(texture(2), 12, start=8), pan(texture(3), 6, start=20)))
        for multiplier in (2, 4):
            for padded in (False, True):
                with self.subTest(multiplier=multiplier, padded=padded):
                    y = interpolate(x, multiplier, padded)
                    untouched = y.clone()
                    images, report = RestoreCuts().restore(x, y)
                    self.assertEqual(images.shape, y.shape)
                    self.assertTrue(torch.equal(y, untouched))
                    changed = {i for i in range(len(y)) if not torch.equal(images[i], y[i])}
                    expected = set()
                    for cut in (7, 19):
                        held = range(cut * multiplier + 1, (cut + 1) * multiplier)
                        expected.update(held)
                        for i in held:
                            self.assertTrue(torch.equal(images[i], x[cut]))
                        self.assertTrue(torch.equal(images[(cut + 1) * multiplier], x[cut + 1]))
                    self.assertEqual(changed, expected)
                    self.assertIn(f"{multiplier}x interpolation", report)
                    self.assertIn("Cut after frame 7.", report)
                    self.assertIn(
                        f"Replaced {2 * (multiplier - 1)} invented frames across 2 steps.", report
                    )

    def test_nothing_to_restore(self):
        x = pan(texture(4), 16)
        y = interpolate(x, 2)
        images, report = RestoreCuts().restore(x, y)
        self.assertIs(images, y)
        self.assertIn("Nothing to restore", report)
        # The same batch on both inputs means no interpolation happened.
        cut = clip(8, 8)
        self.assertIs(RestoreCuts().restore(cut, cut)[0], cut)
        self.assertEqual(RestoreCuts().restore(x[:1], x[:1])[0].shape, x[:1].shape)

    def test_flash_is_held_on_both_sides(self):
        x = clip(20).clone()
        x[10] = 1
        images, report = RestoreCuts().restore(x, interpolate(x, 2))
        self.assertTrue(torch.equal(images[19], x[9]))
        self.assertTrue(torch.equal(images[21], x[10]))
        self.assertIn("Flash at frame 10 (1).", report)

    def test_interpolator_may_change_the_picture_size(self):
        x = clip(8, 8)
        y = interpolate(x, 2).repeat_interleave(2, 1).repeat_interleave(2, 2)
        images, _ = RestoreCuts().restore(x, y)
        self.assertEqual(images.shape, y.shape)
        self.assertTrue(torch.equal(images[15], y[14]))

    def test_counts_that_do_not_line_up(self):
        x = clip(8, 8)
        for frames in (7, 20, 30):
            with self.subTest(frames=frames):
                with self.assertRaisesRegex(ValueError, "whole multiplier"):
                    RestoreCuts().restore(x, interpolate(x, 2)[:frames])


class PackageTests(unittest.TestCase):
    def test_comfyui_entry_point(self):
        name = "ComfyUI-EditRouter"
        spec = importlib.util.spec_from_file_location(
            name, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
            self.assertEqual(
                module.NODE_DISPLAY_NAME_MAPPINGS,
                {
                    "CG_EditRouter": "Edit Router",
                    "CG_SplitShots": "Split Shots",
                    "CG_JoinShots": "Join Shots",
                    "CG_RestoreCuts": "Restore Cuts",
                },
            )
            for key, cls in module.NODE_CLASS_MAPPINGS.items():
                with self.subTest(key=key):
                    self.assertEqual(cls.CATEGORY, "video/analysis")
                    self.assertTrue(callable(getattr(cls, cls.FUNCTION)))
                    self.assertEqual(len(cls.RETURN_TYPES), len(cls.RETURN_NAMES))
        finally:
            for key in list(sys.modules):
                if key == name or key.startswith(name + "."):
                    del sys.modules[key]

    def test_examples_match_the_nodes(self):
        for filename in (
            "restore_cuts_after_interpolation.json",
            "interpolate_each_shot.json",
            "edit_router_first_edit.json",
        ):
            with self.subTest(example=filename):
                workflow = json.loads((ROOT / "examples" / filename).read_bytes())
                nodes = {node["id"]: node for node in workflow["nodes"]}
                self.assertEqual(len(nodes), len(workflow["nodes"]))
                for link, source, output, dest, slot, kind in workflow["links"]:
                    a = nodes[source]["outputs"][output]
                    b = nodes[dest]["inputs"][slot]
                    self.assertIn(link, a["links"])
                    self.assertEqual(link, b["link"])
                    self.assertEqual((a["type"], b["type"]), (kind, kind))
                for node in nodes.values():
                    cls = NODE_CLASS_MAPPINGS.get(node["type"])
                    if cls is None:
                        continue
                    required = cls.INPUT_TYPES()["required"]
                    self.assertEqual([i["name"] for i in node["inputs"]], list(required))
                    self.assertEqual([o["name"] for o in node["outputs"]], list(cls.RETURN_NAMES))
                    self.assertEqual([o["type"] for o in node["outputs"]], list(cls.RETURN_TYPES))
                    widgets = [i["name"] for i in node["inputs"] if "widget" in i]
                    self.assertEqual(len(node["widgets_values"]), len(widgets))
                    getattr(cls(), cls.FUNCTION)  # the saved type still resolves to a node

    def test_interpolation_example_wiring(self):
        workflow = json.loads((ROOT / "examples" / "interpolate_each_shot.json").read_bytes())
        nodes = {node["id"]: node for node in workflow["nodes"]}
        paths = {
            (nodes[source]["type"], nodes[dest]["type"], kind)
            for _, source, _, dest, _, kind in workflow["links"]
        }
        for path in (
            ("CG_SplitShots", "FrameInterpolate", "IMAGE"),
            ("FrameInterpolate", "CG_JoinShots", "IMAGE"),
            ("CG_JoinShots", "CreateVideo", "IMAGE"),
            ("GetVideoComponents", "CreateVideo", "AUDIO"),
        ):
            self.assertIn(path, paths)
        (model,) = (n for n in nodes.values() if n["type"] == "FrameInterpolate")
        (join,) = (n for n in nodes.values() if n["type"] == "CG_JoinShots")
        self.assertEqual(join["widgets_values"], [model["widgets_values"][0] - 1])

    def test_restore_example_wiring(self):
        name = "restore_cuts_after_interpolation.json"
        workflow = json.loads((ROOT / "examples" / name).read_bytes())
        nodes = {node["id"]: node for node in workflow["nodes"]}
        wires = {
            (nodes[source]["type"], nodes[dest]["type"], nodes[dest]["inputs"][slot]["name"])
            for _, source, _, dest, slot, _ in workflow["links"]
        }
        # The same frames feed the interpolator and the source input.
        for wire in (
            ("GetVideoComponents", "FrameInterpolate", "images"),
            ("GetVideoComponents", "CG_RestoreCuts", "source"),
            ("FrameInterpolate", "CG_RestoreCuts", "interpolated"),
            ("CG_RestoreCuts", "CreateVideo", "images"),
        ):
            self.assertIn(wire, wires)


if __name__ == "__main__":
    unittest.main()
