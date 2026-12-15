"""Tests for Magik Frame Extract.

Run from the pack directory:

    python -m unittest discover -s tests -v

Uses the isolated dev environment (.dev-comfyui/dev-venv/bin/python);
never run against production. ComfyUI's `folder_paths` and
`comfy.model_management` are stubbed when not importable, so the tests
also work outside a ComfyUI checkout. Real PyAV and torch are used when
available; tests needing them skip otherwise.
"""

import importlib
import importlib.util
import math
import os
import sys
import tempfile
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

try:
    import av
    HAS_AV = True
except ImportError:
    HAS_AV = False

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

# Flat colors, far apart, so lossy H.264 stays unambiguous at tol=12.
COLORS = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255)]
TOL = 12


class _Env:
    """Stubs for folder_paths / comfy.model_management; originals restored on exit."""

    def __init__(self, input_dir):
        self.input_dir = input_dir
        self._saved = {}

    def _install(self, name, **attrs):
        try:
            importlib.import_module(name)
            return  # real module importable: leave it alone
        except ImportError:
            mod = types.ModuleType(name)
            for key, value in attrs.items():
                setattr(mod, key, value)
            self._saved[name] = sys.modules.get(name)
            sys.modules[name] = mod

    def __enter__(self):
        self._install("folder_paths", get_input_directory=lambda: self.input_dir)
        try:
            importlib.import_module("comfy.model_management")
        except ImportError:
            mm = types.ModuleType("comfy.model_management")
            mm.throw_exception_if_processing_interrupted = lambda: None
            self._saved["comfy.model_management"] = sys.modules.get("comfy.model_management")
            sys.modules["comfy.model_management"] = mm
            self._saved.setdefault("comfy", sys.modules.get("comfy"))
            comfy = sys.modules.get("comfy")
            if comfy is None:
                comfy = types.ModuleType("comfy")
                sys.modules["comfy"] = comfy
            comfy.model_management = mm
        return self

    def __exit__(self, *exc):
        for name, original in self._saved.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original
        self._saved = {}


def make_video(path, colors, size=(32, 32), rate=8):
    """Write a tiny lossy H.264 clip; each frame is one flat color."""
    container = av.open(str(path), mode="w")
    stream = container.add_stream("libx264", rate=rate)
    stream.width, stream.height = size
    stream.pix_fmt = "yuv420p"
    for color in colors:
        arr = np.full((size[1], size[0], 3), color, dtype=np.uint8)
        frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def mean_color(frame):
    arr = frame.to_ndarray(format="rgb24")
    return arr.reshape(-1, 3).mean(axis=0)


def assert_color(test, frame, expected):
    got = mean_color(frame)
    for channel in range(3):
        test.assertAlmostEqual(got[channel], expected[channel], delta=TOL,
                               msg=f"channel {channel}: got {got}, want {expected}")


class Registration(unittest.TestCase):
    def test_package_exports_mappings(self):
        spec = importlib.util.spec_from_file_location(
            "magik_frame_extract_pkg", os.path.join(ROOT, "__init__.py"),
            submodule_search_locations=[ROOT])
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        try:
            spec.loader.exec_module(mod)
        finally:
            sys.modules.pop("magik_frame_extract_pkg", None)
        self.assertIn("MagikFrameExtract", mod.NODE_CLASS_MAPPINGS)
        self.assertEqual(
            mod.NODE_DISPLAY_NAME_MAPPINGS["MagikFrameExtract"], "Magik Frame Extract")

    def test_node_contract(self):
        from magik_frame_extract import MagikFrameExtract as cls
        self.assertEqual(cls.CATEGORY, "Magik/Video")
        self.assertEqual(cls.RETURN_TYPES, ("IMAGE",))
        self.assertEqual(cls.FUNCTION, "extract")
        spec = cls.INPUT_TYPES()["required"]
        self.assertEqual(set(spec), {"video_path", "frame_index", "random"})
        self.assertEqual(spec["frame_index"][1]["min"], 0)
        self.assertEqual(spec["random"][1]["label_on"], "Random")
        self.assertEqual(spec["random"][1]["label_off"], "Index")


@unittest.skipUnless(HAS_AV, "PyAV not installed")
class ResolveVideo(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.input_dir = os.path.join(self.tmp.name, "input")
        os.makedirs(self.input_dir)
        self.env = _Env(self.input_dir)
        self.env.__enter__()
        from magik_frame_extract import resolve_video
        self.resolve = resolve_video

    def tearDown(self):
        self.env.__exit__()
        self.tmp.cleanup()

    def test_empty_path_rejected(self):
        for bad in ("", "   ", '""'):
            with self.assertRaises(ValueError):
                self.resolve(bad)

    def test_quotes_stripped(self):
        target = os.path.join(self.input_dir, "clip.mp4")
        open(target, "wb").close()
        path = self.resolve(f'"{target}"')
        self.assertEqual(str(path), target)

    def test_relative_path_resolves_under_input(self):
        open(os.path.join(self.input_dir, "clip.mp4"), "wb").close()
        path = self.resolve("clip.mp4")
        self.assertEqual(str(path), os.path.join(self.input_dir, "clip.mp4"))

    def test_missing_file_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            self.resolve(os.path.join(self.tmp.name, "nope.mp4"))
        self.assertIn("does not exist", str(ctx.exception))


@unittest.skipUnless(HAS_AV and HAS_NUMPY, "PyAV/numpy not installed")
class SelectFrame(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.video = os.path.join(cls.tmp.name, "clip.mp4")
        make_video(cls.video, COLORS)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _select(self, frame_index, random=False):
        from magik_frame_extract import select_frame
        with av.open(self.video, mode="r") as container:
            return select_frame(container, frame_index, random, lambda: None)

    def test_index_mode_returns_requested_frame(self):
        for index, color in enumerate(COLORS):
            frame, got = self._select(index)
            self.assertEqual(got, index)
            assert_color(self, frame, color)

    def test_out_of_range_reports_valid_indices(self):
        with self.assertRaises(ValueError) as ctx:
            self._select(len(COLORS))
        message = str(ctx.exception)
        self.assertIn("outside this video", message)
        self.assertIn(f"0 to {len(COLORS) - 1}", message)

    def test_random_mode_returns_in_range_frames(self):
        seen = set()
        for _ in range(80):
            frame, index = self._select(0, random=True)
            self.assertIn(index, range(len(COLORS)))
            assert_color(self, frame, COLORS[index])
            seen.add(index)
        # reservoir sampling over 80 draws: missing any frame is ~ (3/4)^80
        self.assertEqual(seen, set(range(len(COLORS))),
                         "random mode never selected some frame")

    def test_interrupt_propagates(self):
        from magik_frame_extract import select_frame

        def interrupt():
            raise RuntimeError("interrupted")

        with av.open(self.video, mode="r") as container:
            with self.assertRaises(RuntimeError):
                select_frame(container, 0, False, interrupt)


class FakeStream:
    pass


class FakeContainer:
    """Minimal stand-in: select_frame only uses .streams.video and .decode()."""

    def __init__(self, frames, has_video=True):
        self.streams_video = [FakeStream()] if has_video else []
        self.streams = types.SimpleNamespace(video=self.streams_video)
        self._frames = frames
        self.decoded = 0

    def decode(self, stream):
        def gen():
            for frame in self._frames:
                self.decoded += 1
                yield frame
        return gen()


class FakeFrame:
    def __init__(self, index):
        self.index = index

    def to_ndarray(self, format="rgb24"):
        import numpy as np
        return np.full((4, 4, 3), self.index * 10, dtype=np.uint8)


@unittest.skipUnless(HAS_NUMPY, "numpy not installed")
class SelectFrameEdgeCases(unittest.TestCase):
    def _select(self, container, frame_index=0, random=False, check=None):
        from magik_frame_extract import select_frame
        return select_frame(container, frame_index, random,
                            check or (lambda: None))

    def test_no_video_stream(self):
        with self.assertRaises(ValueError) as ctx:
            self._select(FakeContainer([], has_video=False))
        self.assertIn("no video stream", str(ctx.exception))

    def test_no_decodable_frames(self):
        with self.assertRaises(ValueError) as ctx:
            self._select(FakeContainer([]))
        self.assertIn("no decodable frames", str(ctx.exception))

    def test_index_mode_stops_early(self):
        container = FakeContainer([FakeFrame(i) for i in range(10)])
        frame, index = self._select(container, frame_index=2)
        self.assertEqual(index, 2)
        self.assertEqual(container.decoded, 3, "index mode must not decode the whole video")

    def test_out_of_range_with_fake_container(self):
        container = FakeContainer([FakeFrame(i) for i in range(3)])
        with self.assertRaises(ValueError) as ctx:
            self._select(container, frame_index=7)
        self.assertIn("0 to 2", str(ctx.exception))


class IsChanged(unittest.TestCase):
    def test_random_mode_always_dirty(self):
        from magik_frame_extract import MagikFrameExtract
        self.assertTrue(math.isnan(MagikFrameExtract.IS_CHANGED("anything", 0, True)))

    def test_missing_file_always_dirty(self):
        from magik_frame_extract import MagikFrameExtract
        self.assertTrue(math.isnan(
            MagikFrameExtract.IS_CHANGED("/nonexistent/xyz.mp4", 0, False)))

    def test_existing_file_hashes_stat(self):
        from magik_frame_extract import MagikFrameExtract
        with tempfile.NamedTemporaryFile(suffix=".mp4") as fh:
            value = MagikFrameExtract.IS_CHANGED(fh.name, 0, False)
        self.assertIsInstance(value, tuple)
        self.assertEqual(len(value), 3)


@unittest.skipUnless(HAS_AV and HAS_NUMPY and HAS_TORCH,
                     "PyAV/numpy/torch not installed")
class ExtractEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.input_dir = os.path.join(cls.tmp.name, "input")
        os.makedirs(cls.input_dir)
        cls.video = os.path.join(cls.input_dir, "clip.mp4")
        make_video(cls.video, COLORS)
        cls.env = _Env(cls.input_dir)
        cls.env.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.env.__exit__()
        cls.tmp.cleanup()

    def test_output_is_comfyui_image(self):
        from magik_frame_extract import MagikFrameExtract
        image, = MagikFrameExtract().extract(self.video, 2, False)
        self.assertEqual(tuple(image.shape), (1, 32, 32, 3))
        self.assertEqual(image.dtype, torch.float32)
        self.assertGreaterEqual(image.min().item(), 0.0)
        self.assertLessEqual(image.max().item(), 1.0)
        expected = [c / 255.0 for c in COLORS[2]]
        got = image[0].reshape(-1, 3).mean(axis=0)
        for channel in range(3):
            self.assertAlmostEqual(got[channel].item(), expected[channel],
                                   delta=TOL / 255.0)

    def test_random_mode_output(self):
        from magik_frame_extract import MagikFrameExtract
        image, = MagikFrameExtract().extract(self.video, 0, True)
        self.assertEqual(tuple(image.shape), (1, 32, 32, 3))

    def test_relative_path_uses_input_directory(self):
        from magik_frame_extract import MagikFrameExtract
        image, = MagikFrameExtract().extract("clip.mp4", 0, False)
        self.assertEqual(tuple(image.shape), (1, 32, 32, 3))

    def test_missing_av_reports_install_hint(self):
        from magik_frame_extract import MagikFrameExtract
        saved = sys.modules.get("av")
        sys.modules["av"] = None  # makes `import av` raise ImportError
        try:
            with self.assertRaises(RuntimeError) as ctx:
                MagikFrameExtract().extract(self.video, 0, False)
        finally:
            if saved is None:
                sys.modules.pop("av", None)
            else:
                sys.modules["av"] = saved
        self.assertIn("PyAV", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()