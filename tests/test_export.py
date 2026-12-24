"""export.py writes loadable models, rejects invalid options, and reports failed formats without raising."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import export
from models.yolo import DetectionModel

NAMES = {0: "bolt", 1: "clip", 2: "seal"}
IMGSZ = 64
ANCHORS = 3 * (8**2 + 4**2 + 2**2)  # 3 anchors per cell at strides 8, 16, 32
OUTPUT_SHAPE = (1, ANCHORS, 5 + len(NAMES))


class ExportFormatsTests(unittest.TestCase):
    def test_arguments_match_order_unpacked_by_run(self):
        # run() unpacks its flags by position, so reordering the table would export the wrong format.
        self.assertEqual(
            list(export.export_formats()["Argument"]),
            [
                "-",
                "torchscript",
                "onnx",
                "openvino",
                "engine",
                "coreml",
                "saved_model",
                "pb",
                "tflite",
                "edgetpu",
                "tfjs",
                "paddle",
            ],
        )

    def test_suffixes_are_unique(self):
        self.assertTrue(export.export_formats()["Suffix"].is_unique)


class TryExportTests(unittest.TestCase):
    def test_success_returns_inner_result(self):
        @export.try_export
        def inner(path, prefix="Fake:"):
            return path, "model"

        self.assertEqual(inner("missing.bin"), ("missing.bin", "model"))

    def test_failure_is_logged_and_returns_none_pair(self):
        @export.try_export
        def inner(prefix="Fake:"):
            raise RuntimeError("boom")

        with patch.object(export.LOGGER, "info") as info:
            self.assertEqual(inner(), (None, None))
        message = info.call_args.args[0]
        self.assertIn("Fake: export failure", message)
        self.assertIn("boom", message)


class IOSModelTests(unittest.TestCase):
    @staticmethod
    def _wrap(height, width):
        class Stub(torch.nn.Module):
            nc = 2

            def forward(self, x):
                # xywh, confidence, two class scores
                return (torch.tensor([[[32.0, 16.0, 64.0, 8.0, 0.5, 0.2, 0.8], [0.0, 0.0, 32.0, 32.0, 1.0, 0.4, 0.6]]]),)

        im = torch.zeros(1, 3, height, width)
        return export.iOSModel(Stub(), im)(im)

    def test_square_input(self):
        scores, boxes = self._wrap(64, 64)
        torch.testing.assert_close(scores, torch.tensor([[0.1, 0.4], [0.4, 0.6]]))
        torch.testing.assert_close(boxes, torch.tensor([[0.5, 0.25, 1.0, 0.125], [0.0, 0.0, 0.5, 0.5]]))

    def test_rectangular_input_scales_each_axis(self):
        _, boxes = self._wrap(32, 64)
        torch.testing.assert_close(boxes, torch.tensor([[0.5, 0.5, 1.0, 0.25], [0.0, 0.0, 0.5, 1.0]]))


class ParseOptTests(unittest.TestCase):
    def test_defaults(self):
        with patch.object(sys, "argv", ["export.py"]):
            opt = export.parse_opt()
        self.assertEqual(opt.include, ["torchscript"])
        self.assertEqual(opt.imgsz, [640, 640])
        self.assertEqual(opt.device, "cpu")
        self.assertFalse(opt.half or opt.dynamic or opt.int8)

    def test_main_runs_once_per_weights_file(self):
        argv = ["export.py", "--weights", "a.pt", "b.pt", "--include", "onnx", "--img", "320"]
        with patch.object(sys, "argv", argv):
            opt = export.parse_opt()
        with patch.object(export, "run") as run:
            export.main(opt)
        self.assertEqual([call.kwargs["weights"] for call in run.call_args_list], ["a.pt", "b.pt"])
        for call in run.call_args_list:
            self.assertEqual(call.kwargs["include"], ["onnx"])
            self.assertEqual(call.kwargs["imgsz"], [320])


class RunTests(unittest.TestCase):
    """Export a randomly initialised YOLOv5n, so no weights are downloaded."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="export-")
        self.addCleanup(temp.cleanup)
        self.weights = Path(temp.name) / "tiny.pt"
        # Never let an export install packages while tests run.
        requirements = patch.object(export, "check_requirements")
        requirements.start()
        self.addCleanup(requirements.stop)

    def _save_weights(self):
        torch.manual_seed(0)
        model = DetectionModel(ROOT / "models" / "yolov5n.yaml", ch=3, nc=len(NAMES))
        model.names = dict(NAMES)
        torch.save({"model": model}, self.weights)

    def _run(self, **kwargs):
        return export.run(weights=self.weights, imgsz=[IMGSZ], device="cpu", **kwargs)

    def test_rejects_unknown_format(self):
        with patch.object(export, "attempt_load") as load:
            with self.assertRaisesRegex(AssertionError, "Invalid --include"):
                self._run(include=["torchscript", "bogus"])
        load.assert_not_called()

    def test_rejects_half_on_cpu(self):
        with patch.object(export, "attempt_load") as load:
            with self.assertRaisesRegex(AssertionError, "--half only compatible with GPU"):
                self._run(include=["torchscript"], half=True)
        load.assert_not_called()

    def test_torchscript_matches_pytorch_and_keeps_metadata(self):
        self._save_weights()
        files = self._run(include=["TorchScript"])  # include is case-insensitive
        target = self.weights.with_suffix(".torchscript")
        self.assertEqual(files, [str(target)])

        extra = {"config.txt": ""}
        scripted = torch.jit.load(str(target), map_location="cpu", _extra_files=extra)
        config = json.loads(extra["config.txt"])
        self.assertEqual(config["shape"], [1, 3, IMGSZ, IMGSZ])
        self.assertEqual(config["stride"], 32)
        self.assertEqual(config["names"], {str(k): v for k, v in NAMES.items()})

        im = torch.rand(1, 3, IMGSZ, IMGSZ, generator=torch.Generator().manual_seed(1))
        native = export.attempt_load(self.weights, device="cpu")
        with torch.no_grad():
            expected = native(im)[0]
            actual = scripted(im)
        actual = actual[0] if isinstance(actual, (tuple, list)) else actual
        self.assertEqual(tuple(actual.shape), OUTPUT_SHAPE)
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)

    def test_image_size_is_rounded_up_to_stride(self):
        self._save_weights()
        with patch.object(export, "export_torchscript", return_value=("out", None)) as exporter:
            export.run(weights=self.weights, imgsz=[50, 90], device="cpu", include=["torchscript"])
        self.assertEqual(tuple(exporter.call_args.args[1].shape), (1, 3, 64, 96))

    def test_failed_format_is_left_out_of_results(self):
        self._save_weights()
        with patch.object(torch.jit, "trace", side_effect=RuntimeError("trace failed")):
            self.assertEqual(self._run(include=["torchscript"]), [])

    def test_onnx_matches_pytorch_and_keeps_metadata(self):
        try:
            import onnx
            import onnxruntime
        except ImportError as error:
            self.skipTest(str(error))
        self._save_weights()
        files = self._run(include=["onnx"], opset=17)
        target = self.weights.with_suffix(".onnx")
        self.assertEqual(files, [str(target)])

        metadata = {p.key: p.value for p in onnx.load(str(target)).metadata_props}
        self.assertEqual(metadata["stride"], "32")
        self.assertEqual(metadata["names"], str(NAMES))

        im = torch.rand(1, 3, IMGSZ, IMGSZ, generator=torch.Generator().manual_seed(1))
        session = onnxruntime.InferenceSession(str(target), providers=["CPUExecutionProvider"])
        actual = torch.from_numpy(session.run(["output0"], {"images": im.numpy()})[0])
        with torch.no_grad():
            expected = export.attempt_load(self.weights, device="cpu")(im)[0]
        self.assertEqual(tuple(actual.shape), OUTPUT_SHAPE)
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
