import unittest
from unittest.mock import patch

import mlop
from mlop.op import Op

try:
    import torch
except ImportError:
    torch = None


class WatchTests(unittest.TestCase):
    def setUp(self):
        # Exercise hook registration without starting a server-backed run.
        self.op = Op.__new__(Op)
        runs = patch.object(mlop, "ops", [self.op])
        runs.start()
        self.addCleanup(runs.stop)

    @unittest.skipUnless(torch, "requires PyTorch")
    def test_mask_rcnn(self):
        try:
            from torchvision.models.detection import MaskRCNN
        except ImportError:
            self.skipTest("requires torchvision")

        model = MaskRCNN(torch.nn.Conv2d(3, 8, 3), num_classes=2)
        self.op.watch(model)
        self.assertIs(self.op._torch, model)
        self.assertTrue(model._hook_param)
        self.assertTrue(model._hook_grad)

    @unittest.skipUnless(torch, "requires PyTorch")
    def test_indirect_subclass_and_watch_options(self):
        class CustomLinear(torch.nn.Linear):
            pass

        class Model(CustomLinear):
            pass

        model = Model(2, 1)
        self.op.watch(model, log="gradients")
        self.assertIs(self.op._torch, model)
        self.assertTrue(model._hook_grad)
        self.assertFalse(hasattr(model, "_hook_param"))

    def test_unsupported_object(self):
        with self.assertLogs("mlop", level="ERROR") as logs:
            self.assertIsNone(self.op.watch(object()))
        self.assertIn("unsupported module type object", logs.output[0])

    def test_optional_torch_missing(self):
        with patch("mlop.compat.torch.torch", None), self.assertLogs("mlop", level="ERROR"):
            self.assertIsNone(self.op.watch(object()))
