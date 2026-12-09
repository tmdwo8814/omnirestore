"""Tests for v3 perturbation isolation, adaptation and frozen-stage restoration."""

import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from train_rsh_staged import evaluation_epoch, parser
from utils.rsh_data import Pair, PairedImages
from utils.rsh_staged_data import EncoderImages, weak_perturb


class DataAndScheduleTests(unittest.TestCase):
    def test_defaults_and_twenty_epoch_evaluation_include_final_epoch(self):
        args = parser().parse_args(["--stage", "stage2"])
        self.assertEqual((args.batch_size, args.max_epochs, args.val_interval), (8, 200, 20))
        self.assertEqual([e for e in range(1, 201) if evaluation_epoch(e, 200, 20)], list(range(20, 201, 20)))
        self.assertTrue(evaluation_epoch(35, 35, 20))

    def test_weak_perturb_is_bounded_reproducible_and_does_not_modify_source(self):
        source = np.full((48, 64, 3), 0.5, dtype=np.float32)
        original = source.copy()
        a = weak_perturb(source, rng=np.random.RandomState(1))
        b = weak_perturb(source, rng=np.random.RandomState(1))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(source, original)
        self.assertTrue(0 <= a.min() <= a.max() <= 1)
        self.assertLess(np.abs(a - source).mean(), 0.05)
        self.assertGreater(np.abs(a - source).mean(), 0)

    def test_only_stage1_training_perturbs_rgb(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "image.png"
            Image.fromarray(np.full((48, 64, 3), 128, dtype=np.uint8)).save(path)
            pair = Pair(str(path), str(path), "haze", "image.png")
            noisy = EncoderImages([pair], True, size=32)[0]["condition"]
            clean = EncoderImages([pair], False, size=32)
            np.testing.assert_array_equal(clean[0]["condition"], clean[0]["condition"])
            self.assertGreater(np.abs(noisy - clean[0]["condition"]).mean(), 0)
            stage2 = PairedImages([pair], True, crop_size=32, embedder_size=32)
            for _ in range(4):
                sample = stage2[0]
                np.testing.assert_array_equal(sample["input"], sample["target"])
                self.assertTrue(np.all(sample["condition"] == np.float32(128 / 255)))


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"),
                     "PyTorch/torchvision are required for model tests")
class ModelTests(unittest.TestCase):
    def features(self):
        import torch
        return torch.nn.functional.normalize(torch.randn(3, 512), dim=-1)

    def test_stage1_fine_tunes_encoder_and_delta_but_not_clip_base(self):
        import torch
        from model.rsh_staged import AdaptedEmbedder
        from train_rsh_staged import classification_objective
        torch.set_num_threads(2)
        model = AdaptedEmbedder(self.features(), pretrained=False).train()
        base = model.base_text_features.clone()
        embedding, prototypes = model(torch.rand(3, 3, 64, 64))
        args = SimpleNamespace(temperature=0.07, alignment_weight=0.1, anchor_weight=0.01)
        loss = classification_objective(embedding, prototypes, model.base_text_features,
                                        torch.tensor([0, 1, 2]), args)
        loss.backward()
        self.assertGreater(model.text_delta.grad.abs().sum().item(), 0)
        self.assertGreater(model.rgb.final.weight.grad.abs().sum().item(), 0)
        self.assertIsNone(model.base_text_features.grad)
        self.assertTrue(torch.equal(base, model.base_text_features))

    def test_stage2_uses_plain_linear_and_freezes_encoder_bn_and_delta(self):
        import torch
        from model.rsh_staged import AdaptedEmbedder, StagedRestorer
        from train_rsh_staged import restoration_objective
        torch.set_num_threads(2)
        model = StagedRestorer(AdaptedEmbedder(self.features()), rgb_only_condition="zero").train()
        before = {k: v.clone() for k, v in model.embedder.state_dict().items()}
        image, condition = torch.rand(2, 3, 16, 24), torch.rand(2, 3, 64, 64)
        labels = torch.tensor([0, 2])
        embedding = model.encode(condition)
        expected_rgb = model.text_fusion(torch.cat([torch.zeros_like(embedding), embedding], -1))
        expected_text = model.text_fusion(torch.cat([model.prototypes[labels], embedding], -1))
        torch.testing.assert_close(model.condition_without_text(embedding), expected_rgb)
        torch.testing.assert_close(model.condition_with_text(embedding, labels), expected_text)
        predictions = model(image, condition, labels)
        loss = restoration_objective(predictions, torch.rand_like(image),
                                     SimpleNamespace(edge_weight=0.1, range_weight=0.01))
        loss.backward()
        self.assertGreater(model.text_fusion.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.restorer.out_conv.weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in model.embedder.parameters()))
        self.assertFalse(model.embedder.training)
        self.assertTrue(all(torch.equal(v, before[k]) for k, v in model.embedder.state_dict().items()))

    def test_dual_restoration_loss_is_exact_average(self):
        import torch
        from train_rsh_staged import restoration_objective
        args = SimpleNamespace(edge_weight=0.0, range_weight=0.0)
        a, b, gt = torch.zeros(1, 3, 8, 8), torch.ones(1, 3, 8, 8), torch.zeros(1, 3, 8, 8)
        loss = restoration_objective((a, b), gt, args)
        torch.testing.assert_close(loss, (((a - gt).square() + 1e-6).sqrt().mean()
                                         + ((b - gt).square() + 1e-6).sqrt().mean()) / 2)

    def test_predicted_policy_matches_known_text_when_labels_match(self):
        import torch
        from model.rsh_staged import AdaptedEmbedder, StagedRestorer
        model = StagedRestorer(AdaptedEmbedder(self.features()), rgb_only_condition="predicted").eval()
        embedding = model.prototypes.detach().clone()
        labels = (embedding @ model.prototypes.T).argmax(-1)
        torch.testing.assert_close(model.condition_without_text(embedding), model.condition_with_text(embedding, labels))


if __name__ == "__main__":
    unittest.main()
