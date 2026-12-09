"""Pairing regressions plus CPU gradient/checkpoint tests when torch is installed."""

import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from utils.rsh_data import (CLASSES, SUBDIRS, Pair, PairedImages, collect_pairs,
                            evaluation_indices, reject_overlap, require_validation_counts, validate_pairs)
from train_rsh_joint import (context, make_grad_scaler, parser, report_delta,
                             resolve_epoch_schedule, should_validate, validation_modes)


class AmpCompatibilityTests(unittest.TestCase):
    def test_modern_grad_scaler_is_preferred(self):
        modern, legacy = Mock(return_value="modern"), Mock(return_value="legacy")
        fake = SimpleNamespace(amp=SimpleNamespace(GradScaler=modern),
                               cuda=SimpleNamespace(amp=SimpleNamespace(GradScaler=legacy)))
        with patch.dict(sys.modules, {"torch": fake}):
            self.assertEqual(make_grad_scaler(True), "modern")
        modern.assert_called_once_with("cuda", enabled=True)
        legacy.assert_not_called()

    def test_missing_grad_scaler_in_amp_uses_cuda_amp_even_when_disabled(self):
        # Matches the reported Python 3.8 server API layout and the default --amp=False.
        legacy = Mock(return_value="legacy")
        fake = SimpleNamespace(amp=SimpleNamespace(),
                               cuda=SimpleNamespace(amp=SimpleNamespace(GradScaler=legacy)))
        with patch.dict(sys.modules, {"torch": fake}):
            self.assertEqual(make_grad_scaler(False), "legacy")
        legacy.assert_called_once_with(enabled=False)

    def test_missing_amp_namespace_uses_cuda_amp(self):
        legacy = Mock(return_value="legacy")
        fake = SimpleNamespace(cuda=SimpleNamespace(amp=SimpleNamespace(GradScaler=legacy)))
        with patch.dict(sys.modules, {"torch": fake}):
            self.assertEqual(make_grad_scaler(True), "legacy")
        legacy.assert_called_once_with(enabled=True)

    def test_disabled_amp_does_not_enter_cuda_autocast(self):
        fake = SimpleNamespace()
        with patch.dict(sys.modules, {"torch": fake}):
            with context(SimpleNamespace(amp=False), SimpleNamespace(type="cuda")):
                pass
            with context(SimpleNamespace(amp=True), SimpleNamespace(type="cpu")):
                pass

    def test_legacy_autocast_is_used_when_top_level_api_is_missing(self):
        legacy = Mock(return_value="legacy context")
        fake = SimpleNamespace(float16="half", cuda=SimpleNamespace(amp=SimpleNamespace(autocast=legacy)))
        with patch.dict(sys.modules, {"torch": fake}):
            result = context(SimpleNamespace(amp=True), SimpleNamespace(type="cuda"))
        self.assertEqual(result, "legacy context")
        legacy.assert_called_once_with(dtype="half")


class ScheduleTests(unittest.TestCase):
    def schedule(self, *arguments):
        return resolve_epoch_schedule(parser().parse_args(list(arguments)))

    def test_default_budget_includes_preparation_and_validates_twenty_times(self):
        args = self.schedule()
        self.assertEqual((args.max_epochs, args.warmup_epochs, args.joint_epochs), (100, 2, 98))
        self.assertEqual([e for e in range(1, 101) if should_validate(e, args)], list(range(5, 101, 5)))

    def test_nondivisible_final_epoch_is_always_validated(self):
        args = self.schedule("--max-epochs", "13", "--val-interval", "5")
        self.assertEqual([e for e in range(1, 14) if should_validate(e, args)], [5, 10, 13])

    def test_preparation_never_evaluates_an_untrained_restorer(self):
        args = self.schedule("--max-epochs", "6", "--warmup-epochs", "2", "--val-interval", "1")
        self.assertEqual([e for e in range(1, 7) if should_validate(e, args)], [3, 4, 5, 6])

    def test_resume_keeps_global_validation_boundaries(self):
        args = self.schedule("--max-epochs", "13", "--val-interval", "5")
        self.assertEqual([e for e in range(8, 14) if should_validate(e, args)], [10, 13])

    def test_long_interval_still_validates_final_epoch(self):
        args = self.schedule("--max-epochs", "3", "--val-interval", "50")
        self.assertEqual([e for e in range(1, 4) if should_validate(e, args)], [3])

    def test_legacy_joint_budget_remains_supported(self):
        args = self.schedule("--joint-epochs", "100")
        self.assertEqual((args.max_epochs, args.joint_epochs), (102, 100))

    def test_invalid_schedules_fail_before_data_loading(self):
        for options in (("--max-epochs", "2"), ("--val-interval", "0"), ("--warmup-epochs", "-1")):
            with self.assertRaises(ValueError):
                self.schedule(*options)


class FullValidationTests(unittest.TestCase):
    def setUp(self):
        self.pairs = [Pair(f"{weather}/{i}.png", f"gt/{weather}/{i}.png", weather, f"{i}.png")
                      for weather in CLASSES for i in range(1250)]

    def test_requires_1250_in_each_weather(self):
        self.assertEqual(require_validation_counts(self.pairs), dict.fromkeys(CLASSES, 1250))
        with self.assertRaisesRegex(ValueError, "Expected 1250"):
            require_validation_counts(self.pairs[:-1])

    def test_all_3750_are_sharded_once_without_padding_or_truncation(self):
        for world in (1, 2, 4, 7):
            indices = [i for rank in range(world) for i in evaluation_indices(len(self.pairs), rank, world)]
            self.assertEqual(sorted(indices), list(range(3750)))
            self.assertEqual(len(set(indices)), 3750)
            selected = [self.pairs[i] for i in indices]
            self.assertEqual(require_validation_counts(selected), dict.fromkeys(CLASSES, 1250))

    def test_rgb_only_legacy_checkpoint_cannot_be_evaluated_as_trained_text_model(self):
        args = SimpleNamespace(eval_only=True, eval_modes="both")
        with self.assertRaisesRegex(ValueError, "dual-trained checkpoint"):
            validation_modes(args, False)
        args.eval_modes = "rgb_only"
        self.assertEqual(validation_modes(args, False), ["rgb_only"])

    def test_dual_training_and_eval_select_both_conditions(self):
        args = SimpleNamespace(eval_only=False, eval_modes="both")
        self.assertEqual(validation_modes(args, True), ["rgb_only", "rgb_text"])
        self.assertEqual(validation_modes(args, True, warmup=True), ["rgb_only"])
        args.eval_only = True
        self.assertEqual(validation_modes(args, True), ["rgb_only", "rgb_text"])

    def test_report_delta_compares_same_conditions_and_weather_rows(self):
        rows = (*CLASSES, "macro", "micro")
        reports = {"rgb_only": {k: {"psnr": 25.0, "ssim": 0.8} for k in rows},
                   "rgb_text": {k: {"psnr": 26.0, "ssim": 0.85} for k in rows}}
        delta = report_delta(reports)
        self.assertEqual(delta["rain"]["psnr"], 1.0)
        self.assertAlmostEqual(delta["macro"]["ssim"], 0.05)


class PairingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.image = np.arange(12 * 16 * 3, dtype=np.uint8).reshape(12, 16, 3)
        for split in ("train", "val"):
            for subdir in SUBDIRS[split]:
                for kind in ("input", "gt"):
                    folder = self.root / subdir / kind
                    folder.mkdir(parents=True)
                    Image.fromarray(self.image).save(folder / "scene.png")

    def test_all_three_weather_pairs_and_independent_paths(self):
        train, val = collect_pairs(self.root, "train"), collect_pairs(self.root, "val")
        self.assertEqual([p.weather for p in train], list(CLASSES))
        validate_pairs(train + val)
        reject_overlap(train, val)

    def test_haze_suffix_matches_clean_scene(self):
        folder = self.root / SUBDIRS["train"][0] / "input"
        (folder / "scene.png").rename(folder / "scene_0.8_0.2.png")
        pair = collect_pairs(self.root, "train")[0]
        self.assertEqual(Path(pair.target).name, "scene.png")

    def test_missing_gt_fails_instead_of_using_input_as_target(self):
        target = self.root / SUBDIRS["train"][1] / "gt" / "scene.png"
        target.rename(target.with_name("unrelated.png"))
        with self.assertRaisesRegex(ValueError, "exactly one GT"):
            collect_pairs(self.root, "train")

    def test_ambiguous_gt_fails(self):
        folder = self.root / SUBDIRS["train"][0] / "gt"
        Image.fromarray(self.image).save(folder / "scene.bmp")
        with self.assertRaisesRegex(ValueError, "Ambiguous GT"):
            collect_pairs(self.root, "train")

    def test_size_mismatch_fails_before_training(self):
        target = self.root / SUBDIRS["val"][2] / "gt" / "scene.png"
        Image.fromarray(self.image[:8]).save(target)
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            validate_pairs(collect_pairs(self.root, "val"))

    def test_train_transforms_keep_pairs_aligned(self):
        dataset = PairedImages(collect_pairs(self.root, "train"), True, 24, 32)
        for _ in range(8):
            sample = dataset[0]
            np.testing.assert_array_equal(sample["input"], sample["target"])
            self.assertEqual(sample["input"].shape, (3, 24, 24))
            self.assertEqual(sample["condition"].shape, (3, 32, 32))
            self.assertTrue(0 <= sample["input"].min() <= sample["input"].max() <= 1)

    def test_validation_is_deterministic_and_preserves_resolution(self):
        dataset = PairedImages(collect_pairs(self.root, "val"), False, 24, 32)
        a, b = dataset[0], dataset[0]
        self.assertEqual(a["input"].shape, (3, 12, 16))
        np.testing.assert_array_equal(a["input"], b["input"])
        np.testing.assert_array_equal(a["condition"], b["condition"])

    def test_hash_check_detects_copied_gt_across_splits(self):
        with self.assertRaisesRegex(ValueError, "Identical GT pixels"):
            reject_overlap(collect_pairs(self.root, "train"), collect_pairs(self.root, "val"), True)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required for evaluation integration")
    def test_dual_validation_keeps_mode_outputs_and_counts_separate(self):
        import csv
        import torch
        from torch import nn
        from torch.utils.data import DataLoader
        from train_rsh_joint import validate

        class TinyRestorer(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("prototypes", torch.nn.functional.normalize(torch.randn(3, 512), dim=-1))
                self.text_fusion = nn.Identity()
                self.text_calls = 0
                self.rgb_calls = 0

            def encode(self, condition):
                return condition.new_ones((condition.shape[0], 512)) / (512 ** 0.5)

            def condition_with_text(self, embedding, labels):
                self.text_calls += 1
                return embedding + 0.2

            def condition_without_text(self, embedding):
                self.rgb_calls += 1
                return embedding

            def restore(self, image, embedding):
                return image - embedding[:, :1, None, None] * 0.01

        output = self.root / "report"
        output.mkdir()
        args = SimpleNamespace(eval_only=True, eval_modes="both", amp=False, val_tile_size=8,
                               val_tile_overlap=2, output=str(output), prediction_dir=str(output / "images"))
        model = TinyRestorer()
        data = PairedImages(collect_pairs(self.root, "val"), False, embedder_size=32)
        reports = validate(model, DataLoader(data, batch_size=1), args, torch.device("cpu"),
                           False, 0, 1, dict.fromkeys(CLASSES, 1))
        self.assertEqual(model.text_calls, 3)
        self.assertEqual(model.rgb_calls, 3)
        for mode in ("rgb_only", "rgb_text"):
            self.assertEqual([reports[mode][c]["n"] for c in CLASSES], [1, 1, 1])
            self.assertEqual(reports[mode]["macro"]["n"], 3)
            self.assertEqual(len(list((output / "images" / mode).rglob("*.png"))), 3)
        with (output / "validation_per_image.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 6)
        self.assertEqual({row["mode"] for row in rows}, {"rgb_only", "rgb_text"})


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"),
                     "PyTorch/torchvision are required for gradient tests")
class ModelTests(unittest.TestCase):
    def test_both_restoration_losses_train_fusion_and_encoder_but_not_prototypes(self):
        import torch
        from model.rsh_joint import JointRestorer
        torch.set_num_threads(2)
        torch.manual_seed(7)
        prototypes = torch.nn.functional.normalize(torch.randn(3, 512), dim=-1)
        model = JointRestorer(prototypes, text_fusion=True).train()
        image, condition = torch.rand(2, 3, 16, 24), torch.rand(2, 3, 64, 64)
        labels = torch.tensor([0, 2])
        outputs, _ = model(image, condition, labels=labels)
        self.assertEqual(len(outputs), 2)
        target = torch.rand_like(outputs[0])
        sum((p - target).square().mean() for p in outputs).backward()
        self.assertGreater(model.text_fusion.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.encoder.final.weight.grad.abs().sum().item(), 0)
        self.assertIsNone(model.prototypes.grad)
        self.assertTrue(torch.equal(model.prototypes, prototypes))
        model.eval()
        with torch.inference_mode():
            rgb, _ = model(image, condition)  # No weather input in RGB-only inference.
        self.assertEqual(rgb.shape, image.shape)

    def test_dual_checkpoint_retains_text_fusion_and_frozen_table(self):
        import torch
        from model.rsh_joint import JointRestorer
        prototypes = torch.nn.functional.normalize(torch.randn(3, 512), dim=-1)
        original = JointRestorer(prototypes, text_fusion=True).eval()
        with torch.no_grad():
            original.text_fusion.weight.normal_(std=0.01)
        restored = JointRestorer(prototypes, text_fusion=True).eval()
        restored.load_state_dict(original.state_dict(), strict=True)
        embedding = torch.nn.functional.normalize(torch.randn(2, 512), dim=-1)
        labels = torch.tensor([1, 2])
        torch.testing.assert_close(original.condition_with_text(embedding, labels),
                                   restored.condition_with_text(embedding, labels))
        self.assertTrue(torch.equal(restored.prototypes, prototypes))

    def test_reconstruction_gradient_reaches_encoder_and_prototypes_stay_fixed(self):
        import torch
        from model.rsh_joint import JointRestorer
        torch.set_num_threads(2)
        torch.manual_seed(3)
        prototypes = torch.nn.functional.normalize(torch.randn(3, 512), dim=-1)
        model = JointRestorer(prototypes)
        model.train()
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
        prediction, _ = model(torch.rand(2, 3, 16, 24), torch.rand(2, 3, 64, 64))
        # No classification/alignment loss: this checks the reconstruction path alone.
        (prediction - torch.rand_like(prediction)).square().mean().backward()
        self.assertGreater(model.encoder.final.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.restorer.out_conv.weight.grad.abs().sum().item(), 0)
        optimizer.step()
        self.assertTrue(torch.equal(model.prototypes, prototypes))
        self.assertIsNone(model.prototypes.grad)

    def test_official_prototype_rows_are_selected_by_class_name(self):
        import torch
        from model.rsh_joint import load_prototypes
        table = torch.eye(12, 512)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "embedder.pt"
            torch.save({"state_dict": {"text_embeddings": table}}, path)
            result = load_prototypes(path)
            self.assertTrue(torch.equal(result, table[[2, 3, 1]]))

    def test_saved_rgb_model_loads_without_source_clip_checkpoint(self):
        import torch
        from model.rsh_joint import JointRestorer
        prototypes = torch.nn.functional.normalize(torch.randn(3, 512), dim=-1)
        original = JointRestorer(prototypes).eval()
        condition, image = torch.rand(1, 3, 64, 64), torch.rand(1, 3, 17, 25)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "joint.pt"
            torch.save(original.state_dict(), path)
            state = torch.load(path, weights_only=True, map_location="cpu")
            restored = JointRestorer(state["prototypes"]).eval()
            restored.load_state_dict(state, strict=True)
            with torch.inference_mode():
                a = original(image, condition)[0]
                b = restored(image, condition)[0]
            self.assertEqual(a.shape, image.shape)
            torch.testing.assert_close(a, b)


if __name__ == "__main__":
    unittest.main()
