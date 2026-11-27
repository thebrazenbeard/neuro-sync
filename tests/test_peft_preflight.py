"""Read-only synthetic PEFT artifacts; no pretrained weights or host access."""

import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from neurosync import peft_preflight as module
from neurosync.peft_preflight import inspect_peft_lora_artifacts


class PEFTPreflightTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = {
            "peft_type": "LORA", "base_model_name_or_path": "example/Qwen-4B",
            "revision": "f" * 40, "r": 2, "lora_alpha": 4,
            "target_modules": ["q_proj"], "bias": "none", "inference_mode": True,
        }
        self.a = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
        self.b = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"
        self.tensors = {
            self.a: {"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 12]},
            self.b: {"dtype": "BF16", "shape": [4, 2], "data_offsets": [12, 28]},
        }
        self.write_artifacts()

    def write_artifacts(self, *, header=None, config_text=None, data=None):
        h = json.dumps(self.tensors if header is None else header, separators=(",", ":")).encode()
        (self.root / "adapter_model.safetensors").write_bytes(
            struct.pack("<Q", len(h)) + h + (b"\x00" * 28 if data is None else data))
        (self.root / "adapter_config.json").write_text(
            json.dumps(self.config) if config_text is None else config_text, encoding="utf8")

    def test_exact_local_artifact_footprint_is_observed_not_authorized(self):
        result = inspect_peft_lora_artifacts(self.root)
        self.assertEqual(result["schema"], "NEUROSYNC_PEFT_ARTIFACT_PREFLIGHT_V1")
        self.assertTrue(result["candidate_only"])
        self.assertFalse(result["trainingday_ready"])
        self.assertEqual(len(result["adapter_sha256"]), 64)
        self.assertEqual(len(result["config_sha256"]), 64)
        self.assertEqual(result["base_model_name_or_path"], "example/Qwen-4B")
        self.assertEqual(result["base_revision"], "f" * 40)
        self.assertEqual(result["lora_pairs"], [{
            "module": "base_model.model.model.layers.0.self_attn.q_proj",
            "rank": 2, "input_features": 3, "output_features": 4,
            "dtype": "BF16", "target": "q_proj",
        }])
        self.assertIn("unverified base-model and tokenizer bytes", " ".join(result["holds"]))

    def test_refuses_hole_overlap_wrong_byte_count_and_tail(self):
        variants = []
        over = json.loads(json.dumps(self.tensors))
        over[self.b]["data_offsets"] = [11, 27]
        variants.append((over, b"\x00" * 28))
        hole = json.loads(json.dumps(self.tensors))
        hole[self.b]["data_offsets"] = [13, 29]
        variants.append((hole, b"\x00" * 29))
        wrong = json.loads(json.dumps(self.tensors))
        wrong[self.a]["shape"] = [2, 4]
        variants.append((wrong, b"\x00" * 28))
        variants.append((self.tensors, b"\x00" * 29))
        for header, data in variants:
            with self.subTest(header=header, size=len(data)):
                self.write_artifacts(header=header, data=data)
                with self.assertRaises(ValueError):
                    inspect_peft_lora_artifacts(self.root)

    def test_rejects_unpaired_or_mismatched_lora_rank(self):
        bad = json.loads(json.dumps(self.tensors))
        del bad[self.b]
        self.write_artifacts(header=bad, data=b"\x00" * 12)
        with self.assertRaises(ValueError):
            inspect_peft_lora_artifacts(self.root)
        bad = json.loads(json.dumps(self.tensors))
        bad[self.b]["shape"] = [2, 4]
        self.write_artifacts(header=bad, data=b"\x00" * 28)
        with self.assertRaises(ValueError):
            inspect_peft_lora_artifacts(self.root)

    def test_rejects_ambiguous_configs_and_headers(self):
        self.write_artifacts(config_text=json.dumps(self.config)[:-1] + ',"r":2}')
        with self.assertRaises(ValueError):
            inspect_peft_lora_artifacts(self.root)
        self.write_artifacts(config_text=json.dumps({**self.config, "r": True}))
        with self.assertRaises(ValueError):
            inspect_peft_lora_artifacts(self.root)
        self.write_artifacts(config_text=json.dumps({**self.config, "revision": None}))
        with self.assertRaises(ValueError):
            inspect_peft_lora_artifacts(self.root)
        self.write_artifacts()
        raw_header = json.dumps(self.tensors)
        dup_header = raw_header[:-1] + ',' + json.dumps(self.a) + ':' + json.dumps(self.tensors[self.a]) + '}'
        encoded = dup_header.encode()
        (self.root / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"\x00" * 28)
        with self.assertRaises(ValueError):
            inspect_peft_lora_artifacts(self.root)

    def test_rejects_unsupported_effectful_peft_variants(self):
        for update in ({"use_dora": True}, {"modules_to_save": ["lm_head"]},
                       {"rank_pattern": {"q_proj": 4}}, {"bias": "all"},
                       {"peft_type": "IA3"}, {"target_modules": ["k_proj"]},
                       {"target_modules": ["q_proj", "v_proj"]},
                       {"fan_in_fan_out": True}):
            with self.subTest(update=update):
                self.write_artifacts(config_text=json.dumps({**self.config, **update}))
                with self.assertRaises(ValueError):
                    inspect_peft_lora_artifacts(self.root)

    def test_rejects_unqualified_lora_config_extensions(self):
        variants = (
            {"init_lora_weights": "olora"}, {"init_lora_weights": False},
            {"lora_bias": True}, {"ensure_weight_tying": True},
            {"lora_dropout": 1.1}, {"lora_dropout": -0.1},
            {"lora_dropout": True}, {"lora_dropout": "0.1"},
            {"target_parameters": ["weight"]}, {"layers_to_transform": [0]},
            {"exclude_modules": ["v_proj"]}, {"layers_pattern": "layers"},
            {"eva_config": {"rho": 2}}, {"corda_config": {"corda_method": "ipm"}},
            {"lora_ga_config": {"example": 1}}, {"velora_config": {"example": 1}},
            {"alora_invocation_tokens": [1]}, {"monteclora_config": {"example": 1}},
            {"use_bdlora": True}, {"arrow_config": {"example": 1}},
            {"kasa_config": {"example": 1}}, {"megatron_config": {"example": 1}},
        )
        for update in variants:
            with self.subTest(update=update):
                self.write_artifacts(config_text=json.dumps({**self.config, **update}))
                with self.assertRaisesRegex(ValueError, "initialization|bias|weight tying|dropout|extension"):
                    inspect_peft_lora_artifacts(self.root)

    def test_accepts_explicit_ordinary_lora_defaults_and_dropout(self):
        for rate in (0.0, 0.1):
            with self.subTest(rate=rate):
                self.write_artifacts(config_text=json.dumps({**self.config,
                    "init_lora_weights": True, "lora_bias": False,
                    "ensure_weight_tying": False, "lora_dropout": rate,
                    "target_parameters": None, "exclude_modules": None,
                    "layers_to_transform": None, "layers_pattern": None,
                }))
                result = inspect_peft_lora_artifacts(self.root)
                self.assertTrue(result["candidate_only"])
                self.assertFalse(result["trainingday_ready"])
                self.assertEqual(result["lora_pairs"][0]["target"], "q_proj")

    def test_rejects_empty_dotted_tensor_module_segments(self):
        for prefix in (".q_proj", "base..q_proj", "base.q_proj."):
            with self.subTest(prefix=prefix):
                header = {
                    prefix + ".lora_A.weight": self.tensors[self.a],
                    prefix + ".lora_B.weight": self.tensors[self.b],
                }
                self.write_artifacts(header=header)
                with self.assertRaisesRegex(ValueError, "non-standard|module"):
                    inspect_peft_lora_artifacts(self.root)

    @unittest.skipUnless(os.name == "posix", "POSIX symlink fixture")
    def test_refuses_symlinked_ancestor_directory(self):
        alias = self.root.parent / (self.root.name + "-alias-parent")
        alias.symlink_to(self.root.parent, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlink|linked|ROOT|root|directory"):
            inspect_peft_lora_artifacts(alias / self.root.name)

    @unittest.skipUnless(os.name == "posix", "POSIX symlink fixture")
    def test_refuses_config_symlink_swapped_during_path_precheck(self):
        outside = self.root.parent / (self.root.name + "-outside.json")
        outside.write_text(json.dumps(self.config), encoding="utf8")
        original = module._open_secure_leaf
        triggered = False

        def swap(root_fd, name, limit):
            nonlocal triggered
            file_fd = original(root_fd, name, limit)
            if name == "adapter_model.safetensors" and not triggered:
                triggered = True
                target = self.root / "adapter_config.json"
                target.unlink()
                target.symlink_to(outside)
            return file_fd

        with patch.object(module, "_open_secure_leaf", side_effect=swap):
            with self.assertRaises(ValueError):
                inspect_peft_lora_artifacts(self.root)
        self.assertTrue(triggered)

    @unittest.skipUnless(os.name == "posix", "POSIX hardlink fixture")
    def test_refuses_hardlinked_adapter_config(self):
        outside = self.root.parent / (self.root.name + "-hardlink")
        inside = self.root / "adapter_config.json"
        inside.rename(outside)
        os.link(outside, inside)
        with self.assertRaises(ValueError):
            inspect_peft_lora_artifacts(self.root)

    @unittest.skipUnless(os.name == "posix", "POSIX directory replacement fixture")
    def test_refuses_original_directory_relocated_during_scan(self):
        moved = self.root.parent / (self.root.name + "-relocated")
        original = module._open_secure_leaf
        triggered = False

        def relocate(root_fd, name, limit):
            nonlocal triggered
            file_fd = original(root_fd, name, limit)
            if name == "adapter_model.safetensors" and not triggered:
                triggered = True
                self.root.rename(moved)
                self.root.mkdir()
                # The inspected old inodes are still available via dirfds.
                # Fresh pathname now names an unrelated adapter directory.
                (self.root / "adapter_config.json").write_text(
                    json.dumps(self.config), encoding="utf8")
                (self.root / "adapter_model.safetensors").write_bytes(b"not-a-real-model")
            return file_fd

        with patch.object(module, "_open_secure_leaf", side_effect=relocate):
            with self.assertRaisesRegex(ValueError, "directory changed"):
                inspect_peft_lora_artifacts(self.root)
        self.assertTrue(triggered)


if __name__ == "__main__":
    unittest.main()
