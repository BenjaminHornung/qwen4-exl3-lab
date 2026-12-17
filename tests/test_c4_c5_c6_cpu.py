#!/usr/bin/env python3
"""CPU unit tests for Step 2 (C4 GRPO fixes, C5 merge/MTP fixes, C6 EXL3-v5 runner & audits).

No GPU, no network, no model download required:
    python tests/test_c4_c5_c6_cpu.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import py_compile
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "training"))

from eval import check_mtp_drift_bf16  # noqa: E402
from training import distill_mtp_head  # noqa: E402
from training import qwen4_train_common as common  # noqa: E402
from training import train_grpo_tier3 as grpo  # noqa: E402


def _import_script(name: str):
    path = os.path.join(REPO_ROOT, "scripts", f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


c4_runner = _import_script("colab_run_c4_grpo")
c5_runner = _import_script("colab_run_c5_merge_mtp")
c6_runner = _import_script("colab_run_c6_exl3")


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 37, hid: int = 12, support_keep: bool = False):
        super().__init__()
        self.emb = nn.Embedding(vocab, hid)
        self.proj = nn.Linear(hid, hid)
        self.head = nn.Linear(hid, vocab, bias=False)
        self.support_keep = support_keep

    def forward(self, input_ids, attention_mask=None, use_cache=False, **kwargs):
        h = torch.tanh(self.proj(self.emb(input_ids)))
        if self.support_keep and kwargs.get("logits_to_keep"):
            keep = int(kwargs["logits_to_keep"])
            h = h[:, -keep:, :]
        elif not self.support_keep and "logits_to_keep" in kwargs:
            raise TypeError("unexpected keyword argument 'logits_to_keep'")
        return types.SimpleNamespace(logits=self.head(h))


def _naive_token_logps(model, input_ids, attention_mask, loss_mask):
    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = out.logits[:, :-1]
    logp = F.log_softmax(logits, dim=-1)
    target = input_ids[:, 1:]
    lp = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1).float()
    return lp, loss_mask[:, 1:].to(lp.dtype)


class TestTokenLogpsAndGrpoFixes(unittest.TestCase):
    def test_chunked_token_logps_matches_naive_values_and_grads(self):
        torch.manual_seed(7)
        vocab, bsz, seq = 37, 3, 11
        model_ref = _TinyCausalLM(vocab=vocab, support_keep=False)
        model_chk = _TinyCausalLM(vocab=vocab, support_keep=False)
        model_chk.load_state_dict(model_ref.state_dict())

        ids = torch.randint(0, vocab, (bsz, seq))
        attn = torch.ones_like(ids)
        mask = torch.ones_like(ids)
        mask[0, -2:] = 0

        for chunk_size in (4, 256):
            model_ref.zero_grad(set_to_none=True)
            model_chk.zero_grad(set_to_none=True)

            ref_lp, ref_m = _naive_token_logps(model_ref, ids, attn, mask)
            if chunk_size == 256:
                got_lp, got_m = grpo.token_logps(model_chk, ids, attn, mask)
            else:
                got_lp, got_m = grpo.token_logps(model_chk, ids, attn, mask, chunk_size=chunk_size)

            self.assertTrue(torch.equal(got_m, ref_m))
            self.assertTrue(torch.allclose(got_lp, ref_lp, atol=1e-5), (got_lp - ref_lp).abs().max())

            loss_ref = (ref_lp * ref_m).sum()
            loss_got = (got_lp * got_m).sum()
            loss_ref.backward()
            loss_got.backward()

            for (n1, p1), (n2, p2) in zip(model_ref.named_parameters(), model_chk.named_parameters()):
                self.assertEqual(n1, n2)
                self.assertIsNotNone(p2.grad, n2)
                self.assertTrue(
                    torch.allclose(p2.grad, p1.grad, atol=1e-5),
                    f"{n2} max diff={(p2.grad - p1.grad).abs().max()}",
                )

    def test_token_logps_logits_to_keep_exact_on_active_tokens(self):
        torch.manual_seed(11)
        vocab, bsz, seq = 29, 2, 10
        model_ref = _TinyCausalLM(vocab=vocab, support_keep=False)
        model_keep = _TinyCausalLM(vocab=vocab, support_keep=True)
        model_keep.load_state_dict(model_ref.state_dict())

        ids = torch.randint(0, vocab, (bsz, seq))
        attn = torch.ones_like(ids)
        mask = torch.zeros_like(ids)
        mask[0, 4:] = 1
        mask[1, 6:9] = 1

        ref_lp, ref_m = _naive_token_logps(model_ref, ids, attn, mask)
        got_lp, got_m = grpo.token_logps(model_keep, ids, attn, mask, chunk_size=3)

        self.assertTrue(torch.equal(got_m, ref_m))
        self.assertTrue(torch.allclose(got_lp * got_m, ref_lp * ref_m, atol=1e-5))

        (ref_lp * ref_m).sum().backward()
        (got_lp * got_m).sum().backward()
        for (_, p1), (_, p2) in zip(model_ref.named_parameters(), model_keep.named_parameters()):
            self.assertTrue(torch.allclose(p2.grad, p1.grad, atol=1e-5))

    def test_adapter_dir_flattening(self):
        with tempfile.TemporaryDirectory() as td:
            nested = os.path.join(td, "policy")
            os.makedirs(nested)
            with open(os.path.join(td, "README.md"), "w", encoding="utf-8") as f:
                f.write("top")
            with open(os.path.join(nested, "adapter_config.json"), "w", encoding="utf-8") as f:
                json.dump({"r": 64}, f)
            with open(os.path.join(nested, "adapter_model.safetensors"), "wb") as f:
                f.write(b"weights")
            with open(os.path.join(nested, "README.md"), "w", encoding="utf-8") as f:
                f.write("nested")

            grpo.flatten_adapter_dir(td, "policy")
            self.assertTrue(os.path.isfile(os.path.join(td, "adapter_config.json")))
            self.assertTrue(os.path.isfile(os.path.join(td, "adapter_model.safetensors")))
            self.assertFalse(os.path.exists(nested))
            # Idempotent if already flattened
            grpo.flatten_adapter_dir(td, "policy")
            self.assertTrue(os.path.isfile(os.path.join(td, "adapter_config.json")))

    def test_sanity_flag_default_false_and_no_redundant_gc(self):
        args = grpo.build_parser().parse_args([])
        self.assertFalse(args.sanity_check)
        args_on = grpo.build_parser().parse_args(["--sanity-check"])
        self.assertTrue(args_on.sanity_check)

        with open(os.path.join(REPO_ROOT, "training", "train_grpo_tier3.py"), encoding="utf-8") as f:
            src = f.read()
        self.assertNotIn("model.gradient_checkpointing_enable()", src)

        with self.assertRaisesRegex(RuntimeError, "SANITY_COLLAPSE_DETECTED"):
            grpo._check_sanity_text("one two three four " * 6)
        with self.assertRaisesRegex(RuntimeError, "SANITY_COLLAPSE_DETECTED"):
            grpo._check_sanity_text("")

    def test_encode_prompt_ids_unwraps_transformers_outputs(self):
        expected = torch.tensor([[11, 22, 33]], dtype=torch.long)

        class _BatchEncodingLike:
            def __init__(self, ids):
                self.input_ids = ids

        for ret in (
            _BatchEncodingLike(expected.clone()),
            {"input_ids": expected.clone()},
            expected.clone(),
            torch.tensor([11, 22, 33], dtype=torch.long),
            [11, 22, 33],
        ):
            tok = mock.Mock()
            tok.apply_chat_template.return_value = ret
            got = grpo._encode_prompt_ids(tok, "hi", torch.device("cpu"))
            self.assertEqual(tuple(got.shape), (1, 3))
            self.assertTrue(torch.equal(got, expected))

    def test_compute_reward_handles_all_verifier_kinds(self):
        schema = json.dumps([{"name": "weather", "parameters": {
            "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}])
        cases = [
            ({"verify": "math", "answer": "42"}, r"\boxed{42}", 1.0),
            ({"verify": "tool_json", "expected_calls": [{"name": "weather", "arguments": {"city": "Berlin"}}],
              "tool_schemas": schema}, "not json", 0.0),
            ({"verify": "tool_json", "expected_calls": [{"name": "weather", "arguments": {"city": "Berlin"}}],
              "tool_schemas": schema}, '<tool_call>{"name":"weather","arguments":{"city":"Berlin"}}</tool_call>', 1.0),
            ({"verify": "mc", "answer_idx": 1, "n_choices": 4}, r"\boxed{B}", 1.0),
            ({"verify": "does_not_exist"}, "anything", 0.0),
        ]
        for ex, resp, expected_acc in cases:
            reward, r_acc, detail = grpo.compute_reward(ex, resp, n_tokens=64)
            self.assertEqual(r_acc, expected_acc)
            self.assertIsInstance(detail, dict)
            self.assertIn("reward", detail)
            self.assertEqual(reward, detail["reward"])


class TestMtpDeviceMapAndLoad4Bit(unittest.TestCase):
    def test_check_mtp_drift_delegates_to_qwen4_train_common_without_root_entry(self):
        params = [
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.1.ple.ple_embedding.ngram_embedding.weight",
            "model.layers.1.ple.ple_embedding.proj.weight",
            "mtp.layers.0.self_attn.q_proj.weight",
            "lm_head.weight",
        ]
        buffers = [
            "model.layers.1.ple.ple_embedding.hash_mods",
            "model.layers.1.ple.ple_embedding.ngram_embedding.x",
        ]
        expected_map = common.device_map_from_names(params, buffers)

        with mock.patch.object(common, "build_device_map_pin_ple_cpu", return_value=expected_map) as mocked:
            dmap = check_mtp_drift_bf16.build_device_map_pin_ple_cpu("/tmp/fake_merged")
            mocked.assert_called_once_with("/tmp/fake_merged")
            self.assertNotIn("", dmap)
            self.assertNotIn(common.NGRAM_MOD, dmap)
            self.assertNotIn(common.PLE_EMBED, dmap)
            self.assertEqual(dmap["lm_head"], 0)
            self.assertEqual(dmap["mtp.layers.0.self_attn.q_proj"], 0)
            self.assertTrue(all(v == 0 for v in dmap.values()))

            # Verify distill_mtp_head inherits the exact same fixed helper
            dmap2 = distill_mtp_head.build_device_map_pin_ple_cpu("OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic")
            self.assertEqual(dmap2, expected_map)
            self.assertEqual(mocked.call_count, 2)

    def test_distill_load_4bit_cpu_offload_and_skip_union(self):
        with tempfile.TemporaryDirectory() as td:
            idx = {
                "weight_map": {
                    "model.layers.0.self_attn.q_proj.weight": "model-00001.safetensors",
                    "model.mtp.fc.weight": "model-00002.safetensors",
                }
            }
            with open(os.path.join(td, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
                json.dump(idx, f)

            captured = {}

            class _FakeBnb:
                def __init__(self, **kwargs):
                    captured["bnb_kwargs"] = kwargs

            class _FakeAutoModel:
                @staticmethod
                def from_pretrained(model_dir, **kwargs):
                    captured["model_dir"] = model_dir
                    captured["model_kwargs"] = kwargs
                    return nn.Linear(4, 4)

            fake_transformers = types.SimpleNamespace(
                BitsAndBytesConfig=_FakeBnb,
                AutoModelForCausalLM=_FakeAutoModel,
            )
            with mock.patch.dict(sys.modules, {"transformers": fake_transformers}), \
                 mock.patch.object(common, "build_device_map_pin_ple_cpu", return_value={"lm_head": 0}):
                model = distill_mtp_head.load_4bit(td)
                self.assertFalse(model.training)

            bnb_kw = captured["bnb_kwargs"]
            self.assertTrue(bnb_kw["llm_int8_enable_fp32_cpu_offload"])
            skip = set(bnb_kw["llm_int8_skip_modules"])
            self.assertTrue(set(common.BNB_SKIP_MODULES).issubset(skip))
            self.assertIn("model.mtp.fc", skip)
            self.assertIn("mtp.fc", skip)
            self.assertEqual(captured["model_kwargs"]["device_map"], {"lm_head": 0})


class TestExl3V5GdnAuditAndC6Helpers(unittest.TestCase):
    def test_exl3_v5_gdn_separate_scale_audit_passes_and_rejects_fusion(self):
        audit = c6_runner.audit_gdn_separate_scales()
        self.assertTrue(audit["separate_gdn_scales"])
        self.assertIn("super4_24gb.yaml", audit["recipes"])
        self.assertIn("rtx4070s_2bpw_256k.yaml", audit["recipes"])
        for _name, bits in audit["recipes"].items():
            self.assertGreaterEqual(bits["in_proj_qkv_bits"], 4)
            self.assertGreaterEqual(bits["in_proj_z_bits"], 4)

        with tempfile.TemporaryDirectory() as td:
            bad_recipe = os.path.join(td, "fused.yaml")
            with open(bad_recipe, "w", encoding="utf-8") as f:
                f.write('target_bpw: 4.0\ntensors:\n  "*.linear_attn.in_proj_qkvz": 6\n')
            with self.assertRaisesRegex(RuntimeError, "in_proj_qkvz"):
                c6_runner.audit_gdn_separate_scales(extra_recipes=[bad_recipe])

    def test_audit_output_gdn_scales_detects_separate_and_fused_outputs(self):
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as td:
            in_dir = os.path.join(td, "in")
            out_dir = os.path.join(td, "out")
            os.makedirs(in_dir)
            os.makedirs(out_dir)
            with open(os.path.join(in_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
                json.dump({
                    "weight_map": {
                        "model.layers.0.linear_attn.in_proj_qkv.weight": "s1.safetensors",
                        "model.layers.0.linear_attn.in_proj_z.weight": "s1.safetensors",
                    }
                }, f)
            with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
                json.dump({"architectures": ["Qwen4MoeForConditionalGeneration"]}, f)
            save_file(
                {
                    "model.layers.0.linear_attn.in_proj_qkv.suh": torch.ones(4),
                    "model.layers.0.linear_attn.in_proj_qkv.svh": torch.ones(4),
                    "model.layers.0.linear_attn.in_proj_z.suh": torch.ones(4),
                    "model.layers.0.linear_attn.in_proj_z.svh": torch.ones(4),
                },
                os.path.join(out_dir, "model.safetensors"),
            )
            res = c6_runner.audit_output_gdn_scales(out_dir, in_dir)
            self.assertEqual(res["qkv_suh_count"], 1)
            self.assertEqual(res["z_suh_count"], 1)

            # Missing separate in_proj_z scale must fail
            save_file(
                {"model.layers.0.linear_attn.in_proj_qkv.suh": torch.ones(4)},
                os.path.join(out_dir, "model.safetensors"),
            )
            with self.assertRaisesRegex(RuntimeError, "in_proj_z"):
                c6_runner.audit_output_gdn_scales(out_dir, in_dir)

    def test_c6_defaults_and_convert_cmd(self):
        self.assertFalse(c6_runner.default_measure_sensitivity("super4_24gb.yaml"))
        self.assertFalse(c6_runner.default_measure_sensitivity("mid3_16gb.yaml"))
        self.assertTrue(c6_runner.default_measure_sensitivity("rtx4070s_2bpw_256k.yaml"))
        self.assertTrue(c6_runner.default_measure_sensitivity("rtx4070s_1p8bpw_360k.yaml"))

        cmd_rcp = c6_runner.build_convert_cmd(
            "python", "exl3_v5/convert_model_v5.py", "/in", "/out", "/work", "rcp.yaml",
            supported_options={"-i", "-o", "-w", "-rcp", "-mb"},
        )
        self.assertIn("-rcp", cmd_rcp)
        self.assertIn("-mb", cmd_rcp)

        cmd_c = c6_runner.build_convert_cmd(
            "python", "exl3_v5/convert_model_v5.py", "/in", "/out", "/work", "rcp.yaml",
            supported_options={"-i", "-o", "-c", "-mb"},
        )
        self.assertIn("-c", cmd_c)
        self.assertIn("-mb", cmd_c)

    def test_c6_ensure_root_tokenizer_files_compat_and_hf_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            compat = os.path.join(td, "tokenizer-compat")
            os.makedirs(compat)
            with open(os.path.join(td, "tokenizer_config.json"), "w", encoding="utf-8") as f:
                f.write('{"root": true}')
            with open(os.path.join(compat, "tokenizer_config.json"), "w", encoding="utf-8") as f:
                f.write('{"compat": true}')
            with open(os.path.join(compat, "tokenizer.json"), "w", encoding="utf-8") as f:
                f.write('{"version": "1.0"}')
            with open(os.path.join(compat, "chat_template.jinja"), "w", encoding="utf-8") as f:
                f.write("{{ bos_token }}")

            populated = c6_runner.ensure_root_tokenizer_files(td)
            self.assertEqual(set(populated), {"tokenizer.json", "chat_template.jinja"})
            with open(os.path.join(td, "tokenizer.json"), encoding="utf-8") as f:
                self.assertEqual(f.read(), '{"version": "1.0"}')
            with open(os.path.join(td, "chat_template.jinja"), encoding="utf-8") as f:
                self.assertEqual(f.read(), "{{ bos_token }}")
            with open(os.path.join(td, "tokenizer_config.json"), encoding="utf-8") as f:
                self.assertEqual(f.read(), '{"root": true}')

        with tempfile.TemporaryDirectory() as td:
            src_dl = os.path.join(td, "dl")
            merged = os.path.join(td, "merged")
            os.makedirs(src_dl)
            os.makedirs(merged)
            with open(os.path.join(merged, "config.json"), "w", encoding="utf-8") as f:
                json.dump({"_name_or_path": None}, f)
            tok_dl = os.path.join(src_dl, "tokenizer.json")
            ct_dl = os.path.join(src_dl, "chat_template.jinja")
            with open(tok_dl, "w", encoding="utf-8") as f:
                f.write('{"dl": true}')
            with open(ct_dl, "w", encoding="utf-8") as f:
                f.write("{{ eos_token }}")

            calls = []

            def _fake_dl(*, repo_id, filename, token=None):
                calls.append((repo_id, filename, token))
                return tok_dl if filename.endswith("tokenizer.json") else ct_dl

            fake_hf = types.SimpleNamespace(hf_hub_download=_fake_dl)
            with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
                populated = c6_runner.ensure_root_tokenizer_files(merged, token="tok_test")

            self.assertEqual(set(populated), {"tokenizer.json", "chat_template.jinja"})
            self.assertTrue(all(r == c6_runner.DEFAULT_BASE_MODEL and t == "tok_test" for r, _, t in calls))
            with open(os.path.join(merged, "tokenizer.json"), encoding="utf-8") as f:
                self.assertEqual(f.read(), '{"dl": true}')
            with open(os.path.join(merged, "chat_template.jinja"), encoding="utf-8") as f:
                self.assertEqual(f.read(), "{{ eos_token }}")


class TestColabRunnersAndC5Helpers(unittest.TestCase):
    def test_colab_runners_compile_and_import_cleanly(self):
        for fname, mod in (
            ("colab_run_c4_grpo.py", c4_runner),
            ("colab_run_c5_merge_mtp.py", c5_runner),
            ("colab_run_c6_exl3.py", c6_runner),
        ):
            path = os.path.join(REPO_ROOT, "scripts", fname)
            py_compile.compile(path, doraise=True)
            self.assertTrue(callable(getattr(mod, "main", None)), fname)

    def test_c5_verify_and_patch_mtp_safetensors(self):
        from safetensors.torch import load_file, save_file

        with tempfile.TemporaryDirectory() as td:
            merged_dir = os.path.join(td, "merged")
            os.makedirs(merged_dir)
            shard = os.path.join(merged_dir, "model-00001.safetensors")
            save_file({"model.mtp.fc.weight": torch.zeros(2, 2, dtype=torch.bfloat16)}, shard)
            with open(os.path.join(merged_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
                json.dump({"weight_map": {"model.mtp.fc.weight": "model-00001.safetensors"}}, f)

            c5_runner.verify_merged_checkpoint(merged_dir)

            distill_st = os.path.join(td, "mtp_distilled.safetensors")
            save_file({"model.mtp.fc.weight": torch.ones(2, 2, dtype=torch.bfloat16)}, distill_st)
            patched = c5_runner.apply_mtp_distill_to_merged(merged_dir, distill_st)
            self.assertEqual(patched, 1)
            reloaded = load_file(shard)["model.mtp.fc.weight"]
            self.assertTrue(torch.equal(reloaded, torch.ones(2, 2, dtype=torch.bfloat16)))


if __name__ == "__main__":
    unittest.main(verbosity=1)
