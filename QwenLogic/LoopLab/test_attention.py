"""注意力实验验收测试。

覆盖：掩码真值、后文干预、填充隔离、路径与 SDPA 标志、共享权重与参数数目、
初始等价、显式参考路径、梯度/新增参数更新、保存与严格加载、评测链路拒绝错配。

运行：python -m unittest -v test_attention
可选真机回归：设置 ATTENTION_TEST_REAL=1 后运行，会检查本地 Qwen3-0.6B 配置与分词器。
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from attention_masks import (  # noqa: E402
    bidirectional_for_round,
    causal_mask,
    round_mask,
    valid_key_mask,
)
from attention_model import (  # noqa: E402
    ALL_ARMS,
    ARM_SPECS,
    AttentionDamped,
    LOOP_LAYERS,
    arm_budgets,
    expected_new_params,
    reference_bidirectional_logits,
)
from attention_train import _copy_master_weights, _layer_call_counts, _trace_stats  # noqa: E402
import attention_report  # noqa: E402
from common import loss  # noqa: E402


def tiny_lm(seed: int = 0):
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=28,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        attention_dropout=0.0,
        rms_norm_eps=1e-6,
    )
    lm = Qwen3ForCausalLM(cfg).eval()
    return lm


def sample_batch(seed: int = 1, batch: int = 2, length: int = 6):
    g = torch.Generator().manual_seed(seed)
    # 数字 32–35 覆盖 A–D 选项行；0 与 61 可作不同填充 token
    x = torch.randint(32, 36, (batch, length), generator=g)
    ends = torch.full((batch,), length - 1, dtype=torch.long)
    return x, ends


class TestMaskTruth(unittest.TestCase):
    def test_valid_key_mask(self):
        ends = torch.tensor([2, 4])
        m = valid_key_mask(ends, 5)
        self.assertEqual(tuple(m.shape), (2, 1, 1, 5))
        self.assertEqual(m.dtype, torch.bool)
        self.assertEqual(m[0, 0, 0].tolist(), [True, True, True, False, False])
        self.assertEqual(m[1, 0, 0].tolist(), [True, True, True, True, True])
        # 因果掩码保持下三角
        c = causal_mask(5)
        self.assertTrue(torch.equal(c[0, 0], torch.tril(torch.ones(5, 5, dtype=torch.bool))))
        # 每行至少允许一个 Key
        self.assertTrue(m.any(dim=-1).all())

    def test_round_schedule(self):
        for t in range(4):
            self.assertFalse(bidirectional_for_round("causal", t, 4))
            self.assertTrue(bidirectional_for_round("full", t, 4))
            self.assertEqual(bidirectional_for_round("hybrid", t, 4), t > 0)
        with self.assertRaises(ValueError):
            bidirectional_for_round("bad", 0, 3)
        with self.assertRaises(ValueError):
            bidirectional_for_round("hybrid", 3, 3)
        ends = torch.tensor([2, 4])
        self.assertIsNone(round_mask("causal", 2, 4, ends, 5))
        self.assertIsNone(round_mask("hybrid", 0, 4, ends, 5))
        m = round_mask("hybrid", 1, 4, ends, 5)
        self.assertEqual(tuple(m.shape), (2, 1, 1, 5))


class TestBehavior(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lm = tiny_lm(0)

    def _early(self, net, x, ends, k=3):
        net.eval()
        with torch.no_grad():
            h, pe, pos = net.prefix(x)
            outs = []
            for t in range(k):
                h = net.loop_step(h, pe, pos, ends, t, k)
                outs.append(h[:, :4].clone())
        return outs

    def test_future_intervention(self):
        x, ends = sample_batch(seed=2, batch=1, length=8)
        x2 = x.clone()
        # 仅修改后部有效 token（位置 5、6、7），前部 0–3 保持一致
        for t in range(3):
            x2[0, 5 + t] = 35 if x[0, 5 + t] != 35 else 34
        self.assertTrue(torch.equal(x[:, :5], x2[:, :5]))

        def diffs(arm):
            net = AttentionDamped(self.lm, arm).eval()
            a = self._early(net, x, ends, 3)
            b = self._early(net, x2, ends, 3)
            return [float((u - v).abs().max()) for u, v in zip(a, b)]

        d0 = diffs("E0")
        d2 = diffs("E2")
        d3 = diffs("E3")
        # 全因果：前部状态每轮都不受后文影响
        self.assertLess(max(d0), 1e-6, d0)
        # 全程双向：第一轮起前部即可变化
        self.assertGreater(d2[0], 1e-4, d2)
        # 渐进式：首轮因果保持不变，第二轮起双向可变化
        self.assertLess(d3[0], 1e-6, d3)
        self.assertGreater(d3[1], 1e-4, d3)

    def test_padding_isolation(self):
        valid = torch.tensor([[32, 33, 34, 35]])
        ends_single = torch.tensor([3])
        net = AttentionDamped(self.lm, "E2").eval()
        with torch.no_grad():
            z_single = net(valid, ends_single, 3)

        # 固定形状与 ends，只改右填充值
        row_a = torch.tensor([[32, 33, 34, 35, 0, 0, 0, 0]])
        row_b = torch.tensor([[32, 33, 34, 35, 61, 61, 61, 61]])
        ends = torch.tensor([3])
        with torch.no_grad():
            za = net(row_a, ends, 3)
            zb = net(row_b, ends, 3)
        self.assertTrue(torch.allclose(za, zb, atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(za, z_single, atol=1e-5, rtol=1e-5))

        # 单题与混批（另一条更长样本）有效输出一致
        long_row = torch.tensor([[32, 34, 33, 35, 32, 34, 33, 35]])
        mixed_x = torch.cat([long_row, row_b], dim=0)
        mixed_ends = torch.tensor([7, 3])
        with torch.no_grad():
            zm = net(mixed_x, mixed_ends, 3)
        self.assertTrue(torch.allclose(zm[1], z_single[0], atol=1e-5, rtol=1e-5))

    def test_path_trace_and_sdpa_flags(self):
        x, ends = sample_batch(seed=3, batch=2, length=6)
        net = AttentionDamped(self.lm, "E3").eval()
        trace = _trace_stats(net, x, ends, 3)
        self.assertEqual(trace["calls"], 30)
        self.assertTrue(trace["shared_layer_identity"])
        self.assertEqual(trace["distinct_layers"], 10)
        self.assertEqual(trace["rounds"]["0"]["bidir"], 0)
        self.assertEqual(trace["rounds"]["1"]["bidir"], 10)
        self.assertEqual(trace["rounds"]["2"]["bidir"], 10)
        self.assertEqual(trace["rounds"]["0"]["mask_dtypes"], ["None"])
        self.assertIn("torch.bool", trace["rounds"]["1"]["mask_dtypes"])
        self.assertIn(f"(2, 1, 1, {x.shape[1]})", trace["rounds"]["1"]["mask_shapes"])

        calls_counts = _layer_call_counts(net, x, ends, 3)
        self.assertEqual(calls_counts, [1] * 9 + [3] * 10 + [1] * 9)
        self.assertEqual(sum(calls_counts), 48)

        # 通过包装 F.scaled_dot_product_attention 核对实际传入的 is_causal 与 mask
        records = []
        orig = torch.nn.functional.scaled_dot_product_attention

        def wrapper(*args, **kwargs):
            records.append(
                dict(
                    is_causal=kwargs.get("is_causal"),
                    mask=kwargs.get("attn_mask"),
                    q_heads=args[0].shape[1],
                )
            )
            return orig(*args, **kwargs)

        with mock.patch.object(torch.nn.functional, "scaled_dot_product_attention", side_effect=wrapper):
            with torch.no_grad():
                net(x, ends, 3)
        self.assertEqual(len(records), 48)
        causal = [r for r in records if r["is_causal"] is True]
        bidir = [r for r in records if r["is_causal"] is False]
        self.assertEqual(len(causal), 28)  # 前缀 9 + 首轮 10 + 后缀 9
        self.assertEqual(len(bidir), 20)   # 后续两轮各 10 层
        for r in causal:
            self.assertIsNone(r["mask"])
        for r in bidir:
            self.assertIsNotNone(r["mask"])
            self.assertEqual(r["mask"].dtype, torch.bool)
            self.assertEqual(tuple(r["mask"].shape), (2, 1, 1, 6))
            self.assertEqual(r["mask"].shape[2], 1)  # 不展开成 [B,H,L,L]

        # E2 全程双向：中间 30 次均为双向，前缀/后缀 18 次因果；E0 全部因果
        for arm, n_bidir in (("E2", 30), ("E0", 0)):
            net_arm = AttentionDamped(self.lm, arm).eval()
            recs = []

            def wrap2(*args, **kwargs):
                recs.append(kwargs.get("is_causal"))
                return orig(*args, **kwargs)

            with mock.patch.object(torch.nn.functional, "scaled_dot_product_attention", side_effect=wrap2):
                with torch.no_grad():
                    net_arm(x, ends, 3)
            self.assertEqual(recs.count(False), n_bidir)
            self.assertEqual(recs.count(True), 48 - n_bidir)

    def test_shared_weights_and_init(self):
        lm = tiny_lm(1)
        base_n = sum(p.numel() for p in lm.parameters())
        base_keys = set(AttentionDamped(lm, "E0").state_dict().keys())
        new_key_map = {
            "E4": {"step_embed.weight", "budget_embed.weight", "remaining_embed.weight"},
            "E5": {"step_embed.weight", "budget_embed.weight", "remaining_embed.weight"},
            "E6": {"gate_logits"},
            "E7": {"step_embed.weight", "budget_embed.weight", "remaining_embed.weight", "gate_logits"},
        }
        for arm in ALL_ARMS:
            net = AttentionDamped(lm, arm)
            n = sum(p.numel() for p in net.parameters() if p.requires_grad)
            expected = base_n + expected_new_params(arm, lm.config.hidden_size, lm.config.num_attention_heads)
            self.assertEqual(n, expected, arm)
            keys = set(net.state_dict().keys())
            extra = keys - base_keys
            self.assertEqual(extra, new_key_map.get(arm, set()), arm)
            # 中间十层共享同一组底层模块对象
            for i in range(*LOOP_LAYERS):
                self.assertIs(net.base.model.layers[i], lm.model.layers[i])
            # 共享层在 state_dict 中只保存一份，没有复制出的第二组权重
            base_keys_now = {k[len("base."):] for k in keys if k.startswith("base.")}
            self.assertEqual(base_keys_now, set(lm.state_dict().keys()), arm)
            # 新增参数零初始化，门值初始为 1
            if ARM_SPECS[arm]["condition"]:
                for name in ("step_embed", "budget_embed", "remaining_embed"):
                    self.assertEqual(float(getattr(net, name).weight.abs().sum()), 0.0)
            if ARM_SPECS[arm]["gate"]:
                self.assertEqual(float(net.gate_logits.abs().sum()), 0.0)
                for t in range(4):
                    for off in range(10):
                        g = net.gate_for(t, off)
                        self.assertTrue(torch.allclose(g, torch.ones_like(g)))
                hooks = [len(layer.self_attn.o_proj._forward_pre_hooks) for layer in lm.model.layers]
                self.assertEqual(hooks[:9], [0] * 9)
                self.assertEqual(hooks[9:19], [1] * 10)
                self.assertEqual(hooks[19:], [0] * 9)
            net.remove_gate_hooks()

    def test_initial_equivalence_and_reference(self):
        lm = tiny_lm(2)
        x, ends = sample_batch(seed=4, batch=2, length=6)

        def mk(arm):
            return AttentionDamped(lm, arm).eval()

        e0, e3 = mk("E0"), mk("E3")
        with torch.no_grad():
            z0_1, z0_3 = e0(x, ends, 1), e0(x, ends, 3)
            z3_1, z3_3 = e3(x, ends, 1), e3(x, ends, 3)
        self.assertTrue(torch.allclose(z3_1, z0_1, atol=1e-5, rtol=1e-5))
        self.assertGreater(float((z0_3 - z0_1).abs().max()), 1e-4)
        for arm, ref1, ref3 in (("E4", z0_1, z0_3), ("E6", z0_1, z0_3),
                                ("E5", z3_1, z3_3), ("E7", z3_1, z3_3)):
            net = mk(arm)
            with torch.no_grad():
                self.assertTrue(torch.allclose(net(x, ends, 1), ref1, atol=1e-5, rtol=1e-5), arm)
                self.assertTrue(torch.allclose(net(x, ends, 3), ref3, atol=1e-5, rtol=1e-5), arm)
            net.remove_gate_hooks()

        # E1/E2 初始 K=1 都走全双向路径，应一致
        e1, e2 = mk("E1"), mk("E2")
        with torch.no_grad():
            self.assertTrue(torch.allclose(e1(x, ends, 1), e2(x, ends, 1), atol=1e-5, rtol=1e-5))

        # 原生因果路径：E0 K=1 与顶层 Qwen3 前向（ends 位置严格 FP32 读出）一致
        with torch.no_grad():
            out = lm.model(input_ids=x, use_cache=False).last_hidden_state
            rows = torch.arange(x.shape[0])
            native = out[rows, ends].float() @ lm.lm_head.weight[32:36].float().T
        self.assertTrue(torch.allclose(z0_1, native, atol=1e-5, rtol=1e-5))

        # 显式双向参考路径：E1/E2/E3 的 K=1 或 K=3 与 eager 参考一致
        for arm, k in (("E1", 1), ("E2", 1), ("E2", 3), ("E3", 3)):
            net = mk(arm)
            with torch.no_grad():
                actual = net(x, ends, k)
            ref = reference_bidirectional_logits(net, x, ends, k)
            self.assertTrue(torch.allclose(actual, ref, atol=1e-5, rtol=1e-5), (arm, k))
            if arm in ("E1", "E2"):
                with torch.no_grad(), net.forced_mode("causal"):
                    causal = net(x, ends, 1)
                self.assertGreater(float((actual - causal).abs().max()), 1e-4)

    def test_gate_mixed_precision_master_copy(self):
        for arm in ("E6", "E7"):
            with self.subTest(arm=arm):
                net = AttentionDamped(tiny_lm().bfloat16(), arm)
                self.addCleanup(net.remove_gate_hooks)
                named = [(name, p) for name, p in net.named_parameters() if p.requires_grad]
                self.assertEqual(named[0][0], "gate_logits")
                self.assertTrue(named[1][0].startswith("base."))
                self.assertEqual(named[-1][0].startswith("base."), arm == "E6")
                for name, param in named:
                    dtype = torch.bfloat16 if name.startswith("base.") else torch.float32
                    self.assertEqual(param.dtype, dtype, name)
                params = [param for _, param in named]
                master = [torch.randn_like(p, dtype=torch.float32) for p in params]
                expected = [torch.empty_like(p) for p in params]
                torch._foreach_copy_(expected, master)  # CPU 参考结果
                with mock.patch.object(torch, "_foreach_copy_", side_effect=AssertionError):
                    _copy_master_weights(net, params, master)
                for (name, param), ref in zip(named, expected, strict=True):
                    self.assertTrue(torch.equal(param, ref), name)

    def test_gradient_new_params_update_and_reload(self):
        lm = tiny_lm(3)
        net = AttentionDamped(lm, "E7")
        x, ends = sample_batch(seed=5, batch=2, length=6)
        y = torch.tensor([0, 3])
        net.train()
        net.zero_grad(set_to_none=True)
        z = net(x, ends, 4)
        l = loss(z, y).mean()
        self.assertTrue(torch.isfinite(l))
        l.backward()
        for name, p in net.named_parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(torch.isfinite(p.grad).all(), name)
        layers = net.base.model.layers
        for i in (0, 9, 15, 19, 27):
            self.assertGreater(float(layers[i].self_attn.q_proj.weight.grad.abs().sum()), 0.0, i)
        for name in ("step_embed.weight", "budget_embed.weight", "remaining_embed.weight", "gate_logits"):
            p = dict(net.named_parameters())[name]
            self.assertGreater(float(p.grad.abs().max()), 0.0, name)

        # 门控钩子数学：在 o_proj 之前按 [1,1,H,1] 缩放
        gate = 2.0 * torch.sigmoid(torch.arange(4, dtype=torch.float32) * 0.1)
        net._active_gate = gate
        dummy = torch.randn(2, 3, 4 * 8)
        module = layers[9].self_attn.o_proj
        scaled_args = net._scale_o_proj_input(module, (dummy,))
        expected = dummy.reshape(2, 3, 4, 8) * gate.view(1, 1, 4, 1)
        self.assertTrue(torch.allclose(scaled_args[0], expected.reshape(2, 3, 32), atol=1e-6))
        net._active_gate = None
        # 改变门值确实改变前向输出（位置在投影之前，而非对 1024 维切片）
        with torch.no_grad():
            base_out = net(x, ends, 1).clone()
            net.gate_logits.data.fill_(0.7)
            gated_out = net(x, ends, 1)
        self.assertGreater(float((gated_out - base_out).abs().max()), 1e-4)

        # 小批量 K=4 训练更新（含新建参数），损失有限且新参数被更新
        init_new = {n: p.detach().clone() for n, p in net.named_parameters()
                    if n in ("step_embed.weight", "budget_embed.weight", "remaining_embed.weight", "gate_logits")}
        opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=1e-3)
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            l = loss(net(x, ends, 4), y).mean()
            self.assertTrue(torch.isfinite(l))
            l.backward()
            opt.step()
        for name, before in init_new.items():
            after = dict(net.named_parameters())[name]
            self.assertGreater(float((after.detach() - before).abs().max()), 0.0, name)

        # 保存与严格加载到另一份随机底座
        net.eval()
        with torch.no_grad():
            z1 = net(x, ends, 4)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "best.pt"
            torch.save(net.state_dict(), path)
            lm2 = tiny_lm(99)
            net2 = AttentionDamped(lm2, "E7").eval()
            state = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(set(state.keys()), set(net2.state_dict().keys()))
            net2.load_state_dict(state, strict=True)
            with torch.no_grad():
                z2 = net2(x, ends, 4)
            self.assertTrue(torch.allclose(z1, z2, atol=1e-5, rtol=1e-5))
            # 键不匹配的路线拒绝严格加载
            bad = AttentionDamped(lm2, "E3")
            with self.assertRaises(RuntimeError):
                bad.load_state_dict(state, strict=True)
            net2.remove_gate_hooks()
            net.remove_gate_hooks()


class TestEvalChain(unittest.TestCase):
    def test_validate_rejects_mismatch(self):
        expected = attention_report.index_rows("dev")[:6]
        ids = np.array([r["example_id"] for r in expected])
        gold = np.array([r["answer"] for r in expected], dtype=np.int64)
        logits_loop = np.random.default_rng(0).normal(size=(len(expected), 4, 4)).astype(np.float32)
        logits_single = logits_loop[:, :1, :]
        attention_report.validate_score_arrays(ids, gold, logits_loop, expected, [1, 2, 3, 4], arm="E0")
        attention_report.validate_score_arrays(ids, gold, logits_single, expected, [1], arm="B0")

        bad_ids = ids.copy()
        bad_ids[0], bad_ids[1] = bad_ids[1], bad_ids[0]
        with self.assertRaises(ValueError):
            attention_report.validate_score_arrays(bad_ids, gold, logits_loop, expected, [1, 2, 3, 4], arm="E0")
        bad_gold = gold.copy()
        bad_gold[0] = (bad_gold[0] + 1) % 4
        with self.assertRaises(ValueError):
            attention_report.validate_score_arrays(ids, bad_gold, logits_loop, expected, [1, 2, 3, 4], arm="E0")
        # 预算轴数量错配 / 路线预算顺序错配 / 轴转置 / 非有限值
        with self.assertRaises(ValueError):
            attention_report.validate_score_arrays(ids, gold, logits_loop, expected, [1, 2, 3], arm="E0")
        with self.assertRaises(ValueError):
            attention_report.validate_score_arrays(ids, gold, logits_loop, expected, [1, 2, 3, 4], arm="B0")
        with self.assertRaises(ValueError):
            attention_report.validate_score_arrays(ids, gold, np.transpose(logits_loop, (1, 0, 2)),
                                                  expected, [1, 2, 3, 4], arm="E0")
        bad_val = logits_loop.copy()
        bad_val[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            attention_report.validate_score_arrays(ids, gold, bad_val, expected, [1, 2, 3, 4], arm="E0")

    def _write_fake_run(self, root: Path, arm_logits: dict, ids, gold):
        run_id = "unit"
        run_root = root / run_id
        for arm, logits in arm_logits.items():
            budgets = attention_report.ARM_BUDGETS[arm]
            sdir = run_root / arm / "s42"
            sdir.mkdir(parents=True, exist_ok=True)
            config = dict(run_id=run_id, arm=arm, seed=42, smoke=False, budgets=budgets,
                          params=1, new_params=0, base_params=1, mode="causal")
            (sdir / "config.json").write_text(json.dumps(config), encoding="utf8")
            with (sdir / "dev.npz").open("wb") as fp:
                np.savez_compressed(fp, ids=np.asarray(ids), gold=np.asarray(gold),
                                    logits=np.asarray(logits, dtype=np.float32))
        return run_root

    def test_self_compare_zero_and_outputs(self):
        expected = attention_report.index_rows("dev")
        ids = [r["example_id"] for r in expected]
        gold = np.array([r["answer"] for r in expected], dtype=np.int64)
        rng = np.random.default_rng(7)
        logits = rng.normal(size=(len(expected), 4, 4)).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_root = self._write_fake_run(root, {"E0": logits, "E3": logits}, ids, gold)
            summary = attention_report.build_report("unit", "dev", seeds=(42,),
                                                    arms=["E0", "E3"], base_dir=root)
            self.assertEqual(summary["metrics"]["E0"]["3"]["pct"],
                             summary["metrics"]["E3"]["3"]["pct"])
            comp = summary["paired"]["E3@K3 - E0@K3"]
            self.assertEqual(comp["pp"], 0.0)
            self.assertEqual(comp["fixed"], [0])
            self.assertEqual(comp["spoiled"], [0])
            self.assertEqual(comp["answer_change_rate"], 0.0)
            comp_own = summary["paired"]["E0@K3 - E0@K1"]
            self.assertIn("ci95", comp_own)
            self.assertTrue((run_root / "summary.json").exists())
            self.assertTrue((run_root / "report.md").exists())
            self.assertTrue((run_root / "predictions.csv").exists())
            import csv

            with (run_root / "predictions.csv").open(encoding="utf-8-sig") as fp:
                rows = list(csv.DictReader(fp))
            self.assertEqual(len(rows), 2 * 4 * len(expected))
            self.assertEqual(set(rows[0].keys()),
                             {"split", "id", "seed", "arm", "K", "gold", "pred", "correct"})

            # 重排预算轴配置必须被报告拒绝
            cfg_path = run_root / "E0" / "s42" / "config.json"
            cfg = json.loads(cfg_path.read_text(encoding="utf8"))
            cfg["budgets"] = [1, 3, 2, 4]
            cfg_path.write_text(json.dumps(cfg), encoding="utf8")
            with self.assertRaises(ValueError):
                attention_report.build_report("unit", "dev", seeds=(42,), arms=["E0"], base_dir=root)


@unittest.skipUnless(
    os.environ.get("ATTENTION_TEST_REAL") == "1" and (HERE.parent / "model" / "config.json").exists(),
    "真实模型回归测试默认跳过（设置 ATTENTION_TEST_REAL=1 后运行）",
)
class TestRealModelStatic(unittest.TestCase):
    def test_config_tokenizer_and_prompt(self):
        model_dir = HERE.parent / "model"
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf8"))
        self.assertEqual(cfg["num_hidden_layers"], 28)
        self.assertEqual(cfg["hidden_size"], 1024)
        self.assertEqual(cfg["num_attention_heads"], 16)
        self.assertEqual(cfg["num_key_value_heads"], 8)
        self.assertEqual(cfg["head_dim"], 128)
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        self.assertEqual([tok.encode(s, add_special_tokens=False) for s in "ABCD"],
                         [[32], [33], [34], [35]])
        from extract import prompt

        row = dict(text="甲比乙高。", question="乙比甲矮吗？", options=["是", "否", "不确定", "无法判断"], answer=0)
        text, _ = prompt(row, tok, (0, 1, 2, 3))
        self.assertTrue(text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))
        self.assertNotIn("答案：A", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
