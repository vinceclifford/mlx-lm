# Copyright © 2026 Apple Inc.

import contextlib
import itertools
import unittest
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from model_parallel_tests import Group

from mlx_lm.models import muse_spark
from mlx_lm.models.cache import (
    BatchKVCache,
    BatchRotatingKVCache,
    RotatingKVCache,
)
from mlx_lm.models.muse_spark import layers as muse_layers

# Layers 0-2 are sliding (window 64) with RoPE, layer 3 is full and NoPE.
# head_dim 64: a head size of the fused attention kernel (window blocks).
CONFIG = {
    "model_type": "muse_spark",
    "image_token_id": 255,
    "text_config": {
        "vocab_size": 256,
        "hidden_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "rms_norm_eps": 1e-5,
        "post_norm_eps": 1e-8,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "layer_rope_theta": [10000.0, 10000.0, 10000.0, 0],
        "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
        "sliding_window": 64,
        "final_logit_softcapping": 20.0,
        "output_multiplier": 2**-0.5,
        "num_local_experts": 4,
        "num_experts_per_tok": 2,
        "moe_hidden_size": 32,
        "moe_intermediate_size": 32,
        "routed_scaling_factor": 1.5,
    },
}

ONE_CALL = patch.object(muse_layers, "WINDOW_QUERY_BLOCK", 1 << 30)


def create_model(dtype=mx.bfloat16, **text):
    mx.random.seed(0)
    config = {**CONFIG, "text_config": {**CONFIG["text_config"], **text}}
    model = muse_spark.Model(muse_spark.ModelArgs.from_dict(config))
    # Random router and residual gates: with the zero defaults every token
    # picks the same experts.
    for layer in model.layers:
        gate = layer.mlp.gate
        gate.weight = mx.random.normal(gate.weight.shape) * 0.5
        bias = gate.e_score_correction_bias
        gate.e_score_correction_bias = mx.random.normal(bias.shape) * 0.1
        dim = layer.add_attn_alpha.shape[-1]
        coefficients = muse_layers.residual_gate_coefficients
        layer.add_attn_alpha, layer.add_attn_beta = coefficients(
            mx.random.normal((dim,))
        )
        layer.add_ffn_alpha, layer.add_ffn_beta = coefficients(mx.random.normal((dim,)))
    model.set_dtype(dtype)
    mx.eval(model.parameters())
    return model


def run(model, tokens, schedule, cache=None):
    """The logits of every position. Ints in schedule are prefill chunks,
    ("d", n) are n greedy decode steps."""
    cache = model.make_cache() if cache is None else cache
    out, pos = [], 0
    for item in schedule:
        if isinstance(item, tuple):
            for _ in range(item[1]):
                y = mx.argmax(out[-1][:, -1:], axis=-1)
                out.append(model(y, cache=cache))
                mx.eval(out[-1])
            continue
        out.append(model(tokens[:, pos : pos + item], cache=cache))
        mx.eval(out[-1], [c.state for c in cache])
        pos += item
    return mx.concatenate(out, axis=1), cache


def tokens_for(schedule, batch=1, vocab=256):
    n = sum(x for x in schedule if isinstance(x, int))
    rng = np.random.default_rng(1)
    return mx.array(rng.integers(0, vocab, size=(batch, n)), dtype=mx.int32)


def devices():
    return [mx.cpu] + ([mx.gpu] if mx.metal.is_available() else [])


@contextlib.contextmanager
def default_device(device):
    old = mx.default_device()
    mx.set_default_device(device)
    try:
        yield
    finally:
        mx.set_default_device(old)


def counting_sdpa():
    """A wrapper of scaled_dot_product_attention and the list of its query lengths."""
    sdpa = muse_layers.scaled_dot_product_attention
    calls = []

    def counting(queries, *args, **kwargs):
        calls.append(queries.shape[2])
        return sdpa(queries, *args, **kwargs)

    return patch.object(muse_layers, "scaled_dot_product_attention", counting), calls


class TestMuseSparkPrefill(unittest.TestCase):
    @unittest.skipIf(not mx.metal.is_available(), "Window blocks run on the GPU.")
    def test_window_blocks_match_one_call(self):
        # Odd chunks, decode steps past the window (the sliding caches wrap),
        # then more chunks.
        schedule = [300, 129, 65, ("d", 70), 257, 3, 1100]
        tokens = tokens_for(schedule)
        # Every listed head size: on a chip where one has no fused kernel, this fails.
        dtypes = (mx.bfloat16, mx.float16, mx.float32)
        with default_device(mx.gpu):
            for dtype, head_dim in itertools.product(
                dtypes, muse_layers.WINDOW_HEAD_DIMS
            ):
                with self.subTest(dtype=dtype, head_dim=head_dim):
                    model = create_model(dtype, head_dim=head_dim)
                    with ONE_CALL:
                        expected, _ = run(model, tokens, schedule)
                    counting, calls = counting_sdpa()
                    with counting, patch.object(muse_layers, "WINDOW_QUERY_BLOCK", 64):
                        out, cache = run(model, tokens, schedule)
                    self.assertTrue(mx.array_equal(expected, out))
                    self.assertIsInstance(cache[0], RotatingKVCache)
                    self.assertTrue(cache[0]._idx < cache[0].offset)
                    # The blocks ran: calls with at most 64 queries of a longer chunk.
                    blocks = [n for n in calls if n not in schedule and n > 1]
                    self.assertTrue(blocks and max(blocks) <= 64)

    def test_window_blocks_off_with_left_padding(self):
        # Padded queries see no keys, so their output depends on the keys of
        # the call: one call.
        schedule = [300, ("d", 3), 600]
        tokens = tokens_for(schedule, batch=2)
        model = create_model()

        def padded_cache():
            return [
                (
                    BatchRotatingKVCache(c.max_size, [0, 37])
                    if isinstance(c, RotatingKVCache)
                    else BatchKVCache([0, 37])
                )
                for c in model.make_cache()
            ]

        with ONE_CALL:
            expected, _ = run(model, tokens, schedule, padded_cache())
        with patch.object(muse_layers, "WINDOW_QUERY_BLOCK", 64):
            out, _ = run(model, tokens, schedule, padded_cache())
        self.assertTrue(mx.array_equal(expected, out))

    def test_window_blocks_need_a_fused_head_dim(self):
        # head_dim 16 has no fused attention kernel. Blocks would differ from
        # one call above 4096 keys, so the attention runs as one call.
        model = create_model(head_dim=16)
        tokens = tokens_for([4500])
        with ONE_CALL:
            expected, _ = run(model, tokens, [4500])
        counting, calls = counting_sdpa()
        with counting:
            out, _ = run(model, tokens, [4500])
        self.assertTrue(mx.array_equal(expected, out))
        self.assertEqual(calls, [4500] * 4)

    def test_window_blocks_one_call_on_cpu(self):
        # Some ops give other results for fewer rows on the CPU.
        q = mx.zeros((1, 4, 1024, 64))
        k = mx.zeros((1, 2, 1024, 64))
        mask = mx.ones((1024, 1024), dtype=mx.bool_)
        counting, calls = counting_sdpa()
        with counting:
            for device in devices():
                with self.subTest(device=device), default_device(device):
                    calls.clear()
                    muse_layers.windowed_attention(
                        q, k, k, cache=None, scale=1.0, mask=mask, window=64
                    )
                    self.assertEqual(calls, [512, 512] if device == mx.gpu else [1024])

    def test_token_split_conditions(self):
        # The token split needs 2 or more ranks with sum_scatter, a cache, the GPU,
        # an unquantized o_proj and TOKEN_SPLIT_MIN_ROWS rows per rank.
        # model_parallel_tests.py checks its results.
        def text_model(size=2, quantize=False, sum_scatter=True, **text):
            model = create_model(**text)
            if quantize:
                nn.quantize(
                    model,
                    group_size=16,
                    bits=4,
                    mode="nvfp4",
                    class_predicate=lambda path, _: path.endswith("o_proj"),
                )

            # The backend for the sum_scatter probe of Model.shard.
            def fake_sum_scatter(x, group):
                if not sum_scatter:
                    raise RuntimeError("[ring] sum_scatter not supported.")
                return x[: x.shape[0] // group.size()]

            with patch.object(mx.distributed, "sum_scatter", fake_sum_scatter):
                model.shard(Group(0, size))
            return model.model.language_model, model.make_cache()

        text, cache = text_model()
        text4, cache4 = text_model(size=4, num_key_value_heads=4)
        shapes = [(1, 255), (1, 256), (1, 511), (1, 512), (1, 513), (2, 255), (2, 256)]
        split = [None, None, None, 512, 513, None, 512]
        for device in devices():
            with self.subTest(device=device), default_device(device):
                for shape, rows in zip(shapes, split):
                    h = mx.zeros((*shape, 64))
                    expected = rows if device == mx.gpu else None
                    self.assertEqual(text._token_split_rows(h, cache), expected)
                # 4 ranks: from 1024 rows; the last 3 rows are on all ranks.
                for L, rows in [(1023, None), (1024, 1024), (1027, 1027)]:
                    h = mx.zeros((1, L, 64))
                    expected = rows if device == mx.gpu else None
                    self.assertEqual(text4._token_split_rows(h, cache4), expected)
                # Without a cache (training): the stock path.
                h = mx.zeros((1, 1024, 64))
                self.assertIsNone(text._token_split_rows(h, [None] * len(cache)))
                # One rank, a quantized o_proj or no sum_scatter: the stock path.
                for other, other_cache in [
                    text_model(size=1),
                    text_model(quantize=True),
                    text_model(sum_scatter=False),
                    text_model(size=4, sum_scatter=False, num_key_value_heads=4),
                ]:
                    self.assertIsNone(other._token_split_rows(h, other_cache))


if __name__ == "__main__":
    unittest.main()
