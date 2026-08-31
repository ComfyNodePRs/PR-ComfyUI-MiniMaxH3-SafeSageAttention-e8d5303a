from types import SimpleNamespace
import unittest

import torch

from safe_sageattention import _sm89_sageattention


def h3_meta_tensor(sequence_length):
    return torch.empty(0, device="meta").as_strided(
        (1, sequence_length, 56, 128),
        (sequence_length * 21504, 21504, 128, 1),
    )


class FakeQAttn:
    def __init__(self, calls):
        self.calls = calls

    def qk_int8_sv_f8_accum_f32_fuse_v_scale_attn_inst_buf(self, *_args):
        self.calls.append("fp32_kernel")

    def qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf(self, *_args):
        self.calls.append("fp16_kernel")


def make_runtime(calls, seen_v, *, sageplus=False):
    def per_thread(q, k, **_kwargs):
        calls.append("qk_quant")
        q_int8 = torch.empty(q.shape, dtype=torch.int8, device=q.device)
        k_int8 = torch.empty(k.shape, dtype=torch.int8, device=k.device)
        scale = torch.empty((1,), dtype=torch.float32, device=q.device)
        return q_int8, scale, k_int8, scale

    def per_channel(v, **_kwargs):
        calls.append("v_quant")
        seen_v.append(v)
        fp8 = torch.empty((1,), dtype=torch.int8, device=v.device)
        scale = torch.empty((1,), dtype=torch.float32, device=v.device)
        return fp8, scale, None

    return SimpleNamespace(
        torch=torch,
        sageplus_sm89_available=sageplus,
        _per_thread_int8_i64=per_thread,
        per_channel_fp8=per_channel,
        _qattn_sm89=FakeQAttn(calls),
    )


class Sm89PathTests(unittest.TestCase):
    def test_safe_v_reaches_quantizer_without_copy(self):
        calls = []
        seen_v = []
        runtime = make_runtime(calls, seen_v)
        q = torch.empty((1, 199729, 56, 128), device="meta")
        k = torch.empty((1, 199729, 56, 128), device="meta")
        v = h3_meta_tensor(199729)
        qkv = [q, k, v]

        _sm89_sageattention(qkv, torch.float16, runtime)

        self.assertEqual(qkv, [])
        self.assertIs(seen_v[0], v)
        self.assertEqual(calls, ["qk_quant", "v_quant", "fp32_kernel"])

    def test_unsafe_v_is_canonical_before_quantizer(self):
        calls = []
        seen_v = []
        runtime = make_runtime(calls, seen_v, sageplus=True)
        q = torch.empty((1, 200064, 56, 128), device="meta")
        k = torch.empty((1, 200064, 56, 128), device="meta")
        v = h3_meta_tensor(200064)

        _sm89_sageattention([q, k, v], torch.float16, runtime)

        self.assertIsNot(seen_v[0], v)
        self.assertEqual(seen_v[0].stride(), (200064 * 7168, 7168, 128, 1))
        self.assertEqual(calls, ["qk_quant", "v_quant", "fp16_kernel"])

    def test_unrepresentable_v_fails_before_any_quantizer(self):
        calls = []
        seen_v = []
        runtime = make_runtime(calls, seen_v)
        shape = (1, 599169, 56, 128)
        q = torch.empty(shape, device="meta")
        k = torch.empty(shape, device="meta")
        v = torch.empty(0, device="meta").as_strided(
            shape,
            (shape[1] * 56 * 128, 56 * 128, 128, 1),
        )

        with self.assertRaisesRegex(RuntimeError, "padded V tensor"):
            _sm89_sageattention([q, k, v], torch.float16, runtime)
        self.assertEqual(calls, [])
        self.assertEqual(seen_v, [])


if __name__ == "__main__":
    unittest.main()
