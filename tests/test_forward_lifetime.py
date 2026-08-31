import gc
from types import SimpleNamespace
import unittest
from unittest import mock
import weakref

import torch

import safe_sageattention
from safe_sageattention import _build_minimax_forward


class IdentityNorm:
    def __call__(self, tensor):
        return tensor


class FakeAttention:
    heads = 2
    head_dim = 2
    q_norm = IdentityNorm()
    k_norm = IdentityNorm()

    def qkv_proj(self, tensor):
        sequence_length = tensor.shape[0]
        return torch.arange(
            sequence_length * self.heads * self.head_dim * 3,
            dtype=tensor.dtype,
        ).view(sequence_length, self.heads * self.head_dim * 3)

    def out_proj(self, tensor):
        return tensor


class ForwardLifetimeTests(unittest.TestCase):
    def test_default_path_hands_off_all_outer_qkv_references(self):
        released_inside_runner = []

        def fake_attention_runner(qkv, dtype, _runtime):
            refs = [weakref.ref(tensor) for tensor in qkv]
            shape = tuple(qkv[0].shape)
            qkv.clear()
            gc.collect()
            released_inside_runner.extend(ref() is None for ref in refs)
            return torch.empty(shape, dtype=dtype)

        runtime = SimpleNamespace(torch=torch)
        forward = _build_minimax_forward(runtime)
        attention = FakeAttention()
        x = torch.empty((3, 4), dtype=torch.float32)

        with mock.patch.object(
            safe_sageattention,
            "_require_sm89_device",
            return_value=None,
        ), mock.patch.object(
            safe_sageattention,
            "_sm89_sageattention",
            side_effect=fake_attention_runner,
        ):
            result = forward.__get__(attention, FakeAttention)(x)

        self.assertEqual(released_inside_runner, [True, True, True])
        self.assertEqual(result.shape, (3, 4))

    def test_device_capability_is_checked_once_per_forward_closure(self):
        runtime = SimpleNamespace(torch=torch)
        forward = _build_minimax_forward(runtime)
        attention = FakeAttention()
        x = torch.empty((3, 4), dtype=torch.float32)

        def fake_attention_runner(qkv, dtype, _runtime):
            shape = tuple(qkv[0].shape)
            qkv.clear()
            return torch.empty(shape, dtype=dtype)

        with mock.patch.object(
            safe_sageattention,
            "_require_sm89_device",
            return_value=None,
        ) as capability_check, mock.patch.object(
            safe_sageattention,
            "_sm89_sageattention",
            side_effect=fake_attention_runner,
        ):
            forward.__get__(attention, FakeAttention)(x)
            forward.__get__(attention, FakeAttention)(x)

        capability_check.assert_called_once()


if __name__ == "__main__":
    unittest.main()
