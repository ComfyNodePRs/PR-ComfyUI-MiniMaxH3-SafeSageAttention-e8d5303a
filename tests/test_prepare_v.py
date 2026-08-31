import unittest

import torch

from safe_sageattention import prepare_v_fp8


def h3_meta_tensor(sequence_length):
    return torch.empty(0, device="meta").as_strided(
        (1, sequence_length, 56, 128),
        (sequence_length * 21504, 21504, 128, 1),
    )


class PrepareVTests(unittest.TestCase):
    def test_safe_boundary_is_zero_copy(self):
        tensor = h3_meta_tensor(199729)
        prepared, plan = prepare_v_fp8(tensor, torch_module=torch)
        self.assertIs(prepared, tensor)
        self.assertFalse(plan.requires_copy)

    def test_first_bad_and_observed_geometry_are_canonicalized(self):
        for sequence_length in (199730, 200064):
            with self.subTest(sequence_length=sequence_length):
                tensor = h3_meta_tensor(sequence_length)
                prepared, plan = prepare_v_fp8(tensor, torch_module=torch)
                self.assertIsNot(prepared, tensor)
                self.assertTrue(plan.requires_copy)
                self.assertEqual(tuple(prepared.shape), tuple(tensor.shape))
                self.assertEqual(prepared.numel(), tensor.numel())
                self.assertEqual(
                    prepared.stride(),
                    (sequence_length * 7168, 7168, 128, 1),
                )

    def test_size_one_last_dimension_is_really_canonicalized(self):
        base = torch.arange(16)
        tensor = torch.as_strided(base, (1, 8, 2, 1), (16, 2, 1, 99))
        self.assertTrue(tensor.is_contiguous())
        self.assertEqual(tensor.contiguous().stride(-1), 99)

        prepared, plan = prepare_v_fp8(tensor, torch_module=torch)
        self.assertTrue(plan.requires_copy)
        self.assertIsNot(prepared, tensor)
        self.assertEqual(prepared.stride(-1), 1)
        torch.testing.assert_close(prepared, tensor)

    def test_unrepresentable_plan_fails_before_clone(self):
        class CloneSpy:
            shape = (1, 599169, 56, 128)

            def __init__(self):
                self.clone_called = False

            def stride(self):
                return (self.shape[1] * 56 * 128, 56 * 128, 128, 1)

            def clone(self, **_kwargs):
                self.clone_called = True
                return self

        tensor = CloneSpy()
        with self.assertRaisesRegex(RuntimeError, "padded V tensor"):
            prepare_v_fp8(tensor, torch_module=torch)
        self.assertFalse(tensor.clone_called)


if __name__ == "__main__":
    unittest.main()
