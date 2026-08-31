import unittest

from safe_sageattention import UINT32_CAPACITY, plan_v_fp8


def h3_metadata(sequence_length):
    return (
        (1, sequence_length, 56, 128),
        (sequence_length * 21504, 21504, 128, 1),
    )


class AddressPlanTests(unittest.TestCase):
    def test_observed_h3_boundary(self):
        safe_shape, safe_stride = h3_metadata(199729)
        first_bad_shape, first_bad_stride = h3_metadata(199730)
        observed_shape, observed_stride = h3_metadata(200064)

        safe = plan_v_fp8(safe_shape, safe_stride)
        first_bad = plan_v_fp8(first_bad_shape, first_bad_stride)
        observed = plan_v_fp8(observed_shape, observed_stride)

        self.assertEqual(safe.max_relative_offset, 4_294_958_079)
        self.assertFalse(safe.requires_copy)
        self.assertEqual(first_bad.max_relative_offset, 4_294_979_583)
        self.assertEqual(first_bad.reasons, ("uint32_offset",))
        self.assertEqual(observed.max_relative_offset, 4_302_161_919)
        self.assertEqual(observed.reasons, ("uint32_offset",))

    def test_exact_uint32_last_offset_is_safe(self):
        plan = plan_v_fp8(
            (1, 2, 1, 1),
            (0, UINT32_CAPACITY - 1, 0, 1),
        )
        self.assertEqual(plan.max_relative_offset, UINT32_CAPACITY - 1)
        self.assertFalse(plan.requires_copy)

    def test_first_unrepresentable_offset_requires_copy(self):
        plan = plan_v_fp8(
            (1, 2, 1, 1),
            (0, UINT32_CAPACITY, 0, 1),
        )
        self.assertEqual(plan.max_relative_offset, UINT32_CAPACITY)
        self.assertIn("uint32_offset", plan.reasons)

    def test_complete_shape_stride_span_is_used(self):
        plan = plan_v_fp8((2, 3, 4, 5), (1000, 100, 10, 1))
        self.assertEqual(plan.max_relative_offset, 1234)

    def test_negative_or_nonunit_last_stride_requires_copy(self):
        negative = plan_v_fp8((1, 8, 2, 4), (64, -8, 4, 1))
        last = plan_v_fp8((1, 8, 2, 1), (16, 2, 1, 99))
        self.assertIn("negative_stride", negative.reasons)
        self.assertIn("last_stride", last.reasons)

    def test_pad_to_64_is_included(self):
        plan = plan_v_fp8((1, 65, 2, 4), (520, 8, 4, 1))
        self.assertEqual(plan.padded_length, 128)
        self.assertEqual(plan.padded_numel, 1024)

    def test_padded_output_beyond_uint32_is_rejected(self):
        shape = (1, 599169, 56, 128)
        stride = (shape[1] * 56 * 128, 56 * 128, 128, 1)
        with self.assertRaisesRegex(RuntimeError, "padded V tensor"):
            plan_v_fp8(shape, stride)

    def test_invalid_geometry_is_rejected(self):
        for shape, stride in (
            ((1, 2, 3), (6, 3, 1)),
            ((1, 0, 2, 4), (8, 8, 4, 1)),
        ):
            with self.subTest(shape=shape):
                with self.assertRaises(ValueError):
                    plan_v_fp8(shape, stride)
        with self.assertRaises(ValueError):
            plan_v_fp8((1, 2, 3, 4), (24, 12, 4, 1), tensor_layout="XYZ")


if __name__ == "__main__":
    unittest.main()
