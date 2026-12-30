"""View lifetimes and transformations around the inline rank boundary."""

import gc
import unittest
from array import array

import arvon as z
from arvon import Tensor


class LayoutTests(unittest.TestCase):
    def test_negative_strides_pin_exported_shape(self):
        for rank in (4, 5, 32):
            with self.subTest(rank=rank):
                source = array("i", range(6))
                prefix = (1,) * (rank - 2)
                root = Tensor.from_buffer(source)
                view = root.view(prefix + (2, 3))[..., ::-1].transpose(-1, -2)
                exported = memoryview(view)
                del root, view
                gc.collect()
                for _ in range(16):
                    _ = Tensor(range(6)).reshape(prefix + (3, 2)).T
                self.assertEqual(exported.shape, prefix + (3, 2))
                self.assertEqual(
                    exported.strides[-2:], (-source.itemsize, 3 * source.itemsize)
                )
                self.assertEqual(exported[(0,) * rank], 2)
                exported[(0,) * (rank - 2) + (2, 1)] = 30
                self.assertEqual(source[3], 30)
                with self.assertRaises(BufferError):
                    source.append(7)
                exported.release()
                source.append(7)

    def test_layout_changes_do_not_mutate_shared_axes(self):
        root = Tensor(range(24), "int32").view(2, 3, 2, 2)
        expanded = root.unsqueeze(1)
        original = expanded.shape, expanded.strides
        transposed = expanded.transpose(0, 2)
        row = transposed[1, :, :, 1].squeeze(0)
        raw = expanded.view("int16")
        self.assertEqual((expanded.shape, expanded.strides), original)
        self.assertEqual(root.shape, (2, 3, 2, 2))
        self.assertEqual(raw.shape, (2, 1, 3, 2, 4))
        self.assertEqual(row.tolist(), [[6, 7], [18, 19]])
        row[1, 0] = -4
        self.assertEqual(root[1, 1, 1, 0], -4)

    def test_high_rank_buffer_and_dlpack_keep_the_owner(self):
        source = array("i", range(6))
        shape = (1,) * 30 + (2, 3)
        t = Tensor.from_buffer(memoryview(source).cast("B").cast("i", shape))
        capsule = t.__dlpack__(copy=False, max_version=(1, 0))
        del t
        gc.collect()
        imported = Tensor.from_dlpack(capsule)
        self.assertEqual(imported.shape, shape)
        imported[..., 1, 0] = 42
        self.assertEqual(source[3], 42)
        self.assertEqual(imported.squeeze().tolist(), [[0, 1, 2], [42, 4, 5]])

    def test_nested_input_and_reshape_copy_across_ranks(self):
        values = [[1, 2, 3], [4, 5, 6]]
        for _ in range(30):
            values = [values]
        x = Tensor(values, "float32", requires_grad=True)
        self.assertEqual(x.shape, (1,) * 30 + (2, 3))
        y = x.squeeze().T.reshape((1,) * 31 + (6,))
        self.assertIsNone(y.base)
        self.assertEqual(y.shape, (1,) * 31 + (6,))
        self.assertEqual(y.flatten().tolist(), [1, 4, 2, 5, 3, 6])
        y.sum().backward()
        self.assertEqual(x.grad.shape, x.shape)
        self.assertEqual(x.grad.flatten().tolist(), [1] * 6)
        with self.assertRaises(ValueError):
            Tensor([values])
        with self.assertRaises(ValueError):
            y.unsqueeze(0)

    def test_high_rank_dispatch_and_writeback(self):
        prefix = (1,) * 30
        x = Tensor(range(6), "float32").view(prefix + (2, 3))
        z.add(x, x[..., :1], out=x)
        self.assertEqual(x.flatten().tolist(), [0, 1, 2, 6, 7, 8])
        y = x @ x.transpose(-1, -2)
        self.assertEqual(y.shape, prefix + (2, 2))
        self.assertEqual(y.squeeze().tolist(), [[5, 23], [23, 149]])
        self.assertEqual(y.sum(dim=-1).squeeze().tolist(), [28, 172])

    def test_meta_and_autocast_keep_independent_high_rank_operands(self):
        prefix = (1,) * 28
        left = prefix + (2, 1, 2, 3)
        right = prefix + (1, 4, 3, 1)
        expected = prefix + (2, 4, 2, 1)
        a = Tensor(range(12), "float32").view(left)[..., ::-1]
        b = Tensor([1] * 12, "float32").view(right)
        with z.autocast("bf16"):
            meta = z.primitives["matmul"].abstract_eval(
                z.AbstractValue(left, "float32"), z.AbstractValue(right, "float32")
            )
            result = a @ b
        self.assertEqual(meta, {"shape": expected, "dtype": "bfloat16"})
        self.assertEqual((result.shape, result.dtype), (expected, "bfloat16"))
        self.assertEqual(result.squeeze().tolist(), [[[3, 12]] * 4, [[21, 30]] * 4])

    def test_high_rank_gradient_mapping_is_independent_of_physical_strides(self):
        x = Tensor([[1, 2, 3], [4, 5, 6]], "float32", requires_grad=True)
        expanded = x.view(1, 1, 2, 1, 3).expand(2, 1, 2, 4, 3)
        permuted = expanded.permute(4, 2, 3, 1, 0)
        picked = permuted[::-2, 1:, :3, None, :, ::-1]
        self.assertEqual(picked.shape, (2, 1, 3, 1, 1, 2))
        total = picked.sum()
        self.assertEqual(total.item(), 60)
        total.backward()
        self.assertEqual(x.grad.tolist(), [[0, 0, 0], [6, 0, 6]])

    @unittest.skipUnless(z.cuda_available(), "requires CUDA and cuBLAS")
    def test_cuda_reshape_copy_preserves_final_rank(self):
        x = Tensor(range(6), "float32", device="cuda").view(2, 3)
        y = x.T.reshape((1,) * 31 + (6,))
        self.assertIsNone(y.base)
        self.assertEqual(y.shape, (1,) * 31 + (6,))
        self.assertEqual(y.cpu().flatten().tolist(), [0, 3, 1, 4, 2, 5])
