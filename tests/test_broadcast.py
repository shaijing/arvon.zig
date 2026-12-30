"""Common shape inference, zero-stride views and their consumers."""

import math
import unittest
from itertools import product
from math import prod

import arvon as z
from arvon import Tensor as T


class BroadcastTests(unittest.TestCase):
    def test_scalar_and_row_simd_division(self):
        # Exercise vector prefixes and tails with both broadcast directions.
        for dtype in ("float32", "float64"):
            x = T([[-1.0] * 67, [0.0] * 67, [1.0] * 67], dtype)
            y = T([[-0.0], [0.0], [-0.0]], dtype)
            for op in (z.div, z.floor_divide):
                result = op(x, y).tolist()
                self.assertEqual(result[0], [math.inf] * 67)
                self.assertTrue(all(math.isnan(v) for v in result[1]))
                self.assertEqual(result[2], [-math.inf] * 67)
                self.assertEqual(op(2, x)[1].tolist(), [math.inf] * 67)
                self.assertEqual(op(x, -0.0)[2].tolist(), [-math.inf] * 67)

    def test_common_shape(self):
        self.assertEqual(z.broadcast_shapes(), ())
        self.assertEqual(z.broadcast_shapes((), [2, 1], 3), (2, 3))
        self.assertEqual(z.broadcast_shapes((0, 1), (1, 4)), (0, 4))
        self.assertEqual(
            z.broadcast_shapes((1,) * 32, (2, 1), (3,)), (1,) * 30 + (2, 3)
        )
        for shapes in [((0,), (2,)), ((-1,),), ((1,) * 33,), ((4,), (2, 1), (3,))]:
            with self.subTest(shapes=shapes), self.assertRaises(ValueError):
                z.broadcast_shapes(*shapes)
        with self.assertRaises(TypeError):
            z.broadcast_shapes((2.5,))
        with self.assertRaises(OverflowError):
            z.broadcast_shapes((2**62, 1), (4,))

    def test_readonly_alias_and_strides(self):
        x = T([1, 2, 3], "int32")
        b = x[::-1].broadcast_to(shape=(4, 3))
        self.assertIs(b.base, x)
        self.assertEqual(b.strides, (0, -4))
        x[0] = 7
        self.assertEqual(b.tolist(), [[3, 2, 7]] * 4)
        for view in (b, z.broadcast_to(x, 3), x.broadcast_to((0, 3))):
            self.assertFalse(view.writable)
            with self.assertRaises(ValueError):
                view.writable = True
            with self.assertRaises(ValueError):
                view.fill_(0)
        b.copy().fill_(4)
        self.assertEqual(x.tolist(), [7, 2, 3])
        self.assertEqual(z.broadcast_to(5, ()).item(), 5)
        self.assertEqual(z.broadcast_to(5, 3).tolist(), [5, 5, 5])
        for shape in [(), (1,), (2, 2), (-1,), (1,) * 33]:
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                x.broadcast_to(shape)

    def test_multiple_inputs_and_inplace(self):
        self.assertEqual(z.broadcast_tensors(), ())
        self.assertEqual(z.broadcast_arrays(), ())
        x, y = T([[1], [2]]), T([3, 4, 5], "float32")
        a, b, c = z.broadcast_tensors(x, y, T(2))
        self.assertEqual(a.dtype, x.dtype)
        self.assertEqual(b.dtype, y.dtype)
        self.assertEqual((a * c + b).tolist(), [[5, 6, 7], [7, 8, 9]])
        self.assertEqual(x.expand_as(b).tolist(), a.tolist())
        self.assertEqual(x.expand(-1, 3).tolist(), a.tolist())
        with self.assertRaises(ValueError):
            x.expand(-1, 2, 1)
        with self.assertRaises(TypeError):
            x.expand_as([1])
        with self.assertRaises(TypeError):
            z.broadcast_tensors(x, 1)
        with self.assertRaises(ValueError):
            x.add_(y)
        self.assertEqual(x.tolist(), [[1], [2]])
        a, b, c = z.broadcast_arrays(x, [3, 4, 5], 2)
        self.assertTrue(all(not t.writable for t in (a, b, c)))
        self.assertEqual((a + b + c).tolist(), [[6, 7, 8], [7, 8, 9]])
        self.assertEqual((x + T([]).reshape(1, 0)).shape, (2, 0))

    def test_batch(self):
        rows = T([[1.0, 2.0], [3.0, 4.0]])
        result = z.vmap(lambda row: row.broadcast_to((3, 2)))(rows)
        self.assertEqual(result.tolist(), [[[1, 2]] * 3, [[3, 4]] * 3])

    def test_numpy_shapes(self):
        try:
            import numpy as np
        except ModuleNotFoundError:
            self.skipTest("NumPy unavailable")
        shapes = [(), (1,), (0,), (3,), (2, 1), (1, 0, 3), (2, 3), (4, 1, 1)]
        for args in product(shapes, repeat=3):
            try:
                expected = np.broadcast_shapes(*args)
            except ValueError:
                with self.assertRaises(ValueError):
                    z.broadcast_shapes(*args)
            else:
                self.assertEqual(z.broadcast_shapes(*args), expected)

    @unittest.skipUnless(z.cuda_available(), "requires CUDA")
    def test_device_copy(self):
        for shape, target in [
            ((7, 1), (7, 13)),
            ((3, 1, 2), (5, 3, 7, 2)),
            ((2, 1, 3, 1), (2, 4, 3, 5)),
        ]:
            x = T(range(prod(shape)), "float32").reshape(shape)
            gpu = x.to("cuda")
            for a, b in [(x, gpu), (x[::-1], gpu[::-1])]:
                view = b.broadcast_to(target)
                self.assertEqual(view.device, gpu.device)
                self.assertFalse(view.writable)
                self.assertEqual(view.copy().tolist(), a.expand(target).tolist())
