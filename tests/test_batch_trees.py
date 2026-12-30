"""Shared transform metadata, tree axes and bounded-memory vectorization."""

import gc
import unittest

import arvon as z
from arvon import AbstractValue as A
from arvon import Tensor as T


class BatchTrees(unittest.TestCase):
    def test_schema_rules(self):
        rules = {
            "unary": "elementwise",
            "binary": "elementwise",
            "reduction": "reduction",
            "matmul": "contraction",
            "mutation": "forbidden",
        }
        for op in z.primitives.values():
            self.assertEqual(op.batch_rule, rules[op.kind])

    def test_nested_axes_and_kwargs(self):
        x = T(range(15), "float32").reshape(3, 5)
        shared = T([1, 2, 3], "float32")
        data = {"x": x, "weights": [shared, x.T]}
        calls = []

        def f(item, *, scale, bias):
            calls.append(item["x"].shape)
            a, b = item["weights"]
            y = (item["x"] + b) * scale + bias
            return {"y": y, "stats": [(y.sum(), a)]}

        mapped = z.vmap(
            f,
            in_axes=({"weights": [None, 0], "x": -1},),
            out_axes={"y": -1, "stats": [(0, None)]},
            chunk_size=2,
        )
        result = mapped(data, scale=2, bias=shared)
        self.assertEqual(calls, [(3,)] * 3)
        expected = x * 4 + shared.unsqueeze(1)
        self.assertEqual(result["y"].tolist(), expected.tolist())
        self.assertEqual(result["stats"][0][0].tolist(), expected.sum(0).tolist())
        self.assertIs(result["stats"][0][1], shared)
        self.assertEqual(
            z.eval_shape(mapped, data, scale=2, bias=shared),
            {
                "y": A((3, 5), "float32"),
                "stats": [(A((5,), "float32"), A((3,), "float32"))],
            },
        )
        self.assertEqual(len(calls), 4)

    def test_shared_inputs_and_constant_outputs(self):
        x = T(range(12), "int32").reshape(4, 3)
        const = T([2, 3], "float64")
        result = z.batch(lambda row: [row, (const, 7)], chunk_size=3)(x)
        self.assertEqual(result[0].tolist(), x.tolist())
        self.assertEqual(result[1][0].tolist(), [[2, 3]] * 4)
        self.assertEqual(result[1][1].tolist(), [7] * 4)
        empty = z.batch(lambda row: (row, const), chunk_size=1)(x[:0])
        self.assertEqual([a.shape for a in empty], [(0, 3), (0, 2)])

    def test_large_abstract_mapping_needs_no_chunks_or_storage(self):
        calls = []

        def constant(row):
            calls.append(row.shape)
            return row, 7

        spec = A((100_000_000, 3), "float32")
        z.reset_peak_memory_stats()
        peak = z.memory_stats()["peak_allocated_bytes"]
        shapes = z.eval_shape(z.vmap(constant, chunk_size=1), spec)
        self.assertEqual(shapes, (spec, A((100_000_000,), "int64")))
        self.assertEqual(calls, [(3,)])
        self.assertEqual(z.memory_stats()["peak_allocated_bytes"], peak)

    def test_chunked_nesting(self):
        x = T(range(60), "float64").reshape(3, 5, 4)[:, ::-1]
        for n in (None, 1, 2, 5, 10):
            with self.subTest(chunk_size=n):
                inner = z.batch(lambda row: (row[::-1], row.sum(-1)), chunk_size=n)
                outer = z.vmap(inner, chunk_size=n)
                a, b = outer(x)
                self.assertEqual(a.tolist(), x[:, :, ::-1].tolist())
                self.assertEqual(b.tolist(), x.sum(-1).tolist())
                self.assertEqual(
                    z.eval_shape(outer, x), (A.from_value(a), A.from_value(b))
                )

    def test_padding_and_matmul(self):
        x = T(range(15), "float32").reshape(5, 3)[:, ::-1]
        w = T(range(24), "float32").reshape(2, 3, 4)
        result = z.vmap(z.matmul, (0, None), 1, chunk_size=2)(x, w)
        self.assertEqual(result.tolist(), (x @ w).tolist())
        result = z.vmap(z.matmul, (None, 0), -1, chunk_size=2)(w.transpose(1, 2), x)
        self.assertEqual(result.tolist(), (w.transpose(1, 2) @ x.T).tolist())
        many = T(range(12), "float32").reshape(1, 1, 2, 1, 2, 3)
        result = z.vmap(z.add, (0, None))(x, many)
        self.assertEqual(result.tolist(), (x.view(5, 1, 1, 1, 1, 1, 3) + many).tolist())

    def test_errors(self):
        x = T(range(6), "int32").reshape(2, 3)
        for size in (0, -1):
            with self.assertRaises(ValueError):
                z.batch(z.sum, chunk_size=size)
        with self.assertRaises(TypeError):
            z.batch(z.sum, chunk_size=1.5)
        with self.assertRaises(ValueError):
            z.batch(z.sum, in_axes=({"wrong": 1},))({"x": x})
        with self.assertRaises(ValueError):
            z.batch(lambda row: {"y": row}, out_axes={"y": None})(x)
        with self.assertRaises(ValueError):
            z.batch(z.add)(x, x[:1])
        with self.assertRaises(ValueError):
            z.batch(lambda row: row.sum((0, -1)))(x)

    @unittest.skipUnless(z.cuda_available(), "requires CUDA")
    def test_cuda_chunk_device_and_outer_mapping(self):
        x = T(range(60), "float32").reshape(3, 5, 4)
        with z.cuda.stream(z.cuda.Stream()):
            f = z.vmap(z.vmap(lambda row: row * 2, chunk_size=2), chunk_size=2)
            result = f(x.cuda())
        self.assertEqual(result.device, f"cuda:{z.cuda.current_device()}")
        self.assertEqual(result.dtype, x.dtype)
        self.assertEqual(result.tolist(), (x * 2).tolist())

    @unittest.skipUnless(z.cuda_available(), "requires CUDA")
    def test_chunk_memory_does_not_accumulate(self):
        # Disable cyclic collection to detect chunk references held in
        # closures after their output was copied into the destination.
        if gc.isenabled():
            self.addCleanup(gc.enable)
            gc.disable()
        x = T(range(64 * 128), "float32").reshape(64, 128).cuda()
        z.cuda.reset_peak_memory_stats()
        before = z.cuda.memory_allocated()
        result = z.vmap(lambda row: row * row + 1, chunk_size=4)(x)
        self.assertEqual(z.cuda.memory_allocated() - before, result.nbytes)
        self.assertLessEqual(
            z.cuda.max_memory_allocated() - before, result.nbytes + 2 * 4 * 128 * 4
        )
