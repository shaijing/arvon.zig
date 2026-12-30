"""Frontend contracts, native plans, and isolated runtime extensions."""

import gc
import unittest
from array import array

import arvon as z
from arvon import AbstractValue as A
from arvon import Tensor as T


class FrontendTests(unittest.TestCase):
    def test_native_exports_match_registry(self):
        for name, op in z.primitives.items():
            if op.kind == "mutation":
                self.assertNotIn(name, z.__all__)
            else:
                self.assertIn(name, z.__all__)
                self.assertIs(getattr(z, name), getattr(z._native, name))

    def test_composed_inference(self):
        a, b = A((20_000_000, 3), "float32"), A((3, 5), "float32")
        product = z.primitives["matmul"].abstract_eval(a, b)
        expected = z.primitives["sum"].abstract_eval(product, dim=1)
        z.reset_peak_memory_stats()
        peak = z.memory_stats()["peak_allocated_bytes"]
        result = z.eval_shape(lambda x, y: (z.abs(x @ y) + 1).sum(1), a, b)
        self.assertEqual(result, expected)
        self.assertEqual(result, A((20_000_000,), "float32"))
        self.assertEqual(z.memory_stats()["peak_allocated_bytes"], peak)

    def test_eval_shape_tracks_views_batching_and_nested_outputs(self):
        x = T(range(6), "float32").reshape(2, 3)
        result = z.eval_shape(
            lambda a: (z.batch(z.sum)(a), {"flat": a.T.reshape(-1)}), x
        )
        self.assertEqual(result, (A((2,), "float32"), {"flat": A((6,), "float32")}))
        with self.assertRaisesRegex(TypeError, "branching"):
            z.eval_shape(lambda a: a if a else 0, x)

    def test_abstract_eval_does_not_require_storage(self):
        p = z.primitives["matmul"]
        a = A((2, 1, 2000000, 0), "float32")
        b = A((3, 0, 6000000), "float32")
        with z.autocast("bf16"):
            result = p.abstract_eval(a, b)
        self.assertEqual(result, A((2, 3, 2000000, 6000000), "bfloat16"))
        self.assertEqual(z.sum(a, dim=(1, 3), backend="meta")["shape"], (2, 2000000))
        self.assertEqual(
            z.abs(A((3,), "complex64"), backend="meta")["dtype"], "float32"
        )
        self.assertEqual(z.add(a, 1.0, backend="meta")["dtype"], "float32")
        self.assertEqual(
            z.add(A((), "float64", True), a, backend="meta")["dtype"], "float32"
        )
        self.assertEqual(z.add(A((), "float64"), a, backend="meta")["dtype"], "float64")
        self.assertEqual(
            z.primitives["sum"].abstract_eval(A((4,), "int8")),
            A((), "int64"),
        )
        with self.assertRaises(ValueError):
            p.abstract_eval(a, a)
        with self.assertRaises(TypeError):
            p(a, b)
        with self.assertRaises(ValueError):
            A((-1, 2), "int64")
        with self.assertRaises(TypeError):
            A((1,), "float64", True)
        with self.assertRaises(ValueError):
            A((1,) * 33, "int64")

    def test_execution_precision_and_high_rank_diagnostics(self):
        x = T(range(6), "float16").view((1,) * 30 + (2, 3))
        add = z.explain("add", x, 1)
        self.assertEqual(add["shape"], x.shape)
        self.assertEqual((add["dtype"], add["compute_dtype"]), ("float16", "float32"))
        self.assertIsNone(add["accumulator"])
        self.assertEqual(z.explain("sum", x)["accumulator"], "float64")
        self.assertEqual(z.explain("sum", T([1, 2]))["accumulator"], "int128")
        self.assertEqual(z.explain("abs", T([1j], "complex64"))["compute_dtype"], "complex64")
        product = z.explain("matmul", x, x.transpose(-1, -2))
        self.assertEqual(product["compute_dtype"], "float32")
        self.assertEqual(product["accumulator"], "float32")

    def test_explain_and_numeric_slots(self):
        a = T([[1, 2], [3, 4]], "float32")
        before = a.tolist()
        info = z.explain("matmul", a, a, out=a)
        self.assertEqual((info["kernel"], info["backend"]), ("cpu.matmul", "cpu"))
        self.assertTrue(info["staged"])
        self.assertEqual(info["output_temporary_bytes"], a.nbytes)
        self.assertEqual(info["shape"], a.shape)
        self.assertEqual(a.tolist(), before)
        with z.autocast("bf16"):
            info = z.explain("matmul", a, a)
        self.assertEqual(info["dtype"], "bfloat16")
        self.assertEqual(info["accumulator"], "float32")
        with self.assertRaises(ValueError):
            z.explain("matmul", a, a, backend="cuda")
        self.assertEqual((5 - a).tolist(), [[4, 3], [2, 1]])
        self.assertEqual((12 / a).tolist(), [[12, 6], [4, 3]])
        self.assertEqual(z.explain("sum", a, dim=1)["shape"], (2,))
        self.assertEqual(z.explain("div", a, 0)["shape"], a.shape)
        with self.assertRaises(ValueError):
            z.explain("missing", a)

    def test_autocast_alias_uses_converted_inputs(self):
        a = T([[1, 2], [3, 4]], "float32")
        # The output overlaps the original inputs, but neither converted input.
        out = a.view("bfloat16").view(8)[:4].view(2, 2)
        before = a.tolist()
        with z.autocast("bf16"):
            z.reset_peak_memory_stats()
            peak = z.memory_stats()["peak_allocated_bytes"]
            info = z.explain("matmul", a, a, out=out)
            self.assertEqual(z.memory_stats()["peak_allocated_bytes"], peak)
            self.assertEqual(a.tolist(), before)
            self.assertEqual(info["dtype"], out.dtype)
            self.assertFalse(info["staged"])
            self.assertEqual(info["output_temporary_bytes"], 0)
            self.assertIs(z.matmul(a, a, out=out), out)
        self.assertEqual(out.tolist(), [[7, 10], [15, 22]])

    def test_device_mismatch_does_not_allocate_result(self):
        a = T([[1], [2]], "float32")
        b = T([[1, 2]], "float32")
        z.reset_peak_memory_stats()
        peak = z.memory_stats()["peak_allocated_bytes"]
        with self.assertRaises(ValueError):
            z.matmul(a, b, backend="cuda")
        self.assertEqual(z.memory_stats()["peak_allocated_bytes"], peak)

    def test_expanded_empty_layout_remains_readonly(self):
        empty = T([]).view(1, 0)
        self.assertTrue(empty.writable)
        expanded = empty.expand(3, 0)
        self.assertFalse(expanded.writable)
        with self.assertRaises(ValueError):
            expanded.writable = True

    def test_layout_survives_nested_views_and_gc(self):
        data = array("i", [1, 2, 3, 4, 5, 6])
        root = T.from_buffer(data)
        tensor = root.view(2, 3)[:, ::-1].T
        buf = memoryview(tensor)
        del root, tensor
        gc.collect()
        for _ in range(24):
            T([1, 2, 3]).expand(4, 3)
        self.assertEqual(buf.shape, (3, 2))
        self.assertEqual(buf.strides, (-4, 12))
        buf[0, 0] = 20
        self.assertEqual(data[2], 20)


class CustomTests(unittest.TestCase):
    def register(self, **kwargs):
        op = z.register_primitive(
            "test::twice", z.CustomSchema(1, **kwargs), lambda x: x
        )
        self.addCleanup(
            lambda: z.unregister(op) if z.custom_primitives.get(op.name) is op else None
        )
        return op

    def test_custom_decorators(self):
        calls = []

        @z.custom_op("demo::twice")
        def twice(x, *, factor=2):
            calls.append(factor)
            return x * factor

        self.addCleanup(z.unregister, twice)
        x = T([1.0, 2.0])
        with self.assertRaisesRegex(NotImplementedError, "meta"):
            twice(x)

        @twice.register_meta
        def infer(x, *, factor=2):
            return z.primitives["mul"].abstract_eval(x, factor)

        @twice.register_batch
        def mapped(xs, axes, **params):
            return twice(*xs, **params), axes[0]

        self.assertEqual(twice.schema.arity, 1)
        self.assertEqual(twice(x, backend="meta"), {"shape": x.shape, "dtype": x.dtype})
        self.assertEqual(z.eval_shape(lambda t: twice(t).sum(), x), A((), x.dtype))
        self.assertEqual(z.eval_shape(z.batch(twice), x), A(x.shape, x.dtype))
        self.assertEqual(calls, [])
        self.assertEqual(twice(x, factor=3).tolist(), [3, 6])
        self.assertEqual(z.vmap(twice)(x).tolist(), [2, 4])
        self.assertEqual(calls, [3, 2])
        with self.assertRaises(ValueError):
            twice.register_meta(infer)
        with self.assertRaises(ValueError):
            twice.register_batch(mapped)

    def test_custom_signature_validation(self):
        with self.assertRaises(TypeError):
            z.custom_op("test::invalid")(lambda *xs: xs[0])
        self.assertNotIn("test::invalid", z.custom_primitives)
        op = self.register()
        for backend in ("unknown", "auto", "meta", "cuda:0"):
            with self.assertRaises(NotImplementedError):
                z.register_kernel(op, backend, lambda x: x)
        for backend in z.primitives["add"].coverage:
            z.register_kernel(op, backend, lambda x: x.copy())

    def test_priority_and_lifetime(self):
        op = self.register()
        x = T([2.0, 3.0])
        with self.assertRaises(ValueError):
            self.register()
        with self.assertRaises(NotImplementedError):
            op(x)
        self.assertEqual(op.abstract_eval(A((10,), "bf16")).dtype, "bfloat16")
        z.register_kernel(op, "cpu", lambda x: x + x, name="general")
        z.register_kernel(
            op,
            "cpu",
            lambda x: x * 2,
            name="fast",
            priority=100,
            supports=lambda x: x.dtype == "float32",
        )
        self.assertEqual(op(x).tolist(), [4, 6])
        with self.assertRaises(ValueError):
            z.register_kernel(op, "cpu", lambda x: x, priority=100)
        with self.assertRaises(TypeError):
            op(x, x)
        z.unregister(op)
        replacement = self.register()
        self.assertIs(z.custom_primitives[op.name], replacement)
        with self.assertRaises(RuntimeError):
            op(x)

    def test_unregister_in_callback_pins_current_call(self):
        def infer(x):
            z.unregister(op)
            return x

        op = z.register_primitive("test::once", z.CustomSchema(1), infer)
        z.register_kernel(op, "cpu", lambda x: x + x)
        self.assertEqual(op(T([3])).tolist(), [6])
        self.assertNotIn(op.name, z.custom_primitives)
        with self.assertRaises(RuntimeError):
            op(T([3]))

    def test_validation_and_failure_are_final(self):
        op = self.register()
        calls = []

        def fail(x):
            calls.append(1)
            raise RuntimeError("failure")

        z.register_kernel(op, "cpu", lambda x: x + x, priority=10)
        z.register_kernel(op, "cpu", fail, priority=100)
        with self.assertRaisesRegex(RuntimeError, "failure"):
            op(T([1.0]))
        self.assertEqual(calls, [1])
        z.unregister(op)
        other = self.register()
        z.register_kernel(other, "cpu", lambda x: x)
        with self.assertRaisesRegex(ValueError, "fresh"):
            other(T([1.0]))

    def test_storage_aliases_are_checked_across_views_and_imports(self):
        x = T([1.0, 2.0])
        for kernel in (lambda a: a[::-1], lambda a: T.from_dlpack(a.__dlpack__())):
            op = self.register()
            z.register_kernel(op, "cpu", kernel)
            with self.assertRaisesRegex(ValueError, "fresh"):
                op(x)
            z.unregister(op)
        op = self.register()
        z.register_kernel(op, "cpu", lambda a: (a * 2)[::-1])
        self.assertEqual(op(x).tolist(), [4.0, 2.0])

    def test_custom_cycle_does_not_poison_sibling_calls(self):
        op = self.register()
        nested = z.register_primitive("test::nested", z.CustomSchema(1), lambda x: x)
        self.addCleanup(z.unregister, nested)
        z.register_kernel(op, "cpu", lambda x: nested(x))
        z.register_kernel(nested, "cpu", lambda x: op(x))
        x = T([2.0])
        with self.assertRaisesRegex(RuntimeError, "cyclic custom kernel"):
            op(x)
        z.register_kernel(nested, "cpu", lambda x: x * 2, name="double", priority=1)
        self.assertEqual(op(x).tolist(), [4.0])

    def test_custom_batch_rule(self):
        op = self.register()
        z.register_kernel(op, "cpu", lambda x: x * 2)
        x = T([2.0, 3.0])
        with self.assertRaises(NotImplementedError):
            z.batch(op)(x)
        with self.assertRaises(ValueError):
            z.register_rule(op, "unknown", lambda x: x)
        z.register_rule(op, "batch", lambda xs, axes: (op(*xs), axes[0]))
        self.assertEqual(z.batch(op)(x).tolist(), [4.0, 6.0])
