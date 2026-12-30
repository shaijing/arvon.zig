"""Frontend contracts, native plans, and isolated runtime extensions."""

import gc
import unittest
from array import array

import arvon as z
from arvon import AbstractValue as A
from arvon import Tensor as T


class FrontendTests(unittest.TestCase):
    def test_abstract_eval_does_not_require_storage(self):
        p = z.primitives["matmul"]
        a = A((2, 1, 2000000, 0), "float32")
        b = A((3, 0, 6000000), "float32")
        with z.autocast("bf16"):
            result = p.abstract_eval(a, b)
        self.assertEqual(
            result, {"shape": (2, 3, 2000000, 6000000), "dtype": "bfloat16"}
        )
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
            {"shape": (), "dtype": "int64"},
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

    def test_explain_and_numeric_slots(self):
        a = T([[1, 2], [3, 4]], "float32")
        before = a.tolist()
        info = z.explain("matmul", a, a, out=a)
        self.assertEqual((info["kernel"], info["backend"]), ("cpu.matmul", "cpu"))
        self.assertTrue(info["staged"])
        self.assertEqual(info["shape"], a.shape)
        self.assertEqual(a.tolist(), before)
        with z.autocast("bf16"):
            info = z.explain("matmul", a, a)
        self.assertEqual(info["dtype"], "bfloat16")
        self.assertEqual(info["accumulator"], "float32")
        staged = z.explain("matmul", a, a, backend="cuda")
        self.assertEqual(staged["kernel"], "cuda.cublas.staged")
        self.assertTrue(staged["fallback"])
        self.assertIn(("cuda.cublas.resident", "placement"), staged["rejected"])
        mixed = z.explain("matmul", a, a.astype("float64"), backend="cuda")
        self.assertEqual(mixed["kernel"], "cuda.cublas.staged")
        self.assertEqual(mixed["dtype"], "float64")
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
            self.assertIs(z.matmul(a, a, out=out), out)
        self.assertEqual(out.tolist(), [[7, 10], [15, 22]])

    def test_rejected_candidate_does_not_allocate_result(self):
        a = T([[1], [2]], "float32")
        b = T([[1, 2]], "int64")
        z.reset_peak_memory_stats()
        peak = z.memory_stats()["peak_allocated_bytes"]
        with self.assertRaises(TypeError):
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

    def test_priority_and_lifetime(self):
        op = self.register()
        x = T([2.0, 3.0])
        with self.assertRaises(ValueError):
            self.register()
        with self.assertRaises(NotImplementedError):
            op(x)
        self.assertEqual(op.abstract_eval(A((10,), "bf16"))["dtype"], "bfloat16")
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

    def test_custom_transforms(self):
        op = self.register(linear=True)
        z.register_kernel(op, "cpu", lambda x: x * 2)
        x = T([2.0, 3.0])
        with self.assertRaises(NotImplementedError):
            z.jvp(op, (x,), (x,))
        z.register_rule(op, "jvp", lambda xs, ds: (op(*xs), ds[0] * 2))
        z.register_rule(op, "batch", lambda xs, axes: (op(*xs), axes[0]))
        z.register_rule(op, "transpose", lambda g, x: (g * 2,))
        z.register_rule(
            op, "jet", lambda xs, rows: (op(*xs), tuple(2 * y for y in rows[0]))
        )
        self.assertEqual(z.jvp(op, (x,), (x,))[1].tolist(), [4.0, 6.0])
        self.assertEqual(z.batch(op)(x).tolist(), [4.0, 6.0])
        self.assertEqual(z.trans(op, x)(x)[0].tolist(), [4.0, 6.0])
        self.assertEqual(z.jet(op, (x,), ((x, x),))[1][1].tolist(), [4.0, 6.0])
        _, pull = z.vjp(op, x)
        z.unregister(op)
        self.assertEqual(pull(x)[0].tolist(), [4.0, 6.0])
