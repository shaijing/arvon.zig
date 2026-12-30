"""Reverse-mode graph lifetime, vector-Jacobian products and view semantics."""

import gc
import math
import unittest

import arvon
from arvon import Tensor


class AutogradTests(unittest.TestCase):
    def test_leaf_accumulation_and_detach(self):
        x = Tensor([2.0, 3.0])
        self.assertFalse(x.requires_grad)
        self.assertIs(x.requires_grad_(), x)
        self.assertTrue(x.requires_grad)
        self.assertIsNone(x.grad)
        detached = x.detach()
        self.assertFalse(detached.requires_grad)
        self.assertIsNone(detached.grad)
        y = x * x + x
        loss = y.sum()
        self.assertTrue(loss.requires_grad)
        self.assertEqual(loss.item(), 18.0)
        loss.backward()
        self.assertEqual(x.grad.tolist(), [5.0, 7.0])
        loss.backward()
        self.assertEqual(x.grad.tolist(), [10.0, 14.0])
        x.zero_grad()
        self.assertEqual(x.grad.tolist(), [0.0, 0.0])
        (x * detached).sum().backward()
        self.assertEqual(x.grad.tolist(), [2.0, 3.0])

    def test_broadcast_and_seed(self):
        x = Tensor([[2.0], [6.0]], requires_grad=True)
        y = Tensor([1.0, 2.0, 4.0], requires_grad=True)
        z = (x / y) - 1
        with self.assertRaises((RuntimeError, ValueError)):
            z.backward()
        with self.assertRaises((RuntimeError, ValueError)):
            z.backward(Tensor([1.0, 2.0, 3.0]))
        self.assertIsNone(x.grad)
        z.backward(Tensor([[1.0, 2.0, 4.0], [2.0, 4.0, 8.0]]))
        self.assertEqual(x.grad.tolist(), [[3.0], [6.0]])
        self.assertEqual(y.grad.tolist(), [-14.0, -7.0, -3.5])

    def test_reductions(self):
        x = Tensor([[2.0, 2.0], [3.0, 4.0]], requires_grad=True)
        x.max(dim=1, keepdim=True).backward(Tensor([[4.0], [6.0]]))
        self.assertEqual(x.grad.tolist(), [[2.0, 2.0], [0.0, 6.0]])
        x.zero_grad()
        arvon.mean(x, dim=0).backward(Tensor([2.0, 6.0]))
        self.assertEqual(x.grad.tolist(), [[1.0, 3.0], [1.0, 3.0]])
        x.zero_grad()
        arvon.sum_squares(x).backward()
        self.assertEqual(x.grad.tolist(), [[4.0, 4.0], [6.0, 8.0]])

    def test_unary_chain(self):
        x = Tensor([-4.0, 9.0], requires_grad=True)
        loss = (-x.abs().sqrt().log()).exp().sum()
        loss.backward()
        for actual, expected in zip(x.grad.tolist(), [1 / 16, -1 / 54]):
            self.assertAlmostEqual(actual, expected, places=12)
        y = Tensor(0.5, requires_grad=True)
        arvon.exp(y).backward()
        self.assertAlmostEqual(y.grad.item(), math.exp(0.5), places=12)

    def test_batch_matmul(self):
        x = Tensor([[[1.0, 2.0]], [[3.0, 4.0]]], requires_grad=True)
        w = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
        arvon.matmul(x, w).backward(Tensor([[[1.0, 1.0, 1.0]], [[2.0, 2.0, 2.0]]]))
        self.assertEqual(x.grad.tolist(), [[[6.0, 15.0]], [[12.0, 30.0]]])
        self.assertEqual(w.grad.tolist(), [[7.0, 7.0, 7.0], [10.0, 10.0, 10.0]])
        a = Tensor([2.0, 3.0], requires_grad=True)
        (a @ a).backward()
        self.assertEqual(a.grad.tolist(), [4.0, 6.0])

    def test_views_and_snapshots(self):
        x = Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], requires_grad=True)
        weights = Tensor([[2.0, 3.0], [5.0, 7.0]])
        view = x.reshape(2, 3).T[::-2]
        loss = (view * weights).sum()
        weights.zero_()
        del view, weights
        gc.collect()
        loss.backward()
        self.assertEqual(x.grad.tolist(), [5.0, 0.0, 2.0, 7.0, 0.0, 3.0])
        x.zero_grad()
        x[:2].expand(3, 2).sum().backward()
        self.assertEqual(x.grad.tolist(), [3.0, 3.0, 0.0, 0.0, 0.0, 0.0])

    def test_expanded_permutation(self):
        x = Tensor([[1.0, 2.0]], requires_grad=True)
        rows = x.expand(3, 2)
        rows.T.backward(Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
        self.assertEqual(rows.grad.tolist(), [[1, 4], [2, 5], [3, 6]])
        self.assertEqual(x.grad.tolist(), [[6, 15]])

    def test_expanded_slice(self):
        x = Tensor([[1.0, 2.0]], requires_grad=True)
        rows = x.expand(3, 2)
        rows[1:].backward(Tensor([[2.0, 3.0], [5.0, 7.0]]))
        self.assertEqual(rows.grad.tolist(), [[0, 0], [2, 3], [5, 7]])
        self.assertEqual(x.grad.tolist(), [[7, 10]])

    def test_gradient_guards(self):
        x = Tensor([3.0], requires_grad=True)
        with self.assertRaises(RuntimeError):
            x += 1
        with self.assertRaises(RuntimeError):
            arvon.add(x, 1, out=x.detach())
        self.assertEqual(x.item(), 3)
        with self.assertRaises(RuntimeError):
            x.detach().backward()
        with self.assertRaises(TypeError):
            x.backward(seed=2)
        with self.assertRaises(ValueError):
            x.backward(seed=Tensor([1j]))
        self.assertIsNone(x.grad)
        loss = x.sqrt().sum()
        self.assertIs(x.requires_grad_(False), x)
        self.assertFalse(x.requires_grad)
        loss.backward()
        self.assertIsNone(x.grad)

    def test_unsupported_gradients(self):
        for dtype in ["int32", "bool", "complex64"]:
            with (
                self.subTest(dtype=dtype),
                self.assertRaises((TypeError, ValueError, RuntimeError)),
            ):
                Tensor([1], dtype=dtype, requires_grad=True)
        x = Tensor([1.0], requires_grad=True)
        with self.assertRaises((TypeError, ValueError, RuntimeError)):
            x // 2

    def test_torch_parity(self):
        try:
            import torch
        except ModuleNotFoundError:
            self.skipTest("PyTorch unavailable")
        raw = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        x = Tensor(raw, requires_grad=True)
        ref = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
        for t in (x, ref):
            ((t.T @ t).sqrt() / t.sum(dim=0)).mean().backward()
        for got, expected in zip(x.grad.flatten(), ref.grad.flatten().tolist()):
            self.assertAlmostEqual(got, expected, places=12)


if __name__ == "__main__":
    unittest.main()
