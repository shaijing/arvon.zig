"""Check optional CPU BLAS dispatch in fresh interpreters."""

import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import arvon as z


def probe(setting, code, **config):
    env = {**os.environ, **config}
    if setting is None:
        env.pop("ARVON_BLAS", None)
    else:
        env["ARVON_BLAS"] = str(setting)
    subprocess.run(
        [sys.executable, "-c", "import arvon as z\n" + textwrap.dedent(code)],
        env=env,
        check=True,
        timeout=30,
    )


class BlasTests(unittest.TestCase):
    def test_disabled_missing_or_incompatible_library(self):
        with tempfile.TemporaryDirectory() as root:
            for setting in (None, "off", Path(root, "missing.so"), z._native.__file__):
                with self.subTest(setting=setting):
                    probe(
                        setting,
                        """
                        assert not z.blas_available()
                        assert z.blas_info() is None
                        x = z.Tensor([2], "float32").expand(6, 6).copy()
                        assert (x @ x)[0, 0] == 24
                        """,
                    )

    @unittest.skipUnless(
        sys.platform == "linux" and shutil.which("cc"),
        "requires cc and Linux library search paths",
    )
    def test_openblas_threading_selection(self):
        with tempfile.TemporaryDirectory() as root:
            # Shadow all OpenBLAS candidates even on hosts with system libraries.
            def select(suffix, target):
                lib = Path(root, f"libopenblas{suffix}.so")
                lib.unlink(missing_ok=True)
                lib.symlink_to(target)

            for suffix, mode in (("", 0), ("p", 1), ("o", 2)):
                lib = Path(root, f"mock{mode}.so")
                subprocess.run(
                    ["cc", "-shared", "-fPIC", "-x", "c", "-", "-o", lib],
                    input=f"""
                    int openblas_get_parallel(void) {{ return {mode}; }}
                    int openblas_get_num_threads(void) {{ return 1; }}
                    void cblas_sgemm(void) {{}}
                    """,
                    text=True,
                    check=True,
                )
                select(suffix, lib)
                Path(root, f"libopenblas{suffix}.so.0").symlink_to(
                    f"libopenblas{suffix}.so"
                )
            search = os.pathsep.join(filter(None, (root, os.getenv("LD_LIBRARY_PATH"))))

            def check(setting, expected):
                info = (
                    None
                    if expected is None
                    else {"threading": expected, "num_threads": 1}
                )
                probe(
                    setting, f"assert z.blas_info() == {info!r}", LD_LIBRARY_PATH=search
                )

            check("auto", "pthread")
            for mode in ("pthread", "openmp", "serial"):
                check(mode, mode)
            check(Path(root, "libopenblas.so"), "serial")

            # A soname alone cannot guarantee the requested threading model.
            select("p", "mock0.so")
            check("auto", "openmp")
            select("o", "mock0.so")
            check("auto", "serial")
            check("pthread", None)
            check("openmp", None)
            # The generic soname can also be a threaded build.
            select("", "mock1.so")
            check("pthread", "pthread")
            check("auto", "pthread")

    @unittest.skipUnless(
        sys.platform in ("linux", "darwin") and shutil.which("cc"),
        "requires a C compiler and runtime loading",
    )
    def test_partial_library_and_native_fallback(self):
        # Export just SGEMM. Count calls so a silent fallback cannot pass.
        with tempfile.TemporaryDirectory() as root:
            lib = Path(root, "probe.so")
            subprocess.run(
                ["cc", "-shared", "-fPIC", "-x", "c", "-", "-o", lib],
                check=True,
                text=True,
                input="""
                #include <stdlib.h>
                const char *openblas_get_config(void) {
                    return getenv("MOCK_ILP64") ? "OpenBLAS USE64BITINT" : "OpenBLAS";
                }
                int calls;
                void cblas_sgemm(int order, int ta, int tb, int m, int n, int k,
                    float alpha, const float *a, int lda, const float *b, int ldb,
                    float beta, float *c, int ldc) {
                    ++calls;
                    if (order != 101 || ta != 112 || tb != 111 || m != 4 ||
                        n != 5 || k != 6 || lda != 8 || ldb != 6 ||
                        ldc != n || alpha != 1 || beta != 0) return;
                    for (int i = 0; i < m; i++)
                        for (int j = 0; j < n; j++) {
                            float sum = 0;
                            for (int p = 0; p < k; p++)
                                sum += a[p*lda+i] * b[p*ldb+j];
                            c[i*ldc+j] = sum;
                        }
                }
                """,
            )
            probe(lib, "assert not z.blas_available()", MOCK_ILP64="1")
            probe(
                lib,
                """
                import ctypes, os
                a = z.Tensor([2, 3], "float32").reshape(2, 1, 1).expand(2, 6, 8).copy()
                b = z.Tensor(list(range(6)), "float32").expand(6, 6).copy()
                x = a[::-1, :, 1:5].transpose(-1, -2)
                y = b[:, 1:]
                out = z.Tensor([0], "float32").expand(2, 5, 4).copy().transpose(-1, -2)
                assert z.matmul(x, y, out=out) is out
                assert z.blas_available()
                assert z.blas_info() == {"threading": None, "num_threads": None}
                calls = ctypes.c_int.in_dll(ctypes.CDLL(os.environ["ARVON_BLAS"]), "calls")
                assert calls.value == 2
                assert out[0, 3, 4] == 3 * 6 * 5
                assert out[1, 0, 0] == 2 * 6
                assert (x[:, ::-1] @ y)[0, 0, 0] == 3 * 6
                assert (x.astype("float64") @ y.astype("float64"))[1, 0, 0] == 2 * 6
                assert (x.astype("float16") @ y)[1, 0, 0] == 2 * 6
                raw = bytearray(1 + 4 * 4 * 6)
                unaligned = z.Tensor.from_buffer(raw, dtype="float32", count=24, offset=1).reshape(4, 6)
                unaligned.fill_(1)
                assert (unaligned @ y)[0, 0] == 6
                assert calls.value == 2
                """,
            )

    def test_real_and_complex_aliasing(self):
        probe(
            "auto",
            """
            for dtype in ("float32", "float64", "complex64", "complex128"):
                x = 1 + 2j if dtype.startswith("complex") else 3
                a = z.Tensor([x], dtype).expand(6, 6).copy()
                b = z.Tensor(list(range(6)), dtype).expand(6, 6).copy()
                assert z.matmul(a.T, b, out=a) is a
                assert a[5].tolist() == [6 * x * j for j in range(6)]
            """,
        )
