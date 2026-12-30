"""Exercise each one-time loader configuration in its own interpreter."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import arvon


def isolated(script, *args, env=None):
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script), *args],
        check=False,
        text=True,
        capture_output=True,
        env=env,
        timeout=60,
    )
    if result.returncode:
        raise AssertionError(result.stderr)
    return json.loads(result.stdout)


class CudaLibraryTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "linux", "requires Linux dynamic loading")
    def test_automatic_wheels_and_per_library_system_fallback(self):
        import _ctypes

        with tempfile.TemporaryDirectory() as root:
            site = Path(root, "site-packages")
            dist = Path(root, "dist-packages")
            for lib in (
                site / "nvidia/cu13/lib/libcudart.so.13",
                site / "nvidia/cu13/lib/libcurand.so.10",
                site / "nvidia/cu13/lib/libcublasLt.so.13",
                site / "nvidia/nccl/lib/libnccl.so.2",
                dist / "cutensor/lib/libcutensor.so.2",
            ):
                lib.parent.mkdir(parents=True, exist_ok=True)
                lib.symlink_to(_ctypes.__file__)
            # The system candidates must not share a loaded wheel's inode.
            for name in ("libcupti.so.13", "libcurand.so.10"):
                shutil.copyfile(_ctypes.__file__, Path(root, name))
            # A script directory is not a package installation directory.
            unrelated = Path(root, "nvidia/cu13/lib")
            unrelated.mkdir(parents=True)
            (unrelated / "libcupti.so.13").symlink_to("missing")
            (site / "arvon").symlink_to(Path(arvon.__file__).parent)
            result = isolated(
                """
                import json, sys
                # Isolate the fixture from any wheels in the actual interpreter.
                sys.path[:] = [*sys.argv[1:], *(p for p in sys.path if not
                    p.rstrip("/").endswith(("/site-packages", "/dist-packages")))]
                import arvon as z
                assert (z.Tensor([1]) + 1).tolist() == [2]
                info = z.cuda_libraries("curand", "nccl", "cutensor", "cupti")
                try:
                    z.configure_cuda_libraries(policy="system")
                except RuntimeError:
                    print(json.dumps(info))
                """,
                root,
                site,
                dist,
                env={**os.environ, "LD_LIBRARY_PATH": root},
            )
        for name in ("curand", "nccl", "cutensor"):
            self.assertEqual(result[name]["source"], "directory", result[name])
        self.assertEqual(result["cupti"]["source"], "system")

    @unittest.skipUnless(sys.platform == "linux", "requires Linux dynamic loading")
    def test_automatic_paths_can_be_overridden_before_first_use(self):
        with tempfile.TemporaryDirectory() as root:
            site = Path(root, "site-packages")
            lib = site / "nvidia/cuda_runtime/lib/libcudart.so.13"
            lib.parent.mkdir(parents=True)
            lib.symlink_to("missing")
            script = """
                import json, sys
                sys.path.insert(0, sys.argv[1])
                import arvon as z
                z.cuda_libraries("driver")
                if sys.argv[2] == "system":
                    z.configure_cuda_libraries(policy="system")
                z.cuda_available()
                print(json.dumps(z.cuda_libraries("runtime")["runtime"]))
            """
            automatic = isolated(script, site, "automatic")
            explicit = isolated(script, site, "system")
        self.assertIn(str(lib), automatic["error"])
        self.assertIn(explicit["source"], ("system", None))
        self.assertNotIn(str(lib), explicit["error"] or "")

    @unittest.skipUnless(sys.platform == "linux", "requires Linux dynamic loading")
    def test_toolkit_sonames_and_npp_wheel(self):
        import _ctypes

        # Loadable stand-ins keep these tests independent of the installed SDK.
        script = """
            import json, sys, arvon as z
            root, selection = sys.argv[1:]
            major = int(selection) if selection else None
            z.configure_cuda_libraries(policy="wheel_only", nvidia_root=root, major=major)
            # Probe NPP first, before the runtime has been explicitly requested.
            info = z.cuda_libraries("npps")
            info.update(z.cuda_libraries("runtime", "cublas", "cublaslt", "cufft", "cupti"))
            print(json.dumps(info))
        """
        with tempfile.TemporaryDirectory() as root:
            def provide(component, soname):
                path = Path(root, component, "lib", soname)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.symlink_to(_ctypes.__file__)

            provide("cuda_runtime", "libcudart.so.12")
            for major in (12, 13):
                for component, name in (("npp", "npps"), ("cublas", "cublas"),
                                        ("cublas", "cublasLt"), ("nvjitlink", "nvJitLink")):
                    provide(component, f"lib{name}.so.{major}")
                provide("cufft", f"libcufft.so.{major - 1}")
            provide("cu13", "libcupti.so.13")
            automatic = isolated(script, root, "")
            provide("cu13", "libcudart.so.13")
            self.assertEqual(automatic, isolated(script, root, "12"))
            current = isolated(script, root, "13")
        for info, major in ((automatic, 12), (current, 13)):
            for name in ("runtime", "cublas", "cublaslt", "npps", "cufft"):
                self.assertTrue(info[name]["available"], info[name])
                version = major - 1 if name == "cufft" else major
                self.assertTrue(info[name]["soname"].endswith(f".so.{version}"))
        self.assertFalse(automatic["cupti"]["available"])
        self.assertEqual(automatic["cupti"]["soname"], "libcupti.so.12")
        self.assertTrue(current["cupti"]["available"])

    @unittest.skipUnless(sys.platform == "linux", "requires Linux dynamic loading")
    def test_major_only_keeps_discovered_paths(self):
        import _ctypes

        with tempfile.TemporaryDirectory() as root:
            site = Path(root, "site-packages")
            for major, part in ((12, "cuda_runtime"), (13, "cu13")):
                lib = site / "nvidia" / part / "lib" / f"libcudart.so.{major}"
                lib.parent.mkdir(parents=True)
                lib.symlink_to(_ctypes.__file__)
            result = isolated(
                """
                import json, sys
                sys.path.insert(0, sys.argv[1])
                import arvon as z
                z.configure_cuda_libraries(major=12)
                print(json.dumps(z.cuda_libraries("runtime")["runtime"]))
                """,
                site,
            )
        self.assertEqual(result["soname"], "libcudart.so.12")
        self.assertEqual(result["source"], "directory")

    def test_selective_diagnostics(self):
        info = arvon.cuda_libraries("nvrtc", "curand", "nvrtc")
        self.assertEqual(set(info), {"nvrtc", "curand"})
        for entry in info.values():
            self.assertEqual(entry["bindings"], entry["error"] is None)
            self.assertEqual(entry["available"], entry["source"] is not None)
        self.assertEqual(info, arvon.cuda_libraries("curand", "nvrtc"))
        with self.assertRaises(ValueError):
            arvon.cuda_libraries("nonexistent")
        with self.assertRaises(TypeError):
            arvon.cuda_libraries(1)

    @unittest.skipUnless(sys.platform == "linux", "requires Linux dynamic loading")
    def test_driver_and_bad_arguments_leave_policy_open(self):
        with tempfile.TemporaryDirectory() as root:
            info = isolated(
                """
                import sys, json, arvon as z
                for options in (dict(major=11), dict(policy="bad"), dict(directories=["relative"]),
                                dict(policy="wheel_only"), dict(nvidia_root="bad")):
                    try:
                        z.configure_cuda_libraries(**options)
                    except ValueError:
                        continue
                    raise AssertionError(options)
                try:
                    z.cuda_libraries("runtime", "invalid")
                except ValueError:
                    pass
                z.cuda_libraries("driver")
                z.configure_cuda_libraries(policy="wheel_only", nvidia_root=sys.argv[1])
                info = z.cuda_libraries()
                assert not z.cuda_available()
                assert (z.Tensor([2]) + 3).tolist() == [5]
                try:
                    z.configure_cuda_libraries(policy="system")
                except RuntimeError:
                    print(json.dumps(info))
                """,
                root,
            )
        self.assertEqual(len(info), 17)
        self.assertIn("npps", info)
        for name, entry in info.items():
            if name != "driver":
                self.assertFalse(entry["available"])
                self.assertIn("configured directories", entry["error"])

    @unittest.skipUnless(sys.platform == "linux", "requires Linux dynamic loading")
    def test_missing_symbols_are_distinct_from_missing_files(self):
        # A real shared object with no CUDA exports exercises the partial ABI.
        with tempfile.TemporaryDirectory() as root:
            import _ctypes

            Path(root, "libcurand.so.10").symlink_to(_ctypes.__file__)
            Path(root, "libcufft.so.12").symlink_to(_ctypes.__file__)
            result = isolated(
                """
                import json, sys, arvon as z
                z.configure_cuda_libraries(policy="wheel_only", directories=[sys.argv[1]])
                first = z.cuda_libraries("curand", "nccl", "cufft")
                assert first == z.cuda_libraries("curand", "nccl", "cufft")
                print(json.dumps(first))
                """,
                root,
            )
        self.assertTrue(result["curand"]["available"])
        self.assertFalse(result["curand"]["bindings"])
        self.assertIn("MissingSymbol (curandGetVersion)", result["curand"]["error"])
        self.assertFalse(result["nccl"]["available"])
        self.assertIn("requires nvjitlink", result["cufft"]["error"])

    @unittest.skipUnless(sys.platform == "linux", "requires Linux dynamic loading")
    def test_path_conflicts_and_broken_wheels(self):
        import _ctypes

        with tempfile.TemporaryDirectory() as root:
            wheel = Path(root, "wheel")
            wheel.mkdir()
            Path(root, "libcurand.so.10").symlink_to(_ctypes.__file__)
            Path(wheel, "libcurand.so.10").symlink_to("missing")
            Path(wheel, "libcufft.so.12").symlink_to(_ctypes.__file__)
            Path(wheel, "libnvJitLink.so.13").symlink_to("missing")
            entry = isolated(
                """
                import ctypes, json, sys, arvon as z
                resident = ctypes.CDLL("libcurand.so.10")
                z.configure_cuda_libraries(policy="wheel_only", directories=[sys.argv[1]])
                print(json.dumps(z.cuda_libraries("curand")["curand"]))
                """,
                wheel,
                env={
                    **os.environ,
                    "LD_LIBRARY_PATH": os.pathsep.join(
                        filter(None, (root, os.environ.get("LD_LIBRARY_PATH")))
                    ),
                },
            )
            self.assertIn("already loaded", entry["error"])
            info = isolated(
                """
                import json, sys, arvon as z
                z.configure_cuda_libraries(major=13, directories=sys.argv[1:])
                print(json.dumps(z.cuda_libraries("curand", "cufft")))
                """,
                wheel,
                root,
            )
            self.assertFalse(info["curand"]["available"])
            self.assertIn(str(wheel), info["curand"]["error"])
            self.assertIn("requires nvjitlink", info["cufft"]["error"])
            self.assertIn("libnvJitLink.so.13", info["cufft"]["error"])

    @unittest.skipUnless(sys.platform == "linux", "requires Linux dynamic loading")
    def test_prefer_wheel_allows_system_fallback(self):
        with tempfile.TemporaryDirectory() as root:
            data = isolated(
                """
                import sys, json, arvon as z
                z.configure_cuda_libraries(directories=[sys.argv[1]])
                print(json.dumps(z.cuda_libraries("cufft", "curand")))
                """,
                root,
            )
        for entry in data.values():
            self.assertIn(entry["source"], ("system", "resident", None))
