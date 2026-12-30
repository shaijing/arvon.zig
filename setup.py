import os
import subprocess
import sys
import sysconfig
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

# Keep editable installs and direct build_ext calls optimized for the host.
GLIBC = "2.35"
triple = sysconfig.get_config_var("MULTIARCH") or ""
wheel_options = {}
target_args = []
if "bdist_wheel" in sys.argv and triple.endswith("-linux-gnu"):
    arch = triple.removesuffix("-linux-gnu")
    wheel_options["plat_name"] = f"manylinux_{GLIBC.replace('.', '_')}_{arch}"
    target_args = [f"-Dtarget={triple}.{GLIBC}", "-Dcpu=baseline"]


class ZigBuildExt(build_ext):
    def build_extension(self, ext):
        output_dir = Path(self.get_ext_fullpath(ext.name)).resolve().parent
        subprocess.run(
            [
                "zig", "build", "extension",
                "--prefix", str(output_dir),
                *target_args,
                f"-Dpython={sys.executable}",
                "-Doptimize=ReleaseFast",
                f"-Dmimalloc={os.getenv('ARVON_MIMALLOC', 'true')}",
                f"-Dstorage-cache={os.getenv('ARVON_STORAGE_CACHE', 'true')}",
            ],
            check=True,
        )


setup(
    options={"bdist_wheel": wheel_options},
    ext_modules=[Extension("arvon._native", sources=[])],
    cmdclass={"build_ext": ZigBuildExt},
)
