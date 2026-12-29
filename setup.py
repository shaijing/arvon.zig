import os
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class ZigBuildExt(build_ext):
    def build_extension(self, ext):
        output_dir = Path(self.get_ext_fullpath(ext.name)).resolve().parent
        subprocess.run(
            [
                "zig", "build", "extension",
                "--prefix", str(output_dir),
                f"-Dpython={sys.executable}",
                "-Doptimize=ReleaseFast",
                f"-Dmimalloc={os.getenv('ZIGO_MIMALLOC', 'true')}",
                f"-Dstorage-cache={os.getenv('ZIGO_STORAGE_CACHE', 'true')}",
            ],
            check=True,
        )


setup(
    ext_modules=[Extension("zigo._native", sources=[])],
    cmdclass={"build_ext": ZigBuildExt},
)
