"""Build of the OpenMP kernel (edrl_md/openmp_counting.pyx) into a module that Python imports.

Run in the project folder, once and after every change of the .pyx file:
    python setup.py build_ext --inplace

Cython turns the .pyx into C (edrl_md/openmp_counting.c), the C compiler builds it with OpenMP,
and --inplace puts the module (.so) next to the .pyx file. The .c and .so files are not in git.

Before the first build on a Mac: brew install libomp (Apple's compiler has OpenMP disabled).
On Linux (e.g. a cluster) gcc supports OpenMP out of the box.
"""

import subprocess
import sys

from Cython.Build import cythonize
from setuptools import Extension, setup

# OpenMP flags: different on macOS and on Linux
if sys.platform == "darwin":
    libomp = subprocess.run(["brew", "--prefix", "libomp"], capture_output=True, text=True).stdout.strip()
    compile_args = ["-Xpreprocessor", "-fopenmp", "-I" + libomp + "/include"]
    link_args = ["-L" + libomp + "/lib", "-lomp"]
else:
    compile_args = ["-fopenmp"]
    link_args = ["-fopenmp"]

extension = Extension(
    "edrl_md.openmp_counting",
    ["edrl_md/openmp_counting.pyx"],
    extra_compile_args=compile_args + ["-O3"],
    extra_link_args=link_args,
)

setup(ext_modules=cythonize([extension]))
