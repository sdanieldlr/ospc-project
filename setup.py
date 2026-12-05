"""Build the Cython kernel in place:

    python setup.py build_ext --inplace
"""

from Cython.Build import cythonize
from setuptools import Extension, setup

# turning src/sim_cython.pyx into C (src/sim_cython.c)


extensions = [
    Extension(
        "src.sim_cython",
        ["src/sim_cython.pyx"],
        # No -ffast-math and no FMA contraction: results must match the Python
        # reference bit for bit.
        extra_compile_args=["-O3", "-ffp-contract=off"],
    )
]

# running the build
setup(
    name="ospc-call-centre",
    ext_modules=cythonize(extensions, compiler_directives={"language_level": "3"}),
    # converting pyx into C
)
