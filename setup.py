import sys
from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext

opt = ["/O2"] if sys.platform == "win32" else ["-O3"]

setup(
    name="card_env",
    ext_modules=[
        Pybind11Extension(
            "card_env",
            ["bindings.cpp"],
            depends=["game_state.hpp"],
            cxx_std=17,
            extra_compile_args=opt,
        )
    ],
    cmdclass={"build_ext": build_ext},
)