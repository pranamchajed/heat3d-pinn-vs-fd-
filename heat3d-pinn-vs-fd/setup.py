from setuptools import setup, find_packages

setup(
    name="transient-heat-conduction-3d",
    version="1.0.0",
    description="Comparative Benchmark of FTCS, Douglas-Gunn ADI, and PINN for 3D Transient Heat Conduction",
    author="Antigravity Team",
    packages=find_packages(include=["solver_3d*", "pinn*", "benchmarks*"]),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.20.0",
        "scipy>=1.7.0",
        "matplotlib>=3.4.0",
        "pyyaml>=5.4.0",
        "torch>=1.10.0",
    ],
    extras_require={
        "dev": ["pytest>=7.0.0"],
        "pydoe": ["pyDOE2>=1.3.0"],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Topic :: Scientific/Engineering :: Mathematics",
        "Topic :: Scientific/Engineering :: Physics",
    ],
)
