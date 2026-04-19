from setuptools import setup, find_packages

setup(
    name="grand-wavefunction-nn",
    version="1.0.0",
    description=(
        "Grand Wavefunction Neural Network: unified HNN + MBP architecture "
        "for many-body quantum wavefunction prediction"
    ),
    author="Youssef El Gharably",
    python_requires=">=3.9",
    packages=find_packages(exclude=["notebooks", "scripts", "data", "figures", "docs"]),
    install_requires=[
        "torch>=2.0",
        "numpy>=1.24",
        "scipy>=1.10",
        "matplotlib>=3.7",
        "tqdm>=4.65",
        "pandas>=2.0",
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Topic :: Scientific/Engineering :: Physics",
        "Intended Audience :: Science/Research",
    ],
)
