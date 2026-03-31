from setuptools import setup, find_packages

setup(
    name="romanian-mwe-detection",
    version="1.0.0",
    author="Andrei-Marius Avram, Verginica Barbu Mititelu, Dumitru-Clementin Cercel",
    description=(
        "Romanian Multiword Expression Detection Using Multilingual "
        "Adversarial Training and Lateral Inhibition"
    ),
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    url="https://arxiv.org/abs/2304.11350",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=1.10.0",
        "transformers>=4.20.0",
        "numpy>=1.21.0",
        "pandas>=1.3.0",
        "scikit-learn>=1.0.0",
        "pyyaml>=5.4.0",
        "tqdm>=4.62.0",
        "seqeval>=1.2.2",
    ],
    extras_require={
        "dev": [
            "matplotlib>=3.5.0",
            "seaborn>=0.11.0",
            "tensorboard>=2.8.0",
            "jupyter>=1.0.0",
            "pytest>=7.0.0",
        ]
    },
    entry_points={
        "console_scripts": [
            "mwe-detect=src.main:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Text Processing :: Linguistic",
    ],
)
