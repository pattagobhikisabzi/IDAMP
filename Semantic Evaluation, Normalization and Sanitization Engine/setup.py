from setuptools import setup, find_packages

setup(
    name="sense-engine",
    version="0.1.0",
    description="Semantic Evaluation, Normalization and Sanitization Engine for AutoML",
    author="AutoML Project Team",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
    ],
    extras_require={
        "mlx": [
            "mlx>=0.10.0",
            "mlx-embeddings",
        ]
    },
    entry_points={
        "console_scripts": [
            "sense-consistency=run_consistency:main",
        ],
    },
)
