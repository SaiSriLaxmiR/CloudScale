from setuptools import find_packages, setup

setup(
    name="cloudscale-ml",
    version="0.1.0",
    description="ML-driven cloud capacity planning and autoscaling simulation",
    author="Sai Sri Laxmi Ryakam",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.10",
)
