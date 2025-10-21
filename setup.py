"""Setup file for the agentic_control package"""

from setuptools import setup, find_packages

setup(
    name="agentic_control",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "scipy",
        "control",
        "langchain",
        "langchain-groq",
        "pydantic",
        "matplotlib",
    ],
    python_requires=">=3.8",
)