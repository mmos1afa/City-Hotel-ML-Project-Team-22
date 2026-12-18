"""Clustering package initialization and shared Windows runtime settings."""

import os

# Set worker cap once for the whole package so joblib/scikit-learn stays quiet on Windows.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
