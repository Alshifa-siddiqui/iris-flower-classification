"""Tests for the Iris classification pipeline.

Uses a non-interactive matplotlib backend so figures are written to files
instead of opening blocking GUI windows.
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")  # headless: no GUI windows

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import iris_model  # noqa: E402


def test_dataset_present():
    assert os.path.exists(iris_model.DATA_PATH), "data/iris.csv is missing"


def test_model_accuracy_is_high():
    accuracy = iris_model.main(show=False)
    # README claims ~95-97%; assert a conservative lower bound.
    assert accuracy >= 0.90, f"accuracy regressed to {accuracy:.3f}"


def test_figures_written():
    iris_model.main(show=False)
    assert os.path.exists(os.path.join(iris_model.OUTPUT_DIR, "pairplot.png"))
    assert os.path.exists(os.path.join(iris_model.OUTPUT_DIR, "confusion_matrix.png"))
