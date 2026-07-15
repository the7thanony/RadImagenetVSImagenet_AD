"""Modular transfer-learning pipeline for RadImageNet vs ImageNet experiments."""

from .registry import build_all_suites, build_adni3_suite, build_oasis_suite, build_root_suite
from .runner import main, run_experiment, run_suite
