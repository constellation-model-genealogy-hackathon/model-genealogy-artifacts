"""Argument types shared by the pipeline commands."""

import argparse

SELECTIVE_CHECKPOINT_SCOPES = (
    "xielu",
    "mlp",
    "mlp-up",
    "attention",
    "attention+mlp-up",
)
HYBRID_CHECKPOINT_SCOPE = "layer+attention"
CHECKPOINT_SCOPES = ("layer", HYBRID_CHECKPOINT_SCOPE, *SELECTIVE_CHECKPOINT_SCOPES)


def positive(value):
    integer = int(value)
    if integer < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return integer


def checkpoint_interval(value):
    integer = int(value)
    if integer in (-1, 0):
        raise argparse.ArgumentTypeError("expected a positive interval or at most -2")
    return integer
