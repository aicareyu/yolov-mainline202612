"""Trainers that run in a process of their own. Every backend module offers the same names."""

from training.backends import dfine, rtdetr, yolo

BACKENDS = {module.TRAINER: module for module in (dfine, yolo, rtdetr)}


def get(trainer_id):
    return BACKENDS[trainer_id]


def find(architecture):
    """The backend of a model size, or None."""
    return next((module for module in BACKENDS.values() if architecture in module.SIZES), None)


def label(architecture):
    module = find(architecture)
    return f"{module.FAMILIES[module.family(architecture)]} {module.SIZES[architecture]}" if module else architecture
