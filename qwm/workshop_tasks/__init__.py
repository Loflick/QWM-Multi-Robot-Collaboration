"""The tasks of the workshop world. Each module, except base, holds one task in the attribute TASK.

A new task is a new file. There is no registry, so no shared line changes.
"""

from __future__ import annotations

import importlib
import pkgutil

from qwm.workshop_tasks.base import Task


def task_names() -> list[str]:
    """Return the names of the task modules, sorted."""
    return sorted(m.name for m in pkgutil.iter_modules(__path__) if m.name != "base" and not m.name.startswith("_"))


def load_task(name: str) -> Task:
    """Return the task object of the module qwm.workshop_tasks.<name>."""
    names = task_names()
    if name not in names:
        raise ValueError(f"task must be one of {names}, got {name!r}.")
    task = getattr(importlib.import_module(f"qwm.workshop_tasks.{name}"), "TASK", None)
    if not isinstance(task, Task) or task.name != name:
        raise ValueError(
            f"The module qwm.workshop_tasks.{name} has no attribute TASK of type Task with the name {name!r}. "
            "Define TASK in that module."
        )
    return task
