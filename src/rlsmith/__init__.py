"""rlsmith: RL fine-tuning for small open models on your own task.

    import rlsmith as rs
    task = rs.Task(name=..., data=..., prompt=..., reward=rs.rewards.json_fields())

Then `rlsmith check task.py`, `rlsmith train task.py`, `rlsmith report runs/x`.
"""

__version__ = "0.1.0.dev0"

from rlsmith import rewards  # noqa: E402
from rlsmith.task import Item, Task, load_task  # noqa: E402

__all__ = ["Item", "Task", "__version__", "load_task", "rewards"]
