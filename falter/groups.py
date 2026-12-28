"""Does the frozen hybrid still win on other images and another kind of model?

Nothing is refitted: every setting, including the link between confidence and accuracy, comes from
the CIFAR-10 development models. Each group is judged by the rule in final.py. The hybrid is said to
generalise only if it wins every group. Fixed before any of these models were trained.
"""
from . import final

# Epochs were set on practice models, one per group, to reach at least 80% clean accuracy.
GROUPS = {"a": {"dataset": "svhn", "arch": "resnet", "epochs": 15, "seed": 400},
          "b": {"dataset": "cifar10", "arch": "cct", "epochs": 45, "seed": 500},
          "c": {"dataset": "svhn", "arch": "cct", "epochs": 30, "seed": 600}}
# New models for the final test in middle.py, with the same training settings as before.
MIDDLE = {"d": {"dataset": "cifar10", "arch": "resnet", "epochs": 15, "seed": 700},
          "e": {"dataset": "cifar10", "arch": "cct", "epochs": 45, "seed": 800}}
ALL = GROUPS | MIDDLE


def roster(group):
    seed = ALL[group]["seed"]
    return ([(f"{group}_planted_{i}", seed + i, final.new_plants(seed + i)) for i in range(final.PLANTED)]
            + [(f"{group}_clean_{i}", seed + 50 + i, []) for i in range(final.CLEAN)])


def options(group):
    return {k: ALL[group][k] for k in ("dataset", "arch")} if group else {}
