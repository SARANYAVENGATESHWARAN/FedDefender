import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

from core.framework import FedDefender  # noqa: E402

SMALL = {"dataset": {"synthetic_n_total": 10000}, "partition": {"n_per_client": 600},
         "federated": {"total_rounds": 4}, "experiment": {"seed": 7}}


def make_fd(train=True, rounds=4, **overrides):
    from core.settings import deep_merge
    fd = FedDefender(overrides=deep_merge(SMALL, overrides)).setup()
    if train:
        fd.train(rounds)
    return fd
