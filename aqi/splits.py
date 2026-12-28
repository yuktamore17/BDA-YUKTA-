"""Chronological splits, purged so no target crosses a boundary."""
import pandas as pd

from .config import BLOCK_DAYS, TEST_END, TEST_START, TRAIN_END


def split_masks(origin, h):
    """Return boolean masks: train / gate / calib / test.

    Jan-Jun 2019 is cut into 14-day blocks that alternate between fitting the gate
    (and early stopping) and calibrating the intervals. A row is kept only when its
    origin and its target fall inside the same block.
    """
    target = origin + pd.Timedelta(hours=h)
    block = (origin - TRAIN_END) // pd.Timedelta(days=BLOCK_DAYS)
    same = block == (target - TRAIN_END) // pd.Timedelta(days=BLOCK_DAYS)
    mid = (origin >= TRAIN_END) & (target < TEST_START) & same
    return {
        "train": (target < TRAIN_END).to_numpy(),
        "gate": (mid & (block % 2 == 0)).to_numpy(),
        "calib": (mid & (block % 2 == 1)).to_numpy(),
        "test": ((origin >= TEST_START) & (target <= TEST_END)).to_numpy(),
    }
