"""Checkpoints inside an epoch (--checkpoint_minutes): resuming continues exactly where it stopped."""

import copy

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from src.bop_dataset import ObjectBalancedSampler
from src.engine import TrainingConfig, train_epoch
from tests.test_dense_engine import batch
from tests.test_no_regression_head import NoHeadDense, boom

OBJ_IDX = np.repeat(np.arange(3), [40, 25, 60])


def make_sampler(rank=0, world_size=1):
    return ObjectBalancedSampler(OBJ_IDX, 72, seed=5, rank=rank, world_size=world_size)


@pytest.mark.parametrize("rank,world_size", [(0, 1), (0, 2), (1, 2)])
def test_sampler_skip_yields_the_rest_of_the_same_epoch(rank, world_size):
    sampler = make_sampler(rank, world_size)
    sampler.set_epoch(3)
    whole, length = list(sampler), len(sampler)
    sampler.set_epoch(3, skip=8)
    assert list(sampler) == whole[8:]
    assert len(sampler) == length == len(whole)  # schedules count the whole epoch
    sampler.set_epoch(4)  # the next epoch is complete again
    assert len(list(sampler)) == length


class Rows(Dataset):
    """Every row is a fixed random crop, so a run depends only on the sample order."""

    def __len__(self):
        return len(OBJ_IDX)

    def __getitem__(self, i):
        sample = batch()
        g = torch.Generator().manual_seed(int(i))
        return {
            k: torch.rand(v.shape[1:], generator=g) if k == "images" else v[0]
            for k, v in sample.items()
            if torch.is_tensor(v)
        }


def run(model, optimizer, lrs, start_batch=0, loss_sums=None, after_batch=None):
    """One epoch of train_epoch as train.py calls it, from start_batch on."""
    sampler = make_sampler()
    sampler.set_epoch(0, skip=start_batch * 4)
    loader = DataLoader(Rows(), batch_size=4, sampler=sampler, drop_last=True)
    config = TrainingConfig(
        rotation_format="matrix", merge_outputs=True, dense=True, mask_loss_weight=1.0,
        xyz_loss_weight=2.0, regression_head=False, muon_lrs=lrs, adam_lrs=lrs,
        muon_param_groups=[0], adam_param_groups=[], use_per_iteration_scheduling=True,
        global_iteration_start=0,
    )
    return train_epoch(
        model, loader, optimizer, boom, boom, torch.device("cpu"), 0, None, config,
        start_batch=start_batch, loss_sums=loss_sums, after_batch=after_batch,
    )


def test_resume_inside_an_epoch_is_exact():
    torch.manual_seed(0)
    model = NoHeadDense()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    lrs = [0.1 / (1 + i) for i in range(18)]  # changes every step: a wrong iteration shows up
    saved, calls = {}, []

    def after_batch(done, get_loss_sums):
        calls.append(done)
        if done == 7:
            saved.update(
                model=copy.deepcopy(model.state_dict()),
                optimizer=copy.deepcopy(optimizer.state_dict()),
                sums=get_loss_sums(),
            )

    whole = run(model, optimizer, lrs, after_batch=after_batch)
    assert calls == list(range(1, 19))

    resumed = NoHeadDense()
    optimizer2 = torch.optim.SGD(resumed.parameters(), lr=0.1, momentum=0.9)
    resumed.load_state_dict(saved["model"])
    optimizer2.load_state_dict(saved["optimizer"])
    calls.clear()
    losses = run(
        resumed, optimizer2, lrs, 7, saved["sums"], lambda done, _: calls.append(done)
    )
    assert calls == list(range(8, 19))  # only the remaining batches
    for k, v in model.state_dict().items():
        assert torch.equal(v, resumed.state_dict()[k]), k
    assert losses == pytest.approx(whole, rel=1e-6)  # the epoch's mean loss covers all batches
