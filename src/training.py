#!/bin/python
"""
    SILVER-COMPUTING-MACHINE converts Nerual nets into human readable code
    or maths
    Copyright (C) 2024-2026 Ethan Riley

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.


    pytorch module - trains models
"""

import random
import importlib
import math
import torch

# torch for tensor LU
from torch.utils.data import DataLoader
import torch.linalg as t_linalg
from torch.utils.data import random_split, default_collate
from torch.utils.data import WeightedRandomSampler
from torchvision.transforms import v2
from torch.profiler import profile, record_function, ProfilerActivity

import scipy.linalg as linalg

import jax.scipy.linalg as j_linalg
import jax.numpy as jnp

import numpy as np

import src.cech_algorithm as ca
from src.meterns import HDRMaskTransform

# something sane here
# 512 / DL_WORKERS just over 24 GB of VRAM
BATCH_SIZE = 64
DL_WORKERS = 4

torch.compiler.set_stance("force_eager")


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# import class e.g. loss or opt and return it
def get_class(module, classname):
    return getattr(importlib.import_module(module), classname)


def epoch(model, spline, runcfg, train, test, save_vid=False,
          batch_size=BATCH_SIZE):

    epochs = runcfg['epochs']
    profiler = runcfg['profiler']

    # init writer loss and opt
    loss_fn = get_class("torch.nn", runcfg["loss"])()
    opt = get_class("torch.optim", runcfg["opti"])(model.parameters())
    best_vloss = 1_000_000.
    mask = HDRMaskTransform(save_vid=save_vid)
    fast_evaluator = v2.Compose([spline, mask])

    def train_one_epoch(epoch_num):
        running_loss = 0.
        last_loss = 0.

        # Here, we use enumerate(train) instead of
        # iter(train) so that we can track the batch
        # index and do some intra-epoch reporting
        for i, data in enumerate(train):
            # Every data instance is an input + label pair
            if len(data) < 2:
                continue

            inputs, labels = data
            inputs = inputs.to(ca.TORCH_DEVICE, non_blocking=True)
            labels = labels.to(ca.TORCH_DEVICE, non_blocking=True)
            inputs = fast_evaluator(inputs)

            # Zero your gradients for every batch!
            opt.zero_grad()

            # Make predictions for this batch
            outputs = model(inputs)

            # Compute the loss and its gradients
            loss = loss_fn(outputs, labels)
            loss.backward()

            # Adjust learning weights
            opt.step()

            # Gather data and report
            running_loss += loss.item()
            if i % BATCH_SIZE == (BATCH_SIZE - 1):
                last_loss = running_loss / BATCH_SIZE  # loss per batch
                print('  batch {} loss: {}'.format(i + 1, last_loss))
                running_loss = 0.

        return last_loss

    # utility function for running the profiler
    def run_profiler(epoch_number,
                     profile_memory=False, device=ca.TORCH_DEVICE):
        activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]

        with profile(activities=activities, record_shapes=False,
                     profile_memory=profile_memory) as prof:
            with record_function("training"):
                ret = train_one_epoch(epoch_number)

        if profile_memory is False:
            print(prof.key_averages().table(sort_by="cuda_time_total",
                                            row_limit=10))
        else:
            print(prof.key_averages().table(sort_by="self_cpu_memory_usage",
                                            row_limit=10))

        return ret

    for epoch_number, epoch in enumerate(range(epochs)):
        print('EPOCH {}:'.format(epoch_number))

        # Make sure gradient tracking is on, and do a pass over the data
        model.train(True)
        avg_loss = None
        if profiler:
            avg_loss = run_profiler(epoch_number,
                                    profile_memory=runcfg["profile_memory"])
        else:
            avg_loss = train_one_epoch(epoch_number)

        running_vloss = 0.0
        # Set the model to evaluation mode, disabling dropout and
        # using population statistics for batch normalization.
        model.eval()

        # Disable gradient computation and reduce memory consumption.
        with torch.no_grad():
            for i, vdata in enumerate(test):
                vinputs, vlabels = vdata
                vinputs = vinputs.to(ca.TORCH_DEVICE, non_blocking=True)
                vlabels = vlabels.to(ca.TORCH_DEVICE, non_blocking=True)
                voutputs = model(vinputs)
                vloss = loss_fn(voutputs, vlabels)
                running_vloss += vloss

        avg_vloss = running_vloss / (epoch_number + 1)
        print('LOSS train {} valid {}'.format(avg_loss, avg_vloss))

        # Track best performance
        if avg_vloss < best_vloss:
            best_vloss = avg_vloss

        if ca.TORCH_DEVICE == "cuda":
            torch.cuda.empty_cache()

    return model


# refuse to reload samples as it will re randomize the output
class ClassLabelWrapper(object):
    def __init__(self):
        with open("imagenet1000_clsidx_to_labels.json") as classes:
            import json
            self.targets = json.load(classes)
            # reverse dict for ease of use
            self.targets = {v: i for i, v in self.targets.items()}

    def __call__(self, ysub):
        if ysub is not list:
            ysub = [ysub]

        y = []
        if type(ysub[0]) is not str:
            y = ysub
        else:
            y = np.array([self.targets[v] for v in
                          self.targets.keys() if v in ysub])

        one_hot = np.zeros(len(self.targets) + 1)
        if np.size(y) != 0:
            one_hot[int(y[0])] = 1.0

        hot_y = torch.from_numpy(one_hot)

        return hot_y


class ImagenetLabelWrapper(ClassLabelWrapper):
    def __init__(self):
        super()
        from oct2py import octave
        octave.addpath("./datasets/manual/ILSVRC/devkit/data")
        self.meta = octave.load("meta_det.mat")['synsets']
        # get name from metadata
        self.meta_keys = {k: kva[2] for k, kva in enumerate(self.meta)}
        # reverse dictionaries for future use
        self.meta_keys = {v: i for i, v in self.meta_keys.items()}
        self.targets_r = {v: i for i, v in self.targets.items()}

    def get_metadata(self, ysub):
        return np.array([self.meta[k]
                         for k in self.meta_keys.keys() if k in ysub])

    def __call__(self, ysub):
        hot_y = super.__call__(self, ysub)
        meta_y = None
        if type(ysub[0]) is str:
            meta_y = self.get_metadata(ysub)
        else:
            # back call
            if np.size(ysub) != 0:
                meta_y = self.get_metadata(self.targets_r[ysub[0]])

        return hot_y, meta_y


def collate_fn(batch):
    return default_collate(batch)


# PYTORCH CODE ONLY
def interpolate_model_train(model, train, bspline, config, edits,
                            save_vid=False, batch_size=BATCH_SIZE,
                            dl_workers=DL_WORKERS):

    all_labels = config['no_optimize']

    # setup for training loop
    # random split for training
    [train_s, test_s] = random_split(train, [0.7, 0.3], generator=ca.GENERATOR)

    # collate fn None raises errors so we use default collate to force
    # collation
    if all_labels:
        train_s = DataLoader(train_s,
                             pin_memory=True,  # persistent_workers=True,
                             batch_size=batch_size, num_workers=dl_workers,
                             worker_init_fn=seed_worker, collate_fn=collate_fn)

        test_s = DataLoader(test_s, pin_memory=True,
                            batch_size=batch_size, num_workers=dl_workers,
                            worker_init_fn=seed_worker, collate_fn=collate_fn)
    else:
        ft_len = len(train_s[0][1])
        use_labels = sum([np.eye(ft_len)[e["features"]]
                          for e in edits["redist_edits"]])
        WeightedRandomSampler(use_labels, batch_size, replacement=False,
                              generator=ca.GENERATOR)
        train_s = DataLoader(train_s,
                             pin_memory=True,
                             batch_size=batch_size, num_workers=dl_workers,
                             worker_init_fn=seed_worker, collate_fn=collate_fn)

        test_s = DataLoader(test_s, pin_memory=True,
                            batch_size=batch_size, num_workers=dl_workers,
                            worker_init_fn=seed_worker, collate_fn=collate_fn)

    # training loop
    epoch(model, bspline, config, train_s, test_s, save_vid=False,
          batch_size=batch_size)

    return model


@torch.compile
def product(xs):
    if xs == []:
        return xs
    y = xs[0]
    for x in xs[1:]:
        y *= x
    return y


# assumes roll_shape is square
def roll_matrix(roll_shape, device=ca.TORCH_DEVICE):
    # gives upper triangular remove diag in lower
    grid = [(roll_shape[0] - i) * np.eye(*roll_shape, k=i, dtype=np.int32)
            for i in range(roll_shape[0])]

    # output symmetric grid
    return torch.Tensor(sum(grid).T + sum(grid[1:])).to(device)


@torch.compile()
def pointmatrix(uniq_knots, x, partial_spline, device=ca.TORCH_DEVICE):
    buckets = torch.bucketize(x.contiguous(),
                              uniq_knots,
                              right=True)
    coeffs_in_bins = partial_spline.reshape(len(uniq_knots), -1)

    n_buckets = len(uniq_knots)

    sq_shape = int(math.sqrt(product(coeffs_in_bins.shape[1:])))
    kernels = coeffs_in_bins.reshape((n_buckets,
                                      sq_shape, sq_shape))

    # roll kernels
    ker_roll = roll_matrix(kernels.shape[1:], device=device)
    ker_mask = torch.stack([torch.where(ker_roll == i, 1., 0.)
                            for i in range(sq_shape)]).to(torch.int32)

    divsor = x.shape[2] // sq_shape
    batch = buckets[0].shape[0]
    ker_shape = kernels[0][ker_mask[0]].shape
    root = int(math.sqrt(ker_shape[0]))
    # using torch repeat to tile
    # cumsum here otherwise mem goes too big
    out = torch.zeros_like(x).to(torch.float32)

    for nm in range(n_buckets - 1):
        mask = torch.where(buckets == nm, 1., 0.).squeeze()
        k_ma = sum([kernels[nm][ker_mask[n]] for n in range(sq_shape)])
        k_ma = k_ma.tile(batch, divsor, divsor)
        k_ma = k_ma.reshape(root, batch, root,
                            *k_ma.shape[1:]).squeeze()

        out += torch.sum(k_ma * mask * x, [0, 1])

    return out


# returns a mask for coefficients to alter
# this has to be on GPU
@torch.compile()
def find_coeff_knot_lookup(uniq_knots, x, partial_spline,
                           device=ca.TORCH_DEVICE):
    buckets = torch.bucketize(x.contiguous(),
                              uniq_knots,
                              right=True).squeeze()
    # here is the changing line
    coeffs_in_bins = partial_spline.reshape(len(uniq_knots), -1)

    n_buckets = len(uniq_knots)

    sq_shape = int(math.sqrt(product(coeffs_in_bins.shape[1:])))
    kernels = coeffs_in_bins.reshape((n_buckets,
                                      sq_shape, sq_shape))

    # roll kernels
    ker_roll = roll_matrix(kernels.shape[1:], device=device)
    ker_mask = torch.stack([torch.where(ker_roll == i, 1., 0.)
                            for i in range(sq_shape)]).to(torch.int32)

    # using torch repeat to tile
    # cumsum here otherwise mem goes too big
    out = torch.zeros_like(partial_spline).to(torch.float32)
    out = torch.ravel(out)
    out_len = product(out.shape)

    divsor = x.shape[2] // sq_shape
    batch = buckets[0].shape[0]
    ker_shape = kernels[0][ker_mask[0]].shape
    root = int(math.sqrt(ker_shape[0]))
    # pre compute tiling index
    idx_ma = torch.arange(product(ker_shape)).reshape(*ker_shape) + 1
    # arange is on cpu
    idx_ma = idx_ma.to(device)
    idx_ma = idx_ma.tile(batch, divsor, divsor)
    idx_ma = idx_ma.reshape(root, batch, root,
                            *idx_ma.shape[1:]).squeeze()

    for nm in range(n_buckets - 1):
        mask = torch.where(buckets == nm, 1., 0.).squeeze()
        k_ma = sum([kernels[nm][ker_mask[n]] for n in range(sq_shape)])
        tiler = k_ma.tile(batch, divsor, divsor)
        tiler = tiler.reshape(root, batch, root, *tiler.shape[1:]
                              ).squeeze()
        sup_out = tiler * mask

        for n in range(product(k_ma.shape)):
            sup_wh = torch.where(idx_ma == n+1, 1., 0.) * sup_out
            out[n % out_len] += torch.sum(sup_wh[sup_wh != 0], 0)

    out = out.reshape(*partial_spline.shape)
    out = out >= 1.
    return out


# have spline evaluation drop in
class FastSplineEvaluator(torch.nn.Module):
    # convert lot to torch tensor
    def __init__(self, spline, out_shape, device=ca.TORCH_DEVICE):
        tck = spline.tck
        self.device = device
        self.spline = spline
        self.tck = [torch.Tensor(x).to(device) for x in tck]
        self.knots = self.tck[0]
        self.coeffs = self.tck[1]
        self.uniq_knots = self.knots.unique()
        self.degree = self.tck[2]
        self.target_size = torch.Tensor(out_shape)
        self.bcoeffs = torch.tensor(linalg.pascal(len(self.degree),
                                    kind="upper").T[-1]).to(
                                    device)
        super().__init__()

    @torch.compile()
    def forward(self, xs):
        outs = []
        for x in xs:
            ts = torch.stack([x.pow(n) for n in range(0, len(self.degree))])
            tms = torch.stack([(1-x).pow(n) for n in range(0,
                                                           len(self.degree))])
            # torch transposing batched tensors is deprecated which causes this
            # pita
            Pt = ts * tms
            Pt = torch.permute(Pt, [i for i in range(Pt.ndim - 1, -1, -1)])
            Pt = Pt * self.bcoeffs
            Pt = torch.permute(Pt, [i for i in range(Pt.ndim - 1, -1, -1)])
            outs.append(pointmatrix(self.uniq_knots, x, self.coeffs,
                                    device=self.device) * Pt)

        return torch.stack(outs)


def make_spline(sols):
    # get shapes
    interpol_shape = sols[-1].shape
    # sensible names
    ins = jnp.array(sols[0])
    # out = jnp.array(sols[1])
    from scipy.interpolate import make_splprep
    # out is already a diagonalized matrix of 1s
    # so therefore the standard basis becomes 0
    _, _, std_basis = j_linalg.svd(ins)
    # solve for the new std_basis
    new_basis = j_linalg.inv(std_basis)
    # create LU Decomposition towards new_basis
    jaxt = ca.jax_to_tensor(jnp.outer(new_basis, ins)).detach().clone()

    lu_decomp = t_linalg.lu_factor_ex(jaxt)
    # interpolate
    lu_decomp = [decomp.detach().clone().numpy() for decomp in lu_decomp]
    # spline shaping err
    [spline, u] = make_splprep(lu_decomp[0].T, k=sum(interpol_shape) + 1)

    # don't use ins here as is jax array, please use numpy
    return {'scipy': spline,
            'cpu': FastSplineEvaluator(spline, interpol_shape, device='cpu'),
            'gpu': FastSplineEvaluator(spline, interpol_shape)}
