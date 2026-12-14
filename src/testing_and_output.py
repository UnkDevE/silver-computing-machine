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
"""
import numpy as np
import matplotlib.pyplot as plt

import torch
from torchvision.models import get_model
from torchvision.transforms import v2
from torch.utils.data import DataLoader
from scipy import stats

import src.cech_algorithm as ca
import src.model_extractor as me
import src.training as tr

import os
import json


def get_activations(model):
    hooks = {}
    for name, _ in model.named_modules():
        attr = getattr(model, name, None)
        if attr is not None:
            hooks[name] = attr

    return hooks


def reset_model_weights(layer):
    if hasattr(layer, 'reset_parameters'):
        layer.reset_parameters()
    else:
        if hasattr(layer, 'children'):
            for child in layer.children():
                reset_model_weights(child)


def ttost_ind(x, y, delta):
    xystat = (stats.ttest_ind(x, y - delta, alternative='greater', axis=None),
              stats.ttest_ind(x, y + delta, alternative='less', axis=None))

    lh = stats.combine_pvalues(xystat[0])
    rh = stats.combine_pvalues(xystat[1])

    return [lh, rh]


# rolls a 1D array
def shifts(x, start):
    y = np.zeros([x.shape[0], *x.shape])
    for i in range(-start, x.shape[0] - start):
        y[i] = np.roll(x, i)
    return np.array(y)


def test_pval(control, predict, pvalue, equiv_bound):
    if np.any(stats.kstest(control, predict).pvalue > pvalue):
        test = stats.mannwhitneyu(control, predict, axis=None)
    else:
        test = ttost_ind(control, predict, equiv_bound)

    return test


def test_spline(bspline, dataset, samples, pval=0.005, equiv_bound=0.05,
                check_spline=False):

    fast_evaluator = bspline['cpu']
    slow_evaluator = None
    if check_spline:
        slow_evaluator = bspline['scipy']

    # cheat to get class_to_idx as there is no standard of getting labels
    f_img, labels = dataset[0]
    no_classes = len(labels)

    class_outs = []
    tests = []
    zero_weight = np.zeros_like(labels)

    from torch.utils.data import WeightedRandomSampler, RandomSampler
    if check_spline:
        sampler = RandomSampler(dataset,
                                num_samples=samples,
                                generator=ca.GENERATOR)
        loader = DataLoader(dataset, batch_size=samples,
                            sampler=sampler)
        for img, k in loader:
            fast = fast_evaluator(img)
            slow = slow_evaluator(img.numpy())
            tests.append(test_pval(slow, fast, pval, equiv_bound))

        if tests != []:
            pval = stats.combine_pvalues(tests)
            with open("spline_acc.json", "a+") as spf:
                json.dump(pval, spf, cls=numpyencoder)

    fast_evaluator = bspline['gpu']
    for i in range(no_classes):
        class_weight = zero_weight
        class_weight[i] = 1.
        sampler = WeightedRandomSampler(class_weight,
                                        samples,
                                        generator=ca.GENERATOR,
                                        replacement=False
                                        )
        loader = DataLoader(dataset, batch_size=samples,
                            sampler=sampler)

        outs = []
        for img, k in loader:
            img_gpu = img.to(ca.TORCH_DEVICE, non_blocking=True)
            fast = fast_evaluator(img_gpu)
            outs.append(fast.cpu())

        outs = torch.stack(outs).squeeze()
        class_outs.append((i, outs))

    return tests, class_outs


def draw_spline(name, bspline, dataset, class_outs):
    f_img, labels = dataset[0]
    no_classes = len(torch.unique(labels))

    ctrl_x = bspline['scipy'].c[:, 0]
    ctrl_y = bspline['scipy'].c[:, 1]

    plt.plot(ctrl_x, ctrl_y,
             'k--', label='Control Points', marker='o', markerfacecolor='red')
    # linear space per pixel
    linspace = np.linspace(0, 1, num=ca.product(f_img.shape)
                           ).reshape(f_img.shape)
    # find permutations of linspace
    lp_space = shifts(linspace, start=0)

    shapes = bspline['scipy'](lp_space)
    plot_shape = bspline['scipy'](
            np.linspace(0, 1, num=ca.product(
                f_img.shape[1:])).reshape(*f_img.shape[1:]))
    plt.plot(plot_shape[0], plot_shape[1], 'b', linewidth=2.0,
             label='B-spline curve')

    plt.savefig("space_"+name)
    # clear figures and axes
    plt.cla()
    plt.clf()

    cl_avg = []
    for cl, outs in class_outs:
        # move batch to iter access
        for batch in outs:
            # move batch from to first position instead of piecewise
            avg = []
            batch = np.moveaxis(batch, 1, 0)
            for outpiecewise, shape in zip(batch, shapes):
                for out in outpiecewise:
                    distance = []
                    for sp in shape:
                        # norm comes out 1d
                        distance.append((np.linalg.norm(out - sp),
                                         cl // no_classes))
                    avg.append(np.average(distance, axis=0))
        cl_avg.append(np.average(avg))

    plt.violinplot(cl_avg)

    plt.savefig(name)
    # clear figures and axes
    plt.cla()
    plt.clf()


def product(xs):
    out = 1
    for x in xs:
        out *= x
    return out


def bspline_new_coeffs(bspline, feature, redist, class_out,
                       in_shape, n_samples=1):

    ds = class_out[feature][1]
    gen = np.random.default_rng(seed=int(torch.initial_seed()))
    samples = gen.choice(ds, size=n_samples)
    to_avg = []
    # this is too slow
    for x in samples:
        x = torch.Tensor(x).to(ca.TORCH_DEVICE)
        to_avg.append(tr.find_coeff_knot_lookup(bspline['gpu'].uniq_knots, x,
                                                bspline['gpu'].coeffs).cpu(
                                                    ).numpy())

    avg_mask = torch.Tensor(np.ceil(np.average(np.stack(to_avg), axis=0)))
    mask = avg_mask.to(ca.TORCH_DEVICE, dtype=torch.bool)

    bspline['gpu'].coeffs[mask] *= redist
    return bspline


def model_create_equation(model, dataset, config, edits):
    runcfg = config["run_params"]
    root = runcfg["dataset_root"]
    in_shape = runcfg["res"]
    test_rounds = runcfg["training_rounds"]
    spline_samples = runcfg["spline_test_samples"]
    edit_samples = runcfg["edit_spline_samples"]

    PVALUE = config["consts"]["pvalue"]
    EQUIVALENCE_BOUND = config["consts"]["equiv_bound"]
    BATCH_SIZE = config["consts"]["batch_size"]

    # check optional args
    # create prerequisites
    base_transform = [v2.ToImage(),
                      v2.ToDtype(torch.float32,
                                 scale=True),
                      v2.Resize([in_shape, in_shape]),
                      v2.RGB()]

    dataset_train = dataset(root, transform=v2.Compose(base_transform),
                            target_transform=tr.ClassLabelWrapper())
    tests = []
    if model is not None:
        # works for IMAGENET MODEL ONLY

        # calculate fft + shape
        layers = []

        # if no activation assume linear
        activations = get_activations(model)

        # extract correct input size
        shapes = [[in_shape, in_shape]]

        # main wb extraction loop
        from itertools import batched
        for [[weights, biases], act] in zip(batched(model.parameters(), 2),
                                            activations):

            shapes.append([weights.size(), biases.size()])
            # make a copy of weights and biases to work off of
            layers.append([np.copy(weights.cpu().detach().numpy()),
                           np.copy(biases.cpu().detach().numpy()),
                           act, shapes[-1]])

        [sheaf, sols, outward, sort_avg] = ca.graph_model(
            model,
            shapes,
            layers)

        # set a label for equiv testing to ignore if edits go through
        label_eqvtest_ignore = []
        redist = []

        bspline = tr.make_spline(sols[-1])
        ds_name = config["ds_name"][-1]
        ds_edits = [e for e in edits["redist_edits"]
                    if ds_name == e["dataset"]]

        if ds_edits != []:
            check_spl = edits["scipy_to_gpu_spline_acc"]
            vidout_yn = edits["vid_output_of_pre_mertens"]

            _, class_outs = test_spline(bspline, dataset_train, spline_samples,
                                        pval=PVALUE,
                                        equiv_bound=EQUIVALENCE_BOUND,
                                        check_spline=check_spl)

            print("FEATURES NO: {}".format(len(class_outs)))
            for featdict in ds_edits:
                ft_label = featdict["feature"]
                one_redist = featdict["redist"]
                print("REDISTRIBUTING FEATURE {} WITH MUL {} ON {}".format(
                    ft_label, one_redist, ds_name))

                bspline = bspline_new_coeffs(bspline, ft_label, one_redist,
                                             class_outs, [in_shape, in_shape],
                                             n_samples=edit_samples)

                label_eqvtest_ignore.append(ft_label)
                redist.append(one_redist)
        else:
            bspline = tr.make_spline(sols[-1])

        for i in range(test_rounds):
            # should we wipe the model every i in TRAIN_SIZE or le
            # plot_test(control, test, shapes[-1],
            #           "{name}-out-epoch-{i}.png".format(name="".join(names),
            #                                            i=i))

            from copy import deepcopy
            # MUST use deepcopy here otherwise model is used twice
            test_model = deepcopy(model)

            # using sols[0] shape as a template for input
            # this would be input, output shape of neural
            # nets e.g. 784,10 for mnist

            # find variance in solved systems
            # keep bspline in scope to allow for editing
            test_model = tr.interpolate_model_train(test_model,
                                                    dataset_train,
                                                    i, bspline['gpu'],
                                                    runcfg, save_vid=vidout_yn)

            # and testing
            # onehots labels
            test_loader = DataLoader(dataset_train, generator=ca.GENERATOR,
                                     batch_size=BATCH_SIZE)

            # safety code so no training happens
            model.eval()
            test_model.eval()

            print("TESTING...")
            ctrls, t_tests, cvst = [[], [], []]
            ectrls, et_tests, ecvst = [[], [], []]
            for data, actual in test_loader:
                data = data.float().to(ca.TORCH_DEVICE, non_blocking=True)

                # find mean over batch
                actual = actual.float().cpu().numpy()
                ctrl = model(data).cpu().detach().numpy()
                test = test_model(data).cpu().detach().numpy()

                ctrl_t, test_t, tvsctrl = [None, None, None]
                if np.any(stats.kstest(test, ctrl).pvalue > PVALUE):
                    ctrl_t = stats.mannwhitneyu(ctrl, actual, axis=None)
                    test_t = stats.mannwhitneyu(test, actual, axis=None)
                    tvsctrl = stats.mannwhitneyu(test, ctrl, axis=None)
                else:
                    ctrl_t = ttost_ind(ctrl, actual, EQUIVALENCE_BOUND)
                    test_t = ttost_ind(test, actual, EQUIVALENCE_BOUND)
                    tvsctrl = ttost_ind(test, ctrl, EQUIVALENCE_BOUND)

                if any([np.argmax(actual) != label for label in
                        label_eqvtest_ignore]):
                    ctrls.append(ctrl_t)
                    t_tests.append(test_t)
                    cvst.append(tvsctrl)
                else:
                    ectrls.append(ctrl_t)
                    et_tests.append(test_t)
                    ecvst.append(tvsctrl)

            ctrl_t = stats.combine_pvalues(ctrls)
            test_t = stats.combine_pvalues(t_tests)
            tvsctrl = stats.combine_pvalues(cvst)

            print("EVAL VS ACT EQUIV:")
            print('{}'.format(ctrl_t))
            print("TEST VS ACT EQUIV:")
            print('{}'.format(test_t))
            print("TEST VS CTRL DIFF EQUIV:")
            print('{}'.format(tvsctrl))

            test_dict = {
                        'eval_pval': '{}'.format(ctrl_t[1]),
                        'test_pval': '{}'.format(test_t[1]),
                        'testvsctrl_pvalue': '{}'.format(tvsctrl[1]),
                        'randomseed': int(torch.initial_seed())
                }

            if label_eqvtest_ignore != []:
                ectrl_t = stats.combine_pvalues(ectrls)
                etest_t = stats.combine_pvalues(et_tests)
                etvsctrl = stats.combine_pvalues(ecvst)

                print("EDIT EVAL VS ACT EQUIV:")
                print('{}'.format(ectrl_t))
                print("EDIT TEST VS ACT EQUIV")
                print('{}'.format(etest_t))
                print("EDIT TEST VS CTRL DIFF EQUIV")
                print('{}'.format(etvsctrl))

                test_dict['edit_act_vs_equiv'] = ectrl_t
                test_dict['edit_test_vs_act'] = etest_t
                test_dict['edit_test_vs_ctrl'] = etvsctrl
                test_dict['redist_amounts'] = [
                        {"feature": a, "redist": b} for (a, b)
                        in zip(label_eqvtest_ignore, redist)
                        ]

            tests.append(test_dict)
            # clean up
            model.to('cpu')
            del model
            import gc
            gc.collect()
            torch.cuda.empty_cache()

        return tests


class numpyencoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return super(numpyencoder, self).default(obj)


def model_test_batch(configs, edits, list_ds=False):
    runcfgs = configs["run_params"]
    download = runcfgs["download_models"]
    res = runcfgs["res"]
    root = runcfgs["dataset_root"]
    datasets = me.download_data(root, res, download=download,
                                ds_names=edits["test_datasets"])
    tests = []
    if list_ds:
        for ds_name, _ in datasets:
            print("DATASET {} in {}".format(ds_name, root))
        exit()

    with open("test_output.json", "a+") as f:
        json.dump({'ran_with_parameters': configs, "ran_with_edits": edits},
                  f, indent=4)
        configs["ds_name"] = []
        try:
            for i, [ds_name, ds] in enumerate(datasets):
                print("USING {} DATASET, LEN {}".format(ds_name,
                                                        len(ds(root))))
                model = get_model(runcfgs["model"],
                                  weights=runcfgs["weights"])
                model.to(ca.TORCH_DEVICE)
                model.eval()
                test = None
                configs["ds_name"].append(ds_name)
                out = model_create_equation(model, ds, configs, edits)
                test = {
                    'dataset': ds_name,
                    'ds_len': len(ds(root)),
                    'test_output': out}
                reset_model_weights(model)

                import shutil
                from pathlib import Path
                # remove runs directory that contains caches of models
                # as it affects model weight performance and changes
                # control
                # file is in src so go up one to dir and remove runs
                cache_path = Path(__file__).parent.resolve() / "runs"

                if os.path.exists(cache_path):
                    shutil.rmtree(cache_path)

                configs["ds_name"].pop()
                tests.append(test)
                # just in case
                model = None

                if tests != []:
                    json.dump(tests, f, indent=4, cls=numpyencoder)
                    tests.pop()
        finally:
            if tests != []:
                json.dump(tests, f, indent=4, cls=numpyencoder)
                tests.pop()


""" # deprecated
def imagenet_test_batch(root, res, rounds, names, seed=0):
    from torchvision import datasets
    from pathlib import Path
    tests = []
    print("USING IMAGENET")

    imagenet_train_ds = datasets.ImageNet(Path(root) + "manual", split='train')

    model = get_model(names[0], weights=names[1])
    model.to(ca.TORCH_DEVICE)
    model.eval()

    out = model_create_equation(model, names, imagenet_train_ds, res, rounds)

    test = {
        'dataset': "IMAGENET2012",
        'ds_len': len(imagenet_train_ds),
        'test_output': out
    }
    tests.append(test)
    with open("imagenet_test_output.json", "a+") as f:
        dct = {'ran_with_parameters': names}
        if tests != []:
            json.dump([dct, tests], f, indent=4, cls=numpyencoder)
        else:
            json.dump(dct, f, indent=4, cls=numpyencoder)
"""
