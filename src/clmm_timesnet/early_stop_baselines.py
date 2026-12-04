"""Select the best healthy-reference checkpoint using existing baseline trainers."""

import random

import numpy as np

from .baseline_validation import validation_callback
from .data.hellbridge import Normalizer
from .matched_baselines_kaggle import BaselineBlock, NATIVE, fit_tranad, native_scores
from .models.backbone import fit_timesnet, seed_everything
from .targeted_checkpoints import Scorer, fit_scorer
from .timesnet_native_1024 import Detector


class StopForValidation(Exception):
    """Exit an existing training loop at a completed epoch."""


class BestEpoch:
    def __init__(self, patience):
        self.patience = patience
        self.epochs_run = self.best_epoch = 0
        self.best_loss = float("inf")
        self.state = None

    def update(self, epoch, loss, model):
        if not np.isfinite(loss):
            raise ValueError(f"Nonfinite validation loss at epoch {epoch}")
        self.epochs_run = epoch
        if loss < self.best_loss:
            self.best_loss = float(loss)
            self.best_epoch = epoch
            self.state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        return epoch - self.best_epoch >= self.patience

    def finish(self, model, log, args, group, name, stage, max_epochs):
        if self.state is None:
            raise RuntimeError(f"No healthy-validation checkpoint for {args.dataset}/{group}/{name}/{stage}")
        model.load_state_dict(self.state)
        model.eval()
        log.append(dict(dataset=args.dataset, group=group, seed=args.seed, model=name, stage=stage,
                        max_epochs=max_epochs, epochs_run=self.epochs_run, best_epoch=self.best_epoch,
                        best_val_loss=self.best_loss, stopped_early=self.epochs_run < max_epochs))
        print(f"  BEST {args.dataset}/{group} {name} {stage} "
              f"epoch={self.best_epoch} val_loss={self.best_loss:.8f} ran={self.epochs_run}/{max_epochs}",
              flush=True)


class EarlyStopBaselineBlock(BaselineBlock):
    def __init__(self, fit, ref, seed, args, device, group, source, *, patience, checkpoint_log):
        name, = args.active_models
        if name == "pca_spe" or patience is None:
            super().__init__(fit, ref, seed, args, device, group, source)
            return

        self.columns = args.active_models
        self.scaler = Normalizer.fit(fit)
        self.models = {}
        xfit, xref = self.scaler.transform(fit), self.scaler.transform(ref)
        train_batch = getattr(args, "train_batch_size", args.batch_size)
        effective = 1 if name == "scatterad" else min(train_batch, len(xfit))
        print(f"  BATCH {args.dataset}/{group} {name} train={effective} reference={len(xref)} windows",
              flush=True)
        validate = validation_callback(args.epoch_losses, args.dataset, group, args.seed, name,
                                       xref, args.batch_size, device, source)
        best = BestEpoch(patience)
        model = graph = None

        def callback(epoch, loss, network, edges=None, transform=None):
            nonlocal model, graph
            model, graph = network, edges
            python_state, numpy_state = random.getstate(), np.random.get_state()
            try:
                validate(epoch, loss, network, edges=edges, transform=transform)
            finally:
                random.setstate(python_state)
                np.random.set_state(numpy_state)
            if best.update(epoch, args.epoch_losses[-1]["val_loss"], model):
                raise StopForValidation

        seed_everything(seed)
        try:
            if name == NATIVE:
                fit_timesnet(xfit, args.epochs, train_batch, device, epoch_callback=callback)
            elif name == "tranad":
                fit_tranad(source, xfit, args.epochs, train_batch, device, epoch_callback=callback)
            else:
                fit_scorer(source, name, xfit, args.epochs, train_batch, device,
                           epoch_callback=callback, score_batch_size=args.batch_size)
        except StopForValidation:
            pass
        best.finish(model, checkpoint_log, args, group, name, "backbone", args.epochs)

        if name == NATIVE:
            self.detector = Detector(fit, ref, seed, args, device, model=model)
            return

        scaler = None
        if name == "tranad":
            normalizer = source.FitMinMax(xfit)
            scaler = (normalizer.low, normalizer.high)
        batch = 1 if name == "tranad" else args.batch_size
        scorer = Scorer(source, name, model, batch, device, scaler, graph)
        if name == "scatterad":
            sample = xfit[:min(3, len(xfit))]
            np.testing.assert_allclose(scorer(sample), source.score_scatterad((model, graph), sample, device),
                                       rtol=5e-5, atol=5e-6)
        scores = native_scores(scorer, xref)
        center = np.median(scores)
        scale = max(1.4826 * np.median(np.abs(scores - center)), .25 * scores.std(), 1e-4)
        self.models[name] = (scorer, center, scale)
