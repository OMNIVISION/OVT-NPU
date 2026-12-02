"""Datasets and scoring for multi-label MobileNetV2."""
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from quartz.modelkit import BaseMetrics

from .openimages_multilabel import OpenImagesMultiLabel, map


class OpenImagesRopt(OpenImagesMultiLabel):
    """
    The label caches of prepare_openimages_multilabel.py as (image, label) pairs, the shape
    BaseInference and BaseTraining iterate. The label is a dict of the multi-hot
    target, its verified-label mask and the background-image flag.

    Set max_per_class to bound a large cache to a handful of images: it keeps up to
    max_per_class verified-positive images per object class (a seeded per-class draw,
    the multi-label analogue of ImageNetSubset11's per-class cap), so every object
    class stays represented and mAP / mean_AUROC remain defined while the validation
    passes of the ROPT flow stay fast.
    """

    def __init__(self, image_dir, cache_path, transform=None, fast_decode=True,
                 max_per_class=None, seed=0):
        super().__init__(image_dir, cache_path, transform, fast_decode)
        if max_per_class is not None:
            self._bound(max_per_class, seed)

    def _bound(self, max_per_class, seed):
        """Keep up to max_per_class verified-positive images per object class."""
        target, mask = self.target, self.mask
        rng = random.Random(seed)
        chosen = set()
        for c in range(self.num_object_classes):
            pos = torch.where((target[:, c] == 1) & (mask[:, c] >= 1))[0].tolist()
            if pos:
                chosen.update(rng.sample(pos, min(max_per_class, len(pos))))
        keep = sorted(chosen)
        if not keep:
            return
        sel = torch.as_tensor(keep)
        self.ids = [self.ids[i] for i in keep]
        self.target = self.target[sel]
        self.mask = self.mask[sel]
        self.is_background = self.is_background[sel]

    def __getitem__(self, i):
        image, target, mask = super().__getitem__(i)
        return image, {"target": target, "mask": mask, "is_background": self.is_background[i]}

class ImageListDataset(Dataset):
    """Unlabelled images, as (image, 0) pairs."""

    def __init__(self, files, transform) -> None:
        self.files = [str(f) for f in files]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i):
        with Image.open(self.files[i]) as image:
            image = image.convert("RGB")
        return self.transform(image), 0

class MultiLabelMetrics(BaseMetrics):
    """
    update() takes the model output as it is, class probabilities (the model ends in a
    sigmoid), so the same object serves the inference stages and the QAT loop, which
    hands over its outputs before any postprocessing.
    """

    def __init__(self, classes, num_object_classes, thresholds=None, verbose=False) -> None:
        super().__init__(verbose=verbose)
        self.classes = list(classes)
        self.num_object_classes = num_object_classes
        self.thresholds = thresholds
        self.reset()

    def reset(self) -> None:
        self._probs, self._target, self._mask, self._is_background = [], [], [], []
        self._result = None

    def update(self, output, target, **kwargs) -> None:
        self._probs.append(output.detach().float().reshape(output.shape[0], -1).cpu())
        self._target.append(target["target"].cpu())
        self._is_background.append(target["is_background"].cpu())
        self._result = None

    def compute(self) -> dict:
        if self._result is not None or not self._probs:
            return self._result or {}

        from sklearn.metrics import roc_auc_score

        probs, target = (torch.cat(t) for t in (self._probs, self._target))
        is_background = torch.cat(self._is_background).bool()
        k = self.num_object_classes

        _, aps = map(probs, target)
        aucs = []
        for c in range(len(self.classes)):
            y, s = target[:, c].numpy(), probs[:, c].numpy()
            p = y.mean() if len(y) else float("nan")
            both = 0 < y.sum() < len(y)
            aucs.append(roc_auc_score(y, s) if both else float("nan"))

        result = {
            "mAP": float(np.nanmean(aps[:k])),
            "mean_AUROC": float(np.nanmean(aucs[:k])),
        }
        # if is_background.any():
        #     result["bg_fpr@0.5"], _ = background_fpr(probs, [0.5] * probs.shape[1], is_background, k)
        #     if self.thresholds is not None:
        #         result["bg_fpr@tuned"], _ = background_fpr(probs, self.thresholds, is_background, k)
        for name, ap, auc in zip(self.classes, aps, aucs):
            result[f"AP/{name}"] = float(ap)
            result[f"AUROC/{name}"] = float(auc)
        self._result = result
        return result

    def report(self) -> None:
        result = self.compute()
        if not result:
            print("No samples were scored")
            return
        print(f'{"class":<12}{"AP":>8}{"AUROC":>8}')
        for name in self.classes:
            print(f"{name:<12}"
                  + "".join(f"{self.format_value(result[f'{m}/{name}']):>8}"
                            for m in ("AP", "AUROC")))
        for name in ("mAP", "mean_AUROC"):
            if name in result:
                print(f"{name}: {self.format_value(result[name])}")

