import logging

import timm
import torch

logger = logging.getLogger(__name__)


def timm_autoclasses(dataset_info, *args, seed: int | None = None, fork_rng_devices=None, **kwargs):
    kwargs["num_classes"] = dataset_info["num_classes"]
    if seed is None:
        model = timm.create_model(**kwargs)
    else:
        with torch.random.fork_rng(devices=fork_rng_devices):
            torch.manual_seed(seed)
            model = timm.create_model(**kwargs)
    return model
