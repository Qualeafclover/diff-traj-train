import torch
from transformers import AutoModelForSequenceClassification


def sequence_classification_autoclasses(dataset_info, *args, seed=None, fork_rng_devices=None, **kwargs):
    kwargs["num_labels"] = dataset_info["num_classes"]
    with torch.random.fork_rng(devices=fork_rng_devices):
        torch.manual_seed(seed)
        model = AutoModelForSequenceClassification.from_pretrained(**kwargs)
    return model
