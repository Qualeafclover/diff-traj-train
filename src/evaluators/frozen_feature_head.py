import logging
from pathlib import Path

import numpy as np
import timm
import torch
import torchvision
from torch.utils.data import DataLoader, Subset

import trans
from trajs import TrajectoryGroup
from utils.get_root import get_project_root

logger = logging.getLogger(__name__)


class FrozenFeatureHead:
    """Score head parameters on validation data through a frozen backbone.

    The backbone is frozen, so its features on the validation split are computed
    once and cached; each head is then a cheap forward pass over the features.
    Loss matches training: BCE for one output (PosNeg), cross-entropy for N outputs (NWay).
    """

    def __init__(self, cache_path: str, num_threads: int = 8, batch_size: int = 128, num_workers: int = 4):
        self.cache_path = Path(cache_path)
        if not self.cache_path.is_absolute():
            self.cache_path = get_project_root() / self.cache_path
        self.num_threads = num_threads
        self.batch_size = batch_size
        self.num_workers = num_workers

    def setup(self, group: TrajectoryGroup, run_root: Path):
        config = group.configs[0]
        dataset = config["dataset"]
        self.source_name = dataset.get("n_way_name") or dataset.get("pos_neg_name")
        self.model_name = group.model_params["model_name"]
        self.reformat_tts = float(dataset["params"]["reformat_tts"])
        if self.source_name != "CIFAR100":
            raise NotImplementedError(f"FrozenFeatureHead only supports CIFAR100 sources, got {self.source_name}")

        if self.cache_path.exists():
            cache = torch.load(self.cache_path, map_location="cpu")
            logger.info(f"Loaded validation features from {self.cache_path}")
        else:
            cache = self._build_cache(group, run_root)
        if cache["model_name"] != self.model_name:
            raise ValueError(f"Cached features are from {cache['model_name']}, but runs use {self.model_name}")
        # Caches written before this field existed used the default 0.2 split.
        if not np.isclose(cache.get("reformat_tts", 0.2), self.reformat_tts):
            raise ValueError(f"Cached features use reformat_tts {cache.get('reformat_tts', 0.2)}, runs use {self.reformat_tts}")

        features = cache["features"].double()
        targets = cache["targets"].numpy()
        self.activation = getattr(torch.nn, group.model_params.get("head_activation", "ReLU"))()
        self.run_classes = group.classes
        self.class_data = {}
        for classes in set(self.run_classes):
            # Both datasets label classes by their position in the config list: classes[k] -> k.
            mask = np.isin(targets, classes)
            position = {source_class: k for k, source_class in enumerate(classes)}
            self.class_data[classes] = (features[mask], torch.tensor([position[int(t)] for t in targets[mask]]))
        self.layout = group.layout

    def _build_cache(self, group: TrajectoryGroup, run_root: Path) -> dict:
        logger.info(f"Building validation feature cache at {self.cache_path}")
        # Backbone weights from any run's checkpoint, leaving out the head.
        checkpoint_path = next((run_root / group.names[0] / "checkpoints").glob("*.ckpt"))
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["state_dict"]
        state = {
            key.removeprefix("model."): value
            for key, value in state.items()
            if key.startswith("model.") and not key.startswith("model.head")
        }
        backbone = timm.create_model(self.model_name, pretrained=False, num_classes=0)
        backbone.load_state_dict(state)
        backbone.eval()

        # Same transforms and validation split as dsets/cifar100.py.
        transform = torchvision.transforms.Compose(
            [
                getattr(trans, cfg["type"])(cfg["name"], **cfg["params"])
                for cfg in group.configs[0]["dataset"]["transforms"]["validation"]
            ]
        )
        source = torchvision.datasets.CIFAR100(
            root=get_project_root() / "data/CIFAR100", train=True, download=False, transform=transform
        )
        valid_len = int(self.reformat_tts * len(source))
        val_indices = np.random.default_rng(0).permutation(len(source))[:valid_len].tolist()

        torch.set_num_threads(self.num_threads)
        loader = DataLoader(Subset(source, val_indices), batch_size=self.batch_size, num_workers=self.num_workers)
        features, targets = [], []
        with torch.inference_mode():
            for images, labels in loader:
                features.append(backbone(images))
                targets.append(labels)
        cache = {
            "features": torch.cat(features),
            "targets": torch.cat(targets),
            "model_name": self.model_name,
            "reformat_tts": self.reformat_tts,
            "checkpoint": str(checkpoint_path),
        }
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cache, self.cache_path)
        return cache

    def logits(self, heads: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """Run flattened heads [n, parameters] on features [samples, in]: logits [n, samples, outputs]."""
        prefixes = self.layout.layer_prefixes
        x = features.expand(len(heads), -1, -1)
        for i, prefix in enumerate(prefixes):
            weight = self.layout.unflatten(heads, f"{prefix}.weight")
            bias = self.layout.unflatten(heads, f"{prefix}.bias")
            x = torch.einsum("nsi,noi->nso", x, weight) + bias[:, None]
            if i < len(prefixes) - 1:
                x = self.activation(x)
        return x

    def evaluate(self, heads: np.ndarray) -> dict[str, np.ndarray]:
        """Validation loss and accuracy of heads [runs, parameters], each on its own run's classes."""
        if len(heads) != len(self.run_classes):
            raise ValueError(f"Expected one head per run ({len(self.run_classes)}), got {len(heads)}")
        head_tensor = torch.from_numpy(np.asarray(heads, dtype=np.float64))
        losses = np.empty(len(heads))
        accuracies = np.empty(len(heads))
        run_classes = np.array([str(classes) for classes in self.run_classes])
        for classes, (features, labels) in self.class_data.items():
            mask = run_classes == str(classes)
            logits = self.logits(head_tensor[torch.from_numpy(mask)], features)
            labels = labels.expand(logits.shape[0], -1)
            if logits.shape[-1] == 1:
                logits = logits[..., 0]
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels.double(), reduction="none")
                correct = (logits > 0) == (labels == 1)
            else:
                # cross_entropy wants classes in dim 1: [n, outputs, samples].
                loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
                correct = logits.argmax(dim=-1) == labels
            losses[mask] = loss.mean(dim=1).numpy()
            accuracies[mask] = correct.double().mean(dim=1).numpy()
        return {"loss": losses, "accuracy": accuracies}
