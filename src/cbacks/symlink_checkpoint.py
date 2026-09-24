from pathlib import Path
from typing import Any

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint


class SymlinkBestCheckpoint(ModelCheckpoint):
    def __init__(self, best_filename: str, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.best_filename = best_filename

    def _save_checkpoint(self, trainer: pl.Trainer, filepath: str) -> None:
        super()._save_checkpoint(trainer, filepath)
        if self.best_model_path:
            assert isinstance(self.dirpath, str), "ensure __init_ckpt_dir has been called"
            symlink_path = Path(self.dirpath) / self.best_filename
            # Remove old symlink if exists
            try:
                if symlink_path.is_symlink() or symlink_path.exists():
                    symlink_path.unlink()
                # Create new symlink
                symlink_path.symlink_to(Path(self.best_model_path).name)
            except (FileExistsError, FileNotFoundError):
                # A concurrent writer likely created the link; treat as success.
                pass
