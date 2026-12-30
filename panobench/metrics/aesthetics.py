"""HPSv3++ Horizon8 preference scores."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml
from hpsv3 import inference

from .weights import snapshot, verify


class Aesthetics:
    def __init__(self, device):
        self.work = TemporaryDirectory()
        folder = Path(self.work.name)
        self.image_path = folder / "view.png"
        source = Path(inference.__file__).parent / "config/train_stage2.yaml"
        verify(source, "fc4d2112ead992b7e5dc0592af92b435bc3f63dda17197783358a2f67dd4fdd7")
        config = yaml.safe_load(source.read_text())
        config.update(model_name_or_path=str(snapshot("hps_base")), output_dir=str(folder))
        path = folder / "inference.yaml"
        path.write_text(yaml.safe_dump(config))
        torch.manual_seed(20261015)
        np.random.seed(20261015)
        torch.set_num_threads(8)
        self.model = inference.HPSv3RewardInferencer(
            config_path=str(path),
            checkpoint_path=str(snapshot("hps") / "hpsv3++.pth"),
            device=device,
        )

    @torch.inference_mode()
    def __call__(self, view):
        view.save(self.image_path)
        values = self.model.reward(prompts=[""], image_paths=[str(self.image_path)], iter_step=0.0)
        if values.shape != (1, 2) or not torch.isfinite(values).all():
            raise ValueError("Expected HPSv3++ reward parameters")
        return float(values[0, 0])
