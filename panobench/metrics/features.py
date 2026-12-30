"""Frozen feature extractors. No center crop, and separate Inception weights for IS and FID."""

import numpy as np
import torch
from torchvision import models
from torchvision import transforms as T

from .weights import snapshot, torch_weights


class Features:
    def __init__(self, name, device):
        self.name, self.device = name, device
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if name == "fid":
            from pytorch_fid import inception

            torch_weights("fid", inception.FID_WEIGHTS_URL)
            net = inception.InceptionV3([3])
            self.transform = T.ToTensor()
        else:
            if name == "dino":
                from transformers import AutoModel

                net = AutoModel.from_pretrained(str(snapshot(name)), local_files_only=True)
                size, mode = 224, T.InterpolationMode.BICUBIC
            else:
                path = torch_weights("is", models.Inception_V3_Weights.IMAGENET1K_V1.url)
                net = models.inception_v3(
                    weights=None, aux_logits=True, transform_input=True, init_weights=False
                )
                net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                size, mode = 299, T.InterpolationMode.BILINEAR
            self.transform = T.Compose(
                [
                    T.Resize((size, size), mode, antialias=True),
                    T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )
        self.net = net.eval().to(device)

    @torch.inference_mode()
    def __call__(self, views):
        features = []
        for start in range(0, len(views), 16):
            batch = [self.transform(v) for v in views[start : start + 16]]
            count = len(batch)
            if self.name == "is":
                batch.extend([batch[0]] * (16 - count))
            x = self.net(torch.stack(batch).to(self.device))
            if self.name == "fid":
                x = x[0].flatten(1)
            elif self.name == "dino":
                x = x.last_hidden_state[:, 0]
            else:
                x = x[:count].double().softmax(-1)
            features.append(x.cpu().numpy())
        return np.concatenate(features)
