import importlib
import os

import cv2
import numpy as np
import torch
from torchvision import models

CSRNET_REPO_DIR = ""


def make_layers(cfg, in_channels=3, batch_norm=False, dilation=False):
    d_rate = 2 if dilation else 1
    layers = []
    for v in cfg:
        if v == "M":
            layers.append(torch.nn.MaxPool2d(kernel_size=2, stride=2))
        else:
            conv2d = torch.nn.Conv2d(
                in_channels, v, kernel_size=3, padding=d_rate, dilation=d_rate
            )
            if batch_norm:
                layers.extend([conv2d, torch.nn.BatchNorm2d(v), torch.nn.ReLU(inplace=True)])
            else:
                layers.extend([conv2d, torch.nn.ReLU(inplace=True)])
            in_channels = v
    return torch.nn.Sequential(*layers)


class CSRNetFallback(torch.nn.Module):
    def __init__(self, load_weights=False):
        super().__init__()
        self.seen = 0
        self.frontend_feat = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512]
        self.backend_feat = [512, 512, 512, 256, 128, 64]
        self.frontend = make_layers(self.frontend_feat)
        self.backend = make_layers(self.backend_feat, in_channels=512, dilation=True)
        self.output_layer = torch.nn.Conv2d(64, 1, kernel_size=1)
        if load_weights:
            vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
            self._initialize_weights()
            vgg_items = list(vgg.state_dict().items())
            own_items = list(self.frontend.state_dict().items())
            for i in range(len(own_items)):
                own_items[i][1].data[:] = vgg_items[i][1].data[:]

    def forward(self, x):
        x = self.frontend(x)
        x = self.backend(x)
        x = self.output_layer(x)
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, torch.nn.Conv2d):
                torch.nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    torch.nn.init.constant_(m.bias, 0)
            elif isinstance(m, torch.nn.BatchNorm2d):
                torch.nn.init.constant_(m.weight, 1)
                torch.nn.init.constant_(m.bias, 0)


def get_csrnet_class():
    if CSRNET_REPO_DIR:
        repo_path = os.path.abspath(CSRNET_REPO_DIR)
        if repo_path not in os.sys.path:
            os.sys.path.insert(0, repo_path)
        model_mod = importlib.import_module("model")
        return model_mod.CSRNet
    return CSRNetFallback


def load_csrnet_checkpoint(ckpt_path: str, device: torch.device):
    csrnet_cls = get_csrnet_class()
    model = csrnet_cls().to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    if isinstance(ckpt, dict):
        state_dict = (
            ckpt.get("state_dict")
            or ckpt.get("model")
            or ckpt.get("model_state_dict")
            or ckpt
        )
    else:
        state_dict = ckpt

    if not isinstance(state_dict, dict):
        raise TypeError(f"Unrecognized `state_dict` format: {type(state_dict)}")

    if any(k.startswith("module.") for k in state_dict):
        state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(
        f"Loaded {os.path.basename(ckpt_path)} | "
        f"missing={len(missing)} | unexpected={len(unexpected)}"
    )
    if missing:
        print("Sample missing keys:", missing[:5])

    model.eval()
    return model


def fit_to_stride_8(frame: np.ndarray, max_side: int) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    new_w = max(8, round(w * scale / 8) * 8)
    new_h = max(8, round(h * scale / 8) * 8)
    if (new_w, new_h) == (w, h):
        return frame
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
