"""Loads the exported checkpoint and classifies one image (same preprocessing as the notebook)."""
import os
from pathlib import Path

import torch
from torch import nn
from torchvision import models, transforms

MODEL_PATH = Path(os.environ.get(
    "MODEL_PATH",
    Path(__file__).parent / "AI_Image_Detector_EfficientNetB0_Final.pth"))


class Detector:
    def __init__(self, path=MODEL_PATH):
        if not Path(path).is_file():
            raise SystemExit(f"Model file not found: {path}\n"
                             "Copy the .pth file exported by the notebook into this folder.")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        self.classes = ckpt["class_names"]
        self.model = models.efficientnet_b0(weights=None)
        features = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Linear(features, len(self.classes))
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        size = ckpt.get("image_size", 224)
        self.transform = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def predict(self, image):
        """image: PIL image. Returns {class name: probability}."""
        tensor = self.transform(image.convert("RGB")).unsqueeze(0)
        with torch.inference_mode():
            probs = torch.softmax(self.model(tensor), dim=1)[0].tolist()
        return dict(zip(self.classes, probs))
