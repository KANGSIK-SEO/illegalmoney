import numpy as np
import torch
import torchvision.models as models
from PIL import Image

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class FeatureExtractor:
    def __init__(self):
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self._model = torch.nn.Sequential(*list(model.children())[:-1])
        self._model.eval()

    def extract(self, image: Image.Image) -> np.ndarray:
        if image.mode != 'RGB':
            image = image.convert('RGB')
        img = image.resize((224, 224))
        buf = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8)
        tensor = buf.reshape(224, 224, 3).float() / 255.0
        tensor = ((tensor.permute(2, 0, 1) - _MEAN) / _STD).unsqueeze(0)
        with torch.no_grad():
            features = self._model(tensor)
        return np.array(features.squeeze().tolist(), dtype=np.float32)
