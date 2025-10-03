import numpy as np
from PIL import Image
import torch

from config import DEVICE


class SyntheticDataGenerator:
    def __init__(self, batch_size=256):
        self.batch_size = batch_size

    def generate_images(self, n):
        return [
            Image.fromarray((np.random.rand(224, 224, 3) * 255).astype(np.uint8))
            for _ in range(n)
        ]

    def generate_texts(self, n):
        return [f"random text {i}" for i in range(n)]

    def generate_audio(self, n, sample_rate=16000):
        return [
            np.random.randn(sample_rate).astype(np.float32)
            for _ in range(n)
        ]

    def get_batch(self, feature_extractor, img_adapter):
        n = self.batch_size
        images = self.generate_images(n)
        texts = self.generate_texts(n)
        audio = self.generate_audio(n)

        with torch.no_grad():
            img_512 = feature_extractor.extract_image_features(images)
            img_768 = img_adapter(img_512)
            txt_768 = feature_extractor.extract_text_features(texts)
            aud_768 = feature_extractor.extract_audio_features(audio)

        return img_768, txt_768, aud_768
