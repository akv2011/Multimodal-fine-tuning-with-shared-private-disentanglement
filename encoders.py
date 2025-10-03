import torch
import numpy as np
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from transformers import AutoModel, AutoTokenizer
from transformers import HubertModel, Wav2Vec2FeatureExtractor

from config import ENCODER_MODELS, DEVICE


def load_clip_encoder():
    model = CLIPModel.from_pretrained(ENCODER_MODELS["clip"]).to(DEVICE)
    processor = CLIPProcessor.from_pretrained(ENCODER_MODELS["clip"])
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model, processor


def load_text_encoder():
    model = AutoModel.from_pretrained(ENCODER_MODELS["text"]).to(DEVICE)
    tokenizer = AutoTokenizer.from_pretrained(ENCODER_MODELS["text"])
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model, tokenizer


def load_audio_encoder():
    processor = Wav2Vec2FeatureExtractor.from_pretrained(ENCODER_MODELS["audio"])
    model = HubertModel.from_pretrained(ENCODER_MODELS["audio"]).to(DEVICE)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model, processor


class FeatureExtractor:
    def __init__(self):
        self.clip_model, self.clip_processor = load_clip_encoder()
        self.text_model, self.text_tokenizer = load_text_encoder()
        self.audio_model, self.audio_processor = load_audio_encoder()

    @torch.no_grad()
    def extract_image_features(self, images):
        inputs = self.clip_processor(images=images, return_tensors="pt").to(DEVICE)
        features = self.clip_model.get_image_features(**inputs)
        return features.float()

    @torch.no_grad()
    def extract_text_features(self, texts):
        tokens = self.text_tokenizer(
            texts, return_tensors="pt", padding=True, 
            truncation=True, max_length=96
        ).to(DEVICE)
        output = self.text_model(**tokens).last_hidden_state
        return output.mean(dim=1).float()

    @torch.no_grad()
    def extract_audio_features(self, audio_samples):
        processed = self.audio_processor(
            audio_samples, sampling_rate=16000, 
            return_tensors="pt", padding=True
        )
        input_values = processed["input_values"].to(DEVICE)
        attention_mask = processed.get("attention_mask", None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(DEVICE)
        
        output = self.audio_model(
            input_values=input_values, 
            attention_mask=attention_mask
        ).last_hidden_state
        
        if output.size(1) > 96:
            stride = int(np.ceil(output.size(1) / 96))
            output = output[:, ::stride]
        
        return output.mean(dim=1).float()
