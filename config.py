import torch

ROOT_DIR = "/mnt/data/multimodal_low_compute_toolkit"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_CONFIG = {
    "dim": 256,
    "num_latents": 6,
    "num_layers": 2,
    "lambda_ortho": 0.0,
    "in_dims": {"img": 768, "txt": 768, "aud": 768}
}

TRAINING_CONFIG = {
    "steps": 250,
    "batch_size": 256,
    "learning_rate": 5e-4,
    "weight_decay": 1e-4,
    "w_var": 60.0,
    "w_cov": 5.0,
    "w_bt": 1.0
}

ENCODER_MODELS = {
    "clip": "openai/clip-vit-base-patch16",
    "text": "distilbert-base-uncased",
    "audio": "facebook/hubert-base-ls960"
}

AUGMENTATION_CONFIG = {
    "noise_std": 0.04,
    "drop_p": 0.12,
    "audio_noise_std": 0.05,
    "audio_drop_p": 0.15
}
