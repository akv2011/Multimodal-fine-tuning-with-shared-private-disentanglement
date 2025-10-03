# Multimodal Fine-tuning with Shared-Private Disentanglement

A low-compute multimodal learning framework that implements shared-private feature disentanglement for image, text, and audio modalities.

## Overview

This project implements a multimodal deep learning architecture that:
- Processes three modalities: images (CLIP), text (DistilBERT), and audio (HuBERT)
- Separates features into shared and private representations
- Uses Multi-modal Bottleneck Transformer (MBT) fusion
- Trains with Barlow Twins decorrelation objectives
- Designed for low-compute environments

## Architecture Components

### Core Modules
- **Modality Heads**: Project each modality into shared (256-D) and private (128-D) spaces
- **MBT Fusion**: Cross-attention based fusion of shared representations
- **Classifier**: Binary classification on fused features

### Training Objectives
- **Barlow Twins Loss**: Cross-view alignment and decorrelation
- **Variance Term**: Prevents dimensional collapse
- **Covariance Penalty**: Reduces within-view correlation
- **Orthogonality Loss**: Enforces shared-private separation

## Requirements

Install dependencies via conda:

```bash
conda activate base
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers pillow numpy
```

## Project Structure

```
.
├── config.py              # Configuration parameters
├── encoders.py            # Pre-trained encoder loaders (CLIP, DistilBERT, HuBERT)
├── losses.py              # Loss functions and augmentation
├── data_generator.py      # Synthetic data generation
├── setup_toolkit.py       # Creates model components in /mnt/data/
├── train.py               # Main training script
└── README.md              # This file
```

## Quick Start

### Basic Training

Run the training pipeline with default settings:

```bash
python train.py
```

This will:
1. Set up the toolkit (creates model files in /mnt/data/)
2. Load pre-trained encoders (CLIP, DistilBERT, HuBERT)
3. Train for 250 steps with synthetic data
4. Save the trained model as `multimodal_model.pt`

### Configuration

Edit `config.py` to modify training parameters:

```python
MODEL_CONFIG = {
    "dim": 256,              # Shared feature dimension
    "num_latents": 6,        # MBT latent tokens
    "num_layers": 2,         # MBT transformer layers
    "lambda_ortho": 0.0      # Orthogonality loss weight
}

TRAINING_CONFIG = {
    "steps": 250,            # Training iterations
    "batch_size": 256,       # Samples per batch
    "learning_rate": 5e-4,   # AdamW learning rate
    "w_var": 60.0,           # Variance term weight
    "w_cov": 5.0,            # Covariance penalty weight
    "w_bt": 1.0              # Barlow Twins weight
}
```

## Using Real Data

The current implementation uses synthetic data for demonstration. To use real datasets:

1. Replace `SyntheticDataGenerator` in `data_generator.py`:
   - Implement a PyTorch Dataset class
   - Load your image, text, and audio files
   - Return PIL images, text strings, and audio waveforms (16kHz)

2. Update `train.py`:
   - Create a DataLoader from your Dataset
   - Replace `self.data_generator.get_batch()` with DataLoader iteration

Example structure:

```python
class RealDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir):
        # Load file paths
        pass
    
    def __getitem__(self, idx):
        # Return (image_pil, text_str, audio_array, label)
        pass
```

## Model Output

The trained model produces:
- `logits`: Binary classification scores (N, 2)
- `embeddings`: Dictionary with shared/private features for each modality
  - `zsi`, `zpi`: Image shared/private
  - `zst`, `zpt`: Text shared/private  
  - `zsa`, `zpa`: Audio shared/private
- `losses`: Dictionary with auxiliary losses

## Hardware Requirements

**Minimum**:
- GPU: 6GB VRAM (RTX 3060 or better)
- RAM: 16GB
- Storage: 10GB for models

**Recommended**:
- GPU: 8GB+ VRAM
- RAM: 32GB
- CUDA 11.8+

## Training Time

With default settings on RTX 3060:
- Encoder loading: ~2 minutes
- Training (250 steps): ~15 minutes
- Total: ~17 minutes

## Technical Details

### Shared-Private Disentanglement

The architecture learns two types of features per modality:
- **Shared**: Information common across modalities (e.g., semantic content)
- **Private**: Modality-specific information (e.g., visual style, audio tone)

The orthogonality loss ensures minimal overlap between these spaces.

### Decorrelation Strategy

Three complementary objectives prevent representation collapse:
1. **Barlow Twins**: Maximizes alignment across augmented views while minimizing feature correlation
2. **Variance Clamp**: Forces all dimensions to maintain unit variance
3. **Off-diagonal Penalty**: Directly penalizes correlation between features

### MBT Fusion

Uses learnable latent queries that attend to all modality tokens via cross-attention. This is more efficient than full self-attention over concatenated features.

## Troubleshooting

**Out of Memory**:
- Reduce `batch_size` in `config.py`
- Decrease `num_latents` or `dim`

**Slow Training**:
- Verify CUDA is available: `python -c "import torch; print(torch.cuda.is_available())"`
- Check GPU usage: `nvidia-smi`

**Import Errors**:
- Ensure conda base environment is activated
- Verify transformers installed: `pip show transformers`

## Citation

This implementation is based on concepts from:
- Barlow Twins (Zbontar et al., 2021)
- Perceiver Architecture (Jaegle et al., 2021)
- PRISM Shared-Private Disentanglement

## License

MIT License
