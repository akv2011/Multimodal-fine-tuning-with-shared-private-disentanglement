import torch
import torch.nn as nn
import sys

from config import MODEL_CONFIG, TRAINING_CONFIG, DEVICE
from setup_toolkit import setup_toolkit
from encoders import FeatureExtractor
from data_generator import SyntheticDataGenerator
from losses import augment_features, compute_decorrelation_loss

sys.path.append("/mnt/data/multimodal_low_compute_toolkit")
from model_skeleton import MultiModalTiny


class MultimodalTrainer:
    def __init__(self):
        self.device = DEVICE
        self.feature_extractor = FeatureExtractor()
        self.data_generator = SyntheticDataGenerator(
            batch_size=TRAINING_CONFIG["batch_size"]
        )
        
        self.img_adapter = nn.Linear(512, 768).to(self.device)
        with torch.no_grad():
            nn.init.xavier_uniform_(self.img_adapter.weight)
            nn.init.zeros_(self.img_adapter.bias)
        
        self.model = MultiModalTiny(**MODEL_CONFIG).to(self.device)
        self.model.train()
        
        self.optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=TRAINING_CONFIG["learning_rate"],
            weight_decay=TRAINING_CONFIG["weight_decay"]
        )

    def train_step(self, step):
        img, txt, aud = self.data_generator.get_batch(
            self.feature_extractor, 
            self.img_adapter
        )
        
        img1 = augment_features(img)
        img2 = augment_features(img)
        txt1 = augment_features(txt)
        txt2 = augment_features(txt)
        aud1 = augment_features(aud, noise_std=0.05, drop_p=0.15)
        aud2 = augment_features(aud, noise_std=0.05, drop_p=0.15)
        
        _, zA, _ = self.model(img1, txt1, aud1, compute_losses=False)
        _, zB, _ = self.model(img2, txt2, aud2, compute_losses=False)
        
        w_bt = TRAINING_CONFIG["w_bt"]
        w_cov = TRAINING_CONFIG["w_cov"]
        w_var = TRAINING_CONFIG["w_var"]
        
        L_img = compute_decorrelation_loss(
            zA["zsi"], zB["zsi"], w_bt, w_cov, w_var
        )
        L_txt = compute_decorrelation_loss(
            zA["zst"], zB["zst"], w_bt, w_cov, w_var
        )
        L_aud = compute_decorrelation_loss(
            zA["zsa"], zB["zsa"], w_bt, w_cov, w_var
        )
        
        loss = L_img + L_txt + L_aud
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        if step % 20 == 0:
            print(f"Step {step:03d} | "
                  f"L_img={L_img.item():.3f} | "
                  f"L_txt={L_txt.item():.3f} | "
                  f"L_aud={L_aud.item():.3f}")
        
        return loss.item()

    def train(self, steps=None):
        if steps is None:
            steps = TRAINING_CONFIG["steps"]
        
        print(f"Training on {self.device}")
        print(f"Steps: {steps}")
        print("-" * 60)
        
        for step in range(steps):
            self.train_step(step)
        
        print("-" * 60)
        print("Training complete")

    def save_model(self, path):
        torch.save(self.model.state_dict(), path)
        print(f"Model saved to {path}")


def main():
    setup_toolkit()
    
    trainer = MultimodalTrainer()
    trainer.train()
    
    trainer.save_model("multimodal_model.pt")


if __name__ == "__main__":
    main()
