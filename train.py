import os
import torch
from omegaconf import OmegaConf
from torch.optim import AdamW
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from models.model import EmotionEngine
from utils.loss import PrismAILoss

def train():
    # 1. Load Configuration
    cfg = OmegaConf.load("configs/config.yaml")
    device = torch.device(cfg.hardware.device if torch.cuda.is_available() else "cpu")
    print(f"🚀 Initializing PrismAI V3 on {device}...")

    # 2. Initialize Model & Loss
    model = EmotionEngine(cfg).to(device)
    model.print_param_counts()
    
    criterion = PrismAILoss(cfg).to(device)
    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), 
                      lr=cfg.training.learning_rate, 
                      weight_decay=cfg.training.weight_decay)
    
    # Gradient Scaler for fp16 mixed precision (saves massive VRAM)
    scaler = GradScaler()

    # TODO: Initialize your PyTorch DataLoaders here based on your dataset paths
    # train_loader = get_dataloader(cfg, split="train")
    
    print("\n⚡ Starting Training Loop...")
    for epoch in range(cfg.training.epochs):
        model.train()
        total_loss = 0
        
        # NOTE: Replace 'dummy_loader' with your actual 'train_loader'
        dummy_loader = range(10) # Placeholder for the loop
        
        pbar = tqdm(dummy_loader, desc=f"Epoch {epoch+1}/{cfg.training.epochs}")
        for step, batch in enumerate(pbar):
            
            # --- DUMMY DATA (Replace with batch unpacking from your dataloader) ---
            # B, seq_len, num_frames, mel_bins, time = 4, 128, 8, 128, 300
            input_ids = torch.randint(0, 1000, (4, 128)).to(device)
            attention_mask = torch.ones((4, 128)).to(device)
            audio_features = torch.randn((4, 128, 300)).to(device)
            pixel_values = torch.randn((4, 8, 3, 224, 224)).to(device)
            dataset_ids = torch.randint(0, 2, (4,)).to(device)
            labels = torch.randint(0, 4, (4,)).to(device)
            # ----------------------------------------------------------------------

            # Dynamic GRL Lambda Annealing
            p = float(step + epoch * len(pbar)) / (cfg.training.epochs * len(pbar))
            lambda_grl = 2. / (1. + torch.exp(torch.tensor(-10. * p))) - 1
            model.set_domain_lambda(lambda_grl.item())

            optimizer.zero_grad()

            # Forward pass with mixed precision
            with autocast():
                outputs = model(input_ids, attention_mask, audio_features, pixel_values, dataset_ids)
                loss, metrics = criterion(outputs, labels, dataset_ids)

            # Backward pass and optimize
            scaler.scale(loss).backward()
            
            # Gradient clipping to prevent exploding gradients
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.clip_grad_norm)
            
            scaler.step(optimizer)
            scaler.update()
            
            # Update EMA Class Means for Mahalanobis Classifier
            model.classifier.update_class_means(outputs["fused_feat"].detach(), labels)

            total_loss += loss.item()
            pbar.set_postfix({"Loss": f"{metrics['loss_total']:.4f}", "GRL": f"{lambda_grl:.2f}"})

        print(f"✅ Epoch {epoch+1} Complete | Avg Loss: {total_loss/len(pbar):.4f}")
        
        # Save Checkpoint
        if (epoch + 1) % cfg.training.save_every_n_epochs == 0:
            os.makedirs(cfg.project.output_dir, exist_ok=True)
            torch.save(model.state_dict(), f"{cfg.project.output_dir}/prism_v3_ep{epoch+1}.pt")

if __name__ == "__main__":
    train()