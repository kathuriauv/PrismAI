import torch
import torch.nn as nn
import torch.nn.functional as F

class PrismAILoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.alpha = cfg.loss.alpha         # Consistency
        self.beta = cfg.loss.beta           # Domain Adversarial
        self.gamma = cfg.loss.gamma         # Calibration
        self.lambda_unc = cfg.loss.lambda_unc # Uncertainty Reg
        
        # Classification Loss (Cross Entropy works on our Mahalanobis logits)
        self.cls_criterion = nn.CrossEntropyLoss()
        
    def forward(self, outputs, labels, dataset_ids):
        # 1. Primary Emotion Classification Loss
        l_cls = self.cls_criterion(outputs["logits"], labels)
        
        # 2. Domain Adversarial Loss (Forces model to forget if it's IEMOCAP or MELD)
        l_domain = self.cls_criterion(outputs["domain_logits"], dataset_ids)
        
        # 3. Uncertainty Regularization (Prevents model from marking everything as "uncertain")
        unc_t = outputs["uncertainties"]["text"]
        unc_a = outputs["uncertainties"]["audio"]
        unc_v = outputs["uncertainties"]["vision"]
        l_unc = (unc_t.mean() + unc_a.mean() + unc_v.mean()) / 3.0
        
        # 4. Total Weighted Loss
        total_loss = l_cls + (self.beta * l_domain) + (self.lambda_unc * l_unc)
        
        return total_loss, {
            "loss_total": total_loss.item(),
            "loss_cls": l_cls.item(),
            "loss_domain": l_domain.item(),
            "loss_unc": l_unc.item()
        }