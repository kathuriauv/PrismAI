"""
models/model.py
===============
EmotionEngine: the top-level nn.Module that wires together:
  1. TextEncoder, AudioEncoder, VisionEncoder  (models/encoders.py)
  2. BidirectionalCrossAttention, MoEFusion,
     DatasetEmbedding                          (models/fusion.py)
  3. MahalanobisClassifier, DomainDiscriminator (models/classifier.py)

This is the single object you instantiate, save, and load.
"""

import torch
import torch.nn as nn
from omegaconf import DictConfig

from models.encoders import TextEncoder, AudioEncoder, VisionEncoder, count_trainable_params
from models.fusion import BidirectionalCrossAttention, MoEFusion, DatasetEmbedding
from models.classifier import MahalanobisClassifier, DomainDiscriminator


class EmotionEngine(nn.Module):
    """
    Full multimodal emotion-aware reasoning engine.

    Forward signature:
        text inputs, audio inputs, vision inputs, dataset_ids
        → emotion logits, domain logits, uncertainty dict, gate probs
    """

    def __init__(self, cfg: DictConfig):
        super().__init__()
        d = cfg.fusion.d_model

        # ── Encoders ─────────────────────────────────────────
        self.text_enc = TextEncoder(cfg)
        self.audio_enc = AudioEncoder(cfg)
        self.vision_enc = VisionEncoder(cfg)

        # ── Fusion ───────────────────────────────────────────
        self.cross_attn = BidirectionalCrossAttention(
            d_model=d,
            num_heads=cfg.fusion.num_heads,
            dropout=cfg.fusion.dropout,
        )
        self.moe = MoEFusion(cfg)
        self.dataset_embed = DatasetEmbedding(
            num_datasets=cfg.classifier.num_datasets,
            d_model=d,
        )

        # ── Classifier ───────────────────────────────────────
        self.classifier = MahalanobisClassifier(
            num_classes=cfg.classifier.num_classes,
            feature_dim=d,
        )
        self.domain_disc = DomainDiscriminator(
            feature_dim=d,
            hidden_dim=cfg.classifier.domain_hidden_dim,
        )

        # Store cfg for easy access
        self.cfg = cfg

    # ─────────────────────────────────────────────────────────
    def forward(
        self,
        input_ids: torch.Tensor,          # (B, seq_len)
        attention_mask: torch.Tensor,     # (B, seq_len)
        audio_features: torch.Tensor,     # (B, mel_bins, time)
        pixel_values: torch.Tensor,       # (B, num_frames, C, H, W)
        dataset_ids: torch.Tensor,        # (B,) — 0=IEMOCAP, 1=MELD
    ):
        """
        Returns dict with:
          logits       : (B, num_classes)  — Mahalanobis-based emotion logits
          domain_logits: (B, 2)            — for adversarial domain loss
          uncertainties: dict with 'text', 'audio', 'vision' each (B,1)
          gate_probs   : (B, n_experts)    — MoE gating weights
          distances    : (B, num_classes)  — Mahalanobis distances (raw)
          fused_feat   : (B, d_model)      — for consistency loss
          attn_weights : (B, num_frames)   — key-frame weights (for viz)
        """
        # ── 1. Encode each modality ──────────────────────────
        t_feat, t_unc = self.text_enc(input_ids, attention_mask)
        a_feat, a_unc = self.audio_enc(audio_features)
        v_feat, v_unc, attn_weights = self.vision_enc(pixel_values)

        # ── 2. Reliability weighting (pre-fusion) ────────────
        # Reliability = 1 - uncertainty; re-scale each modality
        # feature vector by its reliability before cross-attention.
        # This is a soft prior; the cross-attention will refine it.
        t_rel = 1.0 - t_unc   # (B, 1)
        a_rel = 1.0 - a_unc
        v_rel = 1.0 - v_unc

        t_feat_w = t_feat * t_rel
        a_feat_w = a_feat * a_rel
        v_feat_w = v_feat * v_rel

        # ── 3. Bidirectional cross-attention ─────────────────
        ta, tv, av = self.cross_attn(t_feat_w, a_feat_w, v_feat_w)

        # ── 4. MoE fusion ─────────────────────────────────────
        fused, gate_probs = self.moe(
            ta, tv, av,
            t_feat_w, a_feat_w, v_feat_w,
            t_unc, a_unc, v_unc,
        )

        # ── 5. Dataset calibration ────────────────────────────
        fused = self.dataset_embed(fused, dataset_ids)

        # ── 6. Classify ───────────────────────────────────────
        logits, distances = self.classifier(fused)

        # ── 7. Domain discriminator ───────────────────────────
        domain_logits = self.domain_disc(fused)

        return {
            "logits": logits,
            "domain_logits": domain_logits,
            "uncertainties": {"text": t_unc, "audio": a_unc, "vision": v_unc},
            "gate_probs": gate_probs,
            "distances": distances,
            "fused_feat": fused,
            "attn_weights": attn_weights,
        }

    def set_domain_lambda(self, lambda_grl: float):
        """Anneal GRL strength during training."""
        self.domain_disc.set_lambda(lambda_grl)

    def print_param_counts(self):
        count_trainable_params(self.text_enc, "TextEncoder")
        count_trainable_params(self.audio_enc, "AudioEncoder")
        count_trainable_params(self.vision_enc, "VisionEncoder")
        count_trainable_params(self.cross_attn, "CrossAttention")
        count_trainable_params(self.moe, "MoEFusion")
        count_trainable_params(self.classifier, "MahalanobisClassifier")
        count_trainable_params(self.domain_disc, "DomainDiscriminator")
        count_trainable_params(self, "TOTAL")
