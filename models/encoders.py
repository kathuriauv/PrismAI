"""
models/encoders.py
==================
Three modality-specific encoders, each producing:
  - A fixed-size feature vector (projected to d_model)
  - An uncertainty scalar in [0, 1]  (higher = less reliable)

Architecture decisions:
  - DeBERTa-v3-small wrapped with LoRA adapters (text)
  - AST (Audio Spectrogram Transformer) wrapped with LoRA (audio)
  - MobileViT-small frozen + attention-based key-frame selector (vision)
  - All projections land in the same d_model space for clean cross-attention
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoTokenizer,
    AutoModel,
    ASTModel,
    ASTFeatureExtractor,
    MobileViTModel,
    AutoImageProcessor,
)
from peft import get_peft_model, LoraConfig, TaskType


# ─────────────────────────────────────────────────────────────
# Shared: Evidence-Based Uncertainty Head
# ─────────────────────────────────────────────────────────────
class UncertaintyHead(nn.Module):
    """
    Outputs a single uncertainty scalar per sample using a
    small MLP followed by a Sigmoid.

    Uncertainty is modeled as evidence of unreliability:
    high output (→1) means "this modality is noisy / untrustworthy".
    The scalar is used downstream to re-weight modality contributions.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),  # bound to [0, 1]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, in_dim)
        Returns:
            uncertainty: (B, 1)
        """
        return self.net(x)


# ─────────────────────────────────────────────────────────────
# 1.  TEXT ENCODER  ─  DeBERTa-v3-small + LoRA
# ─────────────────────────────────────────────────────────────
class TextEncoder(nn.Module):
    """
    Wraps microsoft/deberta-v3-small with LoRA adapters.

    Only the LoRA delta-weights (rank-8 adapters on QKV projections)
    and the downstream projection + uncertainty head are trainable.
    The base DeBERTa weights stay frozen → ~3 MB of trainable params
    instead of ~141 MB for the full model.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        tc = cfg["text_encoder"]
        d_model = cfg["fusion"]["d_model"]

        # ── Load base model ──────────────────────────────────
        self.tokenizer = AutoTokenizer.from_pretrained(tc["model_name"])
        base_model = AutoModel.from_pretrained(tc["model_name"])

        # ── Freeze all base parameters ───────────────────────
        for p in base_model.parameters():
            p.requires_grad_(False)

        # ── Wrap with LoRA ────────────────────────────────────
        lora_cfg = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=tc["lora_r"],
            lora_alpha=tc["lora_alpha"],
            lora_dropout=tc["lora_dropout"],
            target_modules=tc["lora_target_modules"],
            bias="none",
        )
        self.encoder = get_peft_model(base_model, lora_cfg)

        # ── Gradient checkpointing to save VRAM ──────────────
        if cfg.get("hardware", {}).get("gradient_checkpointing", True):
            self.encoder.gradient_checkpointing_enable()

        # ── Project CLS token → d_model ──────────────────────
        self.proj = nn.Sequential(
            nn.Linear(tc["hidden_size"], d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # ── Uncertainty estimation ────────────────────────────
        self.uncertainty_head = UncertaintyHead(d_model, hidden_dim=128)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ):
        """
        Args:
            input_ids:      (B, seq_len)
            attention_mask: (B, seq_len)
        Returns:
            features:     (B, d_model)
            uncertainty:  (B, 1)
        """
        # DeBERTa returns (last_hidden_state, ...)
        out = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        # Use [CLS] token representation
        cls_repr = out.last_hidden_state[:, 0, :]  # (B, hidden)

        features = self.proj(cls_repr)              # (B, d_model)
        uncertainty = self.uncertainty_head(features)  # (B, 1)

        return features, uncertainty


# ─────────────────────────────────────────────────────────────
# 2.  AUDIO ENCODER  ─  Whisper transcription + AST + LoRA
# ─────────────────────────────────────────────────────────────
class AudioEncoder(nn.Module):
    """
    Audio Spectrogram Transformer (AST) for acoustic feature extraction.

    The pipeline expects a log-mel spectrogram tensor (pre-computed or
    via the ASTFeatureExtractor).  AST features capture pitch, prosody,
    energy, and rhythm — critical for distinguishing e.g. anxious speech
    from calm neutral speech where text cues are absent.

    LoRA is applied to the self-attention QKV layers.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        ac = cfg["audio_encoder"]
        d_model = cfg["fusion"]["d_model"]

        # ── Load base AST ────────────────────────────────────
        base_model = ASTModel.from_pretrained(ac["model_name"])

        # ── Freeze base ──────────────────────────────────────
        for p in base_model.parameters():
            p.requires_grad_(False)

        # ── LoRA ─────────────────────────────────────────────
        lora_cfg = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=ac["lora_r"],
            lora_alpha=ac["lora_alpha"],
            lora_dropout=ac["lora_dropout"],
            target_modules=ac["lora_target_modules"],
            bias="none",
        )
        self.encoder = get_peft_model(base_model, lora_cfg)

        if cfg.get("hardware", {}).get("gradient_checkpointing", True):
            self.encoder.gradient_checkpointing_enable()

        # ── Pool + project ────────────────────────────────────
        # AST hidden size is 768; mean-pool over patch sequence
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Sequential(
            nn.Linear(ac["hidden_size"], d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # ── Uncertainty ───────────────────────────────────────
        self.uncertainty_head = UncertaintyHead(d_model, hidden_dim=128)

    def forward(self, input_values: torch.Tensor):
        """
        Args:
            input_values: (B, mel_bins, time_steps) — log-mel spectrogram
        Returns:
            features:    (B, d_model)
            uncertainty: (B, 1)
        """
        out = self.encoder(input_values=input_values)
        # last_hidden_state: (B, seq_len, hidden)
        hidden = out.last_hidden_state  # (B, T, H)

        # Mean pool across time dimension
        hidden = hidden.transpose(1, 2)   # (B, H, T)
        pooled = self.pool(hidden).squeeze(-1)  # (B, H)

        features = self.proj(pooled)           # (B, d_model)
        uncertainty = self.uncertainty_head(features)

        return features, uncertainty


# ─────────────────────────────────────────────────────────────
# 3.  VISION ENCODER  ─  MobileViT + Attention Key-Frame Selector
# ─────────────────────────────────────────────────────────────
class KeyFrameAttention(nn.Module):
    """
    Learned attention layer that assigns an importance weight
    to each video frame based on its feature representation.

    Frames with high emotional salience (e.g., peak expression)
    receive high weights; near-neutral frames are suppressed.
    This avoids diluting the signal with irrelevant background frames.
    """

    def __init__(self, d_model: int):
        super().__init__()
        # A small scorer: project → scalar score → softmax over frames
        self.scorer = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, frame_features: torch.Tensor):
        """
        Args:
            frame_features: (B, num_frames, d_model)
        Returns:
            weighted_features: (B, d_model)  — attention-pooled
            attention_weights: (B, num_frames) — for visualization
        """
        scores = self.scorer(frame_features)       # (B, num_frames, 1)
        weights = F.softmax(scores, dim=1)         # (B, num_frames, 1)
        weighted = (weights * frame_features).sum(dim=1)  # (B, d_model)
        return weighted, weights.squeeze(-1)


class VisionEncoder(nn.Module):
    """
    MobileViT-small processes each video frame independently.
    A KeyFrameAttention layer then learns to weight frames by
    emotional relevance before pooling to a single feature vector.

    MobileViT is small enough (~5M params) that we freeze it fully
    and only train the projection + attention layers (≈400K params).
    """

    def __init__(self, cfg: dict):
        super().__init__()
        vc = cfg["vision_encoder"]
        d_model = cfg["fusion"]["d_model"]

        # ── Load MobileViT ────────────────────────────────────
        self.backbone = MobileViTModel.from_pretrained(vc["model_name"])

        # ── Freeze entirely — project to d_model instead ─────
        for p in self.backbone.parameters():
            p.requires_grad_(False)

        # ── Frame-level projection ────────────────────────────
        # MobileViT-small pooled output is 640-dim
        self.frame_proj = nn.Sequential(
            nn.Linear(vc["hidden_size"], d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # ── Key-frame selector ────────────────────────────────
        self.key_frame_attn = KeyFrameAttention(d_model)

        # ── Uncertainty ───────────────────────────────────────
        self.uncertainty_head = UncertaintyHead(d_model, hidden_dim=128)

    def forward(self, pixel_values: torch.Tensor):
        """
        Args:
            pixel_values: (B, num_frames, C, H, W)
        Returns:
            features:        (B, d_model)
            uncertainty:     (B, 1)
            attn_weights:    (B, num_frames)  — for Gradio visualization
        """
        B, num_frames, C, H, W = pixel_values.shape

        # ── Process all frames (share backbone, no per-frame grad) ──
        # Flatten batch × frames for a single backbone forward pass
        flat = pixel_values.view(B * num_frames, C, H, W)

        with torch.no_grad():
            # gradient_checkpointing not needed — backbone is frozen
            out = self.backbone(pixel_values=flat)

        # Use pooler_output (B*F, hidden)
        frame_feats = out.pooler_output          # (B*F, 640)
        frame_feats = frame_feats.view(B, num_frames, -1)  # (B, F, 640)

        # ── Project each frame ───────────────────────────────
        frame_feats = self.frame_proj(frame_feats)  # (B, F, d_model)

        # ── Attention-based key-frame pooling ────────────────
        features, attn_weights = self.key_frame_attn(frame_feats)

        # ── Uncertainty ──────────────────────────────────────
        uncertainty = self.uncertainty_head(features)

        return features, uncertainty, attn_weights


# ─────────────────────────────────────────────────────────────
# Convenience: print trainable param counts
# ─────────────────────────────────────────────────────────────
def count_trainable_params(model: nn.Module, name: str = "Model"):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[{name}]  Total: {total/1e6:.2f}M  |  "
        f"Trainable: {trainable/1e6:.3f}M  "
        f"({100*trainable/total:.2f}%)"
    )
