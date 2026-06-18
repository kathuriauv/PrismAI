"""
models/fusion.py
================
Two-stage fusion pipeline:

Stage 1 — Bidirectional Pairwise Cross-Attention
  Each modality pair (T↔A, T↔V, A↔V) exchanges information through
  dedicated cross-attention blocks before being combined.

Stage 2 — Mixture of Experts (MoE) Gating
  Four learned experts (text-specialist, audio-specialist,
  audio-visual specialist, and a general expert) receive the
  cross-attended representation.  A gating network (conditioned on
  the uncertainty scalars) produces sparse top-K expert weights.
  The final fusion vector is a weighted sum of expert outputs.

Reliability-Guided Routing is embedded at the gate:
  If audio uncertainty is high, the gate naturally de-emphasises
  the audio-expert; this is enforced by concatenating the three
  uncertainty scalars to the gate's input feature.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ─────────────────────────────────────────────────────────────
# Helper: single cross-attention block (Q from one modality,
#          K/V from another)
# ─────────────────────────────────────────────────────────────
class CrossAttentionBlock(nn.Module):
    """
    Standard multi-head cross-attention:
      query_modality attends to key/value_modality.

    Residual connection + LayerNorm around the attention output.
    A lightweight FFN follows for mixing attended features.
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,  # (B, seq, dim) convention
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # Position-wise FFN
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        query: torch.Tensor,  # (B, 1, d_model) — the attending modality
        key_value: torch.Tensor,  # (B, 1, d_model) — the source modality
    ) -> torch.Tensor:
        """
        Returns the updated query representation after attending to key_value.
        Shape: (B, 1, d_model)
        """
        attn_out, _ = self.attn(query, key_value, key_value)
        query = self.norm1(query + attn_out)   # residual + norm
        query = self.norm2(query + self.ffn(query))
        return query


# ─────────────────────────────────────────────────────────────
# Stage 1: Bidirectional Pairwise Cross-Attention
# ─────────────────────────────────────────────────────────────
class BidirectionalCrossAttention(nn.Module):
    """
    For each pair (A, B), we compute:
      A' = A attending to B
      B' = B attending to A
    and then fuse A' and B' into a pair representation.

    We cover all three pairs: (T,A), (T,V), (A,V).
    The six cross-attention blocks run in parallel (no inter-block deps),
    so memory is the only bottleneck — kept small via d_model=256.
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()

        # Text ↔ Audio
        self.t2a = CrossAttentionBlock(d_model, num_heads, dropout)
        self.a2t = CrossAttentionBlock(d_model, num_heads, dropout)

        # Text ↔ Vision
        self.t2v = CrossAttentionBlock(d_model, num_heads, dropout)
        self.v2t = CrossAttentionBlock(d_model, num_heads, dropout)

        # Audio ↔ Vision
        self.a2v = CrossAttentionBlock(d_model, num_heads, dropout)
        self.v2a = CrossAttentionBlock(d_model, num_heads, dropout)

        # Pair combiner: merge bidirectional outputs into one vector
        # Each pair produces 2 × d_model; project back to d_model
        self.ta_combine = nn.Linear(d_model * 2, d_model)
        self.tv_combine = nn.Linear(d_model * 2, d_model)
        self.av_combine = nn.Linear(d_model * 2, d_model)

    def forward(
        self,
        text_feat: torch.Tensor,   # (B, d_model)
        audio_feat: torch.Tensor,  # (B, d_model)
        vision_feat: torch.Tensor, # (B, d_model)
    ):
        """
        Returns:
            ta_feat:   (B, d_model)  — text-audio cross-attended
            tv_feat:   (B, d_model)  — text-vision cross-attended
            av_feat:   (B, d_model)  — audio-vision cross-attended
        """
        # Add sequence dim (length=1) for MultiheadAttention
        T = text_feat.unsqueeze(1)    # (B, 1, d_model)
        A = audio_feat.unsqueeze(1)
        V = vision_feat.unsqueeze(1)

        # ── Text ↔ Audio ─────────────────────────────────────
        T_from_A = self.t2a(T, A)  # text attends to audio
        A_from_T = self.a2t(A, T)  # audio attends to text
        ta_feat = self.ta_combine(
            torch.cat([T_from_A.squeeze(1), A_from_T.squeeze(1)], dim=-1)
        )  # (B, d_model)

        # ── Text ↔ Vision ─────────────────────────────────────
        T_from_V = self.t2v(T, V)
        V_from_T = self.v2t(V, T)
        tv_feat = self.tv_combine(
            torch.cat([T_from_V.squeeze(1), V_from_T.squeeze(1)], dim=-1)
        )

        # ── Audio ↔ Vision ────────────────────────────────────
        A_from_V = self.a2v(A, V)
        V_from_A = self.v2a(V, A)
        av_feat = self.av_combine(
            torch.cat([A_from_V.squeeze(1), V_from_A.squeeze(1)], dim=-1)
        )

        return ta_feat, tv_feat, av_feat


# ─────────────────────────────────────────────────────────────
# Stage 2: Mixture of Experts (MoE) Fusion
# ─────────────────────────────────────────────────────────────
class Expert(nn.Module):
    """
    A single MoE expert — a 2-layer MLP with GELU activation.
    Each expert specializes in a different modality regime.
    """

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MoEFusion(nn.Module):
    """
    Mixture of Experts fusion:

    Input:  concatenated cross-attended pair features +
            raw modality features + uncertainty scalars
    Gate:   soft/sparse top-K gating network
    Output: expert-weighted sum → final fused representation

    Expert semantics (emergent, not hard-coded, but named for clarity):
      Expert 0: text-heavy (high text, low audio reliability)
      Expert 1: audio-specialist (clear speech, rich prosody)
      Expert 2: audio-visual (face + voice congruent)
      Expert 3: general multimodal
    """

    def __init__(self, cfg: dict):
        super().__init__()
        d = cfg["fusion"]["d_model"]
        n_exp = cfg["fusion"]["num_experts"]
        h_exp = cfg["fusion"]["expert_hidden_dim"]
        self.top_k = cfg["fusion"]["top_k_experts"]
        self.n_experts = n_exp

        # Input to MoE:
        # 3 pair features (ta, tv, av) + 3 raw features + 3 uncertainty scalars
        # = 3*d + 3*d + 3  →  6*d + 3
        self.moe_in_dim = 6 * d + 3

        # ── Experts ───────────────────────────────────────────
        self.experts = nn.ModuleList(
            [Expert(self.moe_in_dim, h_exp, d) for _ in range(n_exp)]
        )

        # ── Gating network ────────────────────────────────────
        # Conditioned on the same concatenated vector so uncertainty
        # naturally influences which expert is selected
        self.gate = nn.Sequential(
            nn.Linear(self.moe_in_dim, 128),
            nn.GELU(),
            nn.Linear(128, n_exp),
        )

        # ── Output norm ───────────────────────────────────────
        self.out_norm = nn.LayerNorm(d)

    def forward(
        self,
        ta: torch.Tensor,   # (B, d)
        tv: torch.Tensor,   # (B, d)
        av: torch.Tensor,   # (B, d)
        text_feat: torch.Tensor,   # (B, d)
        audio_feat: torch.Tensor,  # (B, d)
        vision_feat: torch.Tensor, # (B, d)
        unc_text: torch.Tensor,    # (B, 1)
        unc_audio: torch.Tensor,   # (B, 1)
        unc_vision: torch.Tensor,  # (B, 1)
    ):
        """
        Returns:
            fused:      (B, d_model)
            gate_probs: (B, n_experts)  — for logging / visualization
        """
        # ── Build MoE input ───────────────────────────────────
        uncertainties = torch.cat([unc_text, unc_audio, unc_vision], dim=-1)  # (B, 3)
        moe_in = torch.cat(
            [ta, tv, av, text_feat, audio_feat, vision_feat, uncertainties], dim=-1
        )  # (B, 6d+3)

        # ── Gating: sparse top-K selection ───────────────────
        gate_logits = self.gate(moe_in)           # (B, n_experts)
        gate_probs = F.softmax(gate_logits, dim=-1)  # (B, n_experts)

        # Top-K sparse gating
        topk_vals, topk_idx = torch.topk(gate_probs, self.top_k, dim=-1)
        # Re-normalise selected weights
        topk_vals = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-9)

        # ── Expert forward pass ───────────────────────────────
        # Run all experts (small enough for laptop GPU)
        # then mask to only the selected top-K
        expert_outs = torch.stack(
            [exp(moe_in) for exp in self.experts], dim=1
        )  # (B, n_experts, d)

        # Scatter top-K weights
        B, d = expert_outs.shape[0], expert_outs.shape[2]
        fused = torch.zeros(B, d, device=moe_in.device, dtype=moe_in.dtype)
        for k in range(self.top_k):
            idx = topk_idx[:, k]          # (B,)
            w = topk_vals[:, k].unsqueeze(-1)  # (B, 1)
            selected = expert_outs[torch.arange(B), idx, :]  # (B, d)
            fused += w * selected

        fused = self.out_norm(fused)

        return fused, gate_probs


# ─────────────────────────────────────────────────────────────
# Dataset Embedding (for label harmonization / calibration)
# ─────────────────────────────────────────────────────────────
class DatasetEmbedding(nn.Module):
    """
    Adds a small learnable bias vector to the fused representation
    conditioned on which dataset the sample came from (IEMOCAP=0, MELD=1).

    This allows the network to calibrate for dataset-specific recording
    artifacts (microphone quality, language register, label conventions)
    without hard-coding those artifacts into the emotion encoders.
    """

    def __init__(self, num_datasets: int, d_model: int):
        super().__init__()
        # One learnable vector per dataset; added as a residual bias
        self.embedding = nn.Embedding(num_datasets, d_model)
        nn.init.zeros_(self.embedding.weight)  # start as identity transform

    def forward(self, fused: torch.Tensor, dataset_ids: torch.Tensor):
        """
        Args:
            fused:       (B, d_model)
            dataset_ids: (B,) — 0 for IEMOCAP, 1 for MELD
        Returns:
            calibrated: (B, d_model)
        """
        bias = self.embedding(dataset_ids)  # (B, d_model)
        return fused + bias
