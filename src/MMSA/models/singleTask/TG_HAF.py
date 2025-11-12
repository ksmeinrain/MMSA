"""Text-Guided Hierarchical Adaptive Fusion model.

This module combines text-guided cross-modal refinement (Direction 2)
with a hierarchical, gated fusion strategy (Direction 1) to alleviate
implicit sentiment, modality misalignment, and noisy observations.
"""
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..subNets import BertTextEncoder

__all__ = ["TG_HAF"]


class _SequenceProjector(nn.Module):
    """Project modality sequences into a shared hidden space."""

    def __init__(self, in_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class _TextGuidedRefiner(nn.Module):
    """Refine acoustic / visual features via text-guided attention."""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.out = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

    def forward(
        self,
        text_summary: torch.Tensor,
        modality_seq: torch.Tensor,
        modality_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return refined modality representation and attention weights."""

        query = text_summary.unsqueeze(1)  # (B, 1, H)
        keys = self.key_proj(modality_seq)
        values = self.value_proj(modality_seq)
        key_padding_mask = None
        if modality_mask is not None:
            key_padding_mask = ~modality_mask.bool()
        attn_output, attn_weights = self.attn(
            query, keys, values, key_padding_mask=key_padding_mask, need_weights=True
        )
        # attn_output: (B, 1, H), attn_weights: (B, 1, T)
        attn_output = attn_output.squeeze(1)
        refined = self.out(attn_output)
        attn_scores = attn_weights.squeeze(1)
        if modality_mask is not None:
            attn_scores = attn_scores * modality_mask.float()
        attn_scores = attn_scores / (attn_scores.sum(dim=-1, keepdim=True) + 1e-6)
        return refined, attn_scores


class _PairwiseGatedFusion(nn.Module):
    """Fuse two modality embeddings with adaptive gates."""

    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        gates = torch.sigmoid(self.gate(torch.cat([x, y], dim=-1)))
        fused = gates[:, :1] * x + gates[:, 1:] * y
        return self.norm(fused), gates


class _PairwiseSelector(nn.Module):
    """Select the most reliable pairwise fusion with attention."""

    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        mid_dim = max(hidden_dim // 2, 32)
        self.score = nn.Sequential(
            nn.Linear(hidden_dim, mid_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mid_dim, 1),
        )

    def forward(self, feats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.score(feats)  # (B, 3, 1)
        weights = torch.softmax(logits, dim=1)
        fused = (weights * feats).sum(dim=1)
        return fused, weights.squeeze(-1)


class TG_HAF(nn.Module):
    """Text-guided hierarchical adaptive fusion network."""

    def __init__(self, args) -> None:
        super().__init__()
        self.args = args
        self.use_bert = getattr(args, "use_bert", False)
        if self.use_bert:
            self.text_model = BertTextEncoder(
                use_finetune=getattr(args, "use_finetune", False),
                transformers=getattr(args, "transformers", "bert"),
                pretrained=getattr(args, "pretrained", "bert-base-uncased"),
            )

        hidden_size = getattr(args, "hidden_size", 192)
        self.hidden_size = hidden_size
        refine_dropout = getattr(args, "refine_dropout", 0.1)
        pair_dropout = getattr(args, "pair_dropout", 0.1)
        fusion_dropout = getattr(args, "fusion_dropout", 0.2)
        text_dropout = getattr(args, "text_dropout", 0.1)
        output_dropout = getattr(args, "output_dropout", 0.2)
        num_heads = getattr(args, "num_heads", 4)
        feature_dims = getattr(args, "feature_dims", [768, 74, 35])

        self.text_dropout = nn.Dropout(text_dropout)
        self.text_projector = _SequenceProjector(feature_dims[0], hidden_size, text_dropout)
        self.audio_projector = _SequenceProjector(feature_dims[1], hidden_size, refine_dropout)
        self.video_projector = _SequenceProjector(feature_dims[2], hidden_size, refine_dropout)

        self.audio_refiner = _TextGuidedRefiner(hidden_size, num_heads, refine_dropout)
        self.video_refiner = _TextGuidedRefiner(hidden_size, num_heads, refine_dropout)

        self.text_norm = nn.LayerNorm(hidden_size)
        self.audio_align = nn.Linear(hidden_size, hidden_size)
        self.video_align = nn.Linear(hidden_size, hidden_size)

        self.pair_ta = _PairwiseGatedFusion(hidden_size, pair_dropout)
        self.pair_tv = _PairwiseGatedFusion(hidden_size, pair_dropout)
        self.pair_av = _PairwiseGatedFusion(hidden_size, pair_dropout)
        self.selector = _PairwiseSelector(hidden_size, fusion_dropout)

        self.fusion_transform = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(fusion_dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(fusion_dropout),
        )
        self.output_dropout = nn.Dropout(output_dropout)

        output_dim = args.num_classes if args.train_mode == "classification" else 1
        self.out_proj = nn.Linear(hidden_size, output_dim)
        self.align_weight = getattr(args, "align_weight", 0.2)

    @staticmethod
    def _mask_from_sequence(sequence: torch.Tensor) -> torch.Tensor:
        mask = sequence.abs().sum(dim=-1) > 0
        valid_counts = mask.sum(dim=1)
        if (valid_counts == 0).any():
            idx = (valid_counts == 0).nonzero(as_tuple=False).view(-1)
            mask[idx, 0] = True
        return mask

    @staticmethod
    def _masked_mean(tensor: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask = mask.unsqueeze(-1).float()
        summed = (tensor * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1e-6)
        return summed / denom

    def forward(
        self,
        text: torch.Tensor,
        audio: torch.Tensor,
        video: torch.Tensor,
        *args,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        if self.use_bert:
            attention_mask = text[:, 1, :]
            if (attention_mask.sum(dim=1) == 0).any():
                invalid = (attention_mask.sum(dim=1) == 0).nonzero(as_tuple=False).view(-1)
                attention_mask[invalid, 0] = 1.0
            text_seq = self.text_model(text)
        else:
            attention_mask = text.new_ones(text.size(0), text.size(1))
            text_seq = text

        text_seq = self.text_projector(self.text_dropout(text_seq))
        text_summary = self._masked_mean(text_seq, attention_mask)
        text_summary = self.text_norm(text_summary)

        audio_seq = self.audio_projector(audio)
        video_seq = self.video_projector(video)
        audio_mask = self._mask_from_sequence(audio)
        video_mask = self._mask_from_sequence(video)

        audio_refined, audio_att = self.audio_refiner(text_summary, audio_seq, audio_mask)
        video_refined, video_att = self.video_refiner(text_summary, video_seq, video_mask)

        fusion_ta, gates_ta = self.pair_ta(text_summary, audio_refined)
        fusion_tv, gates_tv = self.pair_tv(text_summary, video_refined)
        fusion_av, gates_av = self.pair_av(audio_refined, video_refined)

        pair_stack = torch.stack([fusion_ta, fusion_tv, fusion_av], dim=1)
        fused_global, pair_weights = self.selector(pair_stack)
        fused_repr = self.fusion_transform(fused_global)
        logits = self.out_proj(self.output_dropout(fused_repr))

        align_loss = F.mse_loss(self.audio_align(audio_refined), text_summary)
        align_loss = align_loss + F.mse_loss(self.video_align(video_refined), text_summary)
        align_loss = align_loss * 0.5  # average two terms

        res: Dict[str, torch.Tensor] = {
            "Feature_t": text_summary,
            "Feature_a": audio_refined,
            "Feature_v": video_refined,
            "Feature_f": fused_repr,
            "M": logits,
            "align_loss": align_loss,
        }

        # Optional diagnostics kept for potential analysis callers.
        res["attention_audio"] = audio_att
        res["attention_video"] = video_att
        res["pair_weights"] = pair_weights
        res["gate_ta"] = gates_ta
        res["gate_tv"] = gates_tv
        res["gate_av"] = gates_av
        return res
