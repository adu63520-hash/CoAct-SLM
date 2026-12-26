"""CoAct-SLM: Dual-Channel Cooperative Multi-Agent SLM + Published Baselines.

Key architectural components:
  - 4-segment structured token encoder: [CTX | SELF | PEER | TEAM] + 8 continuous scalars
  - Dual-Channel Cooperative Block:
      (1) Sparse Top-K Relational Attention (targeted yield/assist/reciprocity)
      (2) Global Mean-Field Summary (O(N) permutation-invariant load/density context)
  - Three factorized heads: Action (6), Intent/Message (8), Teammate Belief/ToM (6)
  - Native Masked Agent Prediction (MAP) support via learnable mask token
"""

from __future__ import annotations

from typing import Dict, Optional
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.envs import DISCRETE_FIELD_SIZES, CONT_DIM, NUM_ACTIONS, NUM_INTENTS


class StructuredStateEncoder(nn.Module):
    """Encodes [B, N, 12] discrete tokens + [B, N, 8] continuous scalars into [B, N, D]."""

    def __init__(self, d_model: int = 192, dropout: float = 0.05):
        super().__init__()
        self.d_model = d_model
        # Per-field embeddings fused linearly -> compact, fast, zero vocabulary collisions
        self.field_embs = nn.ModuleList([nn.Embedding(sz, d_model // 4) for sz in DISCRETE_FIELD_SIZES])
        self.disc_proj = nn.Linear((d_model // 4) * len(DISCRETE_FIELD_SIZES), d_model)
        self.cont_proj = nn.Sequential(
            nn.Linear(CONT_DIM, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.mask_token, std=0.02)

    def forward(
        self,
        tokens: torch.Tensor,
        cont: torch.Tensor,
        map_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        embs = [emb(tokens[..., i]) for i, emb in enumerate(self.field_embs)]
        x_d = self.disc_proj(torch.cat(embs, dim=-1))
        x_c = self.cont_proj(cont)
        x = self.norm(x_d + x_c)
        if map_mask is not None:
            # Replace masked agents' local representation with [MASK] token
            x = torch.where(map_mask.unsqueeze(-1), self.mask_token.expand_as(x), x)
        return self.drop(x)


class DualChannelCoopBlock(nn.Module):
    """Combines Sparse Top-K Relational Attention + Global Mean-Field Fusion."""

    def __init__(self, d_model: int = 192, n_heads: int = 4, dropout: float = 0.05, use_rel_attn: bool = True, use_mf: bool = True):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_rel_attn = use_rel_attn
        self.use_mf = use_mf

        self.norm1 = nn.LayerNorm(d_model)
        if use_rel_attn:
            self.q_proj = nn.Linear(d_model, d_model)
            self.k_proj = nn.Linear(d_model, d_model)
            self.v_proj = nn.Linear(d_model, d_model)
            self.o_proj = nn.Linear(d_model, d_model)

        if use_mf:
            self.mf_proj = nn.Linear(d_model, d_model)
            self.mf_gate = nn.Linear(d_model * 2, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 3, d_model),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        agent_mask: torch.Tensor,
        peer_idx: torch.Tensor,
    ) -> torch.Tensor:
        """
        x: [B, N, D]
        agent_mask: [B, N] bool
        peer_idx: [B, N, K] int64
        """
        h = self.norm1(x)
        B, N, D = h.shape
        delta = torch.zeros_like(x)

        if self.use_rel_attn:
            K = peer_idx.shape[-1]
            # Gather top-K peer embeddings: [B, N, K, D]
            flat_idx = peer_idx.reshape(B, N * K)
            idx_exp = flat_idx.unsqueeze(-1).expand(-1, -1, D)
            peers = torch.gather(h, dim=1, index=idx_exp).reshape(B, N, K, D)
            peer_valid = torch.gather(agent_mask, dim=1, index=flat_idx).reshape(B, N, K)

            q = self.q_proj(h).view(B, N, 1, self.n_heads, self.head_dim)
            k = self.k_proj(peers).view(B, N, K, self.n_heads, self.head_dim)
            v = self.v_proj(peers).view(B, N, K, self.n_heads, self.head_dim)

            attn = (q * k).sum(dim=-1) / math.sqrt(self.head_dim)  # [B, N, K, H]
            attn = attn.masked_fill(~peer_valid.unsqueeze(-1), -1e4)
            w = F.softmax(attn, dim=2)
            out = (w.unsqueeze(-1) * v).sum(dim=2).reshape(B, N, D)
            delta = delta + self.drop(self.o_proj(out))

        if self.use_mf:
            am = agent_mask.unsqueeze(-1).float()
            mf = (F.silu(self.mf_proj(h)) * am).sum(dim=1, keepdim=True) / am.sum(dim=1, keepdim=True).clamp_min(1.0)
            mf_exp = mf.expand(-1, N, -1)
            gate = torch.sigmoid(self.mf_gate(torch.cat([h, mf_exp], dim=-1)))
            delta = delta + self.drop(gate * mf_exp)

        x = x + delta
        x = x + self.ffn(self.norm2(x))
        return x


class CoActSLM(nn.Module):
    """Unified Context-Reactive & Cooperative Multi-Agent Small Language Model."""

    def __init__(
        self,
        d_model: int = 192,
        n_layers: int = 4,
        n_heads: int = 4,
        dropout: float = 0.05,
        use_rel_attn: bool = True,
        use_mf: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.encoder = StructuredStateEncoder(d_model=d_model, dropout=dropout)
        self.blocks = nn.ModuleList([
            DualChannelCoopBlock(
                d_model=d_model,
                n_heads=n_heads,
                dropout=dropout,
                use_rel_attn=use_rel_attn,
                use_mf=use_mf,
            )
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.action_head = nn.Linear(d_model, NUM_ACTIONS)
        self.intent_head = nn.Linear(d_model, NUM_INTENTS)
        self.tom_head = nn.Linear(d_model, NUM_ACTIONS)

    def forward(
        self,
        tokens: torch.Tensor,
        cont: torch.Tensor,
        agent_mask: torch.Tensor,
        peer_idx: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        map_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        h = self.encoder(tokens, cont, map_mask=map_mask)
        for blk in self.blocks:
            h = blk(h, agent_mask=agent_mask, peer_idx=peer_idx)
        h = self.final_norm(h)
        act_logits = self.action_head(h)
        if action_mask is not None:
            act_logits = act_logits.masked_fill(~action_mask, -1e4)
        return {
            "action_logits": act_logits,
            "intent_logits": self.intent_head(h),
            "tom_logits": self.tom_head(h),
            "hidden": h,
        }


class SingleAgentMLP(nn.Module):
    """Classic single-agent MLP behavioral cloning baseline (no peer interaction)."""

    def __init__(self, d_model: int = 192, dropout: float = 0.05):
        super().__init__()
        self.encoder = StructuredStateEncoder(d_model=d_model, dropout=dropout)
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.action_head = nn.Linear(d_model, NUM_ACTIONS)
        self.intent_head = nn.Linear(d_model, NUM_INTENTS)
        self.tom_head = nn.Linear(d_model, NUM_ACTIONS)

    def forward(
        self,
        tokens: torch.Tensor,
        cont: torch.Tensor,
        agent_mask: torch.Tensor,
        peer_idx: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        map_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        h = self.net(self.encoder(tokens, cont, map_mask=map_mask))
        act_logits = self.action_head(h)
        if action_mask is not None:
            act_logits = act_logits.masked_fill(~action_mask, -1e4)
        return {
            "action_logits": act_logits,
            "intent_logits": self.intent_head(h),
            "tom_logits": self.tom_head(h),
            "hidden": h,
        }


class MeanFieldOnlyNet(CoActSLM):
    """Mean-Field-only baseline (Yang et al., 2018 style; no sparse relational attention)."""

    def __init__(self, d_model: int = 192, n_layers: int = 4, dropout: float = 0.05):
        super().__init__(
            d_model=d_model,
            n_layers=n_layers,
            n_heads=4,
            dropout=dropout,
            use_rel_attn=False,
            use_mf=True,
        )


def build_model(name: str, d_model: int = 192, n_layers: int = 4, n_heads: int = 4) -> nn.Module:
    if name == "mlp_bc":
        return SingleAgentMLP(d_model=d_model)
    if name == "sft_transformer":
        return CoActSLM(d_model=d_model, n_layers=n_layers, n_heads=n_heads, use_rel_attn=False, use_mf=False)
    if name == "mf_only":
        return MeanFieldOnlyNet(d_model=d_model, n_layers=n_layers)
    if name == "coact_slm":
        return CoActSLM(d_model=d_model, n_layers=n_layers, n_heads=n_heads, use_rel_attn=True, use_mf=True)
    raise ValueError(f"Unknown model name: {name}")
