"""CoAct-Mem: Shared-weight compact agent model with persistent per-agent GRU memory.

Every agent i maintains its own lightweight 64-d hidden state:
    h_i^t = GRU(h_i^{t-1}, z_i^t)
while ALL parameters theta are shared across the entire population.
Raw FP16 memory footprint for 10,000 agents:
    10,000 * 64 * 2 bytes = 1.28 MB.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn

from src.models.coact_slm import CoActSLM


class CoActMem(nn.Module):
    """Wraps CoAct dual-channel backbone with a lightweight 64-d per-agent GRU memory cell."""

    def __init__(
        self,
        d_model: int = 192,
        n_layers: int = 4,
        n_heads: int = 4,
        mem_dim: int = 64,
        dropout: float = 0.05,
        use_rel_attn: bool = True,
        use_mf: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.mem_dim = mem_dim
        self.backbone = CoActSLM(
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            dropout=dropout,
            use_rel_attn=use_rel_attn,
            use_mf=use_mf,
        )
        # Lightweight GRU cell updating persistent per-agent memory h_i^t
        self.mem_in = nn.Linear(d_model, mem_dim)
        self.mem_gru = nn.GRUCell(mem_dim, mem_dim)
        self.mem_gate = nn.Linear(d_model + mem_dim, d_model)
        self.mem_proj = nn.Linear(mem_dim, d_model)

    def init_memory(self, batch_size: int, n_agents: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.zeros((batch_size, n_agents, self.mem_dim), device=device, dtype=dtype)

    def forward(
        self,
        tokens: torch.Tensor,
        cont: torch.Tensor,
        agent_mask: torch.Tensor,
        peer_idx: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        map_mask: Optional[torch.Tensor] = None,
        mem: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B, N, _ = tokens.shape
        out = self.backbone(tokens, cont, agent_mask, peer_idx, action_mask=action_mask, map_mask=map_mask)
        z = out["hidden"]  # [B, N, d_model]

        if mem is None:
            mem = self.init_memory(B, N, z.device, z.dtype)

        # Update per-agent persistent memory via shared GRUCell
        x_m = torch.tanh(self.mem_in(z)).reshape(B * N, self.mem_dim)
        h_prev = mem.reshape(B * N, self.mem_dim)
        h_new = self.mem_gru(x_m, h_prev).reshape(B, N, self.mem_dim)

        # Gated residual fusion of memory into decision representation
        m_feat = self.mem_proj(h_new)
        g = torch.sigmoid(self.mem_gate(torch.cat([z, h_new], dim=-1)))
        h_fused = z + g * m_feat

        act_logits = self.backbone.action_head(h_fused)
        if action_mask is not None:
            act_logits = act_logits.masked_fill(~action_mask, -1e4)

        return {
            "action_logits": act_logits,
            "intent_logits": self.backbone.intent_head(h_fused),
            "tom_logits": self.backbone.tom_head(h_fused),
            "hidden": h_fused,
            "mem": h_new,
        }
