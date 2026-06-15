import torch
import torch.nn as nn


def _mask_attention_scores(attn: torch.Tensor, valid: torch.Tensor = None) -> torch.Tensor:
    """Mask invalid keys while keeping at least one key open per row."""
    if valid is None:
        return attn

    key_invalid = ~valid.to(device=attn.device, dtype=torch.bool)
    if key_invalid.ndim != 2:
        raise ValueError(f'valid must be [B, N], got {tuple(key_invalid.shape)}')

    key_invalid = key_invalid.clone()
    all_blocked = key_invalid.all(dim=-1)
    if bool(all_blocked.any()):
        key_invalid[all_blocked, 0] = False
    return attn.masked_fill(key_invalid[:, None, None, :], float('-inf'))


def _zero_invalid_queries(out: torch.Tensor, valid: torch.Tensor = None) -> torch.Tensor:
    if valid is None:
        return out
    return out.masked_fill(~valid.to(device=out.device, dtype=torch.bool).unsqueeze(-1), 0.0)


class RoPE(nn.Module):
    def __init__(self, d_head: int):
        super().__init__()
        half  = d_head // 2
        theta = 1.0 / (10000 ** (torch.arange(half).float() / half))
        self.register_buffer('theta', theta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N   = x.shape[2]
        pos = torch.arange(N, device=x.device).float()
        ang = pos.unsqueeze(1) * self.theta.unsqueeze(0)
        sin = ang.sin()[None, None]
        cos = ang.cos()[None, None]
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack([x1*cos - x2*sin, x1*sin + x2*cos], dim=-1).flatten(-2)


class TimeAttentionBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_head  = cfg.d_model // cfg.n_heads
        self.causal  = cfg.causal
        self.norm1  = nn.LayerNorm(cfg.d_model)
        self.norm2  = nn.LayerNorm(cfg.d_model)
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.rope   = RoPE(self.d_head)
        self.drop   = nn.Dropout(cfg.dropout)
        self.ffn    = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.ffn_dim), nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.ffn_dim, cfg.d_model), nn.Dropout(cfg.dropout),
        )

    def _self_attn(self, x, horizon_start: int = None, valid: torch.Tensor = None):
        B, N, D = x.shape
        H, d    = self.n_heads, self.d_head
        q = self.q_proj(x).reshape(B, N, H, d).transpose(1, 2)
        k = self.k_proj(x).reshape(B, N, H, d).transpose(1, 2)
        v = self.v_proj(x).reshape(B, N, H, d).transpose(1, 2)
        q, k = self.rope(q), self.rope(k)
        attn = (q @ k.transpose(-2, -1)) * (d ** -0.5)
        if self.causal:
            # Context query는 causal을 유지하고, horizon query만 horizon block 전체를 볼 수 있게 한다.
            causal_mask = torch.triu(torch.ones(N, N, device=x.device, dtype=torch.bool), diagonal=1)
            if horizon_start is not None and 0 <= horizon_start < N:
                causal_mask[horizon_start:, :] = False
            attn = attn.masked_fill(causal_mask[None, None], float('-inf'))
        attn = _mask_attention_scores(attn, valid)
        attn = self.drop(attn.softmax(-1))
        out = self.o_proj((attn @ v).transpose(1, 2).reshape(B, N, D))
        return _zero_invalid_queries(out, valid)

    def forward(self, x, horizon_start: int = None, valid_patch: torch.Tensor = None):
        B, C, N, D = x.shape
        h = x.reshape(B*C, N, D)
        valid = valid_patch.reshape(B*C, N) if valid_patch is not None else None
        attn_h = self._self_attn(self.norm1(h), horizon_start=horizon_start, valid=valid)
        h = h + attn_h
        h = h + self.ffn(self.norm2(h))
        h = _zero_invalid_queries(h, valid)
        return h.reshape(B, C, N, D)


class AttentionBlock(nn.Module):
    def __init__(self, d, h, f, dp=0.1):
        super().__init__()
        self.n1   = nn.LayerNorm(d)
        self.n2   = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, h, dropout=dp, batch_first=True)
        self.ffn  = nn.Sequential(nn.Linear(d,f), nn.GELU(), nn.Dropout(dp),
                                   nn.Linear(f,d), nn.Dropout(dp))

    def forward(self, x, valid: torch.Tensor = None):
        x_n1 = self.n1(x)   # 한 번만 계산 → Q, K, V에 재사용 (DDP 중복 gradient 방지)
        key_padding_mask = None
        if valid is not None:
            key_padding_mask = ~valid.to(device=x.device, dtype=torch.bool)
            key_padding_mask = key_padding_mask.clone()
            all_blocked = key_padding_mask.all(dim=-1)
            if bool(all_blocked.any()):
                key_padding_mask[all_blocked, 0] = False
        h, _ = self.attn(x_n1, x_n1, x_n1,
                         key_padding_mask=key_padding_mask,
                         need_weights=False)
        h = _zero_invalid_queries(h, valid)
        out = x + h + self.ffn(self.n2(x + h))
        return _zero_invalid_queries(out, valid)


class SpatialAttentionBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.block = AttentionBlock(cfg.d_model, cfg.n_heads, cfg.ffn_dim, cfg.dropout)

    def forward(self, x, valid_patch: torch.Tensor = None):
        B, C, N, D = x.shape
        h = x.permute(0, 2, 1, 3).reshape(B*N, C, D)
        valid = valid_patch.permute(0, 2, 1).reshape(B*N, C) if valid_patch is not None else None
        out = self.block(h, valid=valid)
        return out.reshape(B, N, C, D).permute(0, 2, 1, 3)


class TransformerEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        period = cfg.time_spatial_ratio + 1
        self.layers = nn.ModuleList([
            TimeAttentionBlock(cfg) if (i%period) < cfg.time_spatial_ratio
            else SpatialAttentionBlock(cfg)
            for i in range(cfg.n_layers)
        ])
        self.norm = nn.LayerNorm(cfg.d_model)
        types = ['T' if isinstance(l, TimeAttentionBlock) else 'S' for l in self.layers]
        print(f"Encoder: {' '.join(types)}")

    def forward(self, x, horizon_start: int = None, valid_patch: torch.Tensor = None):
        for layer in self.layers:
            if isinstance(layer, TimeAttentionBlock):
                x = layer(x, horizon_start=horizon_start, valid_patch=valid_patch)
            else:
                x = layer(x, valid_patch=valid_patch)
        x = self.norm(x)
        if valid_patch is not None:
            x = x.masked_fill(~valid_patch.to(device=x.device, dtype=torch.bool).unsqueeze(-1), 0.0)
        return x
