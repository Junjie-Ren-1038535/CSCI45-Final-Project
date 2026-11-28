
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_config import ModelConfig


class CausalSelfAttention(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()

        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout

        self.qkv = nn.Linear(
            config.n_embd,
            3 * config.n_embd,
            bias=config.bias
        )

        self.proj = nn.Linear(
            config.n_embd,
            config.n_embd,
            bias=config.bias
        )

        self.resid_dropout = nn.Dropout(
            config.dropout
        )

    def forward(self, x):
        B, T, C = x.shape

        q, k, v = self.qkv(x).split(
            self.n_embd,
            dim=2
        )

        head_dim = C // self.n_head

        q = q.view(
            B, T, self.n_head, head_dim
        ).transpose(1, 2)

        k = k.view(
            B, T, self.n_head, head_dim
        ).transpose(1, 2)

        v = v.view(
            B, T, self.n_head, head_dim
        ).transpose(1, 2)

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=(
                self.dropout
                if self.training
                else 0.0
            ),
            is_causal=True
        )

        y = y.transpose(1, 2).contiguous()
        y = y.view(B, T, C)

        return self.resid_dropout(
            self.proj(y)
        )


class MLP(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()

        self.fc = nn.Linear(
            config.n_embd,
            4 * config.n_embd,
            bias=config.bias
        )

        self.proj = nn.Linear(
            4 * config.n_embd,
            config.n_embd,
            bias=config.bias
        )

        self.dropout = nn.Dropout(
            config.dropout
        )

    def forward(self, x):
        x = self.fc(x)
        x = F.gelu(x)
        x = self.proj(x)

        return self.dropout(x)


class TransformerBlock(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()

        self.ln1 = nn.LayerNorm(
            config.n_embd,
            bias=config.bias
        )

        self.attn = CausalSelfAttention(config)

        self.ln2 = nn.LayerNorm(
            config.n_embd,
            bias=config.bias
        )

        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))

        return x


class GPT(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()

        self.config = config

        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.n_embd
        )

        self.position_embedding = nn.Embedding(
            config.block_size,
            config.n_embd
        )

        self.dropout = nn.Dropout(
            config.dropout
        )

        self.blocks = nn.ModuleList([
            TransformerBlock(config)
            for _ in range(config.n_layer)
        ])

        self.ln_f = nn.LayerNorm(
            config.n_embd,
            bias=config.bias
        )

        self.lm_head = nn.Linear(
            config.n_embd,
            config.vocab_size,
            bias=False
        )

        self.apply(self._init_weights)

        # Share token embedding and output weights.
        self.lm_head.weight = (
            self.token_embedding.weight
        )

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

    def forward(self, idx, targets=None):
        B, T = idx.shape

        if T > self.config.block_size:
            raise ValueError(
                "Sequence exceeds context length"
            )

        positions = torch.arange(
            T,
            device=idx.device
        )

        x = (
            self.token_embedding(idx)
            + self.position_embedding(positions)
        )

        x = self.dropout(x)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None

        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(
                    -1, logits.size(-1)
                ),
                targets.reshape(-1)
            )

        return logits, loss

    def num_parameters(self):
        return sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad
        )
