import torch
import torch.nn as nn


class NumericalFeatureTokenizer(nn.Module):
    def __init__(self, n_features, d_token, use_bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_features, d_token))
        self.bias = nn.Parameter(torch.empty(n_features, d_token)) if use_bias else None
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x):
        tokens = x.unsqueeze(-1) * self.weight.unsqueeze(0)
        if self.bias is not None:
            tokens = tokens + self.bias.unsqueeze(0)
        return tokens


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_token,
        n_heads,
        d_ffn,
        attn_dropout=0.1,
        ffn_dropout=0.1,
        residual_dropout=0.0,
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(d_token)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_token,
            num_heads=n_heads,
            dropout=attn_dropout,
            batch_first=True,
        )
        self.dropout1 = nn.Dropout(residual_dropout)

        self.norm2 = nn.LayerNorm(d_token)
        self.ffn = nn.Sequential(
            nn.Linear(d_token, d_ffn),
            nn.GELU(),
            nn.Dropout(ffn_dropout),
            nn.Linear(d_ffn, d_token),
        )
        self.dropout2 = nn.Dropout(residual_dropout)

    def forward(self, x):
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm, need_weights=False)
        x = x + self.dropout1(attn_out)

        x_norm = self.norm2(x)
        ffn_out = self.ffn(x_norm)
        x = x + self.dropout2(ffn_out)
        return x


class FTTransformer(nn.Module):
    def __init__(
        self,
        n_features,
        num_classes,
        d_token=64,
        n_layers=3,
        n_heads=4,
        d_ffn=128,
        attn_dropout=0.1,
        ffn_dropout=0.1,
        residual_dropout=0.0,
        embed_dropout=0.05,
        use_feature_bias=True,
        use_cls_token=True,
        cls_head_hidden_dims=(128, 64),
        cls_head_dropout=0.2,
    ):
        super().__init__()

        if d_token % n_heads != 0:
            raise ValueError("d_token must be divisible by n_heads.")

        self.use_cls_token = use_cls_token

        self.tokenizer = NumericalFeatureTokenizer(
            n_features=n_features,
            d_token=d_token,
            use_bias=use_feature_bias,
        )

        self.cls_token = (
            nn.Parameter(torch.zeros(1, 1, d_token)) if use_cls_token else None
        )

        n_tokens = n_features + (1 if use_cls_token else 0)

        self.pos_embedding = nn.Parameter(torch.zeros(1, n_tokens, d_token))
        self.embed_dropout = nn.Dropout(embed_dropout)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_token=d_token,
                    n_heads=n_heads,
                    d_ffn=d_ffn,
                    attn_dropout=attn_dropout,
                    ffn_dropout=ffn_dropout,
                    residual_dropout=residual_dropout,
                )
                for _ in range(n_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(d_token)

        head_layers = []
        prev_dim = d_token

        for h in cls_head_hidden_dims:
            head_layers.extend(
                [
                    nn.Linear(prev_dim, h),
                    nn.ReLU(),
                    nn.Dropout(cls_head_dropout),
                ]
            )
            prev_dim = h

        head_layers.append(nn.Linear(prev_dim, num_classes))
        self.head = nn.Sequential(*head_layers)

        self.reset_parameters()

    def reset_parameters(self):
        if self.cls_token is not None:
            nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.pos_embedding, std=0.02)

    def forward(self, x):
        tokens = self.tokenizer(x)

        if self.use_cls_token:
            cls = self.cls_token.expand(x.size(0), -1, -1)
            tokens = torch.cat([cls, tokens], dim=1)

        tokens = tokens + self.pos_embedding
        tokens = self.embed_dropout(tokens)

        for block in self.blocks:
            tokens = block(tokens)

        tokens = self.final_norm(tokens)

        if self.use_cls_token:
            x = tokens[:, 0, :]
        else:
            x = tokens.mean(dim=1)

        return self.head(x)