import torch
import  torch.nn as nn
import torch.nn.functional as F

from config import *

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.Wq = nn.Linear(d_model, head_size, bias=False)
        self.Wk = nn.Linear(d_model, head_size, bias=False)
        self.Wv = nn.Linear(d_model, head_size, bias=False)
        self.dropout = nn.Dropout(dropout)

        self.register_buffer('tril', torch.tril(torch.ones(context_len, context_len)))

    def forward(self, x, return_weights=False):
        B, T, C = x.shape # batch time, sequence, channels

        Q = self.Wq(x)
        K = self.Wk(x)
        V = self.Wv(x)

        scores = Q @ K.transpose(-2, -1)*(head_size ** -0.5) # (B,T,T)
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float('-inf'))

        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)

        out = weights @ V
        if return_weights:
            return out, weights
        return out

class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleList([Head() for _ in range(n_heads)])
        self.Wo = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, return_weights=False):
        if return_weights:
            outputs, weights = zip(*[head(x, return_weights=True) for head in self.heads])
            out = torch.cat(outputs, dim=-1)
            return out, list(weights)

        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.Wo(out))
        return out

class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)

class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = MultiHeadAttention()
        self.ffn = FeedForward()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        #attention with residual
        x = x + self.attention(self.norm1(x))
        #feed-forward with residual
        x = x +self.ffn(self.norm2(x))
        return x


class GPTLangModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(context_len, d_model)
        self.blocks = nn.Sequential(*[TransformerBlock() for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model, vocab_size)
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, idx, targets = None):
        batch, seq_len = idx.shape # batch is B, seq_len is T

        tok_emb = self.token_embedding(idx)  # (batch, seq_len, d_model)
        pos_emb = self.position_embedding(torch.arange(seq_len, device=idx.device))  # (seq_len, d_model)
        x = tok_emb + pos_emb

        x = self.blocks(x)
        x = self.norm(x)
        logits = self.proj(x)

        if targets is None:
            loss = None
        else:
            batch, seq_len, V = logits.shape
            loss = F.cross_entropy(logits.view(batch*seq_len, V), targets.view(batch*seq_len))

        return logits, loss

    def generate(self, idx, max_tokens, temperature=1.0):
        for _ in range(max_tokens):
            #crop to context window
            # print(f"idx shape: {idx.shape}")
            idx_cond = idx[: ,-min(idx.shape[1], context_len): ]
            # print(f"idx_cond shape: {idx_cond.shape}")
            logits, _ = self(idx_cond)
            #take logits at last position only
            logits = logits[:, -1, :]           # (B, vocab_size)
            logits = logits / temperature
            probs = F.softmax(logits, dim=-1)   # (B, vocab_size)
            next_token = torch.multinomial(probs, num_samples =1) # (B, 1)
            # print(f"idx shape: {idx.shape}")
            # print(f"logits shape: {logits.shape}")
            # print(f"logits sliced: {logits[..., :-1, :].shape}")
            # print(f"next_token shape: {next_token.shape}")
            idx = torch.cat([idx, next_token], dim=1)  # append to sequence
            # break
        return idx

# if __name__ == '__main__':
#     model = GPTLangModel()
#     print(f"Device: {device}")
#
#     #count total parameters
#     total_params = sum(p.numel() for p in model.parameters())
#     print(f"Total parameters: {total_params}")
#
#     #test forward pass with dummy input
#     dummy_input = torch.zeros((2,10), dtype=torch.long)
#     logits, loss = model(dummy_input)
#     print(f"input shape: {dummy_input.shape}")
#     print(f"output shape: {logits.shape}")
#     print(f"loss: {loss}")