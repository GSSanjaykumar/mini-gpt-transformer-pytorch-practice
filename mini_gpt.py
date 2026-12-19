

import torch
import torch.nn as nn
import torch.nn.functional as F

class SelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, block_size):
        super().__init__()

        assert embed_dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)

        self.register_buffer(
            "mask",
            torch.tril(torch.ones(block_size, block_size))
        )

    def forward(self, x):
        B, T, C = x.shape

        qkv = self.qkv(x)

        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)

        scores = scores.masked_fill(
            self.mask[:T, :T] == 0,
            float("-inf")
        )

        weights = F.softmax(scores, dim=-1)

        output = weights @ v

        output = output.transpose(1, 2).contiguous().view(B, T, C)

        return self.proj(output)

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, block_size):
        super().__init__()

        self.ln1 = nn.LayerNorm(embed_dim)
        self.attention = SelfAttention(
            embed_dim, num_heads, block_size
        )

        self.ln2 = nn.LayerNorm(embed_dim)

        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim)
        )

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.ffn(self.ln2(x))

        return x


class MiniGPT(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim=64,
        num_heads=4,
        block_size=32
    ):
        super().__init__()

        self.block_size = block_size

        self.token_embedding = nn.Embedding(
            vocab_size, embed_dim
        )

        self.position_embedding = nn.Embedding(
            block_size, embed_dim
        )

        self.transformer = TransformerBlock(
            embed_dim, num_heads, block_size
        )

        self.ln_final = nn.LayerNorm(embed_dim)

        self.lm_head = nn.Linear(embed_dim, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        token_emb = self.token_embedding(idx)

        positions = torch.arange(T, device=idx.device)
        position_emb = self.position_embedding(positions)

        x = token_emb + position_emb

        x = self.transformer(x)

        x = self.ln_final(x)

        logits = self.lm_head(x)

        loss = None

        if targets is not None:
            B, T, V = logits.shape

            loss = F.cross_entropy(
                logits.reshape(B * T, V),
                targets.reshape(B * T)
            )

        return logits, loss
        
import torch
import torch.nn as nn
import torch.nn.functional as F

# Small educational training corpus
text = (
    "machine learning is interesting. "
    "deep learning uses neural networks. "
    "transformers use attention mechanisms. "
    "language models learn patterns from text. "
) * 100

# Character-level vocabulary
chars = sorted(set(text))

vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

data = torch.tensor(
    [stoi[ch] for ch in text],
    dtype=torch.long
)

# Train/validation split
split = int(0.9 * len(data))

train_data = data[:split]
val_data = data[split:]

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

block_size = 32
batch_size = 32

def get_batch(source):
    ix = torch.randint(
        len(source) - block_size,
        (batch_size,)
    )

    x = torch.stack([
        source[i:i + block_size] for i in ix
    ])

    y = torch.stack([
        source[i + 1:i + block_size + 1] for i in ix
    ])

    return x.to(device), y.to(device)


# Model
model = MiniGPT(
    vocab_size=vocab_size,
    embed_dim=64,
    num_heads=4,
    block_size=block_size
).to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.001
)

# Training
for step in range(1000):
    model.train()

    x, y = get_batch(train_data)

    logits, loss = model(x, y)

    optimizer.zero_grad()
    loss.backward()

    optimizer.step()

    if step % 100 == 0:
        print(
            f"Step {step}: Loss = {loss.item():.4f}"
        )


# Text generation
@torch.no_grad()
def generate(idx, max_new_tokens):
    model.eval()

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]

        logits, _ = model(idx_cond)

        logits = logits[:, -1, :]

        probabilities = F.softmax(logits, dim=-1)

        next_token = torch.multinomial(
            probabilities, num_samples=1
        )

        idx = torch.cat((idx, next_token), dim=1)

    return idx


start = torch.zeros((1, 1), dtype=torch.long).to(device)

generated = generate(start, 100)

result = "".join(
    itos[i] for i in generated[0].tolist()
)

print("\nGenerated text:")
print(result)