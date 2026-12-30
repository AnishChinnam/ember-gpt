"""A byte-level, decoder-only transformer. No pretrained weights."""

import torch
from torch import nn
from torch.nn import functional as F

CONTEXT, WIDTH, HEADS = 96, 96, 4
END = 256


def encode(text):
    return list(text.encode("utf-8"))


def decode(ids):
    return bytes(i for i in ids if i != END).decode("utf8", "replace")


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.before = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.ff = nn.Sequential(
            nn.LayerNorm(WIDTH),
            nn.Linear(WIDTH, 4 * WIDTH),
            nn.GELU(),
            nn.Linear(4 * WIDTH, WIDTH),
        )

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = (
            self.qkv(self.before(x))
            .view(b, t, 3, HEADS, c // HEADS)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(b, t, c))
        return x + self.ff(x)


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(257, WIDTH)
        self.position = nn.Embedding(CONTEXT, WIDTH)
        self.layers = nn.Sequential(
            Block(), Block(), nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 257)
        )

    def forward(self, ids):
        return self.layers(
            self.token(ids)
            + self.position(torch.arange(ids.size(1), device=ids.device))
        )


@torch.inference_mode()
def generate(model, prompt, limit=80, temperature=0):
    context = encode(prompt)
    if not context:
        raise ValueError("Enter a prompt")
    result = []
    for _ in range(limit):
        logits = model(torch.tensor([context[-CONTEXT:]]))[0, -1]
        i = int(
            torch.multinomial((logits / temperature).softmax(-1), 1)
            if temperature
            else logits.argmax()
        )
        if i == END:
            break
        context.append(i)
        result.append(i)
    return decode(result)


def chat_prompt(question):
    return "Q: " + question.strip() + "\nA: "
