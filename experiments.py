"""CPU/CUDA ablations. Run from the repository root, optionally with --resume."""

import json, os, sys, torch
from collections import Counter
from pathlib import Path
from torch import nn
from model import GPT, Block, encode, chat_prompt, generate, END
from train import load_data, pairs
from infer import load


class BPE:
    def __init__(self):
        self.merges = []

    def merge(self, b, p, i):
        out = []
        j = 0
        while j < len(b):
            if tuple(b[j : j + 2]) == p:
                out.append(i)
                j += 2
            else:
                out.append(b[j])
                j += 1
        return out

    def fit(self, b, n=64):
        for i in range(n):
            pair, count = Counter(zip(b, b[1:])).most_common(1)[0]
            if count < 2:
                break
            self.merges.append(pair)
            b = self.merge(b, pair, 257 + i)
        return b

    def encode(self, b):
        for i, p in enumerate(self.merges):
            b = self.merge(b, p, 257 + i)
        return b

    def decode(self, b):
        for i in reversed(range(len(self.merges))):
            b = [k for v in b for k in (self.merges[i] if v == 257 + i else [v])]
        return b


class Adapter(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.base = layer
        self.down = nn.Linear(96, 8, bias=False)
        self.up = nn.Linear(8, layer.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x))


def sizes(depth, data, valid, digest):
    torch.manual_seed(41)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = GPT()
    m.layers = nn.Sequential(
        *[Block() for _ in range(depth)], nn.LayerNorm(96), nn.Linear(96, 257)
    )
    m.to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=0.002)
    scaler = torch.cuda.amp.GradScaler(enabled=device == "cuda")
    path = Path(f"depth-{depth}.pt")
    first = 0
    rng = torch.Generator().manual_seed(11)
    if "--resume" in sys.argv and path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["digest"] != digest:
            raise ValueError("Corpus changed")
        m.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["amp"])
        rng.set_state(state["rng"])
        first = state["step"]

    def batch(src):
        seq = src[
            torch.randint(len(src) - 96, (16, 1), generator=rng) + torch.arange(97)
        ].to(device)
        return nn.functional.cross_entropy(
            m(seq[:, :-1]).flatten(0, 1), seq[:, 1:].flatten()
        )

    for step in range(first, 300):
        opt.zero_grad()
        with torch.autocast(device_type=device, enabled=device == "cuda"):
            loss = batch(data)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if (step + 1) % 50 == 0:
            tmp = path.with_suffix(".tmp.pt")
            torch.save(
                dict(
                    model=m.state_dict(),
                    optimizer=opt.state_dict(),
                    step=step + 1,
                    rng=rng.get_state(),
                    amp=scaler.state_dict(),
                    digest=digest,
                ),
                tmp,
            )
            tmp.replace(path)
    with torch.no_grad():
        return dict(
            depth=depth,
            parameters=sum(p.numel() for p in m.parameters()),
            validation=sum(batch(valid).item() for _ in range(8)) / 8,
            steps=300,
            device=device,
        )


def tune(lora, seed=41, rows=None):
    torch.manual_seed(seed)
    m = GPT()
    m.load_state_dict(load("base").state_dict())
    if lora:
        m.requires_grad_(False)
        for block in m.layers[:2]:
            block.qkv = Adapter(block.qkv)
            block.out = Adapter(block.out)
        m.layers[-1] = Adapter(m.layers[-1])
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=0.001)
    seqs = []
    targets = []
    for q, a in (pairs if rows is None else rows):
        prompt = encode(chat_prompt(q))
        s = prompt + encode(a) + [END]
        seqs.append(torch.tensor(s[:-1]))
        targets.append(torch.tensor([-100] * (len(prompt) - 1) + s[len(prompt) :]))

    def pad(x, v):
        return nn.utils.rnn.pad_sequence(x, batch_first=True, padding_value=v)

    x, y = pad(seqs, END), pad(targets, -100)
    for _ in range(260):
        opt.zero_grad()
        if rows is None:
            inputs, labels = x, y
        else:
            idx = torch.randint(len(rows), (6,))
            inputs, labels = x[idx], y[idx]
        loss = nn.functional.cross_entropy(m(inputs).flatten(0, 1), labels.flatten())
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1)
        opt.step()
    if rows is not None:
        return m.eval()
    tests = json.loads(
        Path("public/run.js").read_text().split("=", 1)[1].rstrip(";\n")
    )["unseen"]

    def score(rows):
        return sum(generate(m, chat_prompt(q)) == a for q, a, *_ in rows)

    return dict(
        method="rank-8 LoRA" if lora else "full",
        trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),
        recall=score(pairs),
        unseen=score(tests),
    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    data, digest = load_data()
    cut = int(0.9 * len(data))
    train, valid = data[:cut], data[cut:]
    codec = BPE()
    codec.fit(train.tolist())
    b = codec.encode(valid.tolist())
    assert codec.decode(b) == valid.tolist()
    report = dict(
        validation_bytes=len(valid),
        bpe_tokens=len(b),
        merges=len(codec.merges),
        sizes=[sizes(d, train, valid, digest) for d in (1, 2, 3)],
        tuning=[tune(v) for v in (False, True)],
    )
    Path("ablation.json").write_text(json.dumps(report, indent=2))
    print(report)
