import csv, time, json, hashlib, subprocess, os
from pathlib import Path
from model import GPT, CONTEXT, END, encode, generate, chat_prompt
import torch
from torch.nn import functional as F

pairs = [
    ("Who is Alice?", "A curious girl."),
    ("Who wrote Alice?", "Lewis Carroll."),
    ("Who is late?", "The White Rabbit."),
    ("What does Alice follow?", "A white rabbit."),
    ("Who loves tea?", "The Mad Hatter."),
    ("Who smiles?", "The Cheshire Cat."),
    ("What is the setting?", "Wonderland."),
    ("What does Alice drink?", "A mysterious potion."),
    ("What does Alice eat?", "A little cake."),
    ("Who rules Wonderland?", "The Queen of Hearts."),
    ("Hello", "Hello, Alice!"),
    ("Where are we?", "In Wonderland."),
]


def load_data():
    path = Path("alice.txt")
    if not path.exists():
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "https://www.gutenberg.org/cache/epub/11/pg11.txt",
                "-o",
                str(path),
            ],
            check=True,
        )
    raw = (
        path.read_text()
        .split("*** START OF")[1]
        .split("\n", 1)[1]
        .split("*** END OF")[0]
    )
    return torch.tensor(encode(raw)), hashlib.sha256(path.read_bytes()).hexdigest()


def train():
    torch.manual_seed(41)
    torch.set_num_threads(4)
    device = os.getenv("DEVICE", "cpu")
    steps = int(os.getenv("STEPS", "1200"))
    data, digest = load_data()
    split = int(0.9 * len(data))
    train_data, valid = data[:split], data[split:]
    model = GPT().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)

    def batch(source):
        i = torch.randint(len(source) - CONTEXT, (16, 1))
        seq = source[i + torch.arange(CONTEXT + 1)].to(device)
        return seq[:, :-1], seq[:, 1:]

    def loss(x, y):
        return F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100)

    def step(x, y):
        opt.zero_grad()
        error = loss(x, y)
        error.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        opt.step()

    fixed = [[batch(src) for _ in range(5)] for src in (train_data, valid)]
    start = time.monotonic()
    points = []
    for i in range(steps + 1):
        if i % 100 == 0 or i == steps:
            with torch.no_grad():
                point = [i] + [
                    round(sum(loss(*b).item() for b in group) / len(group), 4)
                    for group in fixed
                ]
            print(point, flush=True)
            points.append(point)
        if i < steps:
            step(*batch(train_data))
    seconds = time.monotonic() - start
    model.cpu()
    torch.save(model.state_dict(), "base.pt")
    torch.manual_seed(321)
    sample = generate(model, "Alice ", 140, 0.75)
    model.to(device)
    seqs = []
    for q, a in pairs:
        prompt = encode(chat_prompt(q))
        seq = prompt + encode(a) + [END]
        seqs.append((seq, len(prompt)))
    n = max(len(s) for s, _ in seqs)
    x = torch.tensor([s + [END] * (n - len(s)) for s, _ in seqs], device=device)
    y = torch.tensor(
        [[-100] * (k - 1) + s[k:] + [-100] * (n - len(s)) for s, k in seqs],
        device=device,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    for _ in range(260):
        step(x[:, :-1], y)
    model.cpu().eval()
    torch.save(model.state_dict(), "chat.pt")
    answers = [(q, a, generate(model, chat_prompt(q))) for q, a in pairs]
    report = dict(
        points=points,
        parameters=sum(p.numel() for p in model.parameters()),
        device=device,
        sha256=digest,
        train_bytes=split,
        validation_bytes=len(valid),
        pretrain_seconds=round(seconds, 1),
        total_seconds=round(time.monotonic() - start, 1),
        sample=sample,
        training_examples=answers,
        recall=sum(a == out for q, a, out in answers),
    )
    Path("results.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    train()
