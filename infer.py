import json, torch
from functools import lru_cache
from pathlib import Path
from model import GPT, generate, chat_prompt


@lru_cache(maxsize=2)
def load(kind):
    if kind not in ("chat", "base"):
        raise ValueError("Invalid model")
    torch.set_num_threads(2)
    model = GPT()
    model.load_state_dict(
        torch.load(kind + ".pt", map_location="cpu", weights_only=True)
    )
    return model.eval()


def respond(body):
    text = body["text"].strip()
    if not text or len(text.encode()) > 80:
        raise ValueError("Enter 1 to 80 bytes.")
    kind = body["mode"]
    return {
        "answer": generate(
            load(kind),
            chat_prompt(text) if kind == "chat" else text,
            110,
            0 if kind == "chat" else 0.75,
        )
    }


if __name__ == "__main__":
    report = json.loads(Path("results.json").read_text())
    tests = [
        ("Which animal is late?", "The White Rabbit."),
        ("Who wrote the book?", "Lewis Carroll."),
        ("What is the name of this place?", "Wonderland."),
        ("Who has a grin?", "The Cheshire Cat."),
        ("What did Alice sip?", "A mysterious potion."),
        ("Who likes tea?", "The Mad Hatter."),
    ]
    report["unseen"] = [
        (q, a, respond({"text": q, "mode": "chat"})["answer"]) for q, a in tests
    ]
    print(report["unseen"])
    Path("public/run.js").write_text("window.run=" + json.dumps(report) + ";")
