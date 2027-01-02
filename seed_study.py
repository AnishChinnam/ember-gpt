"""Exact match on seen facts, alternate wording and two withheld QA targets."""

import json
import statistics
from pathlib import Path
import torch
from experiments import tune, pairs, chat_prompt, generate
from difflib import SequenceMatcher


def main():
    torch.set_num_threads(2)
    held = [pairs[1], pairs[2]]
    train = [p for p in pairs if p not in held]
    alt = json.loads(Path("public/run.js").read_text().split("=", 1)[1].rstrip(";\n"))[
        "unseen"
    ]
    groups = {
        "train": train,
        "rephrased": [tuple(a[:2]) for a in alt if a[1] in dict(train).values()],
        "withheld": held + [tuple(a[:2]) for a in alt if a[1] in dict(held).values()],
    }
    assert list(map(len, groups.values())) == [10, 4, 4]

    def nearest(q):
        return max(
            train,
            key=lambda pair: SequenceMatcher(None, q.lower(), pair[0].lower()).ratio(),
        )[1]

    results = {}
    for name in ["Ratcliff-Obershelp", "full", "LoRA"]:
        runs = []
        for seed in [None] if name == "Ratcliff-Obershelp" else [41, 42, 43]:
            if seed:
                model = tune(name == "LoRA", seed, train)
            output = {
                k: [
                    nearest(q) if not seed else generate(model, chat_prompt(q))
                    for q, _ in v
                ]
                for k, v in groups.items()
            }
            scores = {
                k: sum(a == pred for (_, a), pred in zip(v, output[k]))
                for k, v in groups.items()
            }
            runs.append(dict(seed=seed, scores=scores, outputs=output))
        summary = {}
        for k in groups:
            counts = [r["scores"][k] for r in runs]
            summary[k] = [
                round(statistics.mean(counts), 2),
                round(statistics.stdev(counts), 2) if len(counts) > 1 else None,
            ]
        results[name] = dict(runs=runs, mean_and_sample_sd=summary)
        print(name, summary, flush=True)
    Path("seed-results.json").write_text(
        json.dumps(dict(prompts=groups, results=results), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
