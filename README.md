# Ember

[![CI](https://github.com/AnishChinnam/ember-gpt/actions/workflows/verify.yml/badge.svg)](https://github.com/AnishChinnam/ember-gpt/actions/workflows/verify.yml)

**Ember is a byte-level transformer trained from random weights in PyTorch.** Validation loss fell from 5.74 to 1.56 nats per byte in 1,200 steps. It reproduced 12 of 12 training answers but only 1 of 6 reworded prompts, so the study focuses on that gap between memorization and generalization.

**12/12 on training questions. 1/6 on unseen phrasing.** Both LoRA and full tuning reached the same result. [Experiment data](ablation.json)

## Does new wording survive a change of seed?

[Prompts, predictions and scores](seed-results.json) · [Reproduction script](seed_study.py)

Run `python seed_study.py` with the same base checkpoint. I withheld the author and late character from QA training, leaving ten pairs. Full tuning and rank-8 LoRA each used 260 updates with six randomly sampled examples per step. Values are exact matches, mean ± sample standard deviation over seeds 41, 42 and 43. The deterministic nearest-question baseline uses Python SequenceMatcher and copies the nearest training answer.

| Method | Training /10 | Reworded /4 | Withheld /4 |
|---|---:|---:|---:|
| Nearest question | 10 | 3 | 0 |
| Full tuning | 10 ± 0 | 1.33 ± 0.58 | 0 ± 0 |
| LoRA | 10 ± 0 | 1 ± 0 | 0 ± 0 |

The simple baseline won on rewordings. Four withheld questions cover just two facts, each asked twice. Those facts may occur in pretraining. Seeds vary tuning only. The original 12-question run below used a different split.


[Download the verified weights and model card on Hugging Face](https://huggingface.co/BhanuAC/ember-gpt)

[Watch the short walkthrough](docs/walkthrough.mp4)

```mermaid
flowchart LR
    Book --> Bytes --> Decoder --> Checkpoint --> Browser
```

[Open the interactive demo](https://anishchinnam.github.io/ember-gpt/) · Live browser inference and local PyTorch inference.

A byte-level GPT trained from random weights on [Alice’s Adventures in Wonderland](https://www.gutenberg.org/ebooks/11). Explore the learning curve and test the difference between memorization and generalization.

## Reproduce with Python 3.11

    python -m pip install -r requirements.txt
    python train.py
    python infer.py
    python -m unittest
    node test_web.cjs
    python serve.py

`node test_web.cjs` (Node 22) runs the browser decoder in `public/worker.js` on all 18 recorded prompts and checks that it reproduces the PyTorch answers exactly.

Open http://127.0.0.1:8762/ for live inference. The public directory also works as a static report. Training downloads the book using curl and records its SHA-256 in results.json. Checkpoints and corpus stay local.

## Experiment

The decoder uses two causal blocks, four attention heads, width 96 and a 96-byte context. After 1,200 pretraining steps the validation cross-entropy fell from 5.735 to 1.5592 nats per byte on sampled windows from the last 10% of the text. One book and one seed limit what this tells us about new text.

260 additional steps fit 12 question-answer pairs. Greedy decoding matched 12 training answers exactly but only 1 of 6 reworded prompts. This is a study of memorization. It cannot reliably answer open-ended questions. The site exposes the misses so you can inspect them directly. Local CPU timing varies by machine.

### Reproduce the comparison

Run `python experiments.py` after the baseline. The 300-step depth sweep supports automatic mixed precision on CUDA and atomic checkpoints every 50 updates. Use `python experiments.py --resume` to continue that sweep. The separate 64-merge BPE experiment encoded 15,110 validation bytes as 9,307 tokens. The deployed model still uses bytes.

[Experiment results](ablation.json) cover 1, 2 and 3 decoder blocks on CPU and rank-8 LoRA vs full answer tuning. LoRA used 12,040 trainable weights compared with 282,113 for full tuning. Both scored 12/12 on training examples and 1/6 on unseen phrasing. Single-seed comparisons are exploratory.

Run `python export_web.py` to refresh the browser worker tensors. Key/value caches reset when learned position embeddings shift at the context boundary. [Model card](MODEL_CARD.md). Install safetensors and huggingface_hub for `python publish_model.py` to create the weights archive. Explicit publication requires --publish USER/REPO and an authenticated Hugging Face account.

## Publishing the site

The gh-pages branch holds a copy of `public/` at its root and nothing else. After CI passes on main:

    git worktree add ../ember-pages gh-pages
    rsync -a --delete --exclude .git public/ ../ember-pages/
    git -C ../ember-pages add -A
    git -C ../ember-pages commit -m "Publish site from main"
    git -C ../ember-pages push origin gh-pages
    git worktree remove ../ember-pages
