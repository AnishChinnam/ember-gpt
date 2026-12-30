# Ember

[Open the interactive demo](https://anishchinnam.github.io/ember-gpt/) · Recorded examples online, live inference locally.

A byte-level GPT trained from random weights on [Alice’s Adventures in Wonderland](https://www.gutenberg.org/ebooks/11). Explore the learning curve and test the difference between memorization and generalization.

## Reproduce with Python 3.11

    python -m pip install -r requirements.txt
    python train.py
    python infer.py
    python -m unittest
    python serve.py

Open http://127.0.0.1:8762/ for live inference. The public directory also works as a static report. Training downloads the book using curl and records its SHA-256 in results.json. Checkpoints and corpus stay local.

## Experiment

The decoder uses two causal blocks, four attention heads, width 96 and a 96-byte context. After 1,200 pretraining steps the validation cross-entropy fell from 5.735 to 1.5592 nats per byte on sampled windows from the last 10% of the text. One book and one seed limit what this tells us about new text.

260 additional steps fit 12 question-answer pairs. Greedy decoding matched 12 training answers exactly but only 1 of 6 reworded prompts. This is a study of memorization. It cannot reliably answer open-ended questions. The site exposes the misses so you can inspect them directly. Local CPU timing varies by machine.
