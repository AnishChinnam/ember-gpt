---
language: en
pipeline_tag: text-generation
tags:
- pytorch
- education
---
# Ember GPT

A 282,113-parameter, 2-block decoder trained from random weights. Context length is 96 UTF-8 bytes. The vocabulary has 256 bytes and an end token. Architecture and generation code are in [Ember](https://github.com/AnishChinnam/ember-gpt).

## Data and intended use

The first 90% of the body of [Alice’s Adventures in Wonderland](https://www.gutenberg.org/ebooks/11) supplied the training text. The remaining 10% supplied validation windows. The model is intended for demonstrations of memorization and decoding. It can emit fragments of the original text and incorrect answers.

## Evaluation

After 1,200 steps, sampled validation cross-entropy was 1.5592 nats per byte. After an additional 260 steps of answer-only tuning, greedy decoding matched 12/12 training answers and 1/6 paraphrases exactly. These small, hand-written sets cannot establish general conversational ability.

Use model.py with base.safetensors or chat.safetensors and safetensors.torch.load_file. The [web demo](https://anishchinnam.github.io/ember-gpt/) loads the chat model as raw float32 tensors with a JSON index. It uses a GELU approximation and may produce different completions.
