# MiniGPT — Transformer from Scratch using PyTorch

A small character-level GPT-style language model implemented from scratch using PyTorch.

This project explores the core architecture behind modern Large Language Models (LLMs), including self-attention, causal masking, Transformer blocks, and autoregressive text generation.

## Architecture

- Token Embeddings
- Positional Embeddings
- Masked Multi-Head Self-Attention
- Residual Connections
- Layer Normalization
- Feedforward Neural Network
- Linear Language Modeling Head

## Model Configuration

| Parameter | Value |
|---|---:|
| Embedding Dimension | 64 |
| Attention Heads | 4 |
| Transformer Blocks | 1 |
| Context Length | 32 |
| Optimizer | AdamW |
| Training Steps | 1,000 |

## Training Results

Training loss decreased from 3.2128 to 0.0825.

The model learned character-level patterns from a small educational text corpus and successfully generated text resembling its training data.

## Sample Generated Text

```text
language models learn patterns from text.
machine learning is interesting.
deep learning uses neural
```

## Technologies

- Python
- PyTorch
- Neural Networks
- Transformers
- Self-Attention

## Run Locally

```bash
pip install torch
python mini_gpt.py
```

## Learning Objectives

- Understand Query, Key and Value.
- Implement scaled dot-product attention.
- Understand causal masking.
- Build a Transformer block.
- Train a character-level language model.
- Implement autoregressive text generation.

## Limitations

This is an educational miniature language model trained on a very small, repetitive dataset. It is not intended for general-purpose text generation.

## Future Improvements

- Add validation loss evaluation.
- Train on a larger text dataset.
- Experiment with multiple Transformer blocks.
- Implement temperature-based text generation.
- Compare different model configurations.

**Built as part of my PyTorch and Generative AI learning journey.**