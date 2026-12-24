# TinyGPT: A Mini Transformer Language Model

A small GPT-style language model built from scratch using Python and PyTorch.

This educational project demonstrates the fundamental pipeline behind modern language models, from text tokenization to autoregressive text generation.

## Features

- SentencePiece BPE tokenizer
- Token encoding and decoding
- Token and positional embeddings
- Transformer blocks with causal self-attention
- Multi-head attention
- Feed-forward neural networks
- Next-token prediction
- Autoregressive text generation

## Technologies

- Python
- PyTorch
- SentencePiece
- NumPy

## Project Structure

```text
TinyGPT/
├── corpus.txt
├── tinygpt_tokenizer.py
├── transformer_blocks.py
├── tokenizer.model
├── tokenizer.vocab
└── tinygpt.pth
```

## Run the Project

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run:

```bash
python tinygpt_tokenizer.py
```

The model trains on the included text corpus and generates text from a prompt.

## Model Configuration

- Embedding dimension: 32
- Transformer layers: 2
- Attention heads: 2
- Context length: 6 tokens
- Training iterations: 1500
- Optimizer: AdamW

## Learning Outcomes

This project demonstrates how tokenization, embeddings, self-attention, transformer blocks, and next-token prediction work together in a GPT-style language model.

**Note:** TinyGPT is a small educational implementation, not a production-ready language model. Its training corpus and model size are intentionally limited.

## Author

Waheed Alam