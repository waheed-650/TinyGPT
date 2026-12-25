# TinyGPT: A Mini Transformer Language Model

A small GPT-style language model built from scratch using Python, PyTorch, and SentencePiece.

## Features

- SentencePiece BPE tokenizer
- Token and positional embeddings
- Causal self-attention
- Multi-head attention
- Transformer blocks
- Next-token prediction
- Autoregressive text generation
- Separate training and generation modes
- Custom text prompts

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
├── tinygpt.pth
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

Create and activate a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

## Usage

### 1. Train the model

```powershell
python tinygpt_tokenizer.py --train
```

This trains the tokenizer and Transformer model and saves the trained weights.

### 2. Generate text

```powershell
python tinygpt_tokenizer.py --generate --prompt "Pakistan is a beautiful country"
```

Generate more tokens:

```powershell
python tinygpt_tokenizer.py --generate --prompt "Artificial intelligence" --tokens 30
```

Generation loads the saved model without retraining.

## Model Configuration

- Embedding dimension: 32
- Transformer layers: 2
- Attention heads: 2
- Context length: 6 tokens
- Training iterations: 1500
- Optimizer: AdamW

## Learning Outcomes

This project demonstrates the core concepts behind GPT-style language models, including tokenization, embeddings, self-attention, Transformer architecture, and autoregressive generation.

**Note:** TinyGPT is an educational implementation with a small corpus and limited model capacity. It is not a production-ready LLM.

## Author

Waheed Alam