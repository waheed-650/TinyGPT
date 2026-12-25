
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import sentencepiece as spm

from transformer_blocks import Block


# ==========================================
# CONFIGURATION
# ==========================================

torch.manual_seed(42)

device = torch.device("cpu")

BLOCK_SIZE = 6
EMBEDDING_DIM = 32
N_HEADS = 2
N_LAYERS = 2

BATCH_SIZE = 16
LEARNING_RATE = 1e-3
EPOCHS = 1500

CORPUS_FILE = "corpus.txt"
TOKENIZER_FILE = "tokenizer.model"
MODEL_FILE = "tinygpt.pth"


# ==========================================
# TINYGPT MODEL
# ==========================================

class TinyGPT(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size,
            EMBEDDING_DIM
        )

        self.position_embedding = nn.Embedding(
            BLOCK_SIZE,
            EMBEDDING_DIM
        )

        self.blocks = nn.Sequential(*[
            Block(EMBEDDING_DIM, BLOCK_SIZE, N_HEADS)
            for _ in range(N_LAYERS)
        ])

        self.ln_f = nn.LayerNorm(EMBEDDING_DIM)

        self.head = nn.Linear(
            EMBEDDING_DIM,
            vocab_size
        )

    def forward(self, idx, targets=None):

        B, T = idx.shape

        if T > BLOCK_SIZE:
            raise ValueError("Input exceeds block_size.")

        tok_emb = self.token_embedding(idx)

        pos_emb = self.position_embedding(
            torch.arange(T, device=idx.device)
        )

        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)

        logits = self.head(x)

        loss = None

        if targets is not None:

            B, T, C = logits.shape

            loss = F.cross_entropy(
                logits.reshape(B * T, C),
                targets.reshape(B * T)
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, eos_id):

        self.eval()

        for _ in range(max_new_tokens):

            idx_cond = idx[:, -BLOCK_SIZE:]

            logits, _ = self(idx_cond)

            logits = logits[:, -1, :]

            probs = F.softmax(logits, dim=-1)

            next_idx = torch.multinomial(
                probs,
                num_samples=1
            )

            idx = torch.cat((idx, next_idx), dim=1)

            if next_idx.item() == eos_id:
                break

        return idx


# ==========================================
# TRAINING MODE
# ==========================================

def train_model():

    print("\nLoading corpus...")

    with open(CORPUS_FILE, "r", encoding="utf-8") as f:
        text = f.read()

    if not text.strip():
        raise ValueError("corpus.txt is empty.")

    print("Corpus loaded successfully.")

    print("\nTraining SentencePiece tokenizer...")

    spm.SentencePieceTrainer.train(
        input=CORPUS_FILE,
        model_prefix="tokenizer",
        vocab_size=100,
        model_type="bpe",
        hard_vocab_limit=False,
        character_coverage=1.0,
        unk_id=0,
        eos_id=1,
        bos_id=-1,
        pad_id=-1
    )

    sp = spm.SentencePieceProcessor(
        model_file=TOKENIZER_FILE
    )

    vocab_size = sp.get_piece_size()

    print("Tokenizer trained successfully.")
    print("Vocabulary size:", vocab_size)

    # Encode corpus

    ids = []

    for line in text.splitlines():

        if line.strip():

            ids.extend(
                sp.encode(line, out_type=int)
            )

            ids.append(sp.eos_id())

    data = torch.tensor(ids, dtype=torch.long)

    if len(data) <= BLOCK_SIZE:
        raise ValueError("Corpus is too small.")

    print("\nEncoded tensor shape:", data.shape)

    # Batch generation

    def get_batch():

        ix = torch.randint(
            len(data) - BLOCK_SIZE,
            (BATCH_SIZE,)
        )

        x = torch.stack([
            data[i:i + BLOCK_SIZE] for i in ix
        ])

        y = torch.stack([
            data[i + 1:i + BLOCK_SIZE + 1] for i in ix
        ])

        return x.to(device), y.to(device)

    # Initialize model

    model = TinyGPT(vocab_size).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    print("\nStarting TinyGPT training...\n")

    for step in range(EPOCHS):

        xb, yb = get_batch()

        logits, loss = model(xb, yb)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        if step % 300 == 0:

            print(
                f"Step {step}/{EPOCHS}, "
                f"Loss: {loss.item():.4f}"
            )

    # Save model

    torch.save(
        model.state_dict(),
        MODEL_FILE
    )

    print("\nTraining completed!")
    print("Model saved as", MODEL_FILE)


# ==========================================
# GENERATION MODE
# ==========================================

def generate_text(prompt, max_new_tokens):

    print("\nLoading existing tokenizer...")

    sp = spm.SentencePieceProcessor(
        model_file=TOKENIZER_FILE
    )

    vocab_size = sp.get_piece_size()

    print("Tokenizer loaded.")

    print("\nLoading trained TinyGPT model...")

    model = TinyGPT(vocab_size).to(device)

    state_dict = torch.load(
        MODEL_FILE,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict, strict=True)

    model.eval()

    print("Trained model loaded successfully.")

    # Encode user prompt

    context_ids = sp.encode(
        prompt,
        out_type=int
    )

    if not context_ids:
        raise ValueError("Please enter a valid prompt.")

    context = torch.tensor(
        [context_ids],
        dtype=torch.long,
        device=device
    )

    # Generate text

    generated = model.generate(
        context,
        max_new_tokens=max_new_tokens,
        eos_id=sp.eos_id()
    )

    generated_ids = generated[0].tolist()

    generated_text = sp.decode(generated_ids)

    print("\nYour prompt:")
    print(prompt)

    print("\nGenerated text:")
    print(generated_text)


# ==========================================
# COMMAND LINE INTERFACE
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="TinyGPT Training and Text Generation"
    )

    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument(
        "--train",
        action="store_true",
        help="Train TinyGPT from scratch"
    )

    mode.add_argument(
        "--generate",
        action="store_true",
        help="Generate text using the saved model"
    )

    parser.add_argument(
        "--prompt",
        type=str,
        help="Your custom text prompt"
    )

    parser.add_argument(
        "--tokens",
        type=int,
        default=20,
        help="Maximum number of new tokens (default: 20)"
    )

    args = parser.parse_args()

    if args.train:

        train_model()

    elif args.generate:

        if not args.prompt or not args.prompt.strip():
            parser.error("--generate requires a non-empty --prompt.")

        if args.tokens < 1:
            parser.error("--tokens must be greater than zero.")

        generate_text(
            args.prompt,
            args.tokens
        )


if __name__ == "__main__":
    main()
