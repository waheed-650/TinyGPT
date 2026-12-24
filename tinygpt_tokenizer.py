
import torch
import torch.nn as nn
import torch.nn.functional as F
import sentencepiece as spm

from transformer_blocks import Block


# ==========================================
# 1. CONFIGURATION
# ==========================================

torch.manual_seed(42)

device = torch.device("cpu")

print("PyTorch:", torch.__version__)
print("Device:", device)


# ==========================================
# 2. LOAD CORPUS
# ==========================================

with open("corpus.txt", "r", encoding="utf-8") as f:
    text = f.read()

if not text.strip():
    raise ValueError("corpus.txt is empty.")

print("\nCorpus loaded successfully.")


# ==========================================
# 3. TRAIN SENTENCEPIECE BPE TOKENIZER
# ==========================================

spm.SentencePieceTrainer.train(
    input="corpus.txt",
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

sp = spm.SentencePieceProcessor()
sp.load("tokenizer.model")

vocab_size = sp.get_piece_size()

print("\nTokenizer trained successfully.")
print("Vocabulary size:", vocab_size)


# ==========================================
# 4. TEXT TO TOKEN IDS
# ==========================================

ids = []

for line in text.splitlines():
    if line.strip():
        ids.extend(sp.encode(line, out_type=int))
        ids.append(sp.eos_id())

data = torch.tensor(ids, dtype=torch.long)

print("\nEncoded tensor:")
print(data)
print("Tensor shape:", data.shape)

if len(data) <= 7:
    raise ValueError("Corpus is too small for the selected block size.")


# ==========================================
# 5. MODEL CONFIGURATION
# ==========================================

block_size = 6
embedding_dim = 32
n_heads = 2
n_layers = 2

batch_size = 16
learning_rate = 1e-3
epochs = 1500


# ==========================================
# 6. BATCH GENERATION
# ==========================================

def get_batch():

    ix = torch.randint(
        len(data) - block_size,
        (batch_size,)
    )

    x = torch.stack([
        data[i:i + block_size] for i in ix
    ])

    y = torch.stack([
        data[i + 1:i + block_size + 1] for i in ix
    ])

    return x.to(device), y.to(device)


# ==========================================
# 7. TINYGPT MODEL
# ==========================================

class TinyGPT(nn.Module):

    def __init__(self):
        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

        self.position_embedding = nn.Embedding(
            block_size,
            embedding_dim
        )

        self.blocks = nn.Sequential(*[
            Block(embedding_dim, block_size, n_heads)
            for _ in range(n_layers)
        ])

        self.ln_f = nn.LayerNorm(embedding_dim)

        self.head = nn.Linear(
            embedding_dim,
            vocab_size
        )

    def forward(self, idx, targets=None):

        B, T = idx.shape

        if T > block_size:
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
    def generate(self, idx, max_new_tokens):

        self.eval()

        for _ in range(max_new_tokens):

            idx_cond = idx[:, -block_size:]

            logits, _ = self(idx_cond)

            logits = logits[:, -1, :]

            probs = F.softmax(logits, dim=-1)

            next_idx = torch.multinomial(probs, num_samples=1)

            idx = torch.cat((idx, next_idx), dim=1)

            if next_idx.item() == sp.eos_id():
                break

        return idx


# ==========================================
# 8. MODEL TRAINING
# ==========================================

model = TinyGPT().to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)

print("\nStarting TinyGPT training...\n")

for step in range(epochs):

    xb, yb = get_batch()

    logits, loss = model(xb, yb)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if step % 300 == 0:
        print(
            f"Step {step}/{epochs}, "
            f"Loss: {loss.item():.4f}"
        )


print("\nTraining completed!")


# ==========================================
# 9. SAVE TRAINED MODEL
# ==========================================

torch.save(
    model.state_dict(),
    "tinygpt.pth"
)

print("Model saved as tinygpt.pth")


# ==========================================
# 10. TEXT GENERATION
# ==========================================

prompt = "hello"

context_ids = sp.encode(prompt, out_type=int)

context = torch.tensor(
    [context_ids],
    dtype=torch.long,
    device=device
)

generated = model.generate(
    context,
    max_new_tokens=20
)

generated_ids = generated[0].tolist()

generated_text = sp.decode(generated_ids)

print("\nPrompt:", prompt)
print("\nGenerated text:")
print(generated_text)
