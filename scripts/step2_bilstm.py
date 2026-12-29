"""
Step 2 - Tier 2: BiLSTM + Attention sequence-to-sequence baseline (pre-transformer NMT paradigm).
Trains from scratch on the train split, evaluates on test, logs metrics.

Requires: torch (install in Colab: !pip install torch)

Colab usage:
    !python step2_bilstm.py
"""

import os
import random
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import config
import common_eval

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PAD, SOS, EOS, UNK = "<pad>", "<sos>", "<eos>", "<unk>"


class Vocab:
    def __init__(self, sentences, min_freq=1):
        from collections import Counter
        counter = Counter(w for s in sentences for w in str(s).split())
        self.itos = [PAD, SOS, EOS, UNK] + [w for w, c in counter.items() if c >= min_freq]
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def encode(self, sentence, max_len):
        ids = [self.stoi.get(w, self.stoi[UNK]) for w in str(sentence).split()]
        ids = [self.stoi[SOS]] + ids[: max_len - 2] + [self.stoi[EOS]]
        ids = ids + [self.stoi[PAD]] * (max_len - len(ids))
        return ids[:max_len]

    def decode(self, ids):
        words = []
        for i in ids:
            w = self.itos[i] if i < len(self.itos) else UNK
            if w == EOS:
                break
            if w not in (PAD, SOS):
                words.append(w)
        return " ".join(words)

    def __len__(self):
        return len(self.itos)


class PairDataset(Dataset):
    def __init__(self, df, src_vocab, tgt_vocab, max_len):
        self.src = [src_vocab.encode(s, max_len) for s in df[config.SOURCE_COL]]
        self.tgt = [tgt_vocab.encode(t, max_len) for t in df[config.TARGET_COL]]

    def __len__(self):
        return len(self.src)

    def __getitem__(self, idx):
        return torch.tensor(self.src[idx]), torch.tensor(self.tgt[idx])


class Encoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, x):
        embedded = self.embedding(x)
        outputs, (h, c) = self.lstm(embedded)
        h = torch.tanh(self.fc(torch.cat([h[0], h[1]], dim=1))).unsqueeze(0)
        c = torch.tanh(self.fc(torch.cat([c[0], c[1]], dim=1))).unsqueeze(0)
        return outputs, h, c


class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim * 3, hidden_dim)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, hidden, encoder_outputs):
        # hidden: (batch, hidden_dim) -- the decoder's current (last-layer) hidden state
        # encoder_outputs: (batch, seq_len, hidden_dim*2)
        seq_len = encoder_outputs.shape[1]
        hidden = hidden.unsqueeze(1).repeat(1, seq_len, 1)  # (batch, seq_len, hidden_dim)
        energy = torch.tanh(self.attn(torch.cat([hidden, encoder_outputs], dim=2)))
        scores = self.v(energy).squeeze(2)
        return torch.softmax(scores, dim=1)


class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.attention = Attention(hidden_dim)
        self.lstm = nn.LSTM(embed_dim + hidden_dim * 2, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, token, hidden, cell, encoder_outputs):
        embedded = self.embedding(token)
        attn_weights = self.attention(hidden[-1], encoder_outputs).unsqueeze(1)
        context = torch.bmm(attn_weights, encoder_outputs)
        lstm_input = torch.cat([embedded, context], dim=2)
        output, (hidden, cell) = self.lstm(lstm_input, (hidden, cell))
        prediction = self.fc(output.squeeze(1))
        return prediction, hidden, cell


class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, tgt_vocab):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.tgt_vocab = tgt_vocab

    def forward(self, src, tgt, teacher_forcing_ratio=0.5):
        batch_size, tgt_len = tgt.shape
        vocab_size = len(self.tgt_vocab)
        outputs = torch.zeros(batch_size, tgt_len, vocab_size, device=src.device)

        encoder_outputs, hidden, cell = self.encoder(src)
        input_token = tgt[:, 0].unsqueeze(1)  # <sos>

        for t in range(1, tgt_len):
            output, hidden, cell = self.decoder(input_token, hidden, cell, encoder_outputs)
            outputs[:, t] = output
            teacher_force = random.random() < teacher_forcing_ratio
            top1 = output.argmax(1).unsqueeze(1)
            input_token = tgt[:, t].unsqueeze(1) if teacher_force else top1
        return outputs

    @torch.no_grad()
    def generate(self, src, max_len):
        self.eval()
        encoder_outputs, hidden, cell = self.encoder(src)
        batch_size = src.shape[0]
        input_token = torch.full((batch_size, 1), self.tgt_vocab.stoi[SOS], device=src.device, dtype=torch.long)
        results = torch.zeros(batch_size, max_len, dtype=torch.long, device=src.device)
        for t in range(max_len):
            output, hidden, cell = self.decoder(input_token, hidden, cell, encoder_outputs)
            top1 = output.argmax(1)
            results[:, t] = top1
            input_token = top1.unsqueeze(1)
        return results


def main():
    train_df = pd.read_csv(os.path.join(config.SPLIT_DIR, "train.csv"))
    val_df = pd.read_csv(os.path.join(config.SPLIT_DIR, "val.csv"))
    test_df = pd.read_csv(os.path.join(config.SPLIT_DIR, "test.csv"))

    src_vocab = Vocab(pd.concat([train_df[config.SOURCE_COL]]))
    tgt_vocab = Vocab(pd.concat([train_df[config.TARGET_COL]]))
    print(f"Source vocab size: {len(src_vocab)} | Target vocab size: {len(tgt_vocab)}")

    max_len = config.BILSTM_MAX_LEN
    train_ds = PairDataset(train_df, src_vocab, tgt_vocab, max_len)
    train_loader = DataLoader(train_ds, batch_size=config.BILSTM_BATCH_SIZE, shuffle=True)

    encoder = Encoder(len(src_vocab), config.BILSTM_EMBED_DIM, config.BILSTM_HIDDEN_DIM).to(device)
    decoder = Decoder(len(tgt_vocab), config.BILSTM_EMBED_DIM, config.BILSTM_HIDDEN_DIM).to(device)
    model = Seq2Seq(encoder, decoder, tgt_vocab).to(device)

    optimizer = optim.Adam(model.parameters(), lr=config.BILSTM_LR)
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # ignore <pad>

    model.train()
    for epoch in range(config.BILSTM_EPOCHS):
        total_loss = 0.0
        for src, tgt in train_loader:
            src, tgt = src.to(device), tgt.to(device)
            optimizer.zero_grad()
            output = model(src, tgt)
            loss = criterion(output[:, 1:].reshape(-1, output.shape[-1]), tgt[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch + 1}/{config.BILSTM_EPOCHS} - loss: {total_loss / len(train_loader):.4f}")

    # ---- Evaluate on test set ----
    test_ds = PairDataset(test_df, src_vocab, tgt_vocab, max_len)
    test_loader = DataLoader(test_ds, batch_size=config.BILSTM_BATCH_SIZE, shuffle=False)

    predictions = []
    with torch.no_grad():
        for src, _ in test_loader:
            src = src.to(device)
            preds = model.generate(src, max_len)
            for row in preds.cpu().tolist():
                predictions.append(tgt_vocab.decode(row))

    references = test_df[config.TARGET_COL].astype(str).tolist()

    metrics = common_eval.compute_metrics(predictions, references)
    common_eval.log_result("Tier2_BiLSTM_Attention", metrics,
                            notes=f"Trained from scratch, {config.BILSTM_EPOCHS} epochs, vocab sizes src={len(src_vocab)}/tgt={len(tgt_vocab)}.")

    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(config.CHECKPOINT_DIR, "tier2_bilstm.pt"))
    test_df.assign(prediction=predictions).to_csv(
        os.path.join(config.DRIVE_ROOT, "predictions_tier2_bilstm.csv"), index=False
    )
    print("Tier 2 BiLSTM done. Checkpoint and predictions saved.")


if __name__ == "__main__":
    main()
