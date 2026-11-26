import torch
import torch.nn as nn
import pandas as pd
import time

from torch.optim import AdamW
from torch.utils.data import DataLoader

from data import (
    config,
    train_data,
    val_data,
    english_stoi,
    russian_stoi,
    english_vocab_list,
    russian_vocab_list
)

from dataset import TranslationDataset, collate_fn
from model import Encoder, Decoder, Seq2Seq

batch_size = config['batch_size']
embedding_dim = config['embedding_dim']
hidden_size = config['hidden_size']
learning_rate = config['learning_rate']
epochs = config['epochs']
seed = config['seed']

torch.manual_seed(seed)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

device = 'cuda' if torch.cuda.is_available() else 'cpu'

train_dataset = TranslationDataset(train_data, english_stoi, russian_stoi)
val_dataset = TranslationDataset(val_data, english_stoi, russian_stoi)

train_dataloader = DataLoader(
    train_dataset,
    batch_size = batch_size,
    shuffle = True,
    collate_fn = collate_fn
)

val_dataloader = DataLoader(
    val_dataset,
    batch_size = batch_size,
    shuffle = False,
    collate_fn = collate_fn
)

encoder = Encoder(
    vocab_size = len(english_vocab_list),
    embedding_dim = embedding_dim,
    hidden_size = hidden_size
)

decoder = Decoder(
    vocab_size = len(russian_vocab_list),
    embedding_dim = embedding_dim,
    hidden_size = hidden_size
)
checkpoint_path = f'model_{len(train_dataset)}.pt'
model = Seq2Seq(encoder, decoder).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr = learning_rate)
best_val_loss = float('inf')
criterion = nn.CrossEntropyLoss(ignore_index = 0)

epoch_history = []
train_loss_history = []
val_loss_history = []

start_time = time.perf_counter()
for epoch in range(epochs):
    model.train()
    total_loss = 0
    for encoder_input_ids, decoder_input_ids, target_ids in train_dataloader:
        optimizer.zero_grad()
        encoder_input_ids = encoder_input_ids.to(device)
        decoder_input_ids = decoder_input_ids.to(device)
        target_ids = target_ids.to(device)
        logits = model(encoder_input_ids, decoder_input_ids)
        logits = logits.reshape(-1, len(russian_vocab_list))
        target_ids = target_ids.reshape(-1)
        loss = criterion(logits, target_ids)
        total_loss += loss.item()
        loss.backward()
        optimizer.step()
    avg_loss = total_loss / len(train_dataloader)

    model.eval()
    with torch.no_grad():
        val_total_loss = 0
        for val_encoder_input_ids, val_decoder_input_ids, val_target_ids in val_dataloader:
            val_encoder_input_ids = val_encoder_input_ids.to(device)
            val_decoder_input_ids = val_decoder_input_ids.to(device)
            val_target_ids = val_target_ids.to(device)
            val_logits = model(val_encoder_input_ids, val_decoder_input_ids)
            val_logits = val_logits.reshape(-1, len(russian_vocab_list))
            val_target_ids = val_target_ids.reshape(-1)
            val_loss = criterion(val_logits, val_target_ids)
            val_total_loss += val_loss.item()
        val_avg_loss = val_total_loss / len(val_dataloader)

        if val_avg_loss < best_val_loss:
            best_val_loss = val_avg_loss
            torch.save(model.state_dict(), checkpoint_path)
        print(f"Epoch {epoch + 1}/{epochs} | Train Loss: {avg_loss:.4f} | Val Loss: {val_avg_loss:.4f} | Best: {best_val_loss:.4f}")
    epoch_history.append(epoch + 1)
    train_loss_history.append(avg_loss)
    val_loss_history.append(val_avg_loss)
training_time = time.perf_counter() - start_time
history = pd.DataFrame({
    'epoch': epoch_history,
    'train_loss': train_loss_history,
    'val_loss': val_loss_history
})
history_path = f'history_{len(train_dataset)}.csv'
history.to_csv(history_path, index = False)
print(f"Training time: {training_time:.2f} seconds")
print(f"Training time: {training_time / 60:.2f} minutes")
