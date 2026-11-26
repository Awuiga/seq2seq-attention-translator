import torch
from torch.utils.data import DataLoader
import torch.nn as nn
from data import (
    train_data,
    english_stoi,
    russian_stoi,
    english_vocab_list,
    russian_vocab_list,
    config
)
from dataset import TranslationDataset, collate_fn
from model import Encoder, Decoder, Seq2Seq

batch_size = config['batch_size']
embedding_dim = config['embedding_dim']
hidden_size = config['hidden_size']

train_dataset = TranslationDataset(train_data, english_stoi, russian_stoi)

train_dataloader = DataLoader(
    train_dataset,
    batch_size = batch_size,
    shuffle = True,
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

model = Seq2Seq(encoder, decoder)

encoder_input_ids, decoder_input_ids, target_ids = next(iter(train_dataloader))
logits = model(encoder_input_ids, decoder_input_ids)
criterion = nn.CrossEntropyLoss(ignore_index = 0)
logits = logits.reshape(-1,  len(russian_vocab_list))
target_ids = target_ids.reshape(-1)
loss = criterion(logits, target_ids)
loss.backward()

for name, param in model.decoder.attention.named_parameters():
    print(name, param.grad.norm().item())
