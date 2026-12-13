import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

class Encoder(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx = 0)
        self.gru = nn.GRU(
            input_size = embedding_dim,
            hidden_size = hidden_size,
            batch_first = True
        )

    def forward(self, encoder_input_ids):
        lengths = (encoder_input_ids != 0).sum(dim = 1)
        embedded = self.embedding(encoder_input_ids)
        packed = pack_padded_sequence(
            input = embedded,
            lengths = lengths.cpu(),
            batch_first = True,
            enforce_sorted = False
        )

        output, hidden = self.gru(packed)
        encoder_outputs, _ = pad_packed_sequence(
            output,
            batch_first = True
        )

        return encoder_outputs, hidden

class Attention(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()

        self.encoder_projection = nn.Linear(hidden_size, hidden_size)
        self.decoder_projection = nn.Linear(hidden_size, hidden_size)
        self.score_projection = nn.Linear(hidden_size, 1)

    def forward(self, encoder_outputs, hidden, mask):
        
        hidden = hidden.squeeze(dim = 0).unsqueeze(dim = 1)
        encoder_projected = self.encoder_projection(encoder_outputs)
        decoder_projected = self.decoder_projection(hidden)
        energy = torch.tanh(encoder_projected + decoder_projected)
        scores = self.score_projection(energy)
        scores = scores.squeeze(dim = 2)
        scores = scores.masked_fill(~mask, float('-inf'))
        attention_weights = torch.softmax(scores, dim = -1)
        context_vector = torch.bmm(attention_weights.unsqueeze(dim = 1), encoder_outputs)
        return context_vector, attention_weights

class Decoder(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx = 0)
        self.attention = Attention(hidden_size)
        self.gru = nn.GRU(
            input_size = embedding_dim + hidden_size,
            hidden_size = hidden_size,
            batch_first = True
        )
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, decoder_input_ids, hidden, encoder_outputs, mask):
        
        embedded = self.embedding(decoder_input_ids)
        context_vector, attention_weights = self.attention(
            encoder_outputs, hidden, mask
        )
        gru_input = torch.cat([embedded, context_vector], dim = -1)
        output, hidden = self.gru(gru_input, hidden)
        logits = self.fc(output)
        return logits, hidden, attention_weights

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder

    def forward(self, encoder_input_ids, decoder_input_ids):
        encoder_outputs, hidden = self.encoder(encoder_input_ids)
        mask = (encoder_input_ids != 0)
        target_length = decoder_input_ids.shape[1]
        all_logits = []
        for step in range(target_length):
            decoder_input = decoder_input_ids[:, step : step + 1]
            logits, hidden, attention_weights = self.decoder(decoder_input, hidden, encoder_outputs, mask)
            all_logits.append(logits)
        logits = torch.cat(all_logits, dim = 1)
        return logits