import torch
import re

from data import (
    config,
    train_data,
    english_vocab_list,
    russian_vocab_list,
    english_stoi,
    russian_stoi,
    russian_itos,
    encode
)

from model import Encoder, Decoder, Seq2Seq

embedding_dim = config['embedding_dim']
hidden_size = config['hidden_size']
steps = config['steps']

device = 'cuda' if torch.cuda.is_available() else 'cpu'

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
model.to(device)

checkpoint_path = f'model_{len(train_data)}.pt'
state_dict = torch.load(
    checkpoint_path,
    map_location = device,
    weights_only = True
)

model.load_state_dict(state_dict)
model.eval()

def translate(text, return_attention=False):
    encoder_input_ids = encode(text, english_stoi)
    encoder_input_ids = torch.tensor(encoder_input_ids, dtype = torch.long)
    encoder_input_ids = encoder_input_ids.unsqueeze(0)
    encoder_input_ids = encoder_input_ids.to(device)
    mask = encoder_input_ids != 0
    generated_ids = []
    attention_history = []
    with torch.no_grad():
        encoder_outputs, hidden = model.encoder(encoder_input_ids)
        decoder_input_ids = [[russian_stoi['<SOS>']]]
        decoder_input_ids = torch.tensor(decoder_input_ids, dtype = torch.long).to(device)

        for step in range(steps):
            logits, hidden, attention_weights = model.decoder(decoder_input_ids, hidden, encoder_outputs, mask)
            predicted_ids = logits.argmax(dim = -1)
            if predicted_ids.item() == russian_stoi['<EOS>']:
                break
            generated_ids.append(predicted_ids.item())
            decoder_input_ids = predicted_ids
            attention_history.append(attention_weights)

    generated_tokens = []
    for ids in generated_ids:
        generated_tokens.append(russian_itos[ids])
    if attention_history:
        attention_matrix = torch.cat(attention_history, dim = 0).cpu()
    else:
        attention_matrix = None
    text = ' '.join(generated_tokens)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    if return_attention == True:
        return text, generated_tokens, attention_matrix
    return text


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Translate English text into Russian.")
    parser.add_argument("text", nargs="?", default="I love music.")
    args = parser.parse_args()
    print(translate(args.text))
