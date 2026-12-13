import torch
from torch.utils.data import Dataset
from data import encode
from torch.nn.utils.rnn import pad_sequence

class TranslationDataset(Dataset):
    def __init__(self, pairs, english_stoi, russian_stoi):
        
        self.pairs = pairs
        self.english_stoi = english_stoi
        self.russian_stoi = russian_stoi

    def __len__(self):
        
        return len(self.pairs)

    def __getitem__(self, index):
        row = self.pairs.iloc[index]
        english_text = row['english']
        russian_text = row['russian']
        encoder_input_ids = encode(english_text, self.english_stoi)
        target_ids = encode(russian_text, self.russian_stoi)
        decoder_input_ids = [self.russian_stoi['<SOS>']] + target_ids[:-1]
        decoder_input_ids = torch.tensor(decoder_input_ids, dtype = torch.long)
        encoder_input_ids = torch.tensor(encoder_input_ids, dtype = torch.long)
        target_ids = torch.tensor(target_ids, dtype = torch.long)
        return encoder_input_ids, decoder_input_ids, target_ids
    
def collate_fn(batch):
    encoder_input_ids, decoder_input_ids, target_ids = zip(*batch)
    encoder_input_ids = pad_sequence(
        encoder_input_ids,
        batch_first = True,
        padding_value = 0
    )

    decoder_input_ids = pad_sequence(
    decoder_input_ids,
    batch_first = True,
    padding_value = 0
    )

    target_ids = pad_sequence(
        target_ids,
        batch_first = True,
        padding_value = 0
    )
    return encoder_input_ids, decoder_input_ids, target_ids
