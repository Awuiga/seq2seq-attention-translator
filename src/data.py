
import re
import yaml
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit


# Конфигурация
with open("config.yaml", "r", encoding="utf-8") as file:
    config = yaml.safe_load(file)

train_limit = config["train_limit"]
max_lengths = 15


# Загрузка и фильтрация данных
data = pd.read_csv("data/rus.txt", sep="\t", header=None)
data.columns = ["english", "russian", "attribute"]

pairs = data[["english", "russian"]]

english_lengths = pairs["english"].str.split().str.len()
russian_lengths = pairs["russian"].str.split().str.len()

mask = (
    (english_lengths <= max_lengths)
    & (russian_lengths <= max_lengths)
)

filtered_pairs = pairs[mask].copy().reset_index(drop=True)


# Разделение Train / Temporary
groups = filtered_pairs["english"]

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, temp_idx = next(
    splitter.split(filtered_pairs, groups=groups)
)

train_data = filtered_pairs.iloc[train_idx].copy().reset_index(drop=True)
temp_data = filtered_pairs.iloc[temp_idx].copy().reset_index(drop=True)


# Перемешивание и ограничение Train
shuffled = train_data.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

train_data = shuffled.iloc[:train_limit].copy().reset_index(drop=True)


# Разделение Validation / Test
temp_groups = temp_data["english"]

val_test_splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.5,
    random_state=42
)

val_idx, test_idx = next(
    val_test_splitter.split(temp_data, groups=temp_groups)
)

val_data = temp_data.iloc[val_idx].copy().reset_index(drop=True)
test_data = temp_data.iloc[test_idx].copy().reset_index(drop=True)


# Токенизация
def tokenize(text):
    tokens = re.findall(r"\w+|[^\w\s]", text.lower())
    return tokens


# Построение словарей из полного Train
english_vocab = set()
russian_vocab = set()

for sentence in shuffled["english"]:
    english_vocab.update(tokenize(sentence))

for sentence in shuffled["russian"]:
    russian_vocab.update(tokenize(sentence))


# Специальные токены
special_tokens = ["<PAD>", "<UNK>", "<SOS>", "<EOS>"]

english_vocab_list = special_tokens + sorted(english_vocab)
russian_vocab_list = special_tokens + sorted(russian_vocab)


# English: token <-> ID
english_stoi = {}
english_itos = {}

for idx, token in enumerate(english_vocab_list):
    english_stoi[token] = idx
    english_itos[idx] = token


# Russian: token <-> ID
russian_stoi = {}
russian_itos = {}

for idx, token in enumerate(russian_vocab_list):
    russian_stoi[token] = idx
    russian_itos[idx] = token


# Преобразование текста в последовательность ID
def encode(text, stoi):
    tokens = tokenize(text)
    token_ids = []

    for token in tokens:
        token_id = stoi.get(token, stoi["<UNK>"])
        token_ids.append(token_id)

    token_ids.append(stoi["<EOS>"])
    return token_ids

