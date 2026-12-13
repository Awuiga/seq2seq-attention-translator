from data import test_data
from predict import translate
from sacrebleu.metrics import BLEU, CHRF
from data import config, train_data
import pandas as pd

predictions = []
references = []
eval_limit = config['eval_limit']
seed = config['seed']

for index, row in test_data.sample(n = eval_limit, random_state = seed).iterrows():
    predictions.append(translate(row['english']))
    references.append(row['russian'])

bleu = BLEU()
chrf = CHRF()

bleu_score = bleu.corpus_score(predictions, [references]).score
chrf_score = chrf.corpus_score(predictions, [references]).score

results = pd.DataFrame({
    'train_size': [len(train_data)],
    'test_size': [len(predictions)],
    'bleu': [bleu_score],
    'chrf': [chrf_score]
})

results_path = f'result_{len(train_data)}.csv'
results.to_csv(results_path, index = False)

print(f"BLEU: {bleu_score:.2f}")
print(f"chrF: {chrf_score:.2f}")