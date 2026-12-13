# Seq2Seq Attention Translator

[Русский](README.md) · **English**

A PyTorch translator that maps short English sentences to Russian. It extends the [Seq2Seq GRU baseline](https://github.com/Awuiga/seq2seq-gru-translator) with Bahdanau-style additive attention over the encoder outputs.

On the same **1,000 test pairs**, the model trained on 428,319 pairs scored **25.27 BLEU** and **52.27 chrF**. The baseline scored 24.31 BLEU and 48.53 chrF.

## Architecture

[![Architecture showing source encoding and a single GRU decoder step with Bahdanau attention](reports/figures/architecture-en.png)](reports/figures/architecture-en.png)

The encoder packs padded sequences. At each step, attention scores each encoder output using the previous decoder state and masks padding before softmax. The weighted context is concatenated with the previous token's embedding. Training uses teacher forcing and cross-entropy that ignores padding. Inference uses greedy decoding and stops at `<EOS>` or after 30 steps.

## My experiment

The ManyThings English–Russian export from Tatoeba yields 534,565 pairs after filtering to 15 words per side. The split groups by exact English source string and has **428,319 train**, **52,986 validation**, and **53,260 test** pairs. [Dataset source, attribution, and SHA-256](data/README.md)

All sizes share vocabularies built on the full training split. Smaller subsets are nested prefixes of a single shuffle. The tokenizer lowercases text and separates words and punctuation. The collator pads each batch dynamically.

| Setting | Value |
|---|---|
| Batch size | 32 |
| Embedding / hidden size | 128 / 256 |
| Optimizer | AdamW, learning rate 0.001 |
| Epochs | 5 |
| Seed | 42 |
| Checkpoint selection | Lowest validation loss |
| Evaluation | 1,000 fixed test pairs, SacreBLEU 2.6.0 |

Both architectures use the same number of optimizer updates at a given size. The update count increases with corpus size because every run goes through five epochs. The attention model has additional parameters.

## Results

| Training pairs | Train loss | Validation loss | BLEU, GRU | BLEU, +attention | chrF, GRU | chrF, +attention |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 2.1136 | 3.5281 | 4.85 | **8.11** | 18.48 | **23.04** |
| 30,000 | 1.0720 | 2.6016 | 8.22 | **14.11** | 26.18 | **34.07** |
| 100,000 | 0.7666 | 1.8775 | 15.16 | **20.11** | 37.42 | **44.72** |
| 200,000 | 0.7819 | 1.5459 | 19.01 | **23.96** | 43.99 | **49.90** |
| 428,319 | 0.8404 | 1.2682 | 24.31 | **25.27** | 48.53 | **52.27** |

I trained the attention model at five dataset sizes. Losses are from epoch 5 of each run. I compared these runs with my earlier GRU model without attention. At full size the attention model gained **+0.96 BLEU** and **+3.74 chrF**. One run per size leaves uncertainty across seeds.

### Additional verification by Codex

Codex reevaluated all five saved attention checkpoints and checked that the 1,000 test pairs matched the baseline in both content and order. The scores matched my original CSVs. The figures below use the saved histories and verified scores.

![BLEU and chrF comparison](reports/figures/quality-comparison.png)

![Train and validation loss by epoch](reports/figures/loss-by-epoch.png)

[Original scores](reports/original) · [Verified scores](reports/verified) · [Training history](reports/history) · [GRU baseline](reports/baseline)

## Examples and attention weights

These examples come from the checkpoint trained on 428,319 pairs. The last output changes the day of the week.

| English input | Model translation |
|---|---|
| My brother bought a new car yesterday. | мой брат купил новую машину вчера. |
| The weather is beautiful today. | погода сегодня прекрасная. |
| The committee postponed the meeting until Thursday. | комитет отложил встречу до воскресенья. |

### Punctuation sensitivity and repetition

In my example, a single period in the input changes the output of the checkpoint trained on 428,319 pairs. Codex also checked the token probabilities at the step where repetition occurs.

| Input | Model translation |
|---|---|
| `I love music` | я люблю музыку музыка. |
| `I love music.` | я люблю музыку. |

After “я люблю музыку”, the model assigned 67.84% to “музыка” and 7.00% to the period for the input without punctuation. Greedy decoding picked “музыка”. At the same step, 79.57% of the attention weight fell on `music`, which the model had already translated in the previous step. The input period adds a separate token. In this example, it raised the model's probability of a period after “музыку” to 97.63%.

**Without a period · `I love music`**

[![Attention heatmap without a period. The translation repeats the word for music](reports/figures/attention-heatmap.png)](reports/figures/attention-heatmap.png)

**With a period · `I love music.`**

[![Attention heatmap with a period. The translation ends without repetition](reports/figures/attention-heatmap-with-period.png)](reports/figures/attention-heatmap-with-period.png)

Columns are source tokens including `<EOS>`. Rows are generated tokens. Each heatmap has its own color scale, so use the numeric labels on the right to compare weights. Click either heatmap to open it at full size.

## Run on Windows

Verified with Python 3.13.2 and PyTorch 2.10.0+cu126. Scripts select CUDA when available and otherwise use CPU.

```powershell
git clone https://github.com/Awuiga/seq2seq-attention-translator.git
cd seq2seq-attention-translator
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

Invoke-WebRequest 'https://www.manythings.org/anki/rus-eng.zip' -OutFile rus-eng.zip
Expand-Archive rus-eng.zip -DestinationPath data
Get-FileHash data/rus.txt -Algorithm SHA256
```

Check the hash before reusing a checkpoint. Changing the data or row order can change the split and token IDs. Set `train_limit` in `config.yaml` to `10000`, `30000`, `100000`, `200000`, or `null` for the full training split. [Expected hash](data/README.md)

```powershell
python src/train.py
python -c "import sys; sys.path.insert(0, 'src'); from predict import translate; print(translate('I love music'))"
python src/evaluate.py
python src/visualize_attention.py
```

Training writes `model_<train_size>.pt` and `history_<train_size>.csv`. Importing `translate` from `src/predict.py` loads the selected checkpoint. Replace `I love music` in the command to translate another phrase. Evaluation writes `result_<train_size>.csv` in the project root. The attention script saves `attention_heatmap.png` for `I love music`. To produce the second heatmap, rename the first PNG and set `text` in `src/visualize_attention.py` to `'I love music.'` before rerunning it.

```powershell
python src/test_model.py
```

This script checks that gradients reach the attention layer.

## Layout and limitations

- `src/` contains preprocessing, model, training, prediction, evaluation, and attention visualization.
- `reports/` contains the source and verified scores, loss histories, baseline data, and figures.
- `config.yaml` and `requirements.txt` define the run settings and dependencies.

The model is sensitive to punctuation and can repeat a word it has already translated. See the [example with and without a final period](#punctuation-sensitivity-and-repetition).

Word-level tokenization maps unknown words to `<UNK>`. Short training examples and greedy decoding limit performance on longer inputs. Grouping by exact source string can leave near-duplicates across splits. Subwords, beam search, and multiple runs per size are useful next experiments. [Verification](VERIFICATION.md)
