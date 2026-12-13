# Проверка публикации / Release verification

Awuiga обучил пять моделей, сохранил историю по эпохам и результаты перевода. Codex повторно оценил все пять checkpoint в отдельной копии на 1000 парах через `src/evaluate.py`. Новые метрики совпали с исходными CSV. Полное обучение для публикации не запускалось. В исходной папке и в релизе `train_limit` равен `null`.

Codex reevaluated Awuiga's five saved checkpoints in an isolated copy using Python 3.13.2, PyTorch 2.10.0+cu126, and SacreBLEU 2.6.0 on the RTX 2070. The score columns matched the historical CSVs at machine precision. The five existing training histories supplied the loss curves. The compatible GPU and dependency versions are those of the existing local environment.

The baseline CSVs come from [the earlier GRU release](https://github.com/Awuiga/seq2seq-gru-translator/tree/b0b81fbf2cd45e30863122b0e337e4a630216d04/reports/detokenized). The corpus SHA-256, grouped split logic, and sample seed match. Both sets of preprocessing code generated the same ordered 1,000 pairs, with SHA-256 `a6f6f6d496b01259c6c4b7e73ff8443d0498563b7e407b8eb6858efa931c8bb6` for the UTF-8 JSON rows produced by pandas.

The translation function, the attention visualization script, and the original gradient check ran successfully. The full model has 24,546,739 parameters. For `I love music`, the attention matrix has five output tokens and four input positions. The weights on each row sum to one.

The source files include Awuiga's original `translate` function, evaluation, test and visualization scripts. The README shows how to call `translate` from the repository root. Corpus text, local checkpoints, and the environment are excluded from Git.
