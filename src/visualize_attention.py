import matplotlib.pyplot as plt

from predict import translate
from data import english_stoi, english_itos, encode

text = 'I love music'

translated_text, generated_tokens, attention_matrix = translate(text, return_attention = True)

encoder_input_ids = encode(text, english_stoi)

english_tokens = []
for ids in encoder_input_ids:
   english_tokens.append(english_itos[ids])


plt.figure(figsize = (8, 6))
plt.imshow(attention_matrix, cmap = 'Blues', aspect = 'auto')
plt.colorbar()
plt.xticks(range(len(english_tokens)), english_tokens)
plt.yticks(range(len(generated_tokens)), generated_tokens)
plt.xlabel('English tokens')
plt.ylabel('Russian tokens')
plt.title('Bahdanau Attention')
plt.tight_layout()
plt.savefig('attention_heatmap.png')
plt.show()
