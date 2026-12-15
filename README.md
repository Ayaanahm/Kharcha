# Kharcha

**The Hindi token tax: what LLM tokenizers charge Indian languages, and what a better tokenizer buys a small GPT.**

LLM APIs bill per token, context windows are counted in tokens, and generation speed is tokens per second. But the
same sentence costs a very different number of tokens depending on its language. *Kharcha* (Hindi for "cost")
measures that gap for 12 Indian languages, finds one concrete cause of it, and then trains small GPTs on Hindi news
with different tokenizers to see what the gap does to a language model.

![Kharcha dashboard](docs/dashboard.png)

## 1. The token tax

The same 2,009 FLORES-200 sentences, translated into each language, counted with each tokenizer.
The number is tokens needed relative to English (English = 1.00×).

| Language | GPT-2 | GPT-4 (cl100k_base) | Llama | Mistral 7B | Mistral NeMo (Tekken) | BLOOM | MuRIL |
|---|---|---|---|---|---|---|---|
| Hindi | 7.46× | 4.79× | 4.60× | 4.57× | 1.79× | 1.28× | 1.16× |
| Urdu | 6.30× | 4.39× | 4.37× | 4.31× | 1.76× | 1.36× | 1.26× |
| Bengali | 9.65× | 5.84× | 5.38× | 4.92× | 2.05× | 1.17× | 1.01× |
| Marathi | 7.87× | 5.07× | 4.58× | 4.65× | 2.15× | 1.21× | 1.06× |
| Gujarati | 12.27× | 7.69× | 9.98× | 8.64× | 2.73× | 1.35× | 1.19× |
| Punjabi | 7.90× | 7.87× | 9.44× | 10.39× | 2.97× | 1.43× | 1.35× |
| Odia | 13.38× | 12.48× | 11.59× | 12.01× | 12.99× | 1.36× | 1.21× |
| Assamese | 9.79× | 6.20× | 6.14× | 5.70× | 3.30× | 1.41× | 1.24× |
| Tamil | 15.58× | 7.65× | 5.87× | 5.84× | 2.16× | 1.27× | 1.06× |
| Telugu | 13.09× | 8.34× | 10.71× | 7.22× | 2.27× | 1.33× | 1.21× |
| Kannada | 13.69× | 8.90× | 10.83× | 6.28× | 2.22× | 1.31× | 1.06× |
| Malayalam | 15.24× | 9.00× | 5.54× | 10.81× | 2.56× | 1.38× | 1.18× |

**Where the numbers come from.** The two Mistral columns are measured here, with the official tokenizer files that
ship in Mistral's Apache-2.0 [`mistral-common`](https://github.com/mistralai/mistral-common) package. The other
columns are the published counts of Petrov et al. (NeurIPS 2023) on the same sentences. Before using them, this repo
recomputes the character and UTF-8 byte counts of every language and checks that they match the published ones
exactly (they do, for all 13 languages), so both sets of numbers describe the same text.

So a Hindi user of a GPT-4-class tokenizer pays roughly **4.8 times** as much as an English user for the same
content, gets a context window that holds about a fifth as much, and waits longer for each answer. Tokenizers
trained with Indian languages in mind (BLOOM, MuRIL) bring the premium close to 1.

## 2. One cause: a regex that splits Hindi words at every vowel sign

Before BPE merges anything, GPT-2-style tokenizers cut text into chunks with a regex. Its letter class is
`\p{L}+`, which leaves out Unicode **combining marks** (`\p{M}`). In Devanagari, the vowel signs (matras) and the
virama are combining marks, so every word is cut at every vowel sign before BPE can see it whole:

```
ज़िले में नए अस्पताल खोले जाएंगे।     (7 tokens with our Hindi BPE, 22 with the same BPE under the GPT-2 rule)
```

To measure the effect, this repo trains the **same** byte-level BPE on the **same** Hindi news twice, once with the
GPT-2 rule and once with `[\p{L}\p{M}]+`:

| Split rule | Vocabulary it could reach (asked for 16k) | Tokens for Hindi FLORES |
|---|---|---|
| GPT-2 `\p{L}+` | 8,376 | about 167,000 |
| letters **and marks** | 16,000 | 67,184 |

Under the GPT-2 rule, BPE runs out of things to merge at half the vocabulary, and Hindi costs 2.5 times as many
tokens. With the fix, a 32k Hindi BPE trained on 19 million characters of news reaches 62,674 tokens on Hindi
FLORES, level with Google's MuRIL (62,712).

## 3. What the tax does to a small GPT

<!-- GPT:START -->
Four small GPTs, identical except for the tokenizer: same architecture (3.16 million non-embedding parameters), same
BBC Hindi training text, same 1,500 steps. Bits per byte is measured on the same held-out articles, so it compares
models fairly whatever their tokens are; lower is better.

| Tokenizer | Test bits per byte (lower is better) | Characters in a 256-token context |
|---|---|---|
| UTF-8 bytes | 1.214 | 101 |
| Ours, Hindi BPE 4k | 0.709 | 880 |
| Ours, Hindi BPE 16k | 0.649 | 1052 |
| Ours, Hindi BPE, GPT-2 split rule (8k) | 0.870 | 404 |

- **The script-aware tokenizer wins on both counts.** The 16k Hindi BPE predicts held-out news at 0.649 bits per byte,
  against 0.870 for the same BPE under the GPT-2 split rule and 1.214 for raw bytes.
- **It also fits ten times more text in context.** A 256-token window holds about 1,050 characters of Hindi with the
  16k BPE, 404 with the GPT-2 rule and 101 with bytes.
- **One seed, short training.** Each row is a single run (seed 42); the gaps are large, but treat the third decimal
  as noise.
<!-- GPT:END -->

## Run it

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # only for the GPT part
pip install -e .
kharcha count "ज़िले में नए अस्पताल खोले जाएंगे।" --pieces
kharcha serve           # dashboard on http://127.0.0.1:7303
```

### Reproduce

```bash
./scripts/fetch_data.sh             # BBC Hindi news + FLORES-200 from public GitHub repos
python scripts/prepare_data.py      # clean, deduplicate, 90/5/5 split by article
python scripts/train_bpe.py ...     # see the script's header for the four tokenizers
python scripts/token_tax.py         # section 1
python scripts/train_gpt.py bpe_hi_16k --steps 1500   # section 3, one run per tokenizer
python scripts/summarize_gpt.py
```

## Honest limits

- **Published columns are not re-run.** GPT-2, GPT-4, Llama, Qwen, BLOOM, XLM-R and MuRIL numbers come from Petrov et
  al.; this repo checks that the text is the same, not the token counts themselves.
- **Small models, one dataset.** The GPTs are about 3 million non-embedding parameters trained on BBC Hindi news on a
  CPU. They show a direction, not what happens at billions of parameters.
- **Tokens are not the whole bill.** Real API prices, model quality and latency depend on more than token counts.

## Credits

- A. Petrov, E. La Malfa, P. Torr and A. Bibi, *Language Model Tokenizers Introduce Unfairness Between Languages*,
  NeurIPS 2023 ([code and counts](https://github.com/AleksandarPetrov/tokenization-fairness), MIT).
- FLORES-200 (NLLB Team, 2022), CC BY-SA 4.0.
- BBC Hindi news articles collected by
  [AadiSrivastava05/BBC-Hindi-News-Dataset](https://github.com/AadiSrivastava05/BBC-Hindi-News-Dataset-with-web-scraping-script).
  The articles belong to the BBC and are downloaded by the fetch script, not stored here.
- Mistral tokenizers from [`mistral-common`](https://github.com/mistralai/mistral-common) (Apache-2.0).
- Fonts: Noto Sans Devanagari, IBM Plex Sans and Mono (SIL Open Font License).

MIT licence.
