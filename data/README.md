# Data

Not committed. `./scripts/fetch_data.sh` downloads:

- **BBC Hindi news articles** (collected by Aadi Srivastava, public GitHub repository) into `bbc_hindi.csv`
- From Petrov et al.'s [tokenization-fairness](https://github.com/AleksandarPetrov/tokenization-fairness) repository
  (NeurIPS 2023, MIT): the **FLORES-200** sentences they used (CC BY-SA 4.0) into `flores200_dataset/`, and their
  published token counts into `petrov_lengths.csv`

`python scripts/prepare_data.py` then cleans and deduplicates the news and writes `hi_train.txt`, `hi_val.txt` and
`hi_test.txt`, split 90/5/5 by article.
