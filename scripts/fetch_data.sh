#!/usr/bin/env bash
# BBC Hindi news articles and FLORES-200 (dev + devtest), both from public GitHub repositories.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
[ -f data/bbc_hindi.csv ] || curl -fL \
  https://raw.githubusercontent.com/AadiSrivastava05/BBC-Hindi-News-Dataset-with-web-scraping-script/main/bbc_hindi_articles_with_categories_cleaned.csv \
  -o data/bbc_hindi.csv
if [ ! -d data/flores200_dataset ]; then
  tmp=$(mktemp -d)
  git clone --depth 1 https://github.com/AleksandarPetrov/tokenization-fairness "$tmp/tf"
  cp -r "$tmp/tf/flores200_dataset" data/
  cp "$tmp/tf/assets/tokenization_lengths_validated.csv" data/petrov_lengths.csv
fi
echo "data ready in ./data"
