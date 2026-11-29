[![License: BUSL-1.1](https://img.shields.io/badge/license-BUSL--1.1-blue.svg)](./LICENSE)
# Scentient

A Streamlit app for exploring perfumes, finding cheaper alternatives, and predicting how molecules smell.

- **Browse**: filter 46,888 Fragrantica perfumes by note, house, rating, audience and price tier.
- **Search**: rank perfumes by TF-IDF similarity to a list of notes and accords.
- **Alternatives**: find perfumes with a similar note structure. Rare notes weigh more, same-layer matches beat cross-layer ones, and flankers are pushed down. Shows an estimated price per 100 ml and the saving against the original, with filters for cheaper-only, clone houses and a price cap.
- **Odor predictor**: parse a SMILES string with RDKit, compute Mordred descriptors, and score 138 odor words such as fruity, woody or musk.
- **Model**: cross-validated accuracy, per-word accuracy, the descriptors the model relies on, and a button to retrain.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Data

| File | What it is |
| --- | --- |
| `data/perfumes.csv` | The catalogue the app uses. Built by `python src/build_catalogue.py` from the two Fragrantica scrapes below. |
| `data/fragrantica_cleaned.csv` | 24,063 perfumes with parsed note layers. |
| `data/fragrantica_perfumes.csv` | 70,103 perfumes with notes only in free text; parsed to add 22,825 more. |
| `data/brand_prices.csv` | Typical retail price per 100 ml for 270 houses, covering about 91% of all ratings. These are estimates by house, not live prices. |
| `data/odor_molecules.csv` | 4,983 odorants with 138 odor descriptors: curated GoodScents and Leffingwell data released with the Principal Odor Map paper (Lee et al., *Science* 2023) through [OpenPOM](https://github.com/ARY2260/openpom). |
| `data/mordred_features.csv.gz` | Cached Mordred descriptors for those molecules, so retraining doesn't recompute them. |

## Odor model

A blend of one-vs-rest logistic regression and two small neural networks over about 1,400 Mordred descriptors. A random forest scored the same but was about 1 GB, too large to ship. With 5-fold cross-validation:

| Metric | Score |
| --- | --- |
| At least one of the top 3 predicted words is correct | 88% (63% when always guessing the most common words) |
| Average ROC AUC over 138 words | 0.87 |

```bash
python src/main.py --train                       # cross-validate and refit (a few minutes)
python src/main.py --predict "COc1cc(C=O)ccc1O"  # top odor words for a SMILES
python src/main.py --dupe "baccarat rouge 540"   # closest perfumes by note structure
```
