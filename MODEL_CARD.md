---
language:
  - ur
license: mit
library_name: sklearn
pipeline_tag: text-classification
tags:
  - sentiment-analysis
  - roman-urdu
  - tfidf
  - logistic-regression
metrics:
  - accuracy
  - f1
---

# Model card: roman-urdu-sentiment

## Model details

Two scikit-learn pipelines, one per dataset: TF-IDF over character 2-5 grams (`char_wb`) and word 1-2 grams, both with `min_df=2` and sublinear TF, followed by logistic regression (C=1). Text is lowercased and URLs and @mentions are stripped before featurizing (`data.normalize`).

| File | Classes | Size |
|---|---|---|
| `uci20k.joblib` | positive / neutral / negative | 4.2 MB |
| `rusad.joblib` | positive / negative | 2.3 MB |

Train with `uv run rus train --dataset uci20k` (22 s on an Intel Core i5-8350U laptop CPU) or `--dataset rusad` (4 s). Files are joblib (pickle): only load files you trained yourself or got from a source you trust.

## Intended use

- Sentiment of short informal Roman Urdu text: social media comments, chat messages, reviews written in Latin script.
- A fast, small baseline to compare other Roman Urdu models against, with a reproducible split.
- Aggregate analysis (share of positive comments over many texts), where single errors average out.

## Out-of-scope use

- Urdu in Arabic script (Nastaliq), or English. Neither is in the training data.
- Decisions about individual people (moderation bans, hiring, credit) without human review. 1,234 of the 3,898 UCI 20k test texts (32%) are misclassified.
- Sarcasm, mixed opinions in one sentence, and aspect-level sentiment. The model outputs one label per text.
- Formal or domain-specific text (news, legal, medical). The training data is social media comments.

## Training data

| Dataset | Texts after cleaning | Labels | License | Source |
|---|---|---|---|---|
| Roman Urdu Data Set (UCI 20k) | 19,489 | positive / neutral / negative | CC BY 4.0 | [UCI #458](https://archive.ics.uci.edu/dataset/458/roman+urdu+data+set) |
| Roman Urdu Sentiment Analysis Dataset (RUSAD) | 10,959 | positive / negative | CC BY 4.0 | [UCI #854](https://archive.ics.uci.edu/dataset/854/roman+urdu+sentiment+analysis+dataset+rusad) |

Cleaning: normalize, drop texts that are empty afterwards, keep one copy of duplicate texts, and drop texts that appear with conflicting labels.

Citations:

- Zareen Sharf. Roman Urdu Data Set. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/458/roman+urdu+data+set
- Khawar Mehmood, Daryl Essam, Muhammad Kamran Malik. Roman Urdu Sentiment Analysis Dataset (RUSAD). UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/854/roman+urdu+sentiment+analysis+dataset+rusad. Paper: Mehmood, Essam and Shafi, "Sentiment Analysis System for Roman Urdu", Advances in Intelligent Systems and Computing, 2018.

## Evaluation

Protocol: stratified 80/20 train/test split of the cleaned data (`train_test_split`, `random_state=42`), fit on train, score once on test. Cross-validation: stratified 5-fold (`StratifiedKFold`, `random_state=42`) on all cleaned texts, mean ± std over folds. All numbers below come from `uv run rus train --dataset <name>` and `--cv 5`.

| Dataset | Train / test | Accuracy | Macro F1 | 5-fold CV macro F1 |
|---|---|---|---|---|
| UCI 20k | 15,591 / 3,898 | 0.683 | 0.673 | 0.662 ± 0.009 |
| RUSAD | 8,767 / 2,192 | 0.821 | 0.821 | 0.831 ± 0.007 |

Per-class F1 on the test split:

| Dataset | negative | neutral | positive |
|---|---|---|---|
| UCI 20k | 0.629 | 0.721 | 0.671 |
| RUSAD | 0.820 | | 0.822 |

Cross-dataset (`uv run rus cross`, neutral dropped from UCI 20k): trained on UCI 20k and tested on RUSAD, macro F1 0.761; trained on RUSAD and tested on UCI 20k, 0.682.

## Limitations and bias

- **Neutral confusion.** On UCI 20k most errors involve the neutral class: of 3,898 test texts, 316 negative and 303 positive texts are predicted neutral, against 119 negative predicted positive and 107 positive predicted negative.
- **Social media text only.** Both datasets are mostly social media comments, so spelling, topics and slang follow those sources. Scores on other kinds of text may be lower.
- **Offensive language.** The training data is unfiltered and contains insults and profanity. The model may associate words for groups of people, places or religions with the sentiment those words carried in the comments.
- **Spelling variation.** Character n-grams cover many spellings ("nahi", "nhi", "nahin"), but rare spellings and code-switching with English still cause errors.
- **Mixed sentences.** "khana theek tha magar delivery bohat late thi" (the food was fine but delivery was very late) comes out positive at 0.525.
- **Label noise.** Texts with conflicting labels were removed, but single-annotation labels in both datasets are not audited.
