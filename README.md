[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/athrxii-lgtm/SANAD-P04/blob/main/P04_SANAD_CrossPublisher.ipynb)


# P04 — Cross-Publisher Generalization in Arabic News Topic Classification

AI-6302 NLP course project. The project compares TF-IDF + Logistic Regression with fine-tuned AraBERT on SANAD, using two kinds of split:
- a random 70/15/15 split;
- Leave-One-Source-Out (LOSO) over 3 publishers: AlKhaleej, AlArabiya and Akhbarona.

## 1. Setup

```bash
python -m pip install torch==2.15.0 transformers==4.56.2 scikit-learn==1.7.1 pandas==2.1.3 numpy==1.26.4 scipy==1.16.1 matplotlib==3.10.5 python-docx==1.2.0
```

| Item | Version |
|---|---|
| Python | 3.11.9 |
| Hardware | Laptop CPU, no GPU |

`work/results/environment.json` lists the exact versions used.

## 2. Data

SANAD, Mendeley Data, DOI [10.17632/57zpx667y9.2](https://data.mendeley.com/datasets/57zpx667y9/2), licence CC BY 4.0.
- The script downloads `Khaleej.zip`, `Arabiya.zip` and `Akhbarona.zip` into `work/raw/` and skips `SANAD_SUBSET.zip`, because that file repeats articles.
- If the download is blocked, download the zips by hand and set `P04_MANUAL_ZIP` to their path.

## 3a. Google Colab
Open `P04_SANAD_CrossPublisher.ipynb` in Colab (Runtime → GPU T4) and run all cells. Outputs go to `MyDrive/NLP_P04`. Its second code cell sets max length 128 and 2 epochs, as in the report.

## 3b. Exact commands (from scratch)

Run all commands from the project folder.

**1. TF-IDF + LR.** Full grid: 4 splits × raw/normalized × seeds 42, 123, 2026. Takes about 2 minutes plus the download.
```bash
P04_WORK_DIR=work P04_RUN_ARABERT=0 python src/p04_notebook.py > work_tfidf.log
```

**2. AraBERT.** Seed 42, normalized text, max length 128, 2 epochs. Takes about 40 minutes per split on CPU.
```bash
P04_WORK_DIR=work P04_SEEDS=42 P04_ABLATION=0 P04_MAX_LEN=128 P04_EPOCHS=2 python src/p04_notebook.py > work_bert.log
```
- Runs already in `work/results/runs.csv` are skipped, so this command only adds the AraBERT runs.
- On a GPU, add more seeds with `P04_SEEDS=42,123,2026` and the normalization ablation with `P04_ABLATION=1`.

**3. Error labels, paired comparison, per-class F1.**
```bash
python src/label_errors_and_compare.py
```

**4. Rebuild the report.**
```bash
python src/build_report.py
python src/build_slides.py
```

### On Windows PowerShell
Set each variable first, then run the script. For example:
```powershell
$env:P04_WORK_DIR="work"; $env:P04_RUN_ARABERT="0"; python src/p04_notebook.py > work_tfidf.log
```

### Settings that can be changed with environment variables

| Variable | Default | Meaning |
|---|---|---|
| `P04_WORK_DIR` | `./p04_work` | Output folder |
| `P04_MANUAL_ZIP` | empty | Local SANAD zips |
| `P04_PER_CELL` | 195 | Articles per publisher × category |
| `P04_SEEDS` | 42,123,2026 | Model seeds |
| `P04_RUN_ARABERT` | 1 | Set to 0 to skip AraBERT |
| `P04_ABLATION` | 1 | Set to 0 to run AraBERT on normalized text only |
| `P04_MAX_LEN` | 256 | AraBERT max tokens (we used 128) |
| `P04_EPOCHS` | 3 | AraBERT epochs (we used 2) |
| `P04_LR` | 2e-5 | AraBERT learning rate |
| `P04_BERT_SPLITS` | all | AraBERT splits to run |

## 4. Design

| | |
|---|---|
| **Categories** | Culture, Finance, Medical, Politics, Sports, Tech. Religion is dropped because AlArabiya has none. |
| **Sample** | 195 articles per publisher × category, 3,510 in total. Split seed 42. |
| **Splits** | Made once and saved in `work/splits/splits.json` and `split_assignment.csv`. Both models use the same splits. |
| **LOSO** | Train and validation come from 2 publishers. `seen_test` is their test items. `unseen_test` is all 1,170 items of the third publisher. |
| **Generalization gap** | seen − unseen |
| **Model selection** | On validation only. TF-IDF picks C ∈ {0.1, 1, 10}. AraBERT picks the best epoch. The test set is never used for a decision. |
| **Metrics** | Macro-F1 (main), accuracy, per-publisher F1, 95% bootstrap CI (1,000 resamples), confusion matrices, paired bootstrap + McNemar |

## 5. Outputs (`work/`)

| Path | Content |
|---|---|
| `data/sample.csv` | The 3,510 sampled articles |
| `splits/` | Saved split lists |
| `preds/*.csv` | Saved predictions of every run (`id, source, true, pred`) |
| `results/runs.csv` | One row per run and test part, with metrics, CI, time and speed |
| `results/summary_mean_std.csv`, `generalization_gap_*.csv` | Main tables |
| `results/ablation_normalization.csv`, `vocab_reduction.json`, `arabic_issue_rates_by_source.csv` | Arabic normalization analysis |
| `results/publisher_fingerprint_words.csv`, `publisher_guess_accuracy.json`, `topic_top_words_*.csv` | Publisher-style analysis |
| `results/errors_labeled_arabert.csv`, `error_types_summary.csv` | 42 errors sorted into types |
| `results/paired_arabert_vs_tfidf_seed42.csv`, `per_class_f1_unseen_seed42.csv`, `top_confusions_unseen_seed42.csv` | Model comparison |
| `results/cost.csv`, `config.json`, `environment.json` | Cost, settings, versions |
| `figures/` | Confusion matrices |

## 6. Known limits

- AraBERT has only one seed (42) and was trained on CPU.
- There is no AraBERT normalization ablation.
- Memory use was not measured on CPU.
