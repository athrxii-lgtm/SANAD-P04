# Installing and re-running P04 on a new machine

## 1. Requirements
- Python 3.11 (the reported run used 3.11.9).
- About 3 GB free disk space (SANAD download + AraBERT weights).
- Internet access to `data.mendeley.com` and `huggingface.co`.
- CPU is enough. A GPU only makes AraBERT faster.

## 2. Set up the folder
Create one project folder and arrange the submission files like this:

```
P04/
  src/                      <- from 3_Code/src
  P04_SANAD_CrossPublisher.ipynb
  requirements.txt
  work/                     <- copy of 4_Results (results, splits, preds, figures, data)
```

The scripts read and write `work/`. Copying `4_Results` to `work/` keeps the saved splits, so a re-run uses exactly the same 3,510 articles and splits.

## 3. Install
```bash
cd P04
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## 4. Quick check (no training, about 1 minute)
Re-compute the paired comparison and error tables from the saved predictions:
```bash
python src/label_errors_and_compare.py
```
The printed numbers should match Table 4 of the report.

## 5. Full re-run (same settings as the report)
`results/runs.csv` lists finished runs; the notebook skips them. To retrain from scratch, rename `work/results/runs.csv` first.

TF-IDF (3 seeds, normalization on/off, about 5 minutes):
```bash
# Windows PowerShell
$env:P04_WORK_DIR="work"; $env:P04_RUN_ARABERT="0"; python src/p04_notebook.py
# Mac/Linux
P04_WORK_DIR=work P04_RUN_ARABERT=0 python src/p04_notebook.py
```

AraBERT (seed 42, 128 tokens, 2 epochs, normalized text only; about 40 minutes per run on CPU, 4 runs):
```bash
# Windows PowerShell
$env:P04_WORK_DIR="work"; $env:P04_RUN_ARABERT="1"; $env:P04_SEEDS="42"; $env:P04_MAX_LEN="128"; $env:P04_EPOCHS="2"; $env:P04_ABLATION="0"; python src/p04_notebook.py
# Mac/Linux
P04_WORK_DIR=work P04_SEEDS=42 P04_MAX_LEN=128 P04_EPOCHS=2 P04_ABLATION=0 python src/p04_notebook.py
```
Then run `python src/label_errors_and_compare.py` again.

Note: the code defaults (256 tokens, 3 epochs, 3 seeds) are the intended GPU settings. The environment variables above reproduce the CPU settings used in the report.

## 6. Google Colab (alternative)
Open `P04_SANAD_CrossPublisher.ipynb` in Colab, choose a T4 GPU, put the `work` folder at `MyDrive/NLP_P04/`, and Run all.

## 7. Common problems
- **Download fails (HTTP 403):** download the three SANAD zips (Akhbarona, Arabiya, Khaleej) from Mendeley (DOI 10.17632/57zpx667y9.2) by hand and set `P04_MANUAL_ZIP` to the zip path.
- **Out of memory with AraBERT:** lower the batch size in `CFG` (BATCH_SIZE) to 8.
- **Small differences in numbers:** different pandas/scikit-learn/torch versions can change results slightly. Use the versions in `requirements.txt`.
