# Dataset / Veri Kaynağı

**Source:** ULB Machine Learning Group & Worldline — [Credit Card Fraud Detection (Kaggle)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

Running `python diagnostics.py --download` (or `python fraud_experiment.py --download`) automatically downloads the dataset and verifies its SHA-256 checksum. If automatic download is unavailable, download `creditcard.csv` manually from Kaggle and place it in this `data/` directory.

`python diagnostics.py --download` (veya `python fraud_experiment.py --download`) komutu veriyi Kaggle'dan indirip SHA-256 özetini doğrular. Otomatik indirme mümkün olmazsa `creditcard.csv` dosyasını Kaggle'dan indirip bu `data/` dizinine yerleştirin.

- **Expected SHA-256 / Beklenen SHA-256:** `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`
- **Git scope:** Raw CSV and ZIP archives are excluded via `.gitignore`; aggregated experiment metrics and plots are versioned under `results/`.
