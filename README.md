# 🛍️ Amazon Product Recommender — NeuMF

> Neural Matrix Factorization recommender system built on the Amazon Reviews 2023 dataset (Health & Personal Care), featuring a clean Streamlit web interface.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?style=flat-square&logo=pytorch)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-ff4b4b?style=flat-square&logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## 📌 Overview

This project builds an end-to-end **collaborative filtering recommender system** using **Neural Matrix Factorization (NeuMF)**, combining:

- **GMF** (Generalised Matrix Factorisation) — captures linear user–item interactions via element-wise embedding products
- **MLP** (Multi-Layer Perceptron) — captures non-linear, higher-order interactions via deep layers

The trained model is served through a minimal **Streamlit app** where you can select any user and instantly see their interaction history and personalised Top-10 product recommendations.

---

## 🗂️ Project Structure

```
amazon-neumf-recommender/
│
├── app.py                          # Streamlit web application
├── NeuMF notebook.ipynb            # Full training notebook (data → model)
├── requirements.txt                # Python dependencies
│
├── model/
│   └── neumf_Health & Personal Care.pt   # Trained model checkpoint
│
├── data/                           # Auto-created — cached dataset files
│   ├── meta_health.jsonl.gz
│   └── review_health.jsonl.gz
│
└── .venv/                          # Virtual environment (not committed)
```

---

## 📊 Dataset

**Amazon Reviews 2023 — Health & Personal Care**  
Source: [McAuley Lab · UCSD](https://amazon-reviews-2023.github.io/)  
Format: JSONL (gzip), loaded directly from URL — no manual download needed.

| Split | Records |
|---|---|
| Raw reviews | 494,121 |
| After 3-core filtering | ~7,000 |
| Users | 1,489 |
| Items | 1,461 |
| Train interactions | 5,403 |

---

## 🧠 Model Architecture

```
User ID ──► GMF User Embedding ──┐
         └─► MLP User Embedding ──┤
                                  ├──► Concat ──► Linear ──► σ ──► ŷ
Item ID ──► GMF Item Embedding ──┤
         └─► MLP Item Embedding ──┘
                ↑                ↑
         element-wise ×     concat + BN + ReLU + Dropout
```

| Hyperparameter | Value |
|---|---|
| GMF dim | 64 |
| MLP dim | 64 |
| MLP layers | [256, 128, 64] |
| Dropout | 0.2 |
| Optimizer | Adam (lr=1e-3, wd=1e-5) |
| LR Scheduler | CosineAnnealingLR |
| Loss | Binary Cross-Entropy |
| Negative samples | 4 per positive |
| Early stopping patience | 7 epochs |

---

## 📈 Results

| Metric | Value |
|---|---|
| **HR@10** | 0.4238 |
| **NDCG@10** | 0.3801 |
| **ROC-AUC** | 0.6952 |
| Best epoch | 15 / 50 |
| Random baseline HR@10 | 0.10 |
| Improvement over random | **4.2×** |

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/amazon-neumf-recommender.git
cd amazon-neumf-recommender
```

### 2. Create and activate virtual environment

```bash
# Create
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Activate (Mac / Linux)
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the model checkpoint

Place your trained checkpoint inside the `model/` folder:
```
model/neumf_Health & Personal Care.pt
```

> To train from scratch, run all cells in `NeuMF notebook.ipynb`. The checkpoint will be saved automatically.

### 5. Launch the app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 🖥️ App Preview

The interface has three elements:

1. **User ID search bar** — searchable dropdown of all 1,489 users
2. **Recent Interactions** — last 5 products the user rated (shown immediately)
3. **Top-10 Recommendations** — personalised suggestions with star ratings, price, NeuMF score, and a direct Amazon link (shown after clicking the button)

---

## 📓 Notebook Walkthrough

The notebook (`NeuMF notebook.ipynb`) covers the full pipeline:

| Section | Description |
|---|---|
| 1 | Setup & imports |
| 2 | Dataset loading from URL (chunked stream download) |
| 3 | Exploratory data analysis |
| 4 | K-core filtering, ID encoding, train/val/test split |
| 5 | PyTorch Dataset with negative sampling |
| 6 | NeuMF model definition |
| 7 | Training loop with early stopping + cosine LR |
| 8 | Training curves |
| 9 | Final evaluation (HR@10, NDCG@10, AUC) |
| 10 | t-SNE embedding visualisation |
| 11 | Top-N recommendations with metadata |
| 12 | Save & load checkpoint |
| 13 | Experiment summary |

---

## 🔧 Requirements

```
streamlit>=1.32.0
torch>=2.0.0
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
requests>=2.31.0
scikit-learn>=1.3.0
seaborn>=0.12.0
tqdm>=4.65.0
```

---

## 🔭 Next Steps

| Upgrade | Description |
|---|---|
| **LightGCN** | Graph-based embedding propagation over the user-item graph |
| **BPR Loss** | Bayesian Personalised Ranking — directly optimises ranking |
| **Larger embeddings** | Try dim=128 for more expressive representations |
| **Content-based features** | Add BERT title embeddings as side information |
| **FAISS ANN** | Approximate nearest neighbours for production-scale serving |

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- Dataset: [McAuley Lab Amazon Reviews 2023](https://amazon-reviews-2023.github.io/)
- Model: [NeuMF — He et al., 2017](https://arxiv.org/abs/1708.05031)
