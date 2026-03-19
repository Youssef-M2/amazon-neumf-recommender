"""
Amazon Health & Personal Care — NeuMF Recommender
Clean light UI · centered layout · no sidebar

Run:  streamlit run app.py
"""

import gzip, json, os, warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import requests
import streamlit as st
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")

# ── CONFIG ────────────────────────────────────────────────────────────────────
CKPT_PATH    = "model/neumf_Health & Personal Care.pt"
META_URL     = ("https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023"
                "/raw/meta_categories/meta_Health_and_Personal_Care.jsonl.gz")
REVIEW_URL   = ("https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023"
                "/raw/review_categories/Health_and_Personal_Care.jsonl.gz")
LOCAL_META   = "data/meta_health.jsonl.gz"
LOCAL_REVIEW = "data/review_health.jsonl.gz"
TOP_N        = 10
DEVICE       = torch.device("cpu")

# ── PAGE ─────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Amazon Recommender", page_icon="🛍️", layout="centered")

st.markdown("""
<style>
  [data-testid="stAppViewContainer"], [data-testid="stMain"] { background: #ffffff; }
  [data-testid="stSidebar"] { display: none; }
  .block-container { padding-top: 2.5rem; max-width: 720px; }

  .app-title {
      text-align: center; font-size: 1.7rem; font-weight: 700;
      color: #111827; margin-bottom: 0.2rem;
  }
  .app-sub {
      text-align: center; font-size: 0.9rem;
      color: #6b7280; margin-bottom: 2rem;
  }
  .section-label {
      font-size: 0.78rem; font-weight: 600; text-transform: uppercase;
      letter-spacing: 0.08em; color: #9ca3af; margin: 2rem 0 0.6rem;
  }
  .hist-row {
      display: flex; align-items: center; gap: 0.8rem;
      padding: 0.65rem 0; border-bottom: 1px solid #f3f4f6;
  }
  .hist-stars { color: #f59e0b; font-size: 0.85rem; white-space: nowrap; }
  .hist-title { font-size: 0.9rem; color: #374151; }

  .rec-row {
      display: flex; align-items: center; gap: 0.9rem;
      padding: 0.75rem 0; border-bottom: 1px solid #f3f4f6;
  }
  .rec-num {
      font-size: 1rem; font-weight: 700; color: #d1d5db;
      min-width: 1.6rem; text-align: center;
  }
  .rec-title  { font-size: 0.92rem; font-weight: 600; color: #111827; }
  .rec-meta   { font-size: 0.78rem; color: #9ca3af; margin-top: 0.15rem; }
  .rec-score  {
      margin-left: auto; background: #f0fdf4; color: #16a34a;
      font-size: 0.8rem; font-weight: 700; padding: 0.2rem 0.6rem;
      border-radius: 99px; white-space: nowrap;
  }
  .amz-link { color: #f97316; font-size: 0.75rem; text-decoration: none; }
  .amz-link:hover { text-decoration: underline; }

  div[data-testid="stButton"] > button {
      width: 100%; background: #111827; color: #ffffff;
      border: none; border-radius: 10px; padding: 0.65rem 1rem;
      font-size: 0.95rem; font-weight: 600; margin-top: 0.5rem;
  }
  div[data-testid="stButton"] > button:hover { background: #374151; }
</style>
""", unsafe_allow_html=True)


# ── NeuMF ─────────────────────────────────────────────────────────────────────
class NeuMF(nn.Module):
    def __init__(self, num_users, num_items,
                 gmf_dim=64, mlp_dim=64, mlp_layers=None, dropout=0.2):
        super().__init__()
        if mlp_layers is None:
            mlp_layers = [256, 128, 64]
        self.gmf_user_emb = nn.Embedding(num_users, gmf_dim)
        self.gmf_item_emb = nn.Embedding(num_items, gmf_dim)
        self.mlp_user_emb = nn.Embedding(num_users, mlp_dim)
        self.mlp_item_emb = nn.Embedding(num_items, mlp_dim)
        blocks, in_dim = [], mlp_dim * 2
        for out_dim in mlp_layers:
            blocks += [nn.Linear(in_dim, out_dim),
                       nn.BatchNorm1d(out_dim), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = out_dim
        self.mlp     = nn.Sequential(*blocks)
        self.predict = nn.Linear(mlp_layers[-1] + gmf_dim, 1)

    def forward(self, users, items):
        gmf = self.gmf_user_emb(users) * self.gmf_item_emb(items)
        mlp = self.mlp(torch.cat([self.mlp_user_emb(users),
                                   self.mlp_item_emb(items)], dim=-1))
        return torch.sigmoid(self.predict(torch.cat([gmf, mlp], dim=-1)).squeeze(-1))


# ── UTILS ─────────────────────────────────────────────────────────────────────
def stream_download(url, dest):
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    bar = st.progress(0, text="Downloading …")
    with requests.get(url, stream=True, timeout=180) as r:
        r.raise_for_status()
        total, done = int(r.headers.get("content-length", 0)), 0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=32 * 1024 * 1024):
                f.write(chunk); done += len(chunk)
                bar.progress(min(done / total, 1.0) if total else 0,
                             text=f"Downloading … {done/1e6:.0f} / {total/1e6:.0f} MB")
    bar.empty()


def parse_jsonl_gz(path):
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def stars(r):
    r = float(r)
    return "★" * int(r) + "☆" * (5 - int(r)) + f" {r:.1f}"


# ── CACHED LOADERS ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_checkpoint():
    if not os.path.exists(CKPT_PATH):
        st.error(f"Checkpoint not found: `{CKPT_PATH}`  \n"
                 "Put the `.pt` file inside the `model/` folder.")
        st.stop()
    ckpt  = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    cfg   = ckpt["config"]
    model = NeuMF(**cfg).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    u2i = ckpt["user2idx"]
    i2i = ckpt["item2idx"]
    return model, u2i, i2i, {v: k for k, v in u2i.items()}, {v: k for k, v in i2i.items()}, cfg


@st.cache_resource(show_spinner=False)
def load_meta():
    if not os.path.exists(LOCAL_META):
        with st.spinner("Downloading product metadata (one-time) …"):
            stream_download(META_URL, LOCAL_META)
    raw  = parse_jsonl_gz(LOCAL_META)
    cols = [c for c in ["parent_asin", "title", "average_rating", "price"]
            if c in raw.columns]
    return raw[cols].drop_duplicates("parent_asin").set_index("parent_asin")


@st.cache_resource(show_spinner=False)
def load_interactions(user2idx, item2idx):
    if not os.path.exists(LOCAL_REVIEW):
        with st.spinner("Downloading reviews (one-time) …"):
            stream_download(REVIEW_URL, LOCAL_REVIEW)
    raw = parse_jsonl_gz(LOCAL_REVIEW)
    df  = raw[["user_id", "parent_asin", "rating", "timestamp"]].copy()
    df.columns = ["user_id", "item_id", "rating", "timestamp"]
    df["rating"] = df["rating"].astype(float)
    df = df.dropna()
    df = df[df["user_id"].isin(user2idx) & df["item_id"].isin(item2idx)]
    df["u"] = df["user_id"].map(user2idx).astype(int)
    df["i"] = df["item_id"].map(item2idx).astype(int)
    user_pos: dict = defaultdict(set)
    for u, i in zip(df["u"], df["i"]):
        user_pos[u].add(i)
    return df, user_pos


# ── INFERENCE ─────────────────────────────────────────────────────────────────
@torch.no_grad()
def get_recommendations(model, user_idx, num_items, user_pos):
    scores = model(
        torch.tensor([user_idx] * num_items, dtype=torch.long),
        torch.arange(num_items, dtype=torch.long),
    ).numpy()
    scores[list(user_pos[user_idx])] = -1.0
    return np.argsort(-scores)[:TOP_N], scores


# ── MAIN ──────────────────────────────────────────────────────────────────────
def main():
    os.makedirs("data",  exist_ok=True)
    os.makedirs("model", exist_ok=True)

    # load resources
    model, user2idx, item2idx, idx2user, idx2item, cfg = load_checkpoint()
    meta_df                        = load_meta()
    interactions_df, user_pos      = load_interactions(user2idx, item2idx)
    num_items                      = cfg["num_items"]

    # ── Title ──────────────────────────────────────────────────────────────────
    st.markdown('<div class="app-title">🛍️ Amazon Recommender</div>', unsafe_allow_html=True)
    st.markdown('<div class="app-sub">Health &amp; Personal Care · NeuMF</div>',
                unsafe_allow_html=True)

    # ── User selector ──────────────────────────────────────────────────────────
    all_users    = sorted(user2idx.keys())
    selected_uid = st.selectbox(
        "User ID",
        options=all_users,
        label_visibility="collapsed",
        placeholder="Search or select a User ID …",
    )

    run = st.button("Show Recommendations")

    if not selected_uid:
        return

    user_idx = user2idx[selected_uid]

    # ── Recent interactions ────────────────────────────────────────────────────
    st.markdown('<div class="section-label">Recent Interactions</div>',
                unsafe_allow_html=True)

    history = (interactions_df[interactions_df["u"] == user_idx]
               .sort_values("timestamp", ascending=False).head(5))

    if history.empty:
        st.caption("No interaction history available for this user.")
    else:
        for _, row in history.iterrows():
            iid   = idx2item.get(int(row["i"]), "")
            title = (str(meta_df.loc[iid, "title"])[:65]
                     if iid in meta_df.index else iid)
            st.markdown(f"""
            <div class="hist-row">
                <span class="hist-stars">{stars(row["rating"])}</span>
                <span class="hist-title">{title}</span>
            </div>""", unsafe_allow_html=True)

    # ── Recommendations ────────────────────────────────────────────────────────
    if run:
        with st.spinner("Generating recommendations …"):
            top_idx, scores = get_recommendations(model, user_idx, num_items, user_pos)

        st.markdown('<div class="section-label">Top 10 Recommendations</div>',
                    unsafe_allow_html=True)

        for rank, item_idx in enumerate(top_idx, 1):
            iid     = idx2item[item_idx]
            score   = float(scores[item_idx])
            amz_url = f"https://www.amazon.com/dp/{iid}"

            if iid in meta_df.index:
                row      = meta_df.loc[iid]
                title    = str(row.get("title", iid))[:70]
                avg_r    = row.get("average_rating", None)
                price    = row.get("price", None)
                meta_str = " · ".join(filter(None, [
                    stars(avg_r) if avg_r and not pd.isna(avg_r) else None,
                    f"${price}"  if price  and not pd.isna(price)  else None,
                ]))
            else:
                title, meta_str = iid, ""

            sep = "&nbsp;·&nbsp;" if meta_str else ""
            st.markdown(f"""
            <div class="rec-row">
                <span class="rec-num">{rank}</span>
                <div style="flex:1;min-width:0;">
                    <div class="rec-title">{title}</div>
                    <div class="rec-meta">
                        {meta_str}{sep}
                        <a class="amz-link" href="{amz_url}" target="_blank">
                            View on Amazon ↗
                        </a>
                    </div>
                </div>
                <span class="rec-score">{score:.3f}</span>
            </div>""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
