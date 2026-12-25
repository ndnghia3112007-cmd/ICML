"""Real-data populations (public datasets, local models, no API calls).

For each dataset we pool all labelled splits and obtain CROSS-FITTED predictions
(5 folds: each item is scored by a model trained on the other 4 folds), so every item
of the pool carries an out-of-sample probability vector. The pool is then a finite
population exactly as in populations.py: streams sample it i.i.d. with replacement,
so Phi and tau* are exact functions of the pool.

Models:
  tfidf : TF-IDF (word 1-2 grams + char 3-5 grams) + multinomial logistic regression
  bge   : frozen BAAI/bge-base-en-v1.5 sentence embeddings + logistic regression
Datasets:
  banking77  (PolyAI/banking77; 13,083 items, 77 intents)
  clinc150   (clinc/clinc_oos 'plus'; in-scope items only: 22,500 items, 150 intents)
  civil      (google/civil_comments, validation+test: 194,640 comments; binary
              toxic = toxicity >= 0.5; tfidf only)
Output: data/<dataset>_<model>.npz with pmax, yhat, y (and the score u = 1 - native conf).
"""
import os, sys, time
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA = os.environ.get("JEV_DATA_DIR", os.path.join(ROOT, "data"))
os.makedirs(DATA, exist_ok=True)
SEED = 0


def load_texts(name):
    from datasets import load_dataset, concatenate_datasets
    if name == "banking77":
        d = load_dataset("PolyAI/banking77")
        ds = concatenate_datasets([d["train"], d["test"]])
        return list(ds["text"]), np.array(ds["label"])
    if name == "clinc150":
        d = load_dataset("clinc/clinc_oos", "plus")
        ds = concatenate_datasets([d[s] for s in d.keys()])
        names = d["train"].features["intent"].names
        oos = names.index("oos")
        y = np.array(ds["intent"]); txt = np.array(ds["text"], dtype=object)
        keep = y != oos
        y = y[keep]
        # re-index labels to 0..149
        uniq = np.unique(y); remap = {u: i for i, u in enumerate(uniq)}
        return list(txt[keep]), np.array([remap[v] for v in y])
    if name == "civil":
        d = load_dataset("google/civil_comments")
        ds = concatenate_datasets([d["validation"], d["test"]])
        return list(ds["text"]), (np.array(ds["toxicity"]) >= 0.5).astype(int)
    raise ValueError(name)


def features(name, texts, model):
    if model == "tfidf":
        from sklearn.feature_extraction.text import TfidfVectorizer
        from scipy.sparse import hstack
        w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200_000)
        c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True,
                            max_features=200_000)
        return hstack([w.fit_transform(texts), c.fit_transform(texts)]).tocsr()
    if model == "bge":
        from sentence_transformers import SentenceTransformer
        import torch
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        m = SentenceTransformer("BAAI/bge-base-en-v1.5", device=dev)
        return m.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    raise ValueError(model)


def crossfit(X, y, model, n_folds=5):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    K = len(np.unique(y))
    P = np.zeros((len(y), K))
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    C = 10.0 if model == "tfidf" else 20.0
    for tr, te in skf.split(np.zeros(len(y)), y):
        clf = LogisticRegression(C=C, max_iter=2000)
        clf.fit(X[tr], y[tr])
        P[te] = clf.predict_proba(X[te])
    return P


def build(name, model):
    out = f"{DATA}/{name}_{model}.npz"
    if os.path.exists(out):
        print("exists", out); return
    t0 = time.time()
    texts, y = load_texts(name)
    X = features(name, texts, model)
    P = crossfit(X, y, model)
    K = P.shape[1]
    pmax = P.max(1); yhat = P.argmax(1)
    p2 = np.sort(P, 1)[:, -2]
    np.savez_compressed(out, pmax=pmax, p2=p2, yhat=yhat, y=y, K=K)
    print(name, model, "N", len(y), "K", K, "acc", (yhat == y).mean().round(4),
          f"{time.time()-t0:.0f}s", flush=True)


# ---------------------------------------------------------------------------------------
# Later additions (annotator-fraction noise model).
# ---------------------------------------------------------------------------------------


def build_civil_tox():
    """Per-item annotator toxicity FRACTION for the existing civil pool (same order as
    civil_tfidf.npz: validation+test of google/civil_comments). A single annotator's label
    is modelled as Bernoulli(fraction); the pool label is the majority (fraction >= 1/2), so
    the probability that one annotator disagrees with the pool label is eta_i = min(p_i, 1-p_i)."""
    out = f"{DATA}/civil_tox.npz"
    if os.path.exists(out):
        print("exists", out); return
    from datasets import load_dataset, concatenate_datasets
    d = load_dataset("google/civil_comments")
    ds = concatenate_datasets([d["validation"], d["test"]])
    tox = np.array(ds["toxicity"], dtype=np.float64)
    z = np.load(f"{DATA}/civil_tfidf.npz")
    assert np.array_equal((tox >= 0.5).astype(int), z["y"]), "order mismatch with civil_tfidf.npz"
    np.savez_compressed(out, tox=tox)
    print("civil_tox", len(tox), "mean eta", np.minimum(tox, 1 - tox).mean().round(4))




if __name__ == "__main__":
    import argparse, urllib.request
    ap=argparse.ArgumentParser(description="Build all declared pools in a separate destination")
    ap.add_argument('--output-dir',required=True)
    a=ap.parse_args(); DATA=os.path.abspath(a.output_dir);os.makedirs(DATA,exist_ok=True)
    for dn,model in [('banking77','tfidf'),('banking77','bge'),('clinc150','tfidf'),('clinc150','bge'),('civil','tfidf')]:build(dn,model)
    build_civil_tox()
