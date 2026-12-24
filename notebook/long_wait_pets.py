# %% [markdown]
# # Sponsor long-wait pets: which pets will wait longest for a home?
#
# This notebook is the data science half of the **Long-Wait Pets** entry for *PetFinder.my - AI Fur Good*.
#
# **The idea.** Some pets wait months for a home while others are adopted in days. If we can predict, on the day
# a pet is listed, which ones are likely to wait 100+ days, donors can sponsor exactly those pets: their food,
# vaccines and extra promotion while they wait. The web app shows the pets the model ranks highest, explains in
# plain words what is slowing each one down, and takes sponsorships (simulated payments in this demo).
#
# **What this notebook does, start to finish:**
# 1. Finds the adoption table, label files, photos and sentiment files in the attached data.
# 2. Builds features from the listing only (things known on the day the pet is posted).
# 3. Tests the model honestly: 5-fold cross-validation **grouped by rescuer**, so the same rescuer never appears
#    in both the training and the test fold. We also show how much a naive split would overstate the score.
# 4. Compares against two baselines, checks calibration, and checks the score separately for dogs, cats and age groups.
# 5. Exports what the web app needs: `model.json` (a small model that runs in the browser) and `metrics.json`.
#    The pet list and photos are only written when `EXPORT_PETS = True`, so contest data isn't offered as a download here.
#
# **Target.** `AdoptionSpeed` is 0 (same day) to 4 (not adopted after 100 days). We call a pet *long-wait* when
# `AdoptionSpeed == 4`. We also report the full 0-4 ordinal score (quadratic weighted kappa) for comparison with
# earlier PetFinder work.
#
# Runs on Kaggle's free CPU in a few minutes. No internet needed. No requests to petfinder.my.

# %%
import os, re, json, shutil, zipfile, warnings, time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, cohen_kappa_score
import lightgbm as lgb

warnings.filterwarnings("ignore")
T0 = time.time()
SEED = 42
N_FOLDS = 5
N_TEXT_COMPONENTS = 16
N_SPONSOR_PETS = 60          # how many pets go on the sponsor page
TOP_SHARE = 0.10             # "the pets we would feature" = top 10% by predicted risk
EXPORT_PETS = False          # True also writes pets.json and photos for the website. Off here, so contest data is not offered as a download
np.random.seed(SEED)

INPUT_DIR = Path(os.environ.get("PETFINDER_INPUT", "/kaggle/input"))
WORK_DIR = Path(os.environ.get("PETFINDER_OUTPUT", "/kaggle/working"))
OUT_DIR = WORK_DIR / "site_export"
if OUT_DIR.exists():
    shutil.rmtree(OUT_DIR)
(OUT_DIR / "photos").mkdir(parents=True, exist_ok=True)
(OUT_DIR / "charts").mkdir(parents=True, exist_ok=True)
print("Input:", INPUT_DIR, "| Output:", OUT_DIR)

# %% [markdown]
# ## 1. Find the data
# The contest attaches more than one dataset, and folder names can differ, so instead of hard-coding paths we look
# for files by their columns: the adoption table is the largest CSV with both `PetID` and `AdoptionSpeed`.

# %%
all_csvs = sorted(INPUT_DIR.rglob("*.csv"))
heads = {}
for p in all_csvs:
    try:
        heads[p] = set(pd.read_csv(p, nrows=3).columns)
    except Exception as e:
        print("Skipping unreadable CSV:", p, e)

def find_csv(required, largest=True):
    hits = [p for p, cols in heads.items() if set(required) <= cols]
    if not hits:
        return None
    return max(hits, key=lambda p: p.stat().st_size) if largest else hits[0]

TRAIN_CSV = find_csv(["PetID", "AdoptionSpeed"])
assert TRAIN_CSV is not None, "No CSV with PetID and AdoptionSpeed found. Attach the Adoption Prediction dataset."
BREED_CSV = find_csv(["BreedID", "BreedName"])
COLOR_CSV = find_csv(["ColorID", "ColorName"])
STATE_CSV = find_csv(["StateID", "StateName"])
print("Adoption table:", TRAIN_CSV)
print("Breed labels:  ", BREED_CSV)
print("Colour labels: ", COLOR_CSV)
print("State labels:  ", STATE_CSV)

df = pd.read_csv(TRAIN_CSV)
print(f"\n{len(df):,} listings, {df.shape[1]} columns")

EXPECTED = ["Type", "Name", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "MaturitySize",
            "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "State",
            "RescuerID", "VideoAmt", "Description", "PetID", "PhotoAmt", "AdoptionSpeed"]
missing = [c for c in EXPECTED if c not in df.columns]
extra = [c for c in df.columns if c not in EXPECTED]
print("Missing expected columns:", missing or "none")
print("Extra columns (ignored):", extra or "none")
for c, default in [("Breed2", 0), ("Color2", 0), ("Color3", 0), ("VideoAmt", 0), ("PhotoAmt", 0),
                   ("Quantity", 1), ("Fee", 0), ("Name", np.nan), ("Description", ""), ("RescuerID", "unknown")]:
    if c not in df.columns:
        df[c] = default
df = df.dropna(subset=["AdoptionSpeed"]).reset_index(drop=True)
df["AdoptionSpeed"] = df["AdoptionSpeed"].astype(int)

# One pass over the input folders finds photos (<PetID>-<n>.jpg) and sentiment files (<PetID>.json
# in a folder with 'sentiment' in its path). Folders that hold neither are listed but not opened.
photo_index, sentiment_paths = {}, {}
pat = re.compile(r"^([0-9a-zA-Z]+)-(\d+)\.(jpg|jpeg|png)$")
pet_ids = set(df["PetID"].astype(str))
for dirpath, _, files in os.walk(INPUT_DIR):
    is_sent = "sentiment" in dirpath.lower()
    for f in files:
        if is_sent and f.endswith(".json") and f[:-5] in pet_ids:
            sentiment_paths[f[:-5]] = os.path.join(dirpath, f)
            continue
        m = pat.match(f)
        if m and m.group(1) in pet_ids:
            n = int(m.group(2))
            if m.group(1) not in photo_index or n < photo_index[m.group(1)][0]:
                photo_index[m.group(1)] = (n, Path(dirpath) / f)
print(f"Pets with at least one photo file: {len(photo_index):,}")

sentiment = {}
for pid, path in sentiment_paths.items():
    try:
        d = json.load(open(path, encoding="utf-8")).get("documentSentiment", {})
        sentiment[pid] = (d.get("score", np.nan), d.get("magnitude", np.nan))
    except Exception:
        pass
print(f"Pets with a sentiment file: {len(sentiment):,}")

# %% [markdown]
# ## 2. A first look

# %%
speed_names = {0: "Same day", 1: "1-7 days", 2: "8-30 days", 3: "31-90 days", 4: "100+ days (not adopted)"}
dist = df["AdoptionSpeed"].value_counts().sort_index()
print((dist / len(df)).rename(index=speed_names).round(3))
BASE_RATE = float((df["AdoptionSpeed"] == 4).mean())
print(f"\nShare of long-wait pets (AdoptionSpeed == 4): {BASE_RATE:.1%}")
print(f"Rescuers: {df['RescuerID'].nunique():,}. The biggest rescuer posted {df['RescuerID'].value_counts().iloc[0]:,} listings.")

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.bar([speed_names[i] for i in dist.index], dist.values, color="#7a9cc6")
ax.set_ylabel("Listings"); ax.set_title("How long pets waited")
plt.xticks(rotation=20, ha="right"); plt.tight_layout()
plt.savefig(OUT_DIR / "charts" / "adoption_speed.png", dpi=120); plt.show()

# %% [markdown]
# ## 3. Features
# Only things known on the day a pet is listed. `rescuer_listings` (how many pets the same rescuer has posted) is
# a property of the rescuer, not of the outcome, so it is fair to use; the grouped split below stops the model from
# simply memorising each rescuer.

# %%
CONTACT = re.compile(r"(\+?\d[\d\-\s]{6,}\d)|([\w\.-]+@[\w\.-]+\.\w+)|(https?://\S+)|(www\.\S+)")
NO_NAME = re.compile(r"^(no ?name|unknown|none|nil|-|\?|not yet named|noname)$", re.I)

def add_features(d):
    d = d.copy()
    desc = d["Description"].fillna("").astype(str)
    d["desc_text"] = desc
    d["desc_words"] = desc.str.split().str.len().fillna(0).astype(int)
    d["desc_chars"] = desc.str.len()
    name = d["Name"].fillna("").astype(str).str.strip()
    d["has_name"] = ((name != "") & ~name.str.match(NO_NAME)).astype(int)
    d["name_len"] = name.str.len()
    d["is_mixed"] = ((d["Breed1"] == 307) | ((d["Breed2"] > 0) & (d["Breed2"] != d["Breed1"]))).astype(int)
    d["n_colors"] = (d[["Color1", "Color2", "Color3"]] > 0).sum(axis=1)
    d["fee_free"] = (d["Fee"] == 0).astype(int)
    d["has_video"] = (d["VideoAmt"] > 0).astype(int)
    d["rescuer_listings"] = d.groupby("RescuerID")["PetID"].transform("count")
    d["sent_score"] = d["PetID"].map(lambda i: sentiment.get(i, (np.nan, np.nan))[0])
    d["sent_mag"] = d["PetID"].map(lambda i: sentiment.get(i, (np.nan, np.nan))[1])
    return d

df = add_features(df)
y_long = (df["AdoptionSpeed"] == 4).astype(int).values
y_ord = df["AdoptionSpeed"].values
groups = df["RescuerID"].astype(str).values

CAT_COLS = ["Type", "Gender", "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health",
            "State", "Breed1", "Color1"]
NUM_COLS = ["Age", "Quantity", "Fee", "PhotoAmt", "VideoAmt", "desc_words", "desc_chars", "has_name", "name_len",
            "is_mixed", "n_colors", "fee_free", "has_video", "rescuer_listings", "sent_score", "sent_mag"]
for c in CAT_COLS:
    df[c] = df[c].fillna(0).astype(int).astype("category")   # categories set once from the whole table (no labels used)

def text_block(train_text, other_texts):
    tf = TfidfVectorizer(min_df=3, max_features=20000, ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
    Xtr = tf.fit_transform(train_text)
    k = max(2, min(N_TEXT_COMPONENTS, Xtr.shape[1] - 1))
    svd = TruncatedSVD(n_components=k, random_state=SEED)
    cols = [f"text_{i}" for i in range(k)]
    out = [pd.DataFrame(svd.fit_transform(Xtr), columns=cols)]
    for t in other_texts:
        out.append(pd.DataFrame(svd.transform(tf.transform(t)), columns=cols))
    return out

def gbm_matrix(d, text_df):
    X = d[CAT_COLS + NUM_COLS].reset_index(drop=True)
    return pd.concat([X, text_df.reset_index(drop=True)], axis=1)

GBM_PARAMS = dict(n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                  random_state=SEED, verbose=-1, max_cat_to_onehot=8, cat_smooth=20)

# %% [markdown]
# ### The small browser model
# The shelter tool on the website scores a new listing **inside the visitor's browser**, so it costs nothing to run.
# For that we use a logistic regression on fields a rescuer can type into a form. It is exported as plain numbers
# in `model.json` and re-implemented in about 15 lines of JavaScript.

# %%
LR_NUM = [  # name, transform
    ("Age", "log1p"), ("Quantity", "none"), ("Fee", "log1p"), ("PhotoAmt", "log1p"),
    ("desc_words", "log1p"), ("has_video", "none"), ("has_name", "none"), ("is_mixed", "none")]
LR_CAT = ["Type", "Gender", "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health"]

def _tf(v, how):
    v = v.astype(float).fillna(0)
    return np.log1p(v.clip(lower=0)) if how == "log1p" else v

def lr_fit_spec(d):
    spec = {"numeric": [], "categorical": []}
    for c, how in LR_NUM:
        v = _tf(d[c], how)
        spec["numeric"].append({"name": c, "transform": how, "mean": float(v.mean()), "std": float(v.std() or 1.0)})
    for c in LR_CAT:
        spec["categorical"].append({"name": c, "levels": sorted(int(x) for x in d[c].astype(int).unique())})
    return spec

def lr_matrix(d, spec):
    cols = []
    for f in spec["numeric"]:
        cols.append(((_tf(d[f["name"]], f["transform"]) - f["mean"]) / f["std"]).values)
    for f in spec["categorical"]:
        v = d[f["name"]].astype(int).values
        for lvl in f["levels"]:
            cols.append((v == lvl).astype(float))
    return np.column_stack(cols)

# %% [markdown]
# ## 4. Honest testing: 5-fold cross-validation grouped by rescuer
# Many rescuers post dozens of pets with similar text and photos. If the same rescuer sits in both the training and
# the test fold, the model can recognise the rescuer instead of learning what makes a pet wait, and the score looks
# better than it will be on new rescuers. So every fold holds out whole rescuers (`StratifiedGroupKFold`), and the
# folds keep the same mix of adoption speeds.
#
# For each fold we fit everything (text vectoriser, scaler, models) on the training part only, then score the
# held-out part. We compare:
# - **Prior baseline:** predicts the overall long-wait rate for everyone (AUC 0.5 by definition).
# - **Browser model:** the small logistic regression above.
# - **Main model:** LightGBM on all listing features plus description text.
#
# Metrics: ROC-AUC (ranking), average precision (vs the base rate), Brier score (probability quality), and
# **precision in the top 10%**: of the pets we would put on the sponsor page, how many really waited 100+ days.

# %%
def precision_at(y, p, share=TOP_SHARE):
    k = max(1, int(round(len(p) * share)))
    idx = np.argsort(-p)[:k]
    return float(y[idx].mean())

def dist_match_classes(pred, train_labels):
    """Turn a regression score into classes 0-4 so the class mix matches the training fold (uses no test labels)."""
    props = np.bincount(train_labels, minlength=5) / len(train_labels)
    cuts = np.quantile(pred, np.cumsum(props)[:-1])
    return np.searchsorted(cuts, pred, side="right")

def run_cv(splitter, use_groups=True, full=True):
    oof = {"gbm": np.zeros(len(df)), "lr": np.zeros(len(df)), "prior": np.zeros(len(df)), "ord": np.zeros(len(df), int)}
    rows = []
    split_iter = splitter.split(df, y_ord, groups) if use_groups else splitter.split(df, y_ord)
    for fold, (tr, va) in enumerate(split_iter):
        dtr, dva = df.iloc[tr], df.iloc[va]
        ttr, tva = text_block(dtr["desc_text"], [dva["desc_text"]])
        Xtr, Xva = gbm_matrix(dtr, ttr), gbm_matrix(dva, tva)
        gbm = lgb.LGBMClassifier(**GBM_PARAMS).fit(Xtr, y_long[tr])
        oof["gbm"][va] = gbm.predict_proba(Xva)[:, 1]
        r = {"fold": fold, "n_test": len(va), "rescuers_test": dva["RescuerID"].nunique()}
        r["gbm_auc"] = roc_auc_score(y_long[va], oof["gbm"][va])
        if full:
            oof["prior"][va] = y_long[tr].mean()
            spec = lr_fit_spec(dtr)
            lr = LogisticRegression(C=0.5, max_iter=3000).fit(lr_matrix(dtr, spec), y_long[tr])
            oof["lr"][va] = lr.predict_proba(lr_matrix(dva, spec))[:, 1]
            reg = lgb.LGBMRegressor(**GBM_PARAMS).fit(Xtr, y_ord[tr])
            oof["ord"][va] = dist_match_classes(reg.predict(Xva), y_ord[tr])
            for m in ["gbm", "lr", "prior"]:
                p = oof[m][va]
                r[f"{m}_auc"] = roc_auc_score(y_long[va], p) if p.std() > 0 else 0.5
                r[f"{m}_ap"] = average_precision_score(y_long[va], p)
                r[f"{m}_brier"] = brier_score_loss(y_long[va], p)
                r[f"{m}_p_top"] = precision_at(y_long[va], p)
            r["base_rate"] = y_long[va].mean()
            r["qwk"] = cohen_kappa_score(y_ord[va], oof["ord"][va], weights="quadratic")
        rows.append(r)
        print(f"fold {fold}: test pets {len(va):,}, main-model AUC {r['gbm_auc']:.3f}")
    return oof, pd.DataFrame(rows)

print("Grouped by rescuer (the honest split):")
oof, folds = run_cv(StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED))
print("\nNaive split that ignores rescuers (for comparison only):")
_, naive = run_cv(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED), use_groups=False, full=False)

# %%
def ms(col, d=folds):
    return {"mean": round(float(d[col].mean()), 4), "std": round(float(d[col].std()), 4)}

summary = pd.DataFrame({
    m_name: {
        "ROC-AUC": f"{folds[m+'_auc'].mean():.3f} ± {folds[m+'_auc'].std():.3f}",
        "Avg precision": f"{folds[m+'_ap'].mean():.3f} ± {folds[m+'_ap'].std():.3f}",
        "Brier (lower is better)": f"{folds[m+'_brier'].mean():.4f}",
        f"Precision in top {TOP_SHARE:.0%}": f"{folds[m+'_p_top'].mean():.1%}",
    } for m, m_name in [("prior", "Prior baseline"), ("lr", "Browser model"), ("gbm", "Main model")]
}).T
print(summary.to_string())
print(f"\nBase rate of long-wait pets: {BASE_RATE:.1%}")
lift = folds["gbm_p_top"].mean() / BASE_RATE
print(f"Lift in the top {TOP_SHARE:.0%}: {lift:.2f}x the base rate")
print(f"Ordinal 0-4 quadratic weighted kappa (main model): {folds['qwk'].mean():.3f} ± {folds['qwk'].std():.3f}")
gap = naive["gbm_auc"].mean() - folds["gbm_auc"].mean()
print(f"\nNaive split AUC {naive['gbm_auc'].mean():.3f} vs grouped {folds['gbm_auc'].mean():.3f}: "
      f"ignoring rescuers would overstate AUC by {gap:+.3f}")

# %% [markdown]
# ## 5. Are the probabilities trustworthy, and does it work for every kind of pet?
# Calibration: when the model says 60%, about 60% of those pets should really wait 100+ days. We also check the
# score separately for dogs and cats and for age groups, so the page does not quietly fail for one group.

# %%
bins = np.linspace(0, 1, 11)
b = np.clip(np.digitize(oof["gbm"], bins) - 1, 0, 9)
calib = []
for i in range(10):
    m = b == i
    if m.sum() >= 20:
        calib.append({"predicted": round(float(oof["gbm"][m].mean()), 3),
                      "observed": round(float(y_long[m].mean()), 3), "n": int(m.sum())})
cal_df = pd.DataFrame(calib)
print(cal_df.to_string(index=False))

fig, ax = plt.subplots(figsize=(4.5, 4.5))
ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfect")
ax.plot(cal_df["predicted"], cal_df["observed"], "o-", color="#c46b4f", label="Main model")
ax.set_xlabel("Predicted chance of a 100+ day wait"); ax.set_ylabel("Share that really waited")
ax.set_title("Calibration (out-of-fold)"); ax.legend(); plt.tight_layout()
plt.savefig(OUT_DIR / "charts" / "calibration.png", dpi=120); plt.show()

type_name = {1: "Dog", 2: "Cat"}
age_bucket = pd.cut(df["Age"], [-1, 3, 12, 36, 1000], labels=["0-3 months", "4-12 months", "1-3 years", "3+ years"])
slices = []
for label, mask in ([(type_name.get(int(t), str(t)), (df["Type"].astype(int) == t).values) for t in sorted(df["Type"].astype(int).unique())]
                    + [(str(a), (age_bucket == a).values) for a in age_bucket.cat.categories]):
    if mask.sum() >= 50 and 0 < y_long[mask].mean() < 1:
        slices.append({"group": label, "pets": int(mask.sum()), "long_wait_rate": round(float(y_long[mask].mean()), 3),
                       "auc": round(float(roc_auc_score(y_long[mask], oof["gbm"][mask])), 3)})
slice_df = pd.DataFrame(slices)
print(slice_df.to_string(index=False))

# %% [markdown]
# ## 6. Final models and what drives the prediction
# We refit on all listings. The main model's per-pet SHAP contributions give the plain-language reasons shown on
# each pet's card ("Older age", "Few photos", ...). The risk shown on the page is the **out-of-fold** prediction,
# so no pet is scored by a model that saw its own outcome.

# %%
t_all = text_block(df["desc_text"], [])[0]
X_all = gbm_matrix(df, t_all)
final_gbm = lgb.LGBMClassifier(**GBM_PARAMS).fit(X_all, y_long)
spec_all = lr_fit_spec(df)
final_lr = LogisticRegression(C=0.5, max_iter=3000).fit(lr_matrix(df, spec_all), y_long)

GROUP_OF = {"Age": "age", "PhotoAmt": "photos", "desc_words": "text", "desc_chars": "text", "sent_score": "text",
            "sent_mag": "text", "Breed1": "breed", "is_mixed": "breed", "Fee": "fee", "fee_free": "fee",
            "Vaccinated": "care", "Dewormed": "care", "Sterilized": "care", "Health": "health",
            "MaturitySize": "size", "FurLength": "fur", "Type": "species", "State": "location",
            "rescuer_listings": "rescuer", "Quantity": "group", "Gender": "gender", "Color1": "colour",
            "n_colors": "colour", "has_name": "name", "name_len": "name", "VideoAmt": "video", "has_video": "video"}
REASON = {"age": "Older age", "photos": "Few photos", "text": "Listing description", "breed": "Breed",
          "fee": "Adoption fee", "care": "Vaccination or neutering status", "health": "Health condition",
          "size": "Size when grown", "fur": "Fur length", "species": "Species", "location": "Location",
          "rescuer": "Rescuer's other listings", "group": "Listed as a group", "gender": "Gender",
          "colour": "Colouring", "name": "Name on the listing", "video": "No video"}
def group_of(col):
    return "text" if col.startswith("text_") else GROUP_OF.get(col, col)

imp = pd.Series(final_gbm.booster_.feature_importance("gain"), index=X_all.columns)
imp_grp = imp.groupby([group_of(c) for c in imp.index]).sum().sort_values(ascending=False)
imp_grp = (imp_grp / imp_grp.sum()).round(4)
print(imp_grp.head(12).to_string())
fig, ax = plt.subplots(figsize=(6, 4))
top = imp_grp.head(10)[::-1]
ax.barh([REASON.get(i, i) for i in top.index], top.values, color="#7a9cc6")
ax.set_title("What the main model relies on (share of gain)"); plt.tight_layout()
plt.savefig(OUT_DIR / "charts" / "feature_importance.png", dpi=120); plt.show()

# %% [markdown]
# ## 7. Pick the pets for the sponsor page and export the site files

# %%
breeds = pd.read_csv(BREED_CSV).set_index("BreedID")["BreedName"].to_dict() if BREED_CSV else {}
colors = pd.read_csv(COLOR_CSV).set_index("ColorID")["ColorName"].to_dict() if COLOR_CSV else {}
states = pd.read_csv(STATE_CSV).set_index("StateID")["StateName"].to_dict() if STATE_CSV else {}
gender_name = {1: "Male", 2: "Female", 3: "Mixed group"}
yes_no = {1: "Yes", 2: "No", 3: "Not sure"}
health_name = {1: "Healthy", 2: "Minor injury", 3: "Serious injury"}

df["risk"] = oof["gbm"]
cand = df[(df["Quantity"] == 1)].copy()
if photo_index:
    cand = cand[cand["PetID"].isin(photo_index.keys())]
cand = cand.sort_values("risk", ascending=False).head(N_SPONSOR_PETS)

contrib = final_gbm.booster_.predict(X_all.loc[cand.index], pred_contrib=True)[:, :-1]
contrib = pd.DataFrame(contrib, columns=X_all.columns, index=cand.index)
contrib_grp = contrib.T.groupby([group_of(c) for c in contrib.columns]).sum().T

def clean_text(s, limit=320):
    s = CONTACT.sub("[contact removed]", str(s or "")).replace("\r", " ").replace("\n", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return (s[:limit].rsplit(" ", 1)[0] + "…") if len(s) > limit else s

def band(p):
    return "Very high" if p >= 0.6 else "High" if p >= 0.4 else "Medium"

try:
    from PIL import Image
except ImportError:
    Image = None

pets = []
for idx, r in cand.iterrows():
    pid = str(r["PetID"])
    photo = None
    if EXPORT_PETS and Image is not None and pid in photo_index:
        try:
            im = Image.open(photo_index[pid][1]).convert("RGB")
            im.thumbnail((480, 480))
            im.save(OUT_DIR / "photos" / f"{pid}.jpg", "JPEG", quality=72, optimize=True)
            photo = f"photos/{pid}.jpg"
        except Exception as e:
            print("photo failed", pid, e)
    reasons = [REASON.get(g, g) for g, v in contrib_grp.loc[idx].sort_values(ascending=False).items() if v > 0][:3]
    name = str(r["Name"]) if r["has_name"] == 1 else "No name yet"
    t = int(r["Type"])
    pets.append({
        "id": pid, "name": clean_text(name, 40), "type": type_name.get(t, "Pet"),
        "ageMonths": int(r["Age"]), "gender": gender_name.get(int(r["Gender"]), ""),
        "breed": breeds.get(int(r["Breed1"]), "Mixed breed"), "colour": colors.get(int(r["Color1"]), ""),
        "state": states.get(int(r["State"]), ""), "fee": int(r["Fee"]),
        "vaccinated": yes_no.get(int(r["Vaccinated"]), ""), "sterilized": yes_no.get(int(r["Sterilized"]), ""),
        "health": health_name.get(int(r["Health"]), ""), "photos": int(r["PhotoAmt"]),
        "description": clean_text(r["Description"]), "photo": photo,
        "risk": round(float(r["risk"]), 3), "riskBand": band(float(r["risk"])), "reasons": reasons,
        "goal": 120 if t == 1 else 90,
    })

# Browser model as plain numbers
coef = final_lr.coef_[0]
k = 0
model = {"intercept": float(final_lr.intercept_[0]), "numeric": [], "categorical": [],
         "baseRate": BASE_RATE, "note": "Logistic regression; risk = 1/(1+exp(-(intercept + sum(features))))"}
for f in spec_all["numeric"]:
    model["numeric"].append({**f, "coef": float(coef[k])}); k += 1
for f in spec_all["categorical"]:
    model["categorical"].append({"name": f["name"], "coef": {str(l): float(coef[k + i]) for i, l in enumerate(f["levels"])}})
    k += len(f["levels"])
assert k == len(coef)

metrics = {
    "dataset": {"listings": int(len(df)), "rescuers": int(df["RescuerID"].nunique()), "baseRate": round(BASE_RATE, 4),
                "speedShares": {speed_names[i]: round(float(v), 4) for i, v in (dist / len(df)).items()}},
    "validation": {"scheme": f"{N_FOLDS}-fold StratifiedGroupKFold grouped by RescuerID", "topShare": TOP_SHARE},
    "models": {m: {"auc": ms(m + "_auc"), "avgPrecision": ms(m + "_ap"), "brier": ms(m + "_brier"),
                   "precisionTop": ms(m + "_p_top")} for m in ["prior", "lr", "gbm"]},
    "liftTop": round(float(lift), 3),
    "qwk": ms("qwk"),
    "naiveSplitAuc": round(float(naive["gbm_auc"].mean()), 4),
    "groupedSplitAuc": round(float(folds["gbm_auc"].mean()), 4),
    "calibration": calib, "slices": slices,
    "drivers": [{"factor": REASON.get(g, g), "share": float(v)} for g, v in imp_grp.head(8).items()],
    "sponsorPets": len(pets),
}

if EXPORT_PETS:
    json.dump(pets, open(OUT_DIR / "pets.json", "w"), ensure_ascii=False, indent=1)
else:
    shutil.rmtree(OUT_DIR / "photos", ignore_errors=True)
    print("Pet list and photos not exported. Set EXPORT_PETS = True to build them for the website.")
json.dump(model, open(OUT_DIR / "model.json", "w"), indent=1)
json.dump(metrics, open(OUT_DIR / "metrics.json", "w"), indent=1)
zip_path = WORK_DIR / "site_export.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    # Same layout as the website folder: data/*.json, photos/*.jpg, charts/*.png
    for p in OUT_DIR.rglob("*"):
        if p.is_file():
            rel = p.relative_to(OUT_DIR)
            z.write(p, Path("data") / rel if p.suffix == ".json" else rel)
size_mb = sum(p.stat().st_size for p in OUT_DIR.rglob("*") if p.is_file()) / 1e6
print(f"Ranked {len(pets)} pets for the sponsor page. Exported {len(list((OUT_DIR / 'photos').glob('*.jpg')))} photos, {size_mb:.2f} MB -> {zip_path}")

# %% [markdown]
# ## 8. Sanity checks and summary

# %%
assert len(pets) > 0, "No pets exported"
assert all(0 <= p["risk"] <= 1 for p in pets)
assert all("@" not in p["description"] for p in pets), "Contact details left in a description"
# The browser model must give the same answer in Python as the JavaScript will:
row = df.iloc[0]
z = model["intercept"]
for f in model["numeric"]:
    v = float(row[f["name"]]); v = np.log1p(max(v, 0)) if f["transform"] == "log1p" else v
    z += f["coef"] * (v - f["mean"]) / f["std"]
for f in model["categorical"]:
    z += f["coef"].get(str(int(row[f["name"]])), 0.0)
p_manual = 1 / (1 + np.exp(-z))
p_sklearn = final_lr.predict_proba(lr_matrix(df.iloc[[0]], spec_all))[0, 1]
assert abs(p_manual - p_sklearn) < 1e-6, (p_manual, p_sklearn)

print(f"Main model: AUC {metrics['groupedSplitAuc']:.3f}; top-{TOP_SHARE:.0%} precision "
      f"{metrics['models']['gbm']['precisionTop']['mean']:.1%} vs base rate {BASE_RATE:.1%} (lift {lift:.2f}x)")
print(f"Browser model: AUC {metrics['models']['lr']['auc']['mean']:.3f}")
print(f"Done in {time.time() - T0:.0f} s. Download site_export.zip from the Output panel.")
