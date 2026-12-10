# =====================================================================================================
# KEV APP: ALL STEPS IN ONE — kev_app_all.py — v4
# -----------------------------------------------------------------------------------------------------
# KEV Early Warning app, Steps 1-6 in one script. Replaces train_model.py, backfill_store.py,
# fetch_new_cves.py, score_daily.py (now v2 fixes included), update_epss.py, kev_scorecard.py and
# build_dashboard.py. Same logic and outputs as those scripts.
#
# v2: text model seed fixed (random_state=0) so every retrain is exactly reproducible; the script exits
#     with an error if the final check has a FAIL (GitHub then marks the run failed and keeps yesterday's data);
#     runs unchanged on Kaggle and in GitHub Actions (run_daily.sh).
# v3: dashboard rewritten for general readers: plain-language intro, "Does it work?" chart (this model vs
#     CVSS vs EPSS), risk levels in words, age-group tabs, outcome badges, glossary, show-more paging;
#     removed the "Research prototype" label, the script version and "(in preparation)" from the page.
# v4: "Last updated" shows the time-zone abbreviation (e.g. 7:20 AM CST) instead of "(your time)".
#
#   STEP 1  train      production model (paper's M3-reg, 5-seed ensemble) on CVEs published
#                      2010-01-01 .. snapshot - 90 days (Option B); reference set = the last 90 days
#   STEP 2  fetch      first run: (a) backfill the reference-window CVEs from the dataset into the store,
#                      (b) fetch the gap from the dataset snapshot to today from the CVE delta log.
#                      later runs: only CVEs published since the last run
#   STEP 3  score      score every unscored CVE; percentile vs the reference set; tier; "why" words; ICS flags
#   STEP 4  epss       latest EPSS file -> EPSS history -> 3-stage watchlist (model / max(model,EPSS) / EPSS)
#   STEP 5  scorecard  CISA KEV catalog -> where each listed CVE ranked on its publication day
#   STEP 6  dashboard  one self-contained page: kev_app/site/index.html
#   CHECK              final check of every output (prints PASS / WARN per item)
#
# First run in a NEW notebook (Internet ON, dataset attached): paste this whole file and run. ~15-20 min.
# Later runs: same cell -- Step 1 is skipped when a model already exists (add --retrain to force it).
#
# Options (put at the very top of the cell, then paste the script below it):
#   import sys; sys.argv = ["kev_app_all.py"]                       # default: everything
#   import sys; sys.argv = ["kev_app_all.py", "--retrain"]          # force a new model (monthly)
#   import sys; sys.argv = ["kev_app_all.py", "--steps", "2,3,4,5,6"]   # daily update only
#   import sys; sys.argv = ["kev_app_all.py", "--quick"]            # fast TEST model -- never deploy
#
# Output folder (default /kaggle/working/kev_app/):
#   model/  model.joblib, reference_scores.npy, reference_scored.parquet, model_card.json
#   data/   cve_store.parquet, new_cves/, state.json, scores.parquet, latest_scored.csv,
#           epss_history.parquet, watchlist.parquet/.csv, kev_raw.csv, scorecard.parquet/.csv,
#           scorecard_summary.json, scorecard_state.json
#   site/   index.html
# Requires: pandas pyarrow numpy scikit-learn lightgbm joblib
# =====================================================================================================
import argparse
import glob
import gzip
import io
import json
import platform
import time
import urllib.error
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
VERSION = "kev_app_all.py v4"

# ================================================================== paths and sources
KAGGLE_IN = "/kaggle/input/datasets/utkarshadahal/cve-kev-epss"
ON_KAGGLE = Path("/kaggle/working").exists()
WORK = Path("/kaggle/working") if ON_KAGGLE else Path(".")
DELTA_LOG = "https://raw.githubusercontent.com/CVEProject/cvelistV5/main/cves/deltaLog.json"
KEV_CSV = "https://raw.githubusercontent.com/cisagov/kev-data/main/known_exploited_vulnerabilities.csv"
EPSS_URLS = ["https://epss.empiricalsecurity.com/epss_scores-{d}.csv.gz",
             "https://epss.cyentia.com/epss_scores-{d}.csv.gz"]
UA = "kev-research-app (academic research)"

# ================================================================== constants (identical to kev_study.py)
EXPLOIT_RE = (r"(actively |been |being |was |were |is |are |may have been |has been )?exploit(ed|ation)?"
              r"( in the wild)?|in the wild|limited,? targeted attacks?|zero[- ]day")
CVSS_KEYS = {"AV": "AV", "AC": "AC", "PR": "PR", "UI": "UI", "S": "S", "C": "C", "I": "I", "A": "A",
             "AT": "AT", "VC": "C", "VI": "I", "VA": "A"}
NA_VENDORS = ["", "n/a", "na", "none", "unknown", "unspecified"]
META_CATS = ["cvss_AV", "cvss_AC", "cvss_PR", "cvss_UI", "cvss_S", "cvss_C", "cvss_I", "cvss_A", "cvss_AT",
             "cwe", "assigner", "vendor"]
STORE_COLS = ["cve_id", "assigner", "date_reserved", "date_published", "date_updated", "title", "description",
              "cwe_ids", "cwe_primary", "vendor", "product", "n_affected", "n_references", "n_ref_patch",
              "n_ref_vendor_advisory", "n_ref_third_party", "n_ref_exploit", "cvss_source", "cvss_version",
              "cvss_score", "cvss_severity", "cvss_vector", "ssvc_exploitation", "ssvc_automatable",
              "ssvc_technical_impact"]
# ICS flags (v2): "ics_ot" = an industrial-control vendor, or a CNA that IS an industrial vendor.
# "ics_advisory" = coordinated by CISA ICS-CERT (CNA "icscert"), which also covers medical, IoT and camera
# products, so it is reported separately instead of being counted as ICS/OT.
ICS_VENDOR_CNAS = ["siemens", "schneider", "ABB", "Rockwell", "Mitsubishi", "Hitachi Energy", "Moxa",
                   "Honeywell", "Phoenix"]
ICS_VENDOR_RE = (
    r"siemens|schneider|rockwell|honeywell|\babb\b|emerson|mitsubishi|yokogawa|omron|moxa|phoenix contact|"
    r"delta electronics|advantech|hitachi energy|codesys|aveva|johnson controls|unitronics|"
    r"inductive automation|\bwago\b|beckhoff|fuji electric|automationdirect|weintek|ge vernova|"
    r"general electric|ge digital|horner|myscada|fatek|schweitzer|kepware|iconics|triangle microworks|"
    r"hirschmann|opto 22|red lion|prosoft|festo|pilz|bosch rexroth|kunbus|trihedral|indusoft|"
    r"knx association|ecostruxure|wonderware")
STAGES = [(0, 6, "1 disclosure"), (7, 30, "2 hand-off"), (31, 90, "3 EPSS")]
LIVE_MAX_DAYS = 2
TOP_PER_STAGE = 150


# ================================================================== helpers
def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def banner(title):
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100, flush=True)


def find_dataset():
    cands = ["data/cve_kev_dataset.parquet", f"{KAGGLE_IN}/cve_kev_dataset.parquet",
             f"{WORK}/data/cve_kev_dataset.parquet"]
    cands += sorted(glob.glob("/kaggle/input/**/cve_kev_dataset.parquet", recursive=True))
    return next((str(p) for p in cands if Path(p).exists()), cands[1])


def fetch(url, timeout=60, tries=3):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(2 * (i + 1))
        except Exception:
            time.sleep(2 * (i + 1))
    return None


# ================================================================== features (same as the paper)
def text_of(df, exploit_re=EXPLOIT_RE):
    t = (df["title"].fillna("") + " . " + df["description"].fillna("")).str.lower()
    return t.str.replace(exploit_re, " ", regex=True)


def parse_vector(v):
    out = {}
    if isinstance(v, str):
        for part in v.split("/"):
            if ":" in part:
                k, val = part.split(":", 1)
                if k in CVSS_KEYS and CVSS_KEYS[k] not in out:
                    out[CVSS_KEYS[k]] = val
    return out


def build_meta(df, na_vendors=NA_VENDORS):
    v1 = df["vendor"].fillna("").str.split(";").str[0].str.lower().str.strip()
    cna = df["cvss_source"].eq("cna")
    m = pd.DataFrame(index=df.index)
    m["cvss_score"] = pd.to_numeric(df["cvss_score"], errors="coerce").where(cna)
    m["cvss_v4"] = df["cvss_version"].eq("cvssV4_0").where(cna).astype(float)
    vec = df["cvss_vector"].where(cna).map(parse_vector).apply(pd.Series)
    for k in ["AV", "AC", "PR", "UI", "S", "C", "I", "A", "AT"]:
        m["cvss_" + k] = vec[k] if k in vec else np.nan
    m["cwe"] = df["cwe_primary"]
    m["assigner"] = df["assigner"]
    m["vendor"] = v1.where(~v1.isin(na_vendors), np.nan)
    m["n_affected"] = df["n_affected"]
    m["desc_len"] = df["description"].fillna("").str.len()
    m["n_cwe"] = df["cwe_ids"].fillna("").str.count(";") + df["cwe_ids"].notna()
    return m


def fit_vocab(m, min_count=20):
    """Category vocabulary from the TRAINING data only; rare/unseen values become '__other__'."""
    vocab = {}
    for c in META_CATS:
        vc = m[c].value_counts()
        vocab[c] = sorted(vc[vc >= min_count].index.astype(str)) + ["__other__"]
    return vocab


def apply_vocab(m, vocab):
    m = m.copy()
    for c, cats in vocab.items():
        s = m[c].astype("object")
        s = s.where(s.isna() | s.isin(set(cats)), "__other__")
        m[c] = pd.Categorical(s, categories=cats)
    return m


def lgbm_params(y, seed, quick):
    p = dict(objective="binary", learning_rate=0.03, n_estimators=300, num_leaves=7, min_child_samples=200,
             reg_lambda=10.0, subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
             scale_pos_weight=min(50.0, (1 - y.mean()) / max(y.mean(), 1e-9)), verbose=-1, random_state=seed,
             deterministic=True, force_row_wise=True, n_jobs=1)
    if quick:
        p.update(n_estimators=100, learning_rate=0.06)
    return p


def text_lr():
    return LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000, solver="liblinear", random_state=0)


def tier_of(p):
    return np.select([p >= 0.99, p >= 0.95, p >= 0.80], ["Top 1%", "Top 5%", "Top 20%"], "Other")


def top_terms(T, coef, terms, k=3):
    """For each row of the TF-IDF matrix, the k terms with the largest positive contribution (tfidf x weight)."""
    out = []
    T = T.tocsr()
    for i in range(T.shape[0]):
        row = T.getrow(i)
        if row.nnz == 0:
            out.append("")
            continue
        contrib = row.data * coef[row.indices]
        order = np.argsort(-contrib)[:k]
        out.append(", ".join(terms[row.indices[j]] for j in order if contrib[j] > 0))
    return out


def ics_flags(df):
    vend = df["vendor"].fillna("").str.lower()
    ics_ot = df["assigner"].isin(ICS_VENDOR_CNAS) | vend.str.contains(ICS_VENDOR_RE, regex=True)
    return ics_ot.values, df["assigner"].eq("icscert").values


# ================================================================== STEP 1: train
def step1_train(cfg, mdir):
    banner("STEP 1: TRAIN AND SAVE THE PRODUCTION MODEL")
    seeds, folds, max_feat = (2, 3, 30_000) if cfg.quick else (cfg.seeds, 5, 100_000)
    log(f"dataset: {cfg.data} | quick={cfg.quick}")
    df = pd.read_parquet(cfg.data)
    snap = df["snapshot_date"].iloc[0]
    df = df[~(df["days_to_kev"] < 0)].copy()                        # zero-days excluded
    cutoff = snap - pd.Timedelta(days=cfg.cutoff_days)
    pub = df["date_published"]
    tr = df[(pub >= pd.Timestamp(cfg.train_start, tz="UTC")) & (pub < cutoff)].reset_index(drop=True)
    ref = df[pub >= cutoff].reset_index(drop=True)
    ytr = tr["in_kev"].values.astype(int)
    log(f"snapshot {snap:%Y-%m-%d} | train {tr.date_published.min():%Y-%m-%d}..{tr.date_published.max():%Y-%m-%d}: "
        f"{len(tr):,} CVEs, {ytr.sum():,} in KEV ({ytr.mean():.3%}) | reference (last {cfg.cutoff_days} d): "
        f"{len(ref):,} CVEs")

    log("fitting TF-IDF + text model ...")
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_df=0.5, max_features=max_feat,
                          sublinear_tf=True, token_pattern=r"(?u)\b[a-z][a-z0-9_\-\.]{1,}\b")
    Ttr = vec.fit_transform(text_of(tr))
    m2 = text_lr().fit(Ttr, ytr)
    Mtr_raw = build_meta(tr)
    vocab = fit_vocab(Mtr_raw)
    Mtr = apply_vocab(Mtr_raw, vocab)
    feature_cols = list(Mtr.columns) + ["text_score"]

    boosters = []
    for seed in range(seeds):
        log(f"seed {seed + 1}/{seeds}: out-of-fold text score + LightGBM ...")
        oof = np.zeros(len(tr))
        for a, b in StratifiedKFold(folds, shuffle=True, random_state=seed).split(np.zeros(len(ytr)), ytr):
            oof[b] = text_lr().fit(Ttr[a], ytr[a]).decision_function(Ttr[b])
        X = Mtr.assign(text_score=oof)[feature_cols]
        mdl = lgb.LGBMClassifier(**lgbm_params(ytr, seed, cfg.quick))
        mdl.fit(X, ytr, categorical_feature=[c for c in X.columns if X[c].dtype.name == "category"])
        boosters.append(mdl.booster_.model_to_string())

    X = apply_vocab(build_meta(ref), vocab).assign(text_score=m2.decision_function(vec.transform(text_of(ref))))
    X = X[feature_cols]
    ref_score = np.mean([lgb.Booster(model_str=b).predict(X) for b in boosters], axis=0)
    ref_sorted = np.sort(ref_score)
    ref = ref.assign(risk=ref_score, text_score=X["text_score"].values,
                     risk_pct=np.searchsorted(ref_sorted, ref_score, side="right") / len(ref_sorted))
    listed = ref[ref.in_kev == 1]
    top5 = (listed.risk_pct >= 0.95).mean() if len(listed) else np.nan
    top10 = (listed.risk_pct >= 0.90).mean() if len(listed) else np.nan
    log(f"sanity: {len(listed)} reference CVEs already in KEV; {top5:.0%} rank in the top 5%, "
        f"{top10:.0%} in the top 10% (labels incomplete -- a check, not an evaluation)")

    mdir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"version": VERSION, "vectorizer": vec, "text_model": m2, "vocab": vocab,
                 "feature_cols": feature_cols, "boosters": boosters, "exploit_re": EXPLOIT_RE,
                 "na_vendors": NA_VENDORS}, mdir / "model.joblib", compress=3)
    np.save(mdir / "reference_scores.npy", ref_sorted)
    keep = ["cve_id", "date_published", "vendor", "product", "cvss_score", "cvss_source", "cwe_primary",
            "in_kev", "kev_date_added", "risk", "risk_pct", "text_score"]
    ref[keep].sort_values("risk", ascending=False).to_parquet(mdir / "reference_scored.parquet", index=False)
    versions = {}
    for mod in ["pandas", "numpy", "scikit-learn", "lightgbm", "joblib", "pyarrow"]:
        try:
            from importlib.metadata import version
            versions[mod] = version(mod)
        except Exception:
            versions[mod] = "unknown"
    card = {"model": "M3-reg seed ensemble (paper headline model), production fit",
            "script": VERSION, "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "data_file": cfg.data, "data_snapshot": str(snap)[:10], "quick_mode": cfg.quick,
            "train_window": [cfg.train_start, str(cutoff)[:10]], "cutoff_days": cfg.cutoff_days,
            "train_cves": int(len(tr)), "train_positives": int(ytr.sum()),
            "reference_window": [str(cutoff)[:10], str(snap)[:10]], "reference_cves": int(len(ref)),
            "seeds": seeds, "folds": folds, "tfidf_features": int(len(vec.vocabulary_)),
            "sanity_reference_kev": int(len(listed)), "sanity_top5_share": None if np.isnan(top5) else float(top5),
            "sanity_top10_share": None if np.isnan(top10) else float(top10),
            "python": platform.python_version(), "packages": versions}
    (mdir / "model_card.json").write_text(json.dumps(card, indent=2))
    log(f"saved model to {mdir} ({(mdir / 'model.joblib').stat().st_size / 1e6:.1f} MB)")
    print("\nTop 10 riskiest CVEs in the reference window:")
    print(ref.sort_values("risk", ascending=False)[["cve_id", "vendor", "cvss_score", "risk_pct", "in_kev"]]
          .head(10).to_string(index=False))


# ================================================================== STEP 2: backfill + fetch
def step2a_backfill(cfg, mdir, ddir):
    """First run only: copy the reference-window CVEs from the dataset into the store (source='backfill')."""
    log("first run: backfilling the store from the research dataset")
    card = json.loads((mdir / "model_card.json").read_text())
    ref_start = pd.Timestamp(card["reference_window"][0], tz="UTC")
    df = pd.read_parquet(cfg.data)
    snap = df["snapshot_date"].iloc[0]
    df = df[(df.date_published >= ref_start) & ~(df.days_to_kev < 0)]
    add = df[[c for c in STORE_COLS if c in df.columns]].copy()
    add["fetched_at"] = snap
    add["source"] = "backfill"
    add.to_parquet(ddir / "cve_store.parquet", index=False)
    gap = int((datetime.now(timezone.utc) - snap.to_pydatetime()).total_seconds() // 86400) + 1
    log(f"(a) added {len(add):,} dataset CVEs published {ref_start:%Y-%m-%d}..{snap:%Y-%m-%d}; "
        f"gap to today: {gap} days")
    if gap > 30:
        log(f"WARNING: the dataset snapshot is {gap} days old; the CVE delta log covers ~30 days, so part of "
            f"the gap cannot be fetched. Rebuild the dataset first (kev_study.py --stages data --rebuild).")
    return gap


def _first_en(items):
    for d in items or []:
        if str(d.get("lang", "")).lower().startswith("en"):
            return d.get("value")
    return (items or [{}])[0].get("value") if items else None


def _cvss(metrics):
    found = {}
    for m in metrics or []:
        for ver in ("cvssV4_0", "cvssV3_1", "cvssV3_0", "cvssV2_0"):
            if ver in m and ver not in found:
                found[ver] = m[ver]
    for ver in ("cvssV3_1", "cvssV3_0", "cvssV4_0", "cvssV2_0"):
        if ver in found:
            b = found[ver]
            return {"cvss_version": ver, "cvss_score": b.get("baseScore"),
                    "cvss_severity": b.get("baseSeverity"), "cvss_vector": b.get("vectorString")}
    return {}


def _ssvc(metrics):
    for m in metrics or []:
        o = m.get("other") or {}
        if o.get("type") == "ssvc":
            opts = {}
            for kv in (o.get("content") or {}).get("options", []):
                opts.update(kv)
            return {"ssvc_exploitation": opts.get("Exploitation"), "ssvc_automatable": opts.get("Automatable"),
                    "ssvc_technical_impact": opts.get("Technical Impact")}
    return {}


def parse_record(rec):
    meta = rec.get("cveMetadata", {})
    if meta.get("state") != "PUBLISHED":
        return None
    cna = rec.get("containers", {}).get("cna", {})
    adps = rec.get("containers", {}).get("adp", []) or []
    cwes = [d["cweId"] for pt in cna.get("problemTypes", []) or [] for d in pt.get("descriptions", []) or []
            if d.get("cweId")]
    aff = cna.get("affected", []) or []
    refs = list(cna.get("references", []) or []) + [r for a in adps for r in (a.get("references", []) or [])]
    tags = [t for r in refs for t in (r.get("tags") or [])]
    row = {"cve_id": meta.get("cveId"), "assigner": meta.get("assignerShortName"),
           "date_reserved": meta.get("dateReserved"), "date_published": meta.get("datePublished"),
           "date_updated": meta.get("dateUpdated"), "title": cna.get("title"),
           "description": _first_en(cna.get("descriptions")),
           "cwe_ids": ";".join(dict.fromkeys(cwes)) or None, "cwe_primary": cwes[0] if cwes else None,
           "vendor": ";".join(sorted({a.get("vendor") for a in aff if a.get("vendor")})) or None,
           "product": ";".join(sorted({a.get("product") for a in aff if a.get("product")})) or None,
           "n_affected": len(aff), "n_references": len(refs), "n_ref_patch": tags.count("patch"),
           "n_ref_vendor_advisory": tags.count("vendor-advisory"),
           "n_ref_third_party": tags.count("third-party-advisory"), "n_ref_exploit": tags.count("exploit")}
    c = _cvss(cna.get("metrics"))
    row["cvss_source"] = "cna" if c else None
    if not c:
        for a in adps:
            c = _cvss(a.get("metrics"))
            if c:
                row["cvss_source"] = (a.get("providerMetadata") or {}).get("shortName", "adp")
                break
    row.update(c)
    for a in adps:
        s = _ssvc(a.get("metrics"))
        if s:
            row.update(s)
            break
    return row


def get_record(item):
    raw = fetch(item["githubLink"])
    if raw is None:
        return item["cveId"], None
    try:
        return item["cveId"], parse_record(json.loads(raw))
    except Exception:
        return item["cveId"], None


def step2_fetch(cfg, mdir, ddir):
    banner("STEP 2: FETCH NEW CVEs")
    (ddir / "new_cves").mkdir(parents=True, exist_ok=True)
    store_path, state_path = ddir / "cve_store.parquet", ddir / "state.json"
    now = datetime.now(timezone.utc)
    days = cfg.days
    if not store_path.exists():
        gap = step2a_backfill(cfg, mdir, ddir)
        days = days or gap
    state = json.loads(state_path.read_text()) if state_path.exists() and not cfg.days else {}
    since = pd.Timestamp(state["last_fetch_time"]) if "last_fetch_time" in state else \
        pd.Timestamp(now - timedelta(days=days or 1))
    log(f"collecting CVEs marked new after {since:%Y-%m-%d %H:%M} UTC")

    raw = fetch(DELTA_LOG, timeout=120)
    if raw is None:
        raise SystemExit("could not download deltaLog.json (is Internet ON?)")
    entries = json.loads(raw)
    times = pd.to_datetime([e["fetchTime"] for e in entries], utc=True)
    if since < times.min():
        log(f"WARNING: last run ({since:%Y-%m-%d}) is older than the delta log ({times.min():%Y-%m-%d}); "
            f"CVEs in between are missed")
    items = {}
    for e, t in zip(entries, times):
        if t > since:
            for it in e.get("new", []) or []:
                items[it["cveId"]] = it
    log(f"delta log covers {times.min():%Y-%m-%d} .. {times.max():%Y-%m-%d %H:%M}; {len(items):,} new CVE IDs")

    rows, failed = [], 0
    with ThreadPoolExecutor(16) as ex:
        for i, (cid, row) in enumerate(ex.map(get_record, items.values()), 1):
            if row is None:
                failed += 1
            else:
                rows.append(row)
            if i % 500 == 0:
                log(f"  {i:,}/{len(items):,} records")
    new = pd.DataFrame(rows)
    if len(new):
        for c in ("date_reserved", "date_published", "date_updated"):
            new[c] = pd.to_datetime(new[c], errors="coerce", utc=True)
        new["fetched_at"] = pd.Timestamp(now)
        new["source"] = "delta"
        new.to_parquet(ddir / "new_cves" / f"new_cves_{now:%Y%m%dT%H%MZ}.parquet", index=False)
        store = pd.concat([pd.read_parquet(store_path), new]) if store_path.exists() else new
        store = store.sort_values("fetched_at").drop_duplicates("cve_id", keep="last")
        store.to_parquet(store_path, index=False)
    log(f"parsed {len(new):,} published CVEs ({failed} rejected/reserved/unreachable); "
        f"store holds {len(pd.read_parquet(store_path, columns=['cve_id'])):,} CVEs")
    state_path.write_text(json.dumps({"last_fetch_time": str(times.max()),
                                      "last_run_utc": now.isoformat(timespec="seconds"),
                                      "last_batch": int(len(new)), "script": VERSION}, indent=2))
    if len(new):
        print("\nTop vendors in this batch:")
        print(new["vendor"].fillna("(none)").str.split(";").str[0].value_counts().head(10).to_string())


# ================================================================== STEP 3: score
def step3_score(cfg, mdir, ddir):
    banner("STEP 3: SCORE NEW CVEs")
    bundle = joblib.load(mdir / "model.joblib")
    ref_sorted = np.load(mdir / "reference_scores.npy")
    card = json.loads((mdir / "model_card.json").read_text())
    if card.get("quick_mode"):
        log("WARNING: this model was trained with --quick (test settings) -- retrain before relying on it")
    boosters = [lgb.Booster(model_str=b) for b in bundle["boosters"]]
    vec, m2 = bundle["vectorizer"], bundle["text_model"]
    terms, coef = np.array(vec.get_feature_names_out()), m2.coef_[0]
    log(f"model trained {card['trained_at_utc'][:10]} on {card['train_cves']:,} CVEs "
        f"(window {card['train_window'][0]}..{card['train_window'][1]}), {len(boosters)} seeds")

    store = pd.read_parquet(ddir / "cve_store.parquet")
    scores_path = ddir / "scores.parquet"
    done = pd.read_parquet(scores_path) if scores_path.exists() and not cfg.rescore else None
    todo = store if done is None else store[~store.cve_id.isin(done.cve_id)]
    todo = todo[todo.description.notna()].reset_index(drop=True)
    log(f"store: {len(store):,} | already scored: {0 if done is None else len(done):,} | to score: {len(todo):,}")
    if len(todo) == 0:
        log("nothing new to score")
        return

    T = vec.transform(text_of(todo, bundle["exploit_re"]))
    text_score = m2.decision_function(T)
    X = apply_vocab(build_meta(todo, bundle["na_vendors"]), bundle["vocab"]).assign(text_score=text_score)
    risk = np.mean([b.predict(X[bundle["feature_cols"]]) for b in boosters], axis=0)
    risk_pct = np.searchsorted(ref_sorted, risk, side="right") / len(ref_sorted)
    ics_ot, ics_adv = ics_flags(todo)
    scored = pd.DataFrame({
        "cve_id": todo.cve_id, "date_published": todo.date_published,
        "scored_at": pd.Timestamp(datetime.now(timezone.utc)),
        "vendor": todo.vendor, "product": todo["product"], "assigner": todo.assigner,
        "cvss_score": pd.to_numeric(todo.cvss_score, errors="coerce"), "cvss_source": todo.cvss_source,
        "cwe_primary": todo.cwe_primary, "title": todo.title, "description": todo.description.str.slice(0, 400),
        "risk": risk, "risk_pct": risk_pct, "tier": tier_of(risk_pct), "text_score": text_score,
        "why": top_terms(T, coef, terms), "ics_ot": ics_ot, "ics_advisory": ics_adv,
        "model_trained_at": card["trained_at_utc"], "scorer": VERSION})

    hist = scored if done is None else pd.concat([done, scored], ignore_index=True)
    if "ics_advisory" not in hist or hist["ics_advisory"].isna().any():   # scores written by score_daily.py v1
        o, a = ics_flags(hist)
        hist["ics_ot"], hist["ics_advisory"] = o, a
    hist = hist.drop_duplicates("cve_id", keep="last" if cfg.rescore else "first")
    hist.to_parquet(scores_path, index=False)
    latest = scored.sort_values("risk_pct", ascending=False)
    latest.drop(columns=["description"]).to_csv(ddir / "latest_scored.csv", index=False)
    log(f"scored {len(scored):,} CVEs; scores.parquet holds {len(hist):,}")

    pd.set_option("display.width", 220, "display.max_colwidth", 60)
    print("\nTier counts (this run):")
    print(scored.tier.value_counts().reindex(["Top 1%", "Top 5%", "Top 20%", "Other"]).fillna(0).astype(int)
          .to_string())
    print("\nHighest-risk new CVEs:")
    print(latest[["cve_id", "vendor", "cvss_score", "risk_pct", "tier", "why"]].head(15).to_string(index=False))
    ics = latest[latest.ics_ot]
    print(f"\nICS/OT vendor CVEs in this run: {len(ics)} (model known to under-rank these) | "
          f"other ICS-CERT-coordinated CVEs: {int((latest.ics_advisory & ~latest.ics_ot).sum())}")
    if len(ics):
        print("Top 20 ICS/OT by model rank:")
        print(ics[["cve_id", "vendor", "cvss_score", "risk_pct", "tier"]].head(20).to_string(index=False))


# ================================================================== STEP 4: EPSS + watchlist
def fetch_epss_day(d):
    for tmpl in EPSS_URLS:
        for attempt in range(3):
            try:
                req = urllib.request.Request(tmpl.format(d=d.isoformat()), headers={"User-Agent": UA})
                with urllib.request.urlopen(req, timeout=120) as r:
                    raw = gzip.decompress(r.read()).decode("utf-8", "replace")
                model = "unknown"
                if raw.startswith("#"):
                    for part in raw.split("\n", 1)[0].lstrip("#").split(","):
                        if part.startswith("model_version:"):
                            model = part.split(":", 1)[1]
                f = pd.read_csv(io.StringIO(raw), comment="#")
                f.columns = [c.strip().lower() for c in f.columns]
                return model, f[["cve", "epss", "percentile"]]
            except urllib.error.HTTPError as e:
                if e.code in (403, 404):
                    break
                time.sleep(2 * (attempt + 1))
            except Exception:
                time.sleep(2 * (attempt + 1))
    return None, None


def step4_epss(cfg, ddir):
    banner("STEP 4: ADD EPSS AND THE TWO-STAGE PRIORITY (WATCHLIST)")
    scores = pd.read_parquet(ddir / "scores.parquet")
    today = datetime.now(timezone.utc).date()
    epss_date, model, f = None, None, None
    for back in range(cfg.lookback + 1):
        d = today - timedelta(days=back)
        model, f = fetch_epss_day(d)
        if f is not None:
            epss_date = d
            break
    hist_path = ddir / "epss_history.parquet"
    hist = pd.read_parquet(hist_path) if hist_path.exists() else \
        pd.DataFrame(columns=["cve_id", "epss_date", "epss", "epss_percentile", "epss_model"])
    if f is None:
        log(f"WARNING: no EPSS file reachable for {today - timedelta(days=cfg.lookback)}..{today}")
    else:
        sub = f[f.cve.isin(set(scores.cve_id))].rename(columns={"cve": "cve_id", "percentile": "epss_percentile"})
        sub = sub.assign(epss_date=pd.Timestamp(epss_date), epss_model=model)
        hist = pd.concat([hist, sub[hist.columns]], ignore_index=True)
        hist["epss_date"] = pd.to_datetime(hist["epss_date"])
        hist = hist.drop_duplicates(["cve_id", "epss_date"], keep="last")
        hist.to_parquet(hist_path, index=False)
        log(f"EPSS {epss_date} (model {model}): {len(sub):,} of our {len(scores):,} scored CVEs found; "
            f"history {len(hist):,} rows")

    if len(hist):
        hs = hist.sort_values("epss_date")
        latest = hs.groupby("cve_id").tail(1).rename(columns={"epss_date": "epss_latest_date",
                                                              "epss": "epss_latest"})
        latest = latest[["cve_id", "epss_latest", "epss_percentile", "epss_latest_date"]]
        first = hs.groupby("cve_id").head(1).rename(columns={"epss": "epss_first"})[["cve_id", "epss_first"]]
    else:
        latest = pd.DataFrame(columns=["cve_id", "epss_latest", "epss_percentile", "epss_latest_date"])
        first = pd.DataFrame(columns=["cve_id", "epss_first"])
    w = scores.merge(latest, on="cve_id", how="left").merge(first, on="cve_id", how="left")
    for c in ("epss_latest", "epss_percentile", "epss_first"):
        w[c] = pd.to_numeric(w[c], errors="coerce")

    pub_day = pd.to_datetime(w["date_published"], utc=True).dt.tz_convert(None).dt.normalize()
    w["age_days"] = (pd.Timestamp(today) - pub_day).dt.days
    w["stage"] = None
    for lo, hi, name in STAGES:
        w.loc[w.age_days.between(lo, hi), "stage"] = name
    w = w[w.stage.notna()].copy()
    w["model_rank"], w["epss_rank"] = np.nan, np.nan
    for _, _, name in STAGES:
        m = w.stage == name
        w.loc[m, "model_rank"] = w.loc[m, "risk"].rank(pct=True, method="max")
        w.loc[m, "epss_rank"] = w.loc[m, "epss_latest"].rank(pct=True, method="max")
    w["priority"] = np.select(
        [w.stage == "1 disclosure", w.stage == "2 hand-off", w.stage == "3 EPSS"],
        [w.model_rank, np.fmax(w.model_rank, w.epss_rank), w.epss_rank.fillna(w.model_rank)])
    w["priority_basis"] = np.select(
        [w.stage == "1 disclosure", (w.stage == "2 hand-off") & (w.epss_rank > w.model_rank),
         w.stage == "2 hand-off", (w.stage == "3 EPSS") & w.epss_rank.notna()],
        ["model", "EPSS", "model", "EPSS"], "model (no EPSS yet)")
    w["epss_strong"] = w.epss_latest >= 0.1
    w = w.sort_values(["stage", "priority"], ascending=[True, False])
    keep = ["cve_id", "date_published", "age_days", "stage", "priority", "priority_basis", "risk_pct", "tier",
            "epss_first", "epss_latest", "epss_percentile", "epss_latest_date", "epss_strong", "vendor", "product",
            "cvss_score", "cwe_primary", "why", "ics_ot", "ics_advisory", "title", "description"]
    w[keep].to_parquet(ddir / "watchlist.parquet", index=False)
    w[keep].drop(columns=["description"]).to_csv(ddir / "watchlist.csv", index=False)

    pd.set_option("display.width", 220, "display.max_colwidth", 45)
    print("\nWatchlist by stage:")
    print(w.groupby("stage").agg(cves=("cve_id", "size"), with_epss=("epss_latest", lambda s: int(s.notna().sum())),
                                 epss_strong=("epss_strong", "sum")).to_string())
    for _, _, name in STAGES:
        s = w[w.stage == name]
        if len(s):
            print(f"\nTop of stage {name}:")
            print(s[["cve_id", "vendor", "age_days", "priority", "priority_basis", "risk_pct", "epss_latest"]]
                  .head(8).to_string(index=False))
    log(f"watchlist: {len(w):,} CVEs")


# ================================================================== STEP 5: scorecard
def hit_rates(pct):
    pct = pd.Series(pct).dropna()
    if len(pct) == 0:
        return {"n": 0}
    return {"n": int(len(pct)), "top1%": float((pct >= 0.99).mean()), "top5%": float((pct >= 0.95).mean()),
            "top10%": float((pct >= 0.90).mean()), "top20%": float((pct >= 0.80).mean()),
            "median_pct": float(pct.median())}


def step5_scorecard(cfg, ddir):
    banner("STEP 5: LIVE KEV SCORECARD")
    now = pd.Timestamp(datetime.now(timezone.utc))
    raw = fetch(KEV_CSV, timeout=120)
    if raw is None:
        raise SystemExit("could not download the KEV catalog (is Internet ON?)")
    (ddir / "kev_raw.csv").write_bytes(raw)
    kev = pd.read_csv(io.BytesIO(raw)).rename(columns={
        "cveID": "cve_id", "dateAdded": "kev_date_added", "knownRansomwareCampaignUse": "kev_ransomware",
        "vulnerabilityName": "kev_name"})
    kev["kev_date_added"] = pd.to_datetime(kev["kev_date_added"], utc=True)
    log(f"KEV catalog: {len(kev):,} entries, newest added {kev.kev_date_added.max():%Y-%m-%d}")

    s = pd.read_parquet(ddir / "scores.parquet")
    s["date_published"] = pd.to_datetime(s["date_published"], utc=True)
    s["scored_at"] = pd.to_datetime(s["scored_at"], utc=True)
    s["source"] = np.where((s.scored_at - s.date_published).dt.total_seconds() <= LIVE_MAX_DAYS * 86400,
                           "live", "backfill")
    hist_path = ddir / "epss_history.parquet"
    if hist_path.exists():
        h = pd.read_parquet(hist_path).sort_values("epss_date")
        first = h.groupby("cve_id").head(1)[["cve_id", "epss", "epss_date"]].rename(
            columns={"epss": "epss_first", "epss_date": "epss_first_date"})
        s = s.merge(first, on="cve_id", how="left")
    else:
        s["epss_first"], s["epss_first_date"] = np.nan, pd.NaT
    s["epss_first_pct"] = pd.to_numeric(s["epss_first"], errors="coerce").rank(pct=True, method="max")
    s["cvss_pct"] = s["cvss_score"].where(s["cvss_source"].eq("cna")).fillna(-1).rank(pct=True, method="max")

    sc = s.merge(kev[["cve_id", "kev_date_added", "kev_ransomware", "kev_name"]], on="cve_id", how="inner")
    sc["days_to_kev"] = (sc.kev_date_added - sc.date_published.dt.normalize()).dt.days
    sc["group"] = np.where(sc.days_to_kev < 0, "zero-day (excluded)", "listed after publication")
    efd = pd.to_datetime(sc["epss_first_date"])
    efd = efd.dt.tz_localize("UTC") if efd.dt.tz is None else efd
    sc.loc[efd.notna() & (efd >= sc["kev_date_added"]), "epss_first_pct"] = np.nan   # post-listing EPSS: excluded
    keep = ["cve_id", "vendor", "product", "date_published", "kev_date_added", "days_to_kev", "group", "source",
            "risk_pct", "tier", "epss_first", "epss_first_pct", "cvss_score", "cvss_pct", "why", "ics_ot",
            "ics_advisory", "kev_ransomware", "kev_name"]
    sc = sc[keep].sort_values("kev_date_added", ascending=False)
    sc.to_parquet(ddir / "scorecard.parquet", index=False)
    sc.to_csv(ddir / "scorecard.csv", index=False)

    ev = sc[sc.group == "listed after publication"]
    summary = {"script": VERSION, "run_utc": now.isoformat(timespec="seconds"),
               "scored_cves": int(len(s)), "scored_live": int((s.source == "live").sum()),
               "kev_listed_scored": int(len(sc)),
               "zero_days_excluded": int((sc.group == "zero-day (excluded)").sum()),
               "base_rate": float(len(ev) / len(s)) if len(s) else None, "by_source": {}}
    for src in ["live", "backfill", "all"]:
        sub = ev if src == "all" else ev[ev.source == src]
        summary["by_source"][src] = {"model": hit_rates(sub.risk_pct), "epss_first": hit_rates(sub.epss_first_pct),
                                     "cvss": hit_rates(sub.cvss_pct)}
    state_path = ddir / "scorecard_state.json"
    seen = set((json.loads(state_path.read_text()) if state_path.exists() else {}).get("listed_cves", []))
    new_listings = ev[~ev.cve_id.isin(seen)] if seen else ev[ev.kev_date_added >= now - pd.Timedelta(days=7)]
    summary["new_since_last_run"] = new_listings[["cve_id", "vendor", "kev_date_added", "days_to_kev", "risk_pct",
                                                  "tier", "source"]].astype(str).to_dict("records")
    (ddir / "scorecard_summary.json").write_text(json.dumps(summary, indent=2))
    state_path.write_text(json.dumps({"listed_cves": sorted(ev.cve_id), "run_utc": summary["run_utc"]}))

    pd.set_option("display.width", 220, "display.max_colwidth", 40)
    log(f"{len(sc)} KEV-listed CVEs among {len(s):,} scored ({len(ev)} listed after publication, "
        f"{len(sc) - len(ev)} zero-days excluded)")
    rows = []
    for src, d in summary["by_source"].items():
        for name, r in d.items():
            if r.get("n"):
                rows.append({"predictions": src, "ranking": name, "n": r["n"], "in top 1%": f"{r['top1%']:.0%}",
                             "in top 5%": f"{r['top5%']:.0%}", "in top 10%": f"{r['top10%']:.0%}",
                             "median pct": f"{r['median_pct']:.2f}"})
    print("\nWhere KEV-listed CVEs ranked on their publication day:")
    print(pd.DataFrame(rows).to_string(index=False) if rows else "(none yet)")
    if len(new_listings):
        print(f"\nNew KEV listings since last run ({len(new_listings)}):")
        print(new_listings[["cve_id", "vendor", "kev_date_added", "days_to_kev", "risk_pct", "tier", "source"]]
              .to_string(index=False))
    missed = ev[ev.risk_pct < 0.80]
    if len(missed):
        print(f"\nListed but ranked below the top 20% at disclosure ({len(missed)}):")
        print(missed[["cve_id", "vendor", "risk_pct", "ics_ot", "why"]].to_string(index=False))


# ================================================================== STEP 6: dashboard
PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>KEV Early Warning — which new vulnerabilities are likely to be attacked?</title>
<meta name="description" content="A daily ranking of newly published software vulnerabilities by how likely they are to be exploited by attackers and added to CISA's Known Exploited Vulnerabilities catalog.">
<style>
  :root { --ink:#1d2330; --muted:#5d6675; --line:#e3e6eb; --bg:#f7f8fa; --card:#fff; --accent:#1f6feb;
          --accent-soft:#e7f0fe; --neutral:#a3abb8; --warn:#8a5a00; --warn-soft:#fff4d6;
          --good:#1a7f37; --good-soft:#e6f4ea; --bad:#9a3b2e; --bad-soft:#fbeae7; }
  @media (prefers-color-scheme: dark) {
    :root { --ink:#e6e9ef; --muted:#9aa3b2; --line:#2c3340; --bg:#12161d; --card:#1a1f28; --accent:#5b9bff;
            --accent-soft:#1c2a42; --neutral:#5d6675; --warn:#e3b341; --warn-soft:#2e2715;
            --good:#4cc26a; --good-soft:#16291c; --bad:#f08a78; --bad-soft:#33201c; } }
  * { box-sizing:border-box; }
  body { margin:0; font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif; color:var(--ink); background:var(--bg); }
  header { padding:24px 28px 18px; border-bottom:1px solid var(--line); background:var(--card); }
  .wrapw { max-width:1200px; margin:0 auto; }
  h1 { margin:0; font-size:26px; letter-spacing:-.01em; }
  .tagline { font-size:17px; color:var(--muted); margin:2px 0 6px; }
  .updated { font-size:13px; color:var(--muted); }
  main { padding:20px 28px 40px; }
  h2 { font-size:19px; margin:0 0 4px; } h3 { font-size:15px; margin:0 0 4px; }
  section { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:18px 20px; margin-bottom:18px; }
  .lead { color:var(--muted); margin:0 0 12px; max-width:860px; }
  .intro { display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:14px; }
  .intro div { background:var(--bg); border-radius:8px; padding:12px 14px; }
  .intro b { display:block; margin-bottom:2px; }
  .intro p { margin:0; color:var(--muted); font-size:14px; }
  .kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:12px; }
  .kpi { background:var(--bg); border-radius:8px; padding:12px 14px; }
  .kpi .v { font-size:28px; font-weight:650; line-height:1.2; } .kpi .v.acc { color:var(--accent); }
  .kpi .l { color:var(--muted); font-size:13.5px; }
  .answer { font-size:16px; margin:4px 0 14px; max-width:900px; }
  .answer b { color:var(--accent); }
  .bars { max-width:720px; }
  .brow { display:grid; grid-template-columns:200px 1fr 56px; align-items:center; gap:10px; margin:8px 0; cursor:default; }
  .brow .name { font-size:14px; }
  .brow .name small { display:block; color:var(--muted); font-size:12px; }
  .track { height:22px; position:relative; background:var(--bg); border-radius:0 4px 4px 0; }
  .fill { height:22px; border-radius:0 4px 4px 0; background:var(--neutral); }
  .fill.main { background:var(--accent); }
  .brow .val { font-weight:650; text-align:right; font-variant-numeric:tabular-nums; }
  .brow:hover .fill { filter:brightness(1.08); }
  .axisnote { color:var(--muted); font-size:12.5px; margin-top:6px; }
  .caveat { color:var(--muted); font-size:13px; margin-top:10px; max-width:900px; }
  .tabs { display:flex; gap:6px; margin:12px 0 6px; flex-wrap:wrap; }
  .tabs button { border:1px solid var(--line); background:var(--bg); color:var(--ink); padding:7px 14px; border-radius:18px; cursor:pointer; font-size:14px; }
  .tabs button.on { background:var(--accent); border-color:var(--accent); color:#fff; }
  .explain { color:var(--muted); font-size:14px; margin:6px 0 10px; }
  input[type=search] { width:360px; max-width:100%; padding:8px 11px; border:1px solid var(--line); border-radius:6px; background:var(--card); color:var(--ink); font-size:14px; }
  .tablewrap { overflow-x:auto; margin-top:10px; }
  table { border-collapse:collapse; width:100%; font-size:13.5px; }
  th, td { text-align:left; padding:7px 8px; border-bottom:1px solid var(--line); vertical-align:top; }
  th { color:var(--muted); font-weight:600; font-size:12.5px; position:sticky; top:0; background:var(--card); }
  th small { display:block; font-weight:400; }
  td.num { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }
  a { color:var(--accent); text-decoration:none; } a:hover { text-decoration:underline; }
  .badge { display:inline-block; padding:1px 8px; border-radius:10px; font-size:12px; white-space:nowrap; border:1px solid var(--line); background:var(--bg); }
  .lvl-vh { background:var(--accent); color:#fff; border-color:var(--accent); }
  .lvl-h { background:var(--accent-soft); color:var(--accent); border-color:var(--accent-soft); }
  .ics { background:var(--warn-soft); color:var(--warn); border-color:var(--warn-soft); }
  .out-good { background:var(--good-soft); color:var(--good); border-color:var(--good-soft); }
  .out-mid { background:var(--warn-soft); color:var(--warn); border-color:var(--warn-soft); }
  .out-miss { background:var(--bad-soft); color:var(--bad); border-color:var(--bad-soft); }
  .muted { color:var(--muted); font-size:12.5px; }
  .nw { white-space:nowrap; }
  .rank { display:inline-block; height:7px; border-radius:0 3px 3px 0; background:var(--accent); vertical-align:middle; margin-right:6px; }
  .legend { display:flex; flex-wrap:wrap; gap:8px 18px; font-size:13px; color:var(--muted); margin-top:4px; }
  .more { margin-top:8px; }
  .more button { border:1px solid var(--line); background:var(--bg); color:var(--ink); padding:6px 12px; border-radius:6px; cursor:pointer; }
  details { border-top:1px solid var(--line); padding:10px 0; } details:first-of-type { border-top:none; }
  summary { cursor:pointer; font-weight:600; }
  details p { margin:6px 0 0; color:var(--muted); max-width:900px; }
  footer { color:var(--muted); font-size:13px; padding:0 28px 30px; }
  @media (max-width:640px) { header, main, footer { padding-left:14px; padding-right:14px; }
    .brow { grid-template-columns:120px 1fr 48px; } h1 { font-size:22px; } }
</style>
</head>
<body>
<header><div class="wrapw">
  <h1>KEV Early Warning</h1>
  <div class="tagline">Which newly published software vulnerabilities are most likely to be attacked?</div>
  <div class="updated" id="updated"></div>
</div></header>
<main><div class="wrapw">

<section>
  <h2>What this page does</h2>
  <div class="intro">
    <div><b>Hundreds of new flaws every day</b><p>Software vulnerabilities are published daily as <i>CVEs</i>. Teams can't fix them all at once, and most are never used in a real attack: <span id="baseRate"></span>.</p></div>
    <div><b>An official list of attacked flaws</b><p>The U.S. Cybersecurity and Infrastructure Security Agency (CISA) keeps the <i>Known Exploited Vulnerabilities (KEV)</i> catalog: flaws confirmed as attacked in the wild.</p></div>
    <div><b>A ranking on day one</b><p>This page ranks every new CVE on the day it is published by how likely it is to join that list, using only what is known at publication (its description, product and severity). The riskiest come first, so they can be fixed first.</p></div>
  </div>
</section>

<section>
  <h2>Today at a glance</h2>
  <div class="kpis" id="kpis"></div>
</section>

<section>
  <h2>Does it work?</h2>
  <p class="answer" id="answer"></p>
  <h3 id="barsTitle"></h3>
  <div class="bars" id="bars"></div>
  <div class="axisnote">Bar length = share of attacked vulnerabilities each method had placed in its top 5% on the day they were published (0–100%).</div>
  <div class="caveat" id="caveat"></div>
</section>

<section>
  <h2>Watchlist: what to look at first</h2>
  <p class="lead">Vulnerabilities published in the last 90 days, highest risk first. Pick an age group. For brand-new
  vulnerabilities only this page's model has a useful signal; as they get older, real-world activity measured by
  <i>EPSS</i> becomes the better guide, so the ranking gradually hands over to it.</p>
  <div class="tabs" id="tabs"></div>
  <div class="explain" id="stageExplain"></div>
  <input type="search" id="q" placeholder="Search a CVE number, company or product (e.g. Cisco)" aria-label="Search">
  <div class="legend">
    <span><span class="badge lvl-vh">Very high</span> riskiest 1% of new CVEs</span>
    <span><span class="badge lvl-h">High</span> riskiest 5%</span>
    <span><span class="badge">Elevated</span> riskiest 20%</span>
    <span><span class="badge ics">Industrial</span> factory / utility equipment: the model tends to under-rate these, so check them separately</span>
  </div>
  <div class="tablewrap"><table id="watch"></table></div>
  <div class="more" id="watchMore"></div>
</section>

<section>
  <h2>Track record: did we see it coming?</h2>
  <p class="lead">Every vulnerability ranked here that CISA <b>later</b> confirmed as attacked, with the rank it was given on the
  day it was published. <span class="badge out-good">Flagged high</span> = it was in the riskiest 5% on day one;
  <span class="badge out-mid">Flagged elevated</span> = riskiest 20%; <span class="badge out-miss">Missed</span> = ranked lower.</p>
  <div class="tablewrap"><table id="card"></table></div>
  <div class="more" id="cardMore"></div>
</section>

<section>
  <h2>Terms explained</h2>
  <details><summary>CVE</summary><p>Common Vulnerabilities and Exposures: the public ID given to each software security flaw, e.g. CVE-2026-12345. Click any CVE number on this page for its official record.</p></details>
  <details><summary>KEV catalog (CISA)</summary><p>The Known Exploited Vulnerabilities catalog, maintained by the U.S. Cybersecurity and Infrastructure Security Agency. A flaw is added only when there is reliable evidence that attackers have used it. U.S. federal agencies must fix listed flaws by a deadline, and many organisations follow it.</p></details>
  <details><summary>Risk rank / risk level</summary><p>How this CVE compares with other recently published CVEs. "Top 2%" means it was ranked riskier than 98% of them. It is a ranking for deciding what to fix first, not a probability that it will be attacked.</p></details>
  <details><summary>Severity (CVSS)</summary><p>The standard 0–10 score describing how bad a flaw would be if exploited. It is the most common way to prioritise, but it does not say whether anyone is likely to actually attack it, which is why it is used here as the comparison.</p></details>
  <details><summary>EPSS</summary><p>The Exploit Prediction Scoring System from FIRST: a daily estimate of the chance that a CVE will see exploitation activity in the next 30 days. It learns from real-world attack signals, so it is strongest once a vulnerability has been public for a couple of weeks.</p></details>
  <details><summary>"Why flagged" words</summary><p>The words in the CVE's description that raised its score the most, for example "unauthenticated", "remote code execution" or the product name. They show what the model is reacting to.</p></details>
  <details><summary>Live forecast vs checked afterwards</summary><p>A <b>live forecast</b> was ranked by this page within two days of publication, before anyone knew it would be attacked. <b>Checked afterwards</b> means it was ranked when the page was set up, by the same model, which had never seen that vulnerability. Vulnerabilities that were already attacked before they were published (zero-days) are left out, because there was nothing to predict.</p></details>
  <details><summary>How the ranking is made</summary><p>A machine-learning model trained on about <span id="trainN"></span> past CVEs and which of them CISA later listed. It reads the CVE description and the vendor's own severity details available on publication day. It was last trained on <span id="trainDate"></span>.</p></details>
</section>

</div></main>
<footer><div class="wrapw" id="foot"></div></footer>

<script>
const D = __DATA__;
const esc = s => s == null ? "" : String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const fmt = n => Number(n).toLocaleString();
const pctTxt = v => v == null ? "—" : Math.round(100 * v) + "%";
const topTxt = p => { if (p == null) return ""; const t = (1 - p) * 100; return "Top " + (t < 1 ? Math.max(t, 0.1).toFixed(1) : Math.round(t)) + "%"; };
const cveLink = id => `<a href="https://www.cve.org/CVERecord?id=${esc(id)}" target="_blank" rel="noopener">${esc(id)}</a>`;
const LEVEL = {"Top 1%": ["Very high", "lvl-vh"], "Top 5%": ["High", "lvl-h"], "Top 20%": ["Elevated", ""], "Other": ["Lower", ""]};
const level = t => { const [txt, cls] = LEVEL[t] || ["", ""]; return txt ? `<span class="badge ${cls}">${txt}</span>` : ""; };
const icsBadge = r => r.ics_ot ? ` <span class="badge ics" title="Industrial control equipment (factories, utilities). The model tends to under-rate these.">Industrial</span>` : "";
const rankCell = p => p == null ? "" : `<span class="nw"><span class="rank" style="width:${Math.max(2, Math.round(50 * p))}px"></span>${topTxt(p)}</span>`;
const dateTxt = s => s ? new Date(s + "T00:00:00Z").toLocaleDateString(undefined, {month:"short", day:"numeric", year:"numeric", timeZone:"UTC"}) : "";

// ---- header + intro
const upd = new Date(D.meta.updated_iso);
document.getElementById("updated").textContent =
  `Last updated ${upd.toLocaleString(undefined, {year:"numeric", month:"short", day:"numeric", hour:"numeric", minute:"2-digit", timeZoneName:"short"})} · refreshed automatically every morning · ${fmt(D.meta.scored)} vulnerabilities tracked`;
document.getElementById("baseRate").textContent = `historically only about 1 in ${D.meta.base_rate_1_in} ends up confirmed as attacked`;
document.getElementById("trainN").textContent = fmt(D.meta.train_cves);
document.getElementById("trainDate").textContent = dateTxt(D.meta.model_trained);

// ---- KPIs
const k = D.kpis;
document.getElementById("kpis").innerHTML = [
  [fmt(k.new24h), "new vulnerabilities published in the last 24 hours", false],
  [fmt(k.top5_today), "of them ranked <b>High</b> or <b>Very high</b> risk (riskiest 5%)", true],
  [fmt(k.watch), "vulnerabilities on the 90-day watchlist", false],
  [k.model_top5 == null ? "—" : pctTxt(k.model_top5), `of confirmed-attacked vulnerabilities were flagged <b>High</b> on day one (${k.n_eval} so far)`, true],
].map(([v, l, a]) => `<div class="kpi"><div class="v ${a ? "acc" : ""}">${v}</div><div class="l">${l}</div></div>`).join("");

// ---- Does it work?
const A = D.compare;
if (A.n) {
  document.getElementById("answer").innerHTML =
    `So far, CISA has confirmed <b>${A.n}</b> of the vulnerabilities ranked here as attacked. On the day they were published, this page had already placed ` +
    `<b>${pctTxt(A.model)}</b> of them in its riskiest 5%` + (A.cvss != null ? `, compared with ${pctTxt(A.cvss)} if you had sorted by the usual severity score (CVSS).` : ".") +
    ` In other words, fixing just the top 5% would have covered about ${Math.round(A.model * 10)} in 10 of the flaws attackers went on to use.`;
  document.getElementById("barsTitle").textContent = `Share of the ${A.n} attacked vulnerabilities placed in the top 5% on day one`;
  const rows = [["This page's ranking", "uses the description, product and severity", A.model, true, A.n],
                ["Severity score (CVSS)", "the usual way to prioritise", A.cvss, false, A.n],
                ["EPSS on its first day", "attack-signal score", A.epss, false, A.n_epss]].filter(r => r[2] != null);
  document.getElementById("bars").innerHTML = rows.map(([n, sub, v, main, cnt]) =>
    `<div class="brow" title="${esc(n)}: ${pctTxt(v)} of ${cnt} attacked vulnerabilities were in its top 5% on day one">
       <div class="name">${esc(n)}<small>${esc(sub)}</small></div>
       <div class="track"><div class="fill ${main ? "main" : ""}" style="width:${Math.max(1, 100 * v)}%"></div></div>
       <div class="val">${pctTxt(v)}</div></div>`).join("");
  document.getElementById("caveat").textContent =
    `Based on ${A.n} vulnerabilities: ${A.n_live} live forecasts and ${A.n - A.n_live} checked afterwards with the same model, which had never seen them. ` +
    (A.epss == null ? "The EPSS comparison appears once enough newly attacked vulnerabilities have an EPSS score recorded before CISA listed them. " : "") +
    `Small numbers move a lot; this figure will firm up as more months of live forecasts accumulate.`;
} else {
  document.getElementById("answer").textContent = "No vulnerability ranked here has been confirmed as attacked yet. Results will appear as CISA adds them.";
}

// ---- Watchlist
const STAGES = [
  ["1 disclosure", "Brand new (0–6 days)", "Ranked by this page's model alone: real-world attack signals don't exist yet for vulnerabilities this new."],
  ["2 hand-off", "1–4 weeks old", "Ranked by whichever is higher: this page's model or the real-world attack signal (EPSS). This combination worked best in testing."],
  ["3 EPSS", "1–3 months old", "Ranked mainly by EPSS: after a few weeks, real-world attack activity is the better guide."],
];
const BASIS = {"model": "Model", "EPSS": "EPSS", "model (no EPSS yet)": "Model (no EPSS yet)"};
const PAGE_N = 50;
let cur = STAGES[0][0], shownW = PAGE_N, shownC = PAGE_N;
const tabs = document.getElementById("tabs");
tabs.innerHTML = STAGES.map(([s, label]) => `<button data-s="${s}">${label}</button>`).join("");
tabs.onclick = e => { if (e.target.dataset.s) { cur = e.target.dataset.s; shownW = PAGE_N; render(); } };
const q = document.getElementById("q"); q.oninput = () => { shownW = shownC = PAGE_N; render(); };
const match = r => { const t = q.value.trim().toLowerCase(); return !t || [r.cve_id, r.vendor, r.product].some(x => x && String(x).toLowerCase().includes(t)); };
const moreBtn = (id, shown, total, fn) => { document.getElementById(id).innerHTML = total > shown ?
  `<button onclick="${fn}">Show more (${shown} of ${total})</button>` : (total ? `<span class="muted">Showing all ${total}</span>` : ""); };

function render() {
  [...tabs.children].forEach(b => b.classList.toggle("on", b.dataset.s === cur));
  document.getElementById("stageExplain").textContent = STAGES.find(s => s[0] === cur)[2];
  const all = (D.watch[cur] || []).filter(match), rows = all.slice(0, shownW);
  document.getElementById("watch").innerHTML =
    `<thead><tr><th>Vulnerability</th><th>Company / product</th><th>Published</th>
      <th>Risk rank<small>vs CVEs of the same age</small></th><th>Ranked by</th><th>Risk level<small>on day one</small></th>
      <th class="num">EPSS<small>chance of attacks, next 30 days</small></th><th class="num">Severity<small>CVSS, 0–10</small></th>
      <th>Why flagged<small>key words in the description</small></th></tr></thead><tbody>` +
    (rows.length ? rows.map(r => `<tr><td class="nw">${cveLink(r.cve_id)}${icsBadge(r)}</td>
      <td>${esc(r.vendor)}<div class="muted">${esc(r.product)}</div></td>
      <td class="nw">${dateTxt(r.date_published)}<div class="muted">${r.age_days === 0 ? "today" : r.age_days + " days ago"}</div></td>
      <td class="num" style="text-align:left">${rankCell(r.priority)}</td><td class="muted">${esc(BASIS[r.priority_basis] || r.priority_basis)}</td>
      <td>${level(r.tier)}</td>
      <td class="num">${r.epss_latest == null ? "—" : (100 * r.epss_latest).toFixed(1) + "%"}</td>
      <td class="num">${r.cvss_score == null ? "—" : r.cvss_score}</td>
      <td class="muted">${esc(r.why)}</td></tr>`).join("") : `<tr><td colspan="9" class="muted">No matches.</td></tr>`) + "</tbody>";
  moreBtn("watchMore", rows.length, all.length, "shownW+=50;render()");

  const call = D.card.filter(match), crows = call.slice(0, shownC);
  const outcome = p => p >= 0.95 ? `<span class="badge out-good">Flagged high</span>` : p >= 0.80 ? `<span class="badge out-mid">Flagged elevated</span>` : `<span class="badge out-miss">Missed</span>`;
  document.getElementById("card").innerHTML =
    `<thead><tr><th>Vulnerability</th><th>Company</th><th>Added to CISA's list</th><th class="num">Days after publication</th>
      <th>Our rank on day one</th><th>Result</th><th>Forecast</th><th>Why flagged</th></tr></thead><tbody>` +
    (crows.length ? crows.map(r => `<tr><td class="nw">${cveLink(r.cve_id)}${icsBadge(r)}</td><td>${esc(r.vendor)}</td>
      <td class="nw">${dateTxt(r.kev_date_added)}</td><td class="num">${r.days_to_kev}</td><td>${rankCell(r.risk_pct)}</td>
      <td>${outcome(r.risk_pct)}</td><td class="muted">${r.source === "live" ? "Live forecast" : "Checked afterwards"}</td>
      <td class="muted">${esc(r.why)}</td></tr>`).join("") : `<tr><td colspan="8" class="muted">No matches.</td></tr>`) + "</tbody>";
  moreBtn("cardMore", crows.length, call.length, "shownC+=50;render()");
}
render();

document.getElementById("foot").innerHTML =
  `Rankings help decide what to fix first; they are not a guarantee. Always check the official
   <a href="https://www.cisa.gov/known-exploited-vulnerabilities-catalog">CISA KEV catalog</a> and your vendors' advisories.<br>
   Data: <a href="https://github.com/CVEProject/cvelistV5">CVE List V5</a> (CVE Program), <a href="https://github.com/cisagov/kev-data">CISA KEV</a>,
   <a href="https://www.first.org/epss/">FIRST EPSS</a>. Method: Dahal (2026), “Predicting Known Exploitation at Disclosure”.`;
</script>
</body>
</html>
"""


def records(df, cols):
    d = df[[c for c in cols if c in df.columns]].copy()
    for c in d.columns:
        if pd.api.types.is_datetime64_any_dtype(d[c]):
            d[c] = d[c].dt.strftime("%Y-%m-%d")
        elif pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].round(4)
    d = d.astype(object).where(d.notna(), None)
    return d.to_dict("records")


def step6_dashboard(cfg, mdir, ddir, sdir):
    banner("STEP 6: BUILD THE DASHBOARD")
    sdir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    card = json.loads((mdir / "model_card.json").read_text())
    scores = pd.read_parquet(ddir / "scores.parquet")
    w = pd.read_parquet(ddir / "watchlist.parquet")
    sc = pd.read_parquet(ddir / "scorecard.parquet") if (ddir / "scorecard.parquet").exists() else pd.DataFrame()
    summ = json.loads((ddir / "scorecard_summary.json").read_text()) if (ddir / "scorecard_summary.json").exists() \
        else {}
    pub = pd.to_datetime(scores.date_published, utc=True)
    new24 = scores[pub >= pd.Timestamp(now) - pd.Timedelta(hours=24)]
    by = summ.get("by_source", {})
    allr = by.get("all", {})
    kpis = {"new24h": int(len(new24)), "top5_today": int((new24.risk_pct >= 0.95).sum()), "watch": int(len(w)),
            "model_top5": allr.get("model", {}).get("top5%"), "n_eval": allr.get("model", {}).get("n", 0)}
    compare = {"n": allr.get("model", {}).get("n", 0), "model": allr.get("model", {}).get("top5%"),
               "cvss": allr.get("cvss", {}).get("top5%"), "epss": allr.get("epss_first", {}).get("top5%"),
               "n_epss": allr.get("epss_first", {}).get("n", 0),
               "n_live": by.get("live", {}).get("model", {}).get("n", 0)}
    if compare["n_epss"] < 10:                       # too few to show a fair EPSS comparison yet
        compare["epss"] = None
    wcols = ["cve_id", "vendor", "product", "date_published", "age_days", "priority", "priority_basis", "tier",
             "epss_latest", "cvss_score", "why", "ics_ot"]
    watch = {s: records(g.sort_values("priority", ascending=False).head(TOP_PER_STAGE), wcols)
             for s, g in w.groupby("stage")}
    ccols = ["cve_id", "vendor", "kev_date_added", "days_to_kev", "risk_pct", "tier", "source", "why", "ics_ot"]
    cardrows = records(sc[sc.group == "listed after publication"], ccols) if len(sc) else []
    base = card["train_positives"] / max(card["train_cves"], 1)
    data = {"meta": {"updated_iso": now.isoformat(timespec="seconds"), "scored": int(len(scores)),
                     "model_trained": card["trained_at_utc"][:10], "train_cves": int(card["train_cves"]),
                     "base_rate_1_in": int(round(1 / base, -1)) if base else None},
            "kpis": kpis, "compare": compare, "watch": watch, "card": cardrows}
    page = PAGE.replace("__DATA__", json.dumps(data, default=str).replace("</", "<\\/"))
    (sdir / "index.html").write_text(page, encoding="utf-8")
    log(f"wrote {sdir / 'index.html'} ({len(page) / 1e3:.0f} KB): {len(new24)} new in 24 h, "
        f"{sum(len(v) for v in watch.values())} watchlist rows, {len(cardrows)} scorecard rows")


# ================================================================== FINAL CHECK
def final_check(mdir, ddir, sdir):
    banner("FINAL CHECK")
    res = []

    def chk(name, ok, detail, warn_only=False):
        res.append(("PASS" if ok else ("WARN" if warn_only else "FAIL"), name, detail))

    for f in ["model.joblib", "reference_scores.npy", "model_card.json"]:
        chk(f"model/{f}", (mdir / f).exists(), "present" if (mdir / f).exists() else "missing")
    for f in ["cve_store.parquet", "state.json", "scores.parquet", "watchlist.parquet", "scorecard.parquet",
              "scorecard_summary.json"]:
        chk(f"data/{f}", (ddir / f).exists(), "present" if (ddir / f).exists() else "missing")
    chk("data/epss_history.parquet", (ddir / "epss_history.parquet").exists(),
        "present" if (ddir / "epss_history.parquet").exists() else "missing -- EPSS site unreachable; rerun later",
        warn_only=True)
    chk("site/index.html", (sdir / "index.html").exists(),
        f"{(sdir / 'index.html').stat().st_size / 1e3:.0f} KB" if (sdir / "index.html").exists() else "missing")
    if (mdir / "model_card.json").exists():
        card = json.loads((mdir / "model_card.json").read_text())
        chk("full model (not --quick)", not card.get("quick_mode"),
            f"{card['seeds']} seeds, {card['train_cves']:,} training CVEs", warn_only=True)
        chk("model sanity (reference KEV in top 5%)", (card.get("sanity_top5_share") or 0) >= 0.4,
            f"{(card.get('sanity_top5_share') or 0):.0%} (paper ~53%)", warn_only=True)
    if (ddir / "scores.parquet").exists() and (ddir / "cve_store.parquet").exists():
        s = pd.read_parquet(ddir / "scores.parquet", columns=["cve_id", "risk_pct", "date_published"])
        st = pd.read_parquet(ddir / "cve_store.parquet", columns=["cve_id", "description"])
        unscored = int((~st[st.description.notna()].cve_id.isin(s.cve_id)).sum())
        chk("every stored CVE scored", unscored == 0, f"{len(s):,} scored, {unscored} unscored")
        chk("no duplicate scores", not s.cve_id.duplicated().any(), "unique cve_id")
        newest = pd.to_datetime(s.date_published, utc=True).max()
        age = (pd.Timestamp(datetime.now(timezone.utc)) - newest).total_seconds() / 3600
        chk("data is current", age <= 72, f"newest CVE published {newest:%Y-%m-%d %H:%M} UTC ({age:.0f} h ago)",
            warn_only=True)
        top5 = (s.risk_pct >= 0.95).mean()
        chk("top-5% share plausible", 0.01 <= top5 <= 0.15, f"{top5:.1%} of scored CVEs in the top 5%",
            warn_only=True)
    if (ddir / "watchlist.parquet").exists():
        w = pd.read_parquet(ddir / "watchlist.parquet", columns=["stage", "epss_latest"])
        counts = w.stage.value_counts()
        chk("watchlist has all 3 stages", all(counts.get(n, 0) > 0 for _, _, n in STAGES),
            ", ".join(f"{n}: {counts.get(n, 0):,}" for _, _, n in STAGES))
        chk("EPSS coverage", w.epss_latest.notna().mean() >= 0.8, f"{w.epss_latest.notna().mean():.0%} with EPSS",
            warn_only=True)
    if (ddir / "scorecard_summary.json").exists():
        m = json.loads((ddir / "scorecard_summary.json").read_text())["by_source"]["all"]["model"]
        chk("scorecard", m.get("n", 0) > 0,
            f"{m.get('n', 0)} KEV listings; {m.get('top5%', 0):.0%} in top 5%, {m.get('top10%', 0):.0%} in top 10%"
            if m.get("n") else "no KEV listings among scored CVEs yet", warn_only=True)
    print(pd.DataFrame(res, columns=["result", "check", "detail"]).to_string(index=False))
    n_fail = sum(r[0] == "FAIL" for r in res)
    n_warn = sum(r[0] == "WARN" for r in res)
    log(f"final check: {len(res) - n_fail - n_warn} PASS, {n_warn} WARN, {n_fail} FAIL")
    return n_fail


# ================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=find_dataset(), help="research dataset (needed for Step 1 and first run)")
    ap.add_argument("--app-dir", default=str(WORK / "kev_app"))
    ap.add_argument("--steps", default="1,2,3,4,5,6", help="comma list of steps to run")
    ap.add_argument("--retrain", action="store_true", help="train a new model even if one exists")
    ap.add_argument("--quick", action="store_true", help="fast TEST model (do not deploy)")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--train-start", default="2010-01-01")
    ap.add_argument("--cutoff-days", type=int, default=90)
    ap.add_argument("--days", type=float, default=None, help="Step 2: look back this many days (ignores state)")
    ap.add_argument("--rescore", action="store_true", help="Step 3: re-score every CVE in the store")
    ap.add_argument("--lookback", type=int, default=3, help="Step 4: EPSS file look-back in days")
    cfg, _ = ap.parse_known_args()
    app = Path(cfg.app_dir)
    mdir, ddir, sdir = app / "model", app / "data", app / "site"
    ddir.mkdir(parents=True, exist_ok=True)
    steps = {int(x) for x in cfg.steps.split(",") if x.strip()}
    t0 = time.time()
    log(f"{VERSION} | app: {app} | steps: {sorted(steps)} | dataset: {cfg.data}")

    timings = {}
    if 1 in steps:
        t = time.time()
        if (mdir / "model.joblib").exists() and not cfg.retrain:
            banner("STEP 1: TRAIN — skipped (model exists; use --retrain to train a new one)")
        else:
            step1_train(cfg, mdir)
        timings["1 train"] = time.time() - t
    if not (mdir / "model.joblib").exists():
        raise SystemExit("no model found -- run Step 1 first")
    for n, name, fn in [(2, "2 fetch", lambda: step2_fetch(cfg, mdir, ddir)),
                        (3, "3 score", lambda: step3_score(cfg, mdir, ddir)),
                        (4, "4 epss", lambda: step4_epss(cfg, ddir)),
                        (5, "5 scorecard", lambda: step5_scorecard(cfg, ddir)),
                        (6, "6 dashboard", lambda: step6_dashboard(cfg, mdir, ddir, sdir))]:
        if n in steps:
            t = time.time()
            fn()
            timings[name] = time.time() - t
    n_fail = final_check(mdir, ddir, sdir)
    print("\nTime per step: " + " | ".join(f"{k} {v / 60:.1f} min" for k, v in timings.items()))
    log(f"all done in {(time.time() - t0) / 60:.1f} min"
        + ("" if n_fail == 0 else f" -- {n_fail} check(s) FAILED, see above"))
    if ON_KAGGLE:
        log("next: download kev_app/site/index.html from the Output panel, then click Save Version")
    if n_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
