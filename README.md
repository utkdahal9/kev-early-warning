# KEV Early Warning

Daily, disclosure-time ranking of newly published CVEs by how likely they are to be added to CISA's
[Known Exploited Vulnerabilities (KEV)](https://www.cisa.gov/known-exploited-vulnerabilities-catalog) catalog,
handing over to [EPSS](https://www.first.org/epss/) as exploitation signals appear.

Research prototype accompanying: Dahal, U. (2026). *Predicting Known Exploitation at Disclosure* (in preparation).
A rank is a relative priority, not a probability of exploitation.

## How it works

Every day at 13:17 UTC a GitHub Actions workflow runs `kev_app_all.py`:

| Step | What it does |
|---|---|
| 2 fetch | downloads CVEs published since the last run from the [CVE List V5 delta log](https://github.com/CVEProject/cvelistV5) |
| 3 score | scores them with the paper's model (TF-IDF text model + regularized LightGBM, 5-seed ensemble) trained on disclosure-time information only; percentile against a fixed reference set |
| 4 epss | adds the day's EPSS scores and builds a 3-stage watchlist: days 0–6 model only, days 7–30 the higher of model and EPSS rank, days 31–90 EPSS |
| 5 scorecard | checks the CISA KEV catalog: where every listed CVE ranked on its publication day (live forecasts vs retrospective backfill) |
| 6 dashboard | writes a self-contained page, `site/index.html` |

Step 1 (training) runs only when a new model is needed (monthly retrain).

## Repository layout

| Path | Contents |
|---|---|
| `kev_app_all.py` | the whole app (Steps 1–6 and a final check) |
| `run_daily.sh` | restores the data, runs the app, saves the data |
| `.github/workflows/daily.yml` | daily schedule; installs the exact package versions recorded in the model card |
| branch `data` | model, CVE store, scores, EPSS history, watchlist, scorecard and dashboard; overwritten daily as one commit |

## Data sources

CVE List V5 (CVE Program), CISA KEV catalog, FIRST EPSS. All public.

## Run it yourself

`python kev_app_all.py` (first run needs the research dataset `cve_kev_dataset.parquet` to train the model;
see the options at the top of the script).
