#!/usr/bin/env bash
# =====================================================================================================
# KEV APP: DAILY RUN FOR GITHUB ACTIONS — run_daily.sh — v1
# -----------------------------------------------------------------------------------------------------
# Called by .github/workflows/daily.yml. Keeps the app's data on a separate branch called "data" so the
# main branch (code) stays small: the data branch is overwritten every day as ONE commit, so its large
# parquet files never pile up in the history.
#
#   1. restore kev_app/model and kev_app/data from the "data" branch
#      (first run ever: use the kev_app/ folder you uploaded to main -- the bootstrap)
#   2. run kev_app_all.py (default steps 2-6; set KEV_STEPS="1,2,3,4,5,6" plus --retrain to retrain)
#   3. save model/, data/ and site/ back to the "data" branch (force-push, single commit)
#   If the final check FAILS, step 3 is skipped, so yesterday's good data is kept.
#
# Needs: STATE_REMOTE = git URL of this repository with a token (set by the workflow).
# =====================================================================================================
set -euo pipefail
REMOTE="${STATE_REMOTE:?STATE_REMOTE not set}"
BRANCH="data"

# ---- 1. restore state
if git ls-remote --exit-code --heads "$REMOTE" "$BRANCH" >/dev/null 2>&1; then
  rm -rf /tmp/kev_state
  git clone -q --depth 1 --branch "$BRANCH" "$REMOTE" /tmp/kev_state
  rm -rf kev_app && mkdir -p kev_app
  cp -r /tmp/kev_state/model /tmp/kev_state/data kev_app/
  echo "state restored from branch '$BRANCH' ($(git -C /tmp/kev_state log -1 --format=%s))"
else
  echo "no '$BRANCH' branch yet: first run, using the kev_app/ folder from main (bootstrap)"
  test -f kev_app/model/model.joblib || { echo "ERROR: kev_app/model/model.joblib not found"; exit 1; }
  test -f kev_app/data/cve_store.parquet || { echo "ERROR: kev_app/data/cve_store.parquet not found"; exit 1; }
fi

# ---- 2. run the app
python kev_app_all.py --steps "${KEV_STEPS:-2,3,4,5,6}" ${KEV_ARGS:-}

# ---- 3. save state (only reached if the final check passed)
cd kev_app
rm -rf .git
cat > .gitignore <<'EOF'
*.csv
!data/scorecard.csv
data/new_cves/
EOF
cat > README.md <<EOF
# KEV app state (written automatically)
Overwritten every day by run_daily.sh as a single commit. Last update: $(date -u '+%Y-%m-%d %H:%M') UTC.
model/ = trained model, data/ = CVE store, scores, EPSS history, watchlist, scorecard, site/index.html = dashboard.
EOF
git init -q -b "$BRANCH"
git add -A
git -c user.name="kev-bot" -c user.email="kev-bot@users.noreply.github.com" commit -q -m "state $(date -u +%F)"
git push -q -f "$REMOTE" "$BRANCH"
echo "state saved to branch '$BRANCH' ($(du -sh . | cut -f1))"
