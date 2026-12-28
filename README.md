# PiracyLens

[![CI](https://github.com/adilpoyrazaka/piracylens/actions/workflows/ci.yml/badge.svg)](https://github.com/adilpoyrazaka/piracylens/actions/workflows/ci.yml)

Machine learning prototype for four anti-piracy tasks: detecting modified video copies, auditing copyright takedown requests, forecasting takedown volume, and clustering pirate domains.

> **Status:** work in progress. The data pipeline, the takedown audit models and the copy detection models are in place. On four films kept apart for the test, copy detection reaches a mean average precision of 0.94 over ten kinds of distortion. The fine-tuned network shows no overall difference from the off-the-shelf one, and both miss most copies shown as a small picture inside another. On 569 clips from an outside dataset of real camera videos with unknown edits, the fine-tuned network clearly drops: it finds 75% of the copies, against 83% on the test films, and wrongly flags 34% of the clips that are not copies, against 6%. Weekly request volume is forecast one to four weeks ahead. On 67 test weeks, read once, a small LSTM shows no clear gain over the mean of the last four weeks (error 0.946 against 0.964, where repeating the last week is 1), and Prophet does worse than both (1.094). Pirate sites are grouped into families by name and behaviour. In a test fixed beforehand and read once, the clustering does worse than a simple rule that compares names without digits and ending (F1 0.088 against 0.134), so the simple rule is recommended. The test relies on shared page addresses, and a blind check of 100 pairs by a person and an AI model did not confirm this address rule independently: where it says "same", the person agreed on 34% of the decided pairs and the model on 96%. Half of the sites are no longer reported after 68 days, which does not mean that they are offline.

## Requirements

- Linux or WSL2, Python 3.12.9
- Disk: about 105 GB free on the Linux filesystem during conversion (about 90 GB of extracted CSVs plus about 14 GB of Parquet). The CSVs can be deleted after a successful conversion.
- Memory: the DuckDB steps are configured for 16 threads and a 14 GB memory limit.
- The Python environment takes about 2 GB, most of it TensorFlow (CPU build).

## Setup

```bash
git clone git@github.com:adilpoyrazaka/piracylens.git
cd piracylens
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
pip install -e . --no-deps
```

## Data

### Snapshot

All figures in this repository are produced from this snapshot of the Google Transparency Report bulk export for copyright removals from Web Search:

| Field | Value |
| --- | --- |
| File | `google-websearch-copyright-removals.zip` |
| Source | https://storage.googleapis.com/transparencyreport/google-websearch-copyright-removals.zip |
| Downloaded | 2026-10-26 |
| Size | 15,739,542,261 bytes |
| SHA-256 | `6ce3aaf6a31bc834660b1d8644c5796fa42a67f910da5671fb48908659f5707d` |
| Requests covered | 2011-03-10 to 2026-10-24 |

Verify a download against this snapshot:

```bash
echo "6ce3aaf6a31bc834660b1d8644c5796fa42a67f910da5671fb48908659f5707d  google-websearch-copyright-removals.zip" | sha256sum -c -
```

Google updates this export regularly. A new download is a different snapshot and will not reproduce these figures exactly.

### Terms of use

Google publishes this dataset without an explicit data license. This repository does not redistribute it: raw files and derived Parquet files stay local (`data/` is git-ignored). Only code and aggregate figures are published.

### 1. Extract

```bash
mkdir -p data/raw data/interim data/processed
cd data/raw
unzip -q /path/to/google-websearch-copyright-removals.zip
cd ../..
ls -l data/raw/google-websearch-copyright-removals/
```

Expected file sizes (bytes):

| File | Size |
| --- | --- |
| `requests.csv` | 7,738,066,978 |
| `domains.csv` | 36,409,779,308 |
| `urls-no-action-taken.csv` | 45,524,457,061 |
| `README.txt` | 2,341 |

On the reference machine (WSL2, reading the zip from the Windows drive) extraction took about 15 minutes.

### 2. Convert CSV to Parquet

```bash
for t in requests domains urls_no_action; do python -m piracylens.data.convert_raw "$t"; done
```

Before writing, the converter checks each CSV's size and header. It writes to a temporary file and renames it only on success. Output in `data/processed/` (zstd-compressed):

| Table | One row per | Rows |
| --- | --- | --- |
| `requests.parquet` | takedown request | 57,273,319 |
| `domains.parquet` | request x domain | 963,823,791 |
| `urls_no_action.parquet` | URL with no action taken | 456,643,466 |

Reference timings (22 threads): requests 19 s, domains 2.2 min, urls 1.1 min. After a successful conversion the CSVs can be deleted; keep `README.txt`, which documents the columns.

### 3. Build owner name keys

```bash
python -m piracylens.data.build_owner_keys
```

Writes `data/interim/owner_name_keys.parquet`, which maps each raw copyright owner name to a normalized key. Normalization covers HTML entities, invisible Unicode characters, Cyrillic transliteration, legal-form suffixes and repeated tokens. On this snapshot: 1,702,749 names map to 1,544,395 keys; about 18 s on the reference machine.

### 4. Generate scope candidates

Scope is defined by a rule and applied in two stages, so the one manual decision is made before any owner-level output exists. Every threshold, reporter list and name prefix is in `configs/scope_candidates.yaml`, committed before any candidate list was produced.

```bash
python -m piracylens.data.scope_candidates agencies
```

Writes `data/interim/scope_agencies.csv`: one row per reporter group above the volume threshold, with its request count and seed share (the share of its requests that belong to the seed owners listed in the parameter file). Reporter names are normalized and merged with `configs/reporter_aliases.yaml`. The film/TV agencies are then picked by hand from this table and recorded under `film_tv_agencies.selected`. On this snapshot: 58 groups covering 71.2% of requests since 2021-01-01; about 19 s on the reference machine.

```bash
python -m piracylens.data.scope_candidates candidates
```

Writes `data/interim/scope_candidates.csv`: one row per owner key caught by any of four sources (request volume, the protection-network reporters, the selected agencies, the name-prefix scan), plus every seed owner. Columns hold volumes and evidence only: source flags, matched prefixes, name variants, and the top reporter group with its share. There is no label or outcome column, so the scope review cannot be steered by results. The command refuses to run while `selected` is empty or names a group outside the agency table. On this snapshot: 1,302 candidates; about 27 s on the reference machine.

Both modes stop before writing anything if a seed owner key, a reporter alias key or a protection-network reporter is missing from the data.

### 5. Measure scope coverage

```bash
python -m piracylens.data.scope_metrics
```

Reads the reviewed scope in `configs/owner_aliases.yaml`, the candidate table and the parameter file, and writes `data/interim/scope_metrics.json` and `data/interim/scope_metrics_keys.csv`. All figures are request counts from the window start, and each request counts once: the scope share; the share in scope of requests filed by the protection-network reporters and by the other selected agencies, with the out-of-scope remainder split into owners reviewed and left out, owners never caught by a source, and requests without an owner key; in-scope breakdowns by group, market, evidence basis and candidate source; and the owner keys a lower ranking threshold (2,000) would add as unreviewed candidates. No label or outcome column is read. On this snapshot: about 24 s on the reference machine.

### 6. Build the scoped sub-tables

```bash
python -m piracylens.data.scoped_tables requests
python -m piracylens.data.scoped_tables domains
```

`requests` writes `data/interim/scoped_requests.parquet`: one row per in-scope request from 2019-01-01, with the owner group, brand, market, region, content type and evidence basis from `configs/owner_aliases.yaml`, the reporter key and group, the candidate source flags and the four URL counters. Rows before the window start are feature history only (`in_window` is false). The command stops if a request maps to more than one in-scope owner key, or if the number of in-window rows differs from the in-scope count in `data/interim/scope_metrics.json`, so the table is provably the scope measured in step 5. Raw owner and reporter names are not copied; they can be joined back by `request_id`. On this snapshot: 8,924,437 requests (8,247,558 in the window), about 105 MB; about 100 s and up to 14 GB of memory on the reference machine.

`domains` writes `data/interim/scoped_domains.parquet`: the request × domain rows of those requests, with the four counters, the request time and `in_window`. Other attributes come from a join on `request_id`. On this snapshot: 195,531,504 rows (169,861,660 in the window), about 1.0 GB; about 18 s.

Both commands print row counts only, per window flag and per year; they print no sums or rates of the URL counters.

### 7. Build the audit feature table

```bash
python -m piracylens.audit.features --dry-run
python -m piracylens.audit.features
```

Reads the pre-registered audit design in `configs/audit_preregistration.yaml`, both alias files, the scoped sub-tables from step 6 and the full processed `requests` and `domains` tables, and writes `data/interim/audit_features.parquet`: one row per decided in-window request × domain row (at least one URL removed or left with no action), with its split by filing date (train, validation, test), the model inputs fixed in the design file and both labels. A domain's past no-action rate uses only decided rows from every owner filed at least 30 days earlier; its age uses only strictly earlier appearances; request size counts every row of the request, decided or not. Category encodings and the domain character n-grams are not built here: the model pipeline fits them on training rows only. `--dry-run` prints the sizes and writes nothing; `--memory-limit` sets the DuckDB memory limit (default 14GB). The command prints row counts and feature coverage only, never label sums or rates, and writes to a temporary file that replaces the target only after the row count matches. On this snapshot: 112,708,603 rows (train 63,797,596, validation 9,881,520, test 39,029,487), about 2.7 GB; about 71 s for the dry run and 10 min for the build at a 14 GB memory peak on the reference machine.

### 8. Evaluate the audit baselines

```bash
python -m piracylens.audit.baselines --dry-run
python -m piracylens.audit.baselines
```

Reads the training and validation rows of `data/interim/audit_features.parquet` (test rows are filtered out in the query, so no test label is read) and writes `data/interim/audit_baselines.json`. Two baselines are evaluated for both labels: the training base rate as a constant score, and the domain's past no-action rate, with the training base rate for rows whose domain has no history. Each is scored on all validation rows and separately on rows with and without domain history: PR-AUC as average precision, recall at the precision target of the design file, and the Brier score, each with a percentile interval from domain-level bootstrap resamples (number, confidence and seed from the design file). `--dry-run` reads no label column: it prints the row, group and domain counts and times one batch of resamples on placeholder labels. On this snapshot: 9,881,520 validation rows over 155,089 domains, compressed to 1,623,800 groups; about 8 s for the dry run and 4 min for the run with 1,000 resamples, at a 3.1 GB memory peak on the reference machine.

### 9. Fit and evaluate the audit logistic regression

```bash
python -m piracylens.audit.models --dry-run
python -m piracylens.audit.models
python -m piracylens.audit.models --model linear_svm --dry-run
python -m piracylens.audit.models --model linear_svm
python -m piracylens.audit.models --model xgboost --dry-run
python -m piracylens.audit.models --model xgboost
```

Draws the training sample (the number of whole training requests set in the design file, uniformly with the design seed) and writes its request ids to `data/interim/audit_train_sample.parquet`, so every model trains on the same rows. The input encoding is fitted on the sample rows only: domain character n-grams, the most frequent categories with one "other" column, log-transformed counts and scaled numeric inputs; a missing past rate becomes the training base rate and a missing domain age zero days. A grid of logistic regressions (four regularization strengths, with and without class weighting) is fitted on the encoded sample, and the fit with the highest validation PR-AUC wins, so its validation figures are optimistic; the test set is not read. Writes `data/interim/audit_models/logreg.json` (every grid fit; the winner's PR-AUC, recall at the precision target and Brier score with domain-bootstrap intervals, overall and by domain history, each paired with the domain past-rate baseline; the decision threshold at the precision target; peak memory) and `logreg.joblib` (the encoder, the model, an isotonic calibrator fitted on validation and the threshold). The Brier score uses isotonic probabilities cross-fitted on validation domain folds. The bootstrap runs in 6 worker processes that read memory-mapped arrays from a temporary folder in the output directory; the result does not depend on their number. `--dry-run` reads no label column: it draws the sample (writing it only if the file does not exist yet), fits the encoding and times the encoding of one validation chunk. A run with an existing sample file stops unless the file holds exactly the drawn requests.

`--model linear_svm` fits a linear SVM (hinge loss, stochastic gradient descent) on the same sample, with the grid of regularization strengths and the stopping rule from the design file, crossed with and without class weighting. It is compared with the stored logistic regression (`--reference`, by default `logreg.joblib` in the output directory): the refitted encoding must reproduce the stored encoder's training matrix exactly, and the stored model's validation metrics must reproduce `logreg.json` before the bootstrap starts. Writes `linear_svm.json` and `linear_svm.joblib`; every metric is paired with both the domain past-rate baseline and the logistic regression on the same resamples. Its dry run also checks that the n-gram vocabulary and categories equal the stored encoder's.

`--model xgboost` fits gradient-boosted trees (XGBoost, histogram method) on the same sample and the same encoded matrix, with the depths, learning rate, number of trees and tree checkpoints from the design file, with and without `scale_pos_weight` (negatives per positive in the sample). Each fit is scored on validation with its first 100, 200, 300 and 500 trees without refitting, and the depth, weighting and number of trees are chosen together by validation PR-AUC. It runs the same reference checks against the stored logistic regression and writes `xgboost.json` and `xgboost.joblib` (which records the chosen number of trees). Its dry run adds a 20-tree timing fit at the deepest depth on placeholder labels and prints an upper bound for the grid's run time. XGBoost keeps at most 64 node histograms in memory instead of its default cache: with about 260,000 columns the default reached 16.7 GB at depth 10 against 8.2 GB for the cap, at the same speed and with identical predictions. Each finished fit is saved under `audit_models/xgboost_fits/`, keyed by the training sample, the training matrix size, the design's gradient-boosting settings, the fit's own settings and the library version; a rerun loads matching fits instead of refitting them, so an interrupted run keeps its finished fits.

### 10. Audit the trees for leakage

```bash
python -m piracylens.audit.leakage importance
python -m piracylens.audit.leakage separation --dry-run
python -m piracylens.audit.leakage separation
```

Reads `data/interim/audit_models/xgboost.joblib` and `xgboost.json` and writes `xgboost_importance.json` in the same folder. The rules come from the `leakage_audit` section of the design file, which was committed before any importance was read. For every input it sums the total gain of the splits on its encoded columns, over the trees the chosen model uses: the saved fit grows more trees than it is scored with, and only the first ones, as recorded with the model, are read. A one-hot or flag input counts as one input, and so do all character n-grams together; the strongest individual n-grams and the strongest columns of each listed input are reported as well. Inputs are listed from the largest gain down until they carry the design's share of the total gain, together with the request-size inputs built from the outcome counters. Gain only selects what to inspect, because it favours inputs with many split points. The step reads no label or data table and takes seconds.

`separation` scores each listed input on its own and refits the model without the inputs that need a closer look. It reuses the stored training sample and the saved encoding. Each listed input alone (all its encoded columns) is fitted as trees with the chosen model's learning rate and class weighting, at the depth and number of trees set in the design file, and scored on validation by PR-AUC, overall and by domain history. An input at or above the stored logistic regression's validation PR-AUC is flagged. The chosen model's settings are then refit without each flagged input, and without the two counter-built request-size inputs together, and the change in validation PR-AUC is reported. It stops before any output unless the saved model reproduces its stored validation PR-AUC and the training sample gives the saved model's class weight. Writes `xgboost_leakage.json`; the test set is not read. `--dry-run` reads no label column: it encodes the training sample and times the encoding and scoring of one validation chunk.

### 11. Explain the chosen trees with SHAP

```bash
python -m piracylens.audit.explain --dry-run
python -m piracylens.audit.explain
```

Explains a uniform random sample of validation rows (size and seed from the `explanation` section of the design file, fixed before any value was computed) with exact tree SHAP over the trees the chosen model is scored with, in log-odds units. Every encoded column gets a value, so rows are processed in batches and the values are summed per input at once; each batch is checked to add up to the model's score. Writes `data/interim/audit_models/xgboost_shap.json`: mean absolute and mean signed SHAP per input, overall and by domain history, the strongest columns of the owner group, reporter group and reporter brand inputs, and the strongest n-grams. The values describe what the model learned, not why a request was decided as it was. The test set is not read, and no label is read. `--dry-run` times two batches and writes nothing.

### 12. Evaluate once on the test set

```bash
python -m piracylens.audit.evaluate --dry-run
python -m piracylens.audit.evaluate
```

The single test run, with settings from the `final_evaluation`, `checks` and `business_metric` sections of the design file, all committed before the test set was read. It refuses to start when `data/interim/audit_models/evaluation_test.json` exists, so the test set is read once. The chosen trees are scored on test with the stored validation threshold and calibrator, unchanged: PR-AUC and Brier are paired with the domain past rate and the logistic regression, overall, by domain history and for domains that first appear on or after the test start, with domain-level bootstrap intervals; precision, recall and the business metric (the share and count of test no-action URLs in flagged rows) are reported at the stored threshold. The checks refit the chosen model's settings on variants of the stored training sample (requests filed from the stability start; without the excluded owner groups; without the reporter inputs) and compare each with the chosen model on the same validation and test rows; per-group figures cover owner groups with enough test rows, and the no-reporter comparison is repeated on requests whose owner entered the scope only through the design's source subset. The test scores are saved to `evaluation_test_scores.npz` before the report is computed. It stops before reading test unless the saved model reproduces its stored validation PR-AUC. `--dry-run` reads no label and no outcome counter, and times one test chunk.

### 13. Post-hoc analyses of the test scores

```bash
python -m piracylens.audit.posthoc --dry-run
python -m piracylens.audit.posthoc
```

Analyses declared in the `posthoc` section of the design file after the single test run and before any of their figures was computed; they do not replace the test results above. They read the test scores saved by that run and the training split, not the test split again, and change no model, threshold or input. They repeat the headline test figures without one owner group; compare the model with a score that is each owner group's training label rate, overall and without that group, with domain-level intervals; and summarise each owner group's lift (test PR-AUC divided by its test label rate, the PR-AUC of a ranking by chance) weighted by test rows. Writes `data/interim/audit_models/posthoc_test.json`. `--dry-run` checks that the saved group codes match the test split's owner groups and reads no test label.

### 14. Build the weekly request series

```bash
python -m piracylens.forecast.series
```

Reads the pre-registered forecast design in `configs/forecast_preregistration.yaml` and the scoped requests from step 6, and writes `data/interim/forecast_series.parquet`: requests per whole week (Monday start, UTC) for the in-scope total, the total without the largest owner, the total without the Russian market and the owner groups picked by the rule in the design file. A series starts in the first week from which at least 7 of 13 weeks have requests; after that, empty weeks count as zero. Requests filed after the validation period are filtered out when the table is read, so the test weeks reach neither the file nor the printout. The command makes no forecast.

### 15. Score the forecast baselines

```bash
python -m piracylens.forecast.evaluate
```

Forecasts every validation week one to four weeks ahead with the three baselines of the design file (repeat the last week, the same week last year, the mean of the last four weeks), using only the weeks known at each point, and writes `data/interim/forecast/validation_baselines.json`. The score is the mean absolute error divided by that of repeating the last week; gains come with an interval from resampled blocks of weeks. The best baseline on the in-scope total is the one later models have to beat. The test weeks are not in the series file of step 14 and cannot be scored here.

### 16. Choose and score Prophet

```bash
python -m piracylens.forecast.prophet_model
```

Runs [Prophet](https://facebook.github.io/prophet/) on the same validation weeks, refitted before every forecast on the weeks known by then. The six settings of the design file (yearly seasonality on or off, three trend flexibilities) are compared on the in-scope total, and the best one is scored on every series against the best baseline of step 15. Writes `data/interim/forecast/validation_prophet.json`. The command stops if the baselines were scored with other inputs or if another Prophet version is installed. It makes no claim about winning: that is decided once, on the test weeks.

### 17. Choose and score the LSTM

```bash
python -m piracylens.forecast.lstm_model
```

Trains one small LSTM network for all series, from scratch every 13 weeks and on the weeks known by then; between refits only the input moves on. The network predicts the change from the last known week, so an untrained one repeats the last week. The four settings of the design file (input length, units) are each trained with three seeds whose forecasts are averaged, and compared on the in-scope total. Writes `data/interim/forecast/validation_lstm.json`. Runs on the CPU in TensorFlow's repeatable mode. Like step 16 it makes no claim about winning.

### 18. Read the test weeks once

```bash
python -m piracylens.forecast.single_reading
```

Follows the rules in `configs/forecast_test_reading.yaml`, committed before this command existed. First the chosen models repeat their validation forecasts from steps 15 to 17; the command stops if any differs by more than 0.01 requests, or if the weeks up to the end of validation have changed. Only then are the test weeks counted from the scoped requests and forecast by the baselines, Prophet and the LSTM, the last two also with training from 2019. All forecasts and true counts are saved to `data/interim/forecast/test_forecasts.json` before any error is computed, and the report goes to `data/interim/forecast/test_reading.json`. One figure decides: the gain of the LSTM over the mean of the last four weeks on the in-scope total. Everything else is description. If a run breaks off after the forecasts are saved, the next one only makes the report; once the report exists, the command refuses to run.

### 19. Describe when the level shifted

```bash
python -m piracylens.forecast.change_points
```

Runs once, after step 18, by the rules in `configs/forecast_change_points.yaml`, and changes no result. Compares all ways of splitting the weeks from 2021 to the end of the test into stretches of at least 13 weeks with a level of their own, for the three totals. A shift counts only if it lowers the squared error by more than an amount set on 2,000 made-up series without any shift, of which at most 5% may show one. This is strict, so smaller shifts can be missed. Writes the first week of each shift with the mean weekly requests before and after it to `data/interim/forecast/change_points.json`, and two figures next to it: the shifts, and the trend and yearly pattern of the training weeks. It names no cause.

### 20. Build the site tables

```bash
python -m piracylens.cluster.sites
```

Reads the pre-registered design in `configs/cluster_preregistration.yaml` and the scoped tables from step 6, and writes four Parquet files and a record to `data/interim/cluster/`. Domains are merged into sites: a site is a registered name, so `www1.example.com` and `example.com` are one site, while every blog on a hosting platform is a site of its own. The rules for this come from the public suffix list shipped with the pinned `tldextract` version, and no network is used. A request that names a site several times counts once. For sites with at least 10 requests since 2021, the command also counts the requests per quarter and per owner group. It reads no removal outcome and no page address, compares no names and forms no group of sites.

### 21. Build the clustering inputs

```bash
python -m piracylens.cluster.inputs
```

Turns the site tables into one row of numbers per site, in four weighted blocks: character n-grams of the name (reduced to 200 numbers), activity per quarter, owner groups, and the ending. The weights are in the design file. The command stops if a site table differs from its record or was built under another design. It also writes the two check variants of the design: names only, and without the sites that only the Russian market reported. Sites whose name holds no known n-gram are left out and counted. Removal outcomes and page addresses are not read.

### 22. Group sites by the simple name rule

```bash
python -m piracylens.cluster.baseline
```

Writes the baseline a clustering method has to beat: sites whose names are equal once digits and the ending are gone form a family. Only the number and the sizes of the families are printed.

### 23. Cluster the sites and choose a setting

```bash
python -m piracylens.cluster.fit --dry-run
python -m piracylens.cluster.fit
```

Runs KMeans with 1,000, 10,000 and 50,000 clusters and DBSCAN with four distances, as fixed in the design file. Each result is scored over all sites: how much closer is a site to the centre of its own cluster than to the nearest other centre? Sites alone count as zero. The best score picks the setting of each method and the method that is later compared with the name baseline; the page addresses used as truth are not read. KMeans with 50,000 clusters takes by far the longest, possibly more than an hour. Every finished setting is saved, so the command can be stopped and run again.

```bash
python -m piracylens.cluster.fit --checks
```

Clusters the two side checks of the design in the same way, with the chosen method only: on the names alone, and without the sites that only the Russian market reported.

### 24. Read the truth once

```bash
python -m piracylens.cluster.reading --dry-run
python -m piracylens.cluster.reading
```

Compares the chosen method with the name baseline. The truth comes from page addresses in the published "no action" list, which no method has seen: two sites have the same origin if they share at least three distinctive addresses, and are different if they share none. This shows a shared origin or content source, not a shared operator. The command checks every earlier file before it opens the addresses, saves the truth and the counts per site before any score is computed, and refuses to run once `data/interim/cluster/reading.json` exists. The dry run only checks. The other method and the side checks are described, not claimed.

### 25. Build the lifetime table

```bash
python -m piracylens.cluster.lifetimes
```

Measures how long each site keeps being reported by any rights holder, which is not the same as how long it is online. A site counts as gone at its first 364 days without a report; a shorter silence of 182 days is computed as a check. Silences too close to the end of the data to be seen in full do not count, so sites still active at the cutoff are censored there. The command also counts the reports of each site's first 28 days, the only facts a later model may use. It prints counts only.

### 26. Lifetime curves and Cox model

```bash
python -m piracylens.cluster.survival
```

Draws how long sites keep being reported (Kaplan-Meier), for all sites and by the year of the first report, and fits a Cox model on facts from a site's first 28 days. The model is fitted on sites that arrived from 2021 to 2023 and tested on later arrivals with the concordance index, where 0.5 is chance. A hazard ratio above 1 means that a site stops being reported sooner; it describes a pattern, not a cause. Writes `survival.json` and `survival.png` to `data/interim/cluster/`.

### 27. Check the truth by hand

```bash
python -m piracylens.cluster.hand_check draw
```

Tests the address rule of step 24, not the clustering, by the rules in `configs/cluster_hand_check.yaml`. Draws 50 pairs of sites that the rule gives the same origin and 50 it calls different although KMeans or the name rule had joined them, shuffles them and writes `pairs.html`, a page for labelling, and `pairs.json`, the same pairs as data, to `data/interim/cluster/hand_check/`. Both show up to 20 page addresses per site with the site names hidden. The answers of the rule go to `answers.json`, which stays closed until both labellers, a person and an AI model, have finished; only its hash is printed. The command opens the page addresses again, stops unless they give the same truth as step 24, and scores no method.

```bash
python -m piracylens.cluster.hand_check compare --person person.json --ai-model ai_model.json
```

Reports for each half of the pairs how often the rule agrees with each labeller and the labellers with each other, with 95% intervals and the number of undecided pairs. It runs once and changes neither the rule nor the result of step 24.

## Copy detection films

Copy detection is trained on distorted copies of twelve open films by Blender. The selection rule, the films and the candidates it left out are in `configs/detection_films.yaml`, committed before any film was downloaded. The films are not part of this repository.

```bash
python -m piracylens.detect.download_films --dry-run
python -m piracylens.detect.download_films
```

Downloads each film from [Blender's video site](https://video.blender.org) to `data/raw/films/`, about 1.7 GB in total. A file is kept only if its size matches what the site reports and its picture height and duration match the list. The first download records the address, size, SHA-256 and picture properties of every file in `configs/detection_films_manifest.json`; later runs check local files against it and download only what is missing. `--dry-run` asks the site for the file sizes and downloads nothing.

```bash
python -m piracylens.detect.extract_frames --dry-run
python -m piracylens.detect.extract_frames
```

Checks every film against the manifest, then writes the undistorted frames of the study to `data/interim/detection_frames/`: the catalogue (one frame per whole second) and the 10-second clips, whose frames are taken at instants shifted against the catalogue. Logos, titles and credits listed in `configs/detection_cuts.yaml` are left out, and so are flat frames. The sampling rules are in `configs/detection_preregistration.yaml`, committed before any frame was extracted. `index.json` in the same folder lists every frame and clip. The folder appears only when all films are done; an existing one is never overwritten. `--dry-run` prints the planned counts and reads no film.

```bash
python -m piracylens.detect.perceptual_hash --dry-run
python -m piracylens.detect.perceptual_hash
```

Evaluates the simplest baseline, a 64-bit perceptual hash, on the validation clips. Every clip is distorted once per training type, with a strength drawn from the ranges in the design file, and scored against the catalogue with its own film (a copy) and without it (not a copy). Writes `data/interim/detection/phash_validation.json`: average precision, ROC-AUC, precision at 1 and the share of copies found at the 5% false alarm threshold, per type, per film and on average, with intervals from resampled one-minute blocks, plus the same figures for undistorted clips as a reference; `phash_validation.npz` holds the clip scores. No test clip is read. `--dry-run` times one clip and prints no score.

```bash
python -m piracylens.detect.frozen_cnn --dry-run
python -m piracylens.detect.frozen_cnn
```

Evaluates both backbones of the design file, EfficientNetB0 and ResNet50, with their ImageNet weights and no training, on the same distorted clips and with the same scoring as the perceptual hash. Whole frames are shrunk to 224×224 pixels, the averaged last features are compared by cosine similarity, and every figure is given with and without a PCA to 256 numbers that is fitted on catalogue frames of the training films only. Keras downloads the weights on first use (about 110 MB); the command stops if a weight file does not have the hash of the design file or if TensorFlow or Keras has another version. It needs the stored scores of the perceptual hash and also reports the gain in mean average precision over it, with an interval from the same resampled blocks. Writes `frozen_<backbone>_<with or without PCA>_validation.json` and `.npz` to `data/interim/detection/`, and `frozen_cnn_validation.json` with the backbone that is the frozen network in later comparisons. No test clip is read. `--dry-run` checks the weights, estimates the run time and prints no score.

The two commands above also report an extra check, added to the design file after the first validation results: how often the most similar catalogue frame of the clip's own film lies within 2 seconds of the instant the clip frame was taken. It tells finding the copied scene apart from recognising the style of a film, and changes no threshold, main metric or comparison rule.

```bash
python -m piracylens.detect.pack_frames --dry-run
python -m piracylens.detect.pack_frames training_frames.tar
```

Packs the frames that training reads into one uncompressed tar, for training on a machine with a GPU: `index.json` and the catalogue and clip frames of the training films, exactly as the index lists them. No frame of a validation or test film goes in, so a network trained elsewhere cannot see them. The tar also holds `training_pack.sha256`, one SHA-256 line per file, so the frames can be checked after unpacking with `sha256sum -c training_pack.sha256`. The same frames always give the same tar and hash. The command checks the index against the design file and the film manifest, reads the tar back file by file, never overwrites a pack, and writes nothing if a listed frame is missing. `--dry-run` counts the files and their size.

```bash
python -m piracylens.detect.train --dry-run
python -m piracylens.detect.train --backbone ResNet50 --blocks 1
```

Trains the last one or two blocks of a backbone with a triplet loss, on distorted clip frames of the training films only, by the rules of `models.training` in the design file. All candidates see the same distorted pictures in the same order. The command prints the loss and never scores a clip; it saves the network of the last round with a record of the run to `data/interim/detection_models/`, never overwrites a trained network, and saves nothing if the loss is not finite or the vectors collapse. A GPU is needed to finish in reasonable time. `--dry-run` times all four candidates, `--repeat 1` and `--repeat 2` train the chosen one again with other distortions and another order. Where the package cannot be installed, for example on Google Colab, it runs from source with `PYTHONPATH=src`; it stops if TensorFlow or Keras has another version than the design file.

```bash
PYTHONPATH=src python -m piracylens.detect.colab_train \
    --pack /content/drive/MyDrive/piracylens/piracylens_training_frames.tar \
    --pack-sha256 <hash printed by pack_frames> \
    --save /content/drive/MyDrive/piracylens/models \
    --run ResNet50 1 1 --run ResNet50 1 2
```

Runs the training on a rented GPU such as Google Colab, from the repo checked out at the commit to be used, with the drive mounted. It copies the pack from the drive, checks its hash, unpacks it and checks every frame against the pack's own list; then it trains each `--run` (backbone, unfrozen blocks, repeat) with the training command in a process of its own and copies the network and its record back to the drive, checking the copy. A run already on the drive is checked and skipped, so an interrupted run is simply started again; a failed training stops before the next run and copies nothing of it. Runs outside the design file are refused before anything is unpacked. The trained networks are evaluated on the local machine only, in the locked environment.

The GPU machine needs the TensorFlow and Keras versions of the design file; the training stops if they differ. Google Colab changes its own versions over time. On 2026-12-22 it had TensorFlow 2.22.0, and these lines, run in the same shell before the command above, installed the right versions with their CUDA libraries:

```bash
pip install "tensorflow[and-cuda]==2.21.0" "keras==3.15.1"
export LD_LIBRARY_PATH="$(python -c "import glob, os, site; print(':'.join(sorted(d for p in site.getsitepackages() for d in glob.glob(os.path.join(p, 'nvidia', '*', 'lib')))))"):${LD_LIBRARY_PATH:-}"
```

Every new Colab runtime needs them again. Before a long run, check that the training prints the name of the GPU (for example `on Tesla T4`) and not the CPU.

```bash
python -m piracylens.detect.fine_tuned --dry-run
python -m piracylens.detect.fine_tuned
python -m piracylens.detect.fine_tuned --repeats
```

Scores the four trained candidates on the validation clips with exactly the scoring of the frozen networks, with and without a PCA fitted on each network's own vectors of the training films' catalogue frames. Before a network is used, its file must have the hash in its training record, the record must name the current design file, and TensorFlow and Keras must be the design's versions. Every candidate is scored and saved first; then one is chosen by the rule of the design file, without PCA: the simplest candidate that is not clearly worse than the best, where clearly worse means that the whole interval of the best one's gain over it lies above zero. Each candidate's gain over the perceptual hash, over the frozen network and over the frozen version of its own backbone is reported beside it, with the moment check, and changes nothing; whether fine-tuning beats the frozen network is decided on the test set only. Writes `fine_tuned_<network>_<with or without PCA>_validation.json` and `.npz` and the choice in `fine_tuned_validation.json` to `data/interim/detection/`. It needs the stored scores of the perceptual hash and the frozen networks, and reads no test clip. `--repeats` scores the chosen network's two repeats to show the spread; they change neither the choice nor which version is tested. `--dry-run` checks every network and estimates the run time.

```bash
python -m piracylens.detect.single_reading --dry-run
python -m piracylens.detect.single_reading
```

Reads the test films, once. The rules are in `configs/detection_test_reading.yaml`, committed before this command was written: the perceptual hash, the frozen network and the chosen fine-tuned network are read, each with the threshold stored with its validation result, and one figure decides whether fine-tuning beats the frozen network. The command first scores the validation clips again with every model and stops, with no test clip opened, unless the stored scores come out. The scores of all models on the test clips are then saved together to `data/interim/detection/test_reading_scores.npz` before any figure is computed. From then on no clip is scored again; if the report fails, running the command again makes it from the saved scores. Writes `data/interim/detection/test_reading.json`: the verdict, and beside it the figures of every model per group of distortion types, per type and per film, with the live-action film on its own, the gains and the moment check. Once that file exists, the command refuses to run. `--dry-run` checks the inputs, estimates the time of the networks and opens no test clip.

```bash
python -m piracylens.detect.grad_cam
```

Shows which parts of a picture the frozen and the fine-tuned network used, as heat maps (Grad-CAM) of 20 test clips drawn by the seed of the design, two for each distortion type. The rules are in `configs/detection_grad_cam.yaml`, committed before any map was made. Each map explains the similarity of the clip's middle frame to the catalogue frame the network ranks first, right or wrong, and its 49 cells add up to that similarity; the command stops if they do not. It runs only after the test films were read, computes no metric and changes no result. Writes two sheets of pictures and `grad_cam.json` to `data/interim/detection/grad_cam/`. The sheets are for local use: they include the live-action film, whose actors keep their portrait rights.

```bash
python -m piracylens.detect.outside_videos --dry-run
python -m piracylens.detect.outside_videos --license-accepted
```

Downloads the videos of the outside test, which asks whether the results carry over to videos from real cameras: part of the test queries of Meta's Video Similarity Challenge (VSC2022) and the reference videos they were copied from. The design file fixed the choice before any network was run: every query with exactly one copied part of at least 11 seconds. The dataset has its own [license agreement](https://www.drivendata.org/competitions/219/competition-meta-vsc-desc-open/page/770/); read it before you download, and pass `--license-accepted` only if you accept it. The address list `vsc_url_list.txt` and the test ground truth from the [dataset page](https://github.com/facebookresearch/vsc2022/blob/main/docs/dataset.md) must already be in `data/raw/vsc22/`. A video that cannot be fetched or read in three attempts is left out with its clip and reported. The command can be stopped and run again; it continues where it stopped. The videos are for local use only: no video, picture or uploader name from the dataset enters this repository.

```bash
python -m piracylens.detect.outside_frames --dry-run
python -m piracylens.detect.outside_frames
```

Extracts the frames of the outside test into `data/interim/outside_frames/`: for every query ten frames, one second apart, from a random place inside its copied part, and for every reference the frame at each whole second. Flat frames are dropped, and a video that ends early gives the frames that can be read. A clip with fewer than five frames, or whose reference has none, is left out and reported. The details are in `configs/detection_outside_reading.yaml`, committed before any of these pictures was opened. No model is loaded, and the command refuses to run again once the frames exist, so the clips are settled before anything is scored.

```bash
python -m piracylens.detect.outside_reading --dry-run
python -m piracylens.detect.outside_reading
```

Scores the outside test, once, with the perceptual hash, the frozen network and the fine-tuned network, each at the threshold stored with its validation result. As with the test films, the stored validation scores must come out again first, all scores are saved before any figure is computed, and the command refuses to run once `data/interim/detection/outside_reading.json` exists. The main result searches each clip among about as many reference frames as the study's own catalogue has; a second one searches all references. One question is decided: whether the fine-tuned network finds clearly fewer copies, or raises clearly more false alarms, than on the test films. Everything else is description. The dataset does not say which edit a copy has, so there is one average precision, which cannot be compared with the mean over distortion types on the test films.

Credits (Creative Commons Attribution; no version is given where only the video site's label states the license):

| Film | License | Credit |
| --- | --- | --- |
| Elephants Dream (2006) | [CC BY 2.5](https://orange.blender.org/press/) | (c) copyright 2006, Blender Foundation / Netherlands Media Art Institute / www.elephantsdream.org |
| Big Buck Bunny (2008) | [CC BY 3.0](https://peach.blender.org/about) | (c) copyright 2008, Blender Foundation / www.bigbuckbunny.org |
| Sintel (2010) | [CC BY 3.0](https://durian.blender.org/sharing/) | © copyright Blender Foundation \| durian.blender.org |
| Tears of Steel (2012) | [CC BY 3.0](https://mango.blender.org/sharing/) | (CC) Blender Foundation \| mango.blender.org |
| Cosmos Laundromat: First Cycle (2015) | [CC BY](https://video.blender.org/videos/watch/f507dfdc-e73e-45a4-9778-d758cbe1ce96) | (CC) Blender Foundation \| studio.blender.org |
| Glass Half (2015) | [CC BY 3.0](https://studio.blender.org/films/glass-half/pages/licensing) | (CC) Blender Foundation \| studio.blender.org |
| Caminandes: Llamigos (2016) | [CC BY](https://video.blender.org/videos/watch/23f3ef79-15dc-44c5-aa45-cf92e78a4509) | (CC) Blender Foundation \| studio.blender.org |
| The Daily Dweebs (2017) | [CC BY](https://video.blender.org/videos/watch/7b2eff2a-35f2-4403-9d88-d0dd6e4b5ba1) | (CC) Blender Foundation \| studio.blender.org |
| Spring (2019) | [CC BY 4.0](https://studio.blender.org/films/spring/pages/about/) | © Blender Foundation \| cloud.blender.org/spring |
| Coffee Run (2020) | [CC BY 4.0](https://studio.blender.org/films/coffee-run/pages/licensing) | (CC) Blender Foundation \| studio.blender.org |
| Sprite Fright (2021) | [CC BY 1.0](https://studio.blender.org/projects/sprite-fright/pages/about/) | (CC) Blender Foundation \| studio.blender.org |
| Wing It! (2023) | [CC BY 4.0](https://studio.blender.org/projects/wing-it/pages/licensing/) | (CC) Blender Foundation \| studio.blender.org |

Distorted versions of these films are made by this project and are not endorsed by Blender. Logos and trademarks are not covered by the licenses, and soundtracks are not used.

## Development

```bash
pytest -q
ruff check .
ruff format --check .
```

CI runs the same checks on every push to `main` and on pull requests. The tests do not need the dataset.

## Project layout

```
configs/            alias groups and pre-registered parameters (YAML)
docs/               data card and public summary of the scope review
src/piracylens/     package source
  data/             conversion, owner normalization, alias loading
  audit/            audit feature table, baselines, models and pre-registered design loader
  cluster/          site families: pre-registered design, site tables, inputs, name baseline, KMeans, DBSCAN, the truth reading, its hand check and the lifetimes
  detect/           copy detection: source films, design, frame extraction, distortions and evaluation
  forecast/         weekly request forecast: pre-registered design, series, baselines, scoring, Prophet, LSTM, test reading and change points
tests/              unit tests
data/               local data, git-ignored (raw/, interim/, processed/)
```

## License

The code and documentation in this repository are released under the [MIT License](LICENSE). The license does not cover the data: the Google Transparency Report export and the video datasets are not part of the repository and stay under their own terms (see `docs/data_card.md` for the takedown data).
