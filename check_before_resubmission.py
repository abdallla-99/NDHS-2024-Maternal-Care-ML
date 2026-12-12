"""
Pre-resubmission checks on the 2024 NDHS Children's Recode (NGKR8BFL.dta).

Run once with the authorized data file in the same folder:
    python check_before_resubmission.py

It answers three questions:
  1. Do the codes 8 or 9 occur in v731 (employment) among analysed records?
  2. Do the code 9 occur in v157-v159 (media exposure) among analysed records?
  3. Are the excluded most recent births the ones born 36 months or more before
     the interview (outside the DHS-8 Section 4 window of 0-35 months)?

If check 1 or 2 finds any such codes, rerun model_comparison.py and
feature_importance_shap.py (which now treat them as missing) and update every
affected number, table and figure. If both find none, the results are unchanged.
"""
import numpy as np
import pandas as pd

DTA_PATH = "NGKR8BFL.dta"
raw = pd.read_stata(DTA_PATH, convert_categoricals=False)
recent = raw["bidx"].eq(1)

# Same outcome definitions as model_comparison.py
anc = pd.Series(np.nan, index=raw.index)
anc[recent & raw["m14"].eq(0)] = 1
anc[recent & raw["m14"].between(1, 97)] = 0
nonfacility = [11, 12, 33, 34]
facility = [21, 22, 23, 24, 25, 26, 27, 31, 32, 35, 36, 37, 38, 41, 42, 46]
fac = pd.Series(np.nan, index=raw.index)
fac[recent & raw["m15"].isin(nonfacility)] = 1
fac[recent & raw["m15"].isin(facility)] = 0
pnc = pd.Series(np.nan, index=raw.index)
pnc_yes = recent & (raw["m62"].eq(1) | raw["m66"].eq(1))
pnc_no = recent & raw["m66"].eq(0) & (raw["m62"].isna() | raw["m62"].eq(0))
pnc[pnc_yes] = 0
pnc[pnc_no & ~pnc_yes] = 1
outcomes = {"ANC": anc, "Facility delivery": fac, "Maternal PNC": pnc}
analysed = anc.notna() | fac.notna() | pnc.notna()

print("=" * 70)
print("CHECK 1: v731 (employment) among analysed most recent births")
print(raw.loc[analysed, "v731"].value_counts(dropna=False).sort_index().to_string())
emp_bad = int(raw.loc[analysed, "v731"].isin([8, 9]).sum())
print(f"-> records with v731 = 8 or 9: {emp_bad}")

print("=" * 70)
print("CHECK 2: v157-v159 (media) among analysed most recent births")
media_bad = 0
for v in ["v157", "v158", "v159"]:
    print(f"{v}:", raw.loc[analysed, v].value_counts(dropna=False).sort_index().to_dict())
media_bad = int((raw.loc[analysed, ["v157", "v158", "v159"]] == 9).any(axis=1).sum())
print(f"-> records with code 9 in any media variable: {media_bad}")

print("=" * 70)
print("CHECK 3: exclusions by child's age at interview (most recent births)")
if "b19" in raw.columns:
    age_m = raw["b19"]
    source = "b19"
else:
    age_m = raw["v008"] - raw["b3"]
    source = "v008 - b3"
age_grp = pd.cut(age_m, [-1, 35, 59, np.inf], labels=["0-35 months", "36-59 months", "60+ months"])
print(f"(child age from {source})")
for name, y in outcomes.items():
    tab = pd.crosstab(age_grp[recent], y[recent].notna().map({True: "retained", False: "excluded"}))
    print(f"\n{name}:\n{tab.to_string()}")
    kept_old = int((y.notna() & age_m.gt(35)).sum())
    excl_young = int((recent & y.isna() & age_m.le(35)).sum())
    print(f"  retained births aged 36+ months: {kept_old}")
    print(f"  excluded births aged 0-35 months: {excl_young}")

print("=" * 70)
print("SUMMARY")
if emp_bad == 0 and media_bad == 0:
    print("No missing codes were miscoded. Model results do not need to be rerun.")
else:
    print("Missing codes were present. Rerun model_comparison.py and "
          "feature_importance_shap.py and update all affected results.")
print("For check 3, the manuscript text assumes nearly all exclusions are births "
      "aged 36+ months. If 'excluded births aged 0-35 months' is large, report "
      "that number separately in the Methods and S1 Fig.")
