# NDHS 2024 Maternal Care Machine Learning

This repository contains the Python scripts, Jupyter notebook, and aggregate supporting results for the study of dropout from antenatal care, facility delivery, and maternal postnatal care in Nigeria using the 2024 Nigeria Demographic and Health Survey (NDHS).

## Repository contents

The following files are available in the root directory:

- `model_comparison.py`: Final comparison of eight machine-learning algorithms across five PSU-grouped holdout splits (Table 2, Fig 5, `model_comparison_summary.csv`).
- `feature_importance_shap.py`: Final weighted permutation importance and SHAP analysis for the selected models (Fig 7, `shap_importance_summary.csv`, `weighted_permutation_importance.csv`).
- `maternal_pnc_reconstruction.py`: Construction and audit of the maternal postnatal-care outcome (M62/M66). It is a helper that is run inside the notebook session.
- `check_before_resubmission.py`: Frequency checks of the employment (v731) and media-exposure (v157-v159) codes and of the excluded records by child's age.
- `main_analysis.ipynb`: Development notebook. It records the full history of the analysis, including earlier specifications (for example SMOTE, mother-grouped splits, and earlier model selections) that were superseded. The final analysis is in the last cells of the notebook and in the scripts above; where they differ from earlier cells, the scripts are authoritative.
- `model_comparison_summary.csv`, `shap_importance_summary.csv`, `weighted_permutation_importance.csv`: Aggregate, non-disclosive results.
- `requirements.txt`: Python package dependencies, with the versions reported in the manuscript.
- `.gitignore`: Files excluded from version control.

## Study outcomes

The analysis examines three outcomes:

1. Antenatal care (ANC) dropout.
2. Facility-delivery dropout.
3. Maternal postnatal-care (PNC) dropout.

The maternal PNC outcome is based on maternal postnatal-check indicators M62 and M66. The child postnatal-check indicator M70 is not used to define maternal PNC.

## Machine-learning models

Eight algorithms are compared:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Gradient Boosting
5. XGBoost
6. LightGBM
7. AdaBoost
8. Naive Bayes

Model evaluation uses repeated primary-sampling-unit (PSU)-grouped holdout partitions and DHS-weighted performance metrics.

## Data access

The study uses the 2024 Nigeria Demographic and Health Survey (NDHS) Children’s Recode.

Individual-level DHS microdata are not included in this repository. Researchers must request access directly from The DHS Program and comply with its registration and data-use requirements:

https://dhsprogram.com/

## Running the analysis

1. Obtain authorized access to the 2024 NDHS Children's Recode (`NGKR8BFL.dta`) from The DHS Program.
2. Install the dependencies: `pip install -r requirements.txt`.
3. Place `NGKR8BFL.dta` in the repository folder.
4. Run `python model_comparison.py`, then `python feature_importance_shap.py`.

The notebook was developed in Google Colab and uses Colab paths (`/content/...`); adjust these before running it elsewhere.

## Code availability

The author-generated analysis code is publicly available through this GitHub repository. The archived release is available on Zenodo.

## License

The code in this repository is licensed under the Apache License 2.0. Third-party materials and restricted DHS microdata are not covered by this license.

## Citation and DOI

Please cite the archived software release when using this code.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24247127.svg)](https://doi.org/10.5281/zenodo.24247127)

https://doi.org/10.5281/zenodo.24247127
