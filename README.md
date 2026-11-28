Domain: Recruitment

# Apna Recruitment Decision Intelligence

Reproducible, offline analysis of synthetic recruitment records. No real Apna records are used.

## How to run
From a clean clone, using Python 3.10+:

```bash
python -m pip install -r requirements.txt
python generate_data.py
python part1.py
python part2.py
python part3.py
python part4.py
```

All scripts run from the repository root. Results are written under `outputs/`.

## Part 1 findings
The analysis estimates the average offer-decision time, tests the 8-day planning claim, calculates a future sample size, and compares closed-form regression with gradient descent. The raw and log-log residual spread ratios are included to assess heteroscedasticity. The multiple regression coefficients and adjusted R-squared values are in `outputs/part1_results.txt`.

## Part 2 findings
A stratified 70/30 split is used; standardisation and model fitting use training rows only. Logistic regression is implemented with batch gradient descent, and KNN is implemented with stable distance sorting and five-fold CV. Threshold costs use INR 50 per false alarm and INR 400 per missed decline. Detailed metrics and threshold sweep are in the corresponding output files.

## Part 3 findings
K-means uses pinned starting rows and deterministic assignments. The supplied six-cohort dissimilarity table is clustered with single, complete and average linkage. PCA is calculated from the standardised five-feature matrix using an eigen-decomposition.

## Part 4 findings
The repository includes split-criterion calculations, an AdaBoost worked calculation, out-of-bag share and parameter counts for the specified architectures. This section is a quantitative sizing exercise; no neural network is trained.

## Model-choice memo
To the Head of Talent-Acquisition Operations: use the logistic-regression baseline as a transparent initial benchmark, with the threshold selected on training data by the stated INR cost rule. The test-set cost and comparison with the 0.5 threshold and flag-nobody policy are reported in `outputs/part2_results.txt`. The evidence is limited by synthetic data and a single fixed split; performance should be validated on representative, consented operational data before deployment. Model B (resume-text sequence model) is the more directly relevant future investment for sorting resume text, but it should follow validation of the structured-data pipeline.

## Limitations
The records are synthetic and do not establish real-world hiring behaviour. Results depend on the fixed data-generation assumptions, one train/test split, and the small positive test set. Model outputs are decision support, not an automated hiring decision.
