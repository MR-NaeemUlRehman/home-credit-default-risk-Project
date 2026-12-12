# Viva presentation outline (≈ 10 minutes)

Use `streamlit run dashboard/app.py` with **Also load project notebooks** ticked as the live demo surface;
figures referenced below are in `reports/figures/`.

| # | Slide | Show | Presenter |
|---|---|---|---|
| 1 | Problem & data | brief, shape verification table (`p1_shape_verification`) | Naeem Ul Rehman (23F-0690) |
| 2 | Data challenges found | `p1_days_employed_anomaly.png`, integrity checks, XNA codes | Naeem Ul Rehman (23F-0690) |
| 3 | Missingness taxonomy | `p1_missing_pattern.png`, taxonomy table, imputation comparison | Naeem Ul Rehman (23F-0690) |
| 4 | Leak-free split & pipeline | split table, ColumnTransformer diagram (notebook 03) | Naeem Ul Rehman (23F-0690) |
| 5 | Why accuracy fails | `p2_target_imbalance.png` + the π·TPR + (1−π)·TNR derivation | Ubaid Ullah (23F-0704) |
| 6 | Risk drivers | `p2_kde_continuous.png`, `p2_age_ext_deciles.png`, chi² table | Ubaid Ullah (23F-0704) |
| 7 | Feature engineering & imbalance | `p3_engineered_feature_deciles.png`, `p3_imbalance_strategies.png` | Naeem Ul Rehman (23F-0690) |
| 8 | Why OLS fails | `p4_ols_diagnostics.png`, outlier-sensitivity table | Ubaid Ullah (23F-0704) |
| 9 | Regularisation | `p4_l2_coefficient_paths.png`, `p4_l1_sparsity.png` | Ubaid Ullah (23F-0704) |
| 10 | Leaderboard | dashboard → Project overview → leaderboard | Both (Naeem & Ubaid) |
| 11 | ROC/PR, calibration, thresholds | `p5_roc_pr_combined.png`, `p5_threshold_analysis.png` | Both (Naeem & Ubaid) |
| 12 | Explainability & errors | `p5_odds_ratios.png`, `p5_segment_errors.png` | Both (Naeem & Ubaid) |
| 13 | Limitations / next steps | bureau data, recalibration, fairness review | Both (Naeem & Ubaid) |
