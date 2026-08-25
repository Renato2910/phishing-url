from pathlib import Path

# Caminho raiz do projeto
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Pastas principais
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ROBUST_DATA_DIR = DATA_DIR / "robust"

REPORTS_DIR = PROJECT_ROOT / "reports"
DATA_REPORTS_DIR = REPORTS_DIR / "data"
MODELS_DIR = PROJECT_ROOT / "models"

# Datasets brutos
PHRESHPHISH_RAW_DIR = RAW_DATA_DIR / "phreshphish"
LEGITPHISH_RAW_DIR = RAW_DATA_DIR / "legitphish"
PHISHTANK_RAW_DIR = RAW_DATA_DIR / "phishtank"
OPENPHISH_RAW_DIR = RAW_DATA_DIR / "openphish"
PHISHTANK_SNAPSHOTS_RAW_DIR = PHISHTANK_RAW_DIR / "snapshots"

# Arquivos processados
PHRESHPHISH_CLEAN_PATH = PROCESSED_DATA_DIR / "phreshphish_clean.csv"
LEGITPHISH_CLEAN_PATH = PROCESSED_DATA_DIR / "legitphish_clean.csv"
PHISHTANK_CLEAN_PATH = PROCESSED_DATA_DIR / "phishtank_clean.csv"

MASTER_DATASET_PATH = PROCESSED_DATA_DIR / "master_dataset.csv"

# Splits experimentais
SPLITS_DATA_DIR = PROCESSED_DATA_DIR / "splits"
TRAIN_DATA_PATH = SPLITS_DATA_DIR / "train.csv"
VALIDATION_DATA_PATH = SPLITS_DATA_DIR / "validation.csv"
TEST_DATA_PATH = SPLITS_DATA_DIR / "test.csv"
EXTERNAL_DATA_PATH = SPLITS_DATA_DIR / "external_legitphish.csv"
TEMPORAL_DATA_PATH = SPLITS_DATA_DIR / "temporal_phishtank.csv"

# Snapshot temporal PhishTank aprovado para avaliacao futura
TEMPORAL_PROCESSED_DATA_DIR = PROCESSED_DATA_DIR / "temporal"
PHISHTANK_TEMPORAL_SNAPSHOT_PATH = (
    TEMPORAL_PROCESSED_DATA_DIR / "phishtank_temporal_snapshot.csv"
)
PHISHTANK_TEMPORAL_FINAL_PATH = (
    TEMPORAL_PROCESSED_DATA_DIR / "phishtank_temporal_final.csv"
)
PHISHTANK_TEMPORAL_RECENT_365D_PATH = (
    TEMPORAL_PROCESSED_DATA_DIR / "phishtank_temporal_recent_365d.csv"
)
TEMPORAL_SNAPSHOT_MANIFEST_PATH = (
    DATA_REPORTS_DIR / "temporal_snapshot_manifest.json"
)
TEMPORAL_RECENT_365D_MANIFEST_PATH = (
    DATA_REPORTS_DIR / "temporal_recent_365d_manifest.json"
)
TEMPORAL_RECENT_365D_MONTHLY_DISTRIBUTION_PATH = (
    DATA_REPORTS_DIR / "temporal_recent_365d_monthly_distribution.csv"
)
PHISHTANK_TEMPORAL_SOURCE_URL = "https://data.phishtank.com/data/online-valid.csv"

# Representacoes e avaliacao temporal PhishTank 365d
TEMPORAL_FEATURES_DATA_DIR = TEMPORAL_PROCESSED_DATA_DIR / "features"
PHISHTANK_TEMPORAL_RECENT_LEXICAL_FEATURES_PATH = (
    TEMPORAL_FEATURES_DATA_DIR / "phishtank_temporal_recent_365d_lexical.csv"
)
PHISHTANK_TEMPORAL_RECENT_TFIDF_FEATURES_PATH = (
    TEMPORAL_FEATURES_DATA_DIR / "phishtank_temporal_recent_365d_tfidf.npz"
)
TEMPORAL_FEATURES_MANIFEST_PATH = DATA_REPORTS_DIR / "temporal_features_manifest.json"

# Features lexicais
FEATURES_DATA_DIR = PROCESSED_DATA_DIR / "features"
LEXICAL_FEATURES_DATA_DIR = FEATURES_DATA_DIR / "lexical"
TRAIN_LEXICAL_FEATURES_PATH = LEXICAL_FEATURES_DATA_DIR / "train_lexical.csv"
VALIDATION_LEXICAL_FEATURES_PATH = LEXICAL_FEATURES_DATA_DIR / "validation_lexical.csv"
TEST_LEXICAL_FEATURES_PATH = LEXICAL_FEATURES_DATA_DIR / "test_lexical.csv"
EXTERNAL_LEXICAL_FEATURES_PATH = LEXICAL_FEATURES_DATA_DIR / "external_legitphish_lexical.csv"
TEMPORAL_LEXICAL_FEATURES_PATH = LEXICAL_FEATURES_DATA_DIR / "temporal_phishtank_lexical.csv"

# TF-IDF com n-grams de caracteres
TFIDF_FEATURES_DATA_DIR = FEATURES_DATA_DIR / "tfidf"
TRAIN_TFIDF_FEATURES_PATH = TFIDF_FEATURES_DATA_DIR / "train_tfidf.npz"
VALIDATION_TFIDF_FEATURES_PATH = TFIDF_FEATURES_DATA_DIR / "validation_tfidf.npz"
TEST_TFIDF_FEATURES_PATH = TFIDF_FEATURES_DATA_DIR / "test_tfidf.npz"
EXTERNAL_TFIDF_FEATURES_PATH = TFIDF_FEATURES_DATA_DIR / "external_legitphish_tfidf.npz"
TEMPORAL_TFIDF_FEATURES_PATH = TFIDF_FEATURES_DATA_DIR / "temporal_phishtank_tfidf.npz"

# Artefatos de vetorizacao
VECTORIZERS_DIR = MODELS_DIR / "vectorizers"
TFIDF_VECTORIZER_PATH = VECTORIZERS_DIR / "tfidf_char_3_5.joblib"

# Modelos baseline
BASELINE_MODELS_DIR = MODELS_DIR / "baselines"
LOGREG_LEXICAL_MODEL_PATH = BASELINE_MODELS_DIR / "logreg_lexical_baseline.joblib"
LOGREG_TFIDF_MODEL_PATH = BASELINE_MODELS_DIR / "logreg_tfidf_baseline.joblib"
LINEAR_SVM_LEXICAL_MODEL_PATH = (
    BASELINE_MODELS_DIR / "linear_svm_lexical_baseline.joblib"
)
LINEAR_SVM_TFIDF_MODEL_PATH = BASELINE_MODELS_DIR / "linear_svm_tfidf_baseline.joblib"
RANDOM_FOREST_LEXICAL_MODEL_PATH = (
    BASELINE_MODELS_DIR / "random_forest_lexical_baseline.joblib"
)
XGBOOST_LEXICAL_MODEL_PATH = BASELINE_MODELS_DIR / "xgboost_lexical_baseline.joblib"

# Resultados experimentais
METRICS_REPORTS_DIR = REPORTS_DIR / "metrics"
EXPERIMENT_METRICS_DIR = METRICS_REPORTS_DIR / "experiments"
MODEL_RESULTS_PATH = METRICS_REPORTS_DIR / "model_results.csv"
PREDICTIONS_REPORTS_DIR = REPORTS_DIR / "predictions"

# Avaliacao temporal PhishTank recente 365d
TEMPORAL_METRICS_DIR = METRICS_REPORTS_DIR / "temporal"
TEMPORAL_EXPERIMENTS_DIR = TEMPORAL_METRICS_DIR / "experiments"
TEMPORAL_RESULTS_PATH = TEMPORAL_METRICS_DIR / "temporal_results.csv"
TEMPORAL_MONTHLY_RESULTS_PATH = TEMPORAL_METRICS_DIR / "temporal_monthly_results.csv"
TEMPORAL_AGE_BUCKET_RESULTS_PATH = (
    TEMPORAL_METRICS_DIR / "temporal_age_bucket_results.csv"
)
TEMPORAL_INTERNAL_TEST_COMPARISON_PATH = (
    TEMPORAL_METRICS_DIR / "internal_test_vs_temporal.csv"
)
TEMPORAL_EXTERNAL_COMPARISON_PATH = (
    TEMPORAL_METRICS_DIR / "external_vs_temporal_recall.csv"
)
TEMPORAL_GENERALIZATION_RECALL_SUMMARY_PATH = (
    TEMPORAL_METRICS_DIR / "generalization_recall_summary.csv"
)
TEMPORAL_PREDICTIONS_DIR = PREDICTIONS_REPORTS_DIR / "temporal"

LOGREG_LEXICAL_VALIDATION_PREDICTIONS_PATH = (
    PREDICTIONS_REPORTS_DIR / "logreg_lexical_baseline_validation.csv"
)
LOGREG_TFIDF_VALIDATION_PREDICTIONS_PATH = (
    PREDICTIONS_REPORTS_DIR / "logreg_tfidf_baseline_validation.csv"
)
LINEAR_SVM_LEXICAL_VALIDATION_PREDICTIONS_PATH = (
    PREDICTIONS_REPORTS_DIR / "linear_svm_lexical_baseline_validation.csv"
)
LINEAR_SVM_TFIDF_VALIDATION_PREDICTIONS_PATH = (
    PREDICTIONS_REPORTS_DIR / "linear_svm_tfidf_baseline_validation.csv"
)
RANDOM_FOREST_LEXICAL_VALIDATION_PREDICTIONS_PATH = (
    PREDICTIONS_REPORTS_DIR / "random_forest_lexical_baseline_validation.csv"
)
XGBOOST_LEXICAL_VALIDATION_PREDICTIONS_PATH = (
    PREDICTIONS_REPORTS_DIR / "xgboost_lexical_baseline_validation.csv"
)
FEATURE_IMPORTANCE_REPORTS_DIR = METRICS_REPORTS_DIR / "feature_importance"
RANDOM_FOREST_LEXICAL_FEATURE_IMPORTANCE_PATH = (
    FEATURE_IMPORTANCE_REPORTS_DIR / "random_forest_lexical_baseline.csv"
)
XGBOOST_LEXICAL_FEATURE_IMPORTANCE_PATH = (
    FEATURE_IMPORTANCE_REPORTS_DIR / "xgboost_lexical_baseline.csv"
)
XGBOOST_LEXICAL_BOOSTER_GAIN_IMPORTANCE_PATH = (
    FEATURE_IMPORTANCE_REPORTS_DIR / "xgboost_lexical_baseline_booster_gain.csv"
)

# Selecao de thresholds orientada a recall
THRESHOLD_METRICS_DIR = METRICS_REPORTS_DIR / "thresholds"
THRESHOLD_CURVES_DIR = THRESHOLD_METRICS_DIR / "curves"
THRESHOLD_EXPERIMENTS_DIR = THRESHOLD_METRICS_DIR / "experiments"
THRESHOLD_SELECTION_PATH = THRESHOLD_METRICS_DIR / "threshold_selection.csv"
THRESHOLD_TUNED_PREDICTIONS_DIR = PREDICTIONS_REPORTS_DIR / "threshold_tuned"
FROZEN_THRESHOLDS_PATH = THRESHOLD_METRICS_DIR / "frozen_thresholds.json"

# Avaliacao oficial no teste
TEST_METRICS_DIR = METRICS_REPORTS_DIR / "test"
TEST_EXPERIMENTS_DIR = TEST_METRICS_DIR / "experiments"
OFFICIAL_TEST_RESULTS_PATH = TEST_METRICS_DIR / "official_test_results.csv"
VALIDATION_VS_TEST_PATH = TEST_METRICS_DIR / "validation_vs_test.csv"
TEST_PREDICTIONS_DIR = PREDICTIONS_REPORTS_DIR / "test"

# Validacao externa LegitPhish
EXTERNAL_METRICS_DIR = METRICS_REPORTS_DIR / "external"
EXTERNAL_EXPERIMENTS_DIR = EXTERNAL_METRICS_DIR / "experiments"
EXTERNAL_VALIDATION_RESULTS_PATH = (
    EXTERNAL_METRICS_DIR / "external_validation_results.csv"
)
INTERNAL_TEST_VS_EXTERNAL_PATH = (
    EXTERNAL_METRICS_DIR / "internal_test_vs_external.csv"
)
GENERALIZATION_SUMMARY_PATH = EXTERNAL_METRICS_DIR / "generalization_summary.csv"
LEXICAL_DISTRIBUTION_SHIFT_PATH = (
    EXTERNAL_METRICS_DIR / "lexical_distribution_shift.csv"
)
EXTERNAL_PREDICTIONS_DIR = PREDICTIONS_REPORTS_DIR / "external"

# Robustez a perturbacoes sinteticas de URL
ROBUSTNESS_DATA_DIR = PROCESSED_DATA_DIR / "robustness"
ROBUSTNESS_PERTURBED_DATA_PATH = (
    ROBUSTNESS_DATA_DIR / "phishing_test_perturbed.csv"
)
ROBUSTNESS_LEXICAL_FEATURES_PATH = (
    ROBUSTNESS_DATA_DIR / "phishing_test_perturbed_lexical.csv"
)
ROBUSTNESS_TFIDF_FEATURES_PATH = (
    ROBUSTNESS_DATA_DIR / "phishing_test_perturbed_tfidf.npz"
)
ROBUSTNESS_METRICS_DIR = METRICS_REPORTS_DIR / "robustness"
ROBUSTNESS_DATASET_MANIFEST_PATH = (
    ROBUSTNESS_METRICS_DIR / "robustness_dataset_manifest.json"
)
ROBUSTNESS_RESULTS_PATH = ROBUSTNESS_METRICS_DIR / "robustness_results.csv"
URL_LEVEL_ROBUSTNESS_PATH = (
    ROBUSTNESS_METRICS_DIR / "url_level_robustness.csv"
)
MODEL_ROBUSTNESS_SUMMARY_PATH = (
    ROBUSTNESS_METRICS_DIR / "model_robustness_summary.csv"
)
ROBUSTNESS_PREDICTIONS_DIR = PREDICTIONS_REPORTS_DIR / "robustness"

# Consolidacao final dos resultados experimentais
CONSOLIDATED_METRICS_DIR = METRICS_REPORTS_DIR / "consolidated"
CONSOLIDATED_FIGURES_DIR = REPORTS_DIR / "figures" / "consolidated"
RECALL_GENERALIZATION_SUMMARY_PATH = (
    CONSOLIDATED_METRICS_DIR / "recall_generalization_summary.csv"
)
FALSE_NEGATIVE_SUMMARY_PATH = (
    CONSOLIDATED_METRICS_DIR / "false_negative_summary.csv"
)
RANKING_METRICS_SUMMARY_PATH = (
    CONSOLIDATED_METRICS_DIR / "ranking_metrics_summary.csv"
)
BASELINE_VS_TUNED_SUMMARY_PATH = (
    CONSOLIDATED_METRICS_DIR / "baseline_vs_tuned_summary.csv"
)
RECALL_PRECISION_TRADEOFF_PATH = (
    CONSOLIDATED_METRICS_DIR / "recall_precision_tradeoff.csv"
)
ROBUSTNESS_COMPARISON_PATH = (
    CONSOLIDATED_METRICS_DIR / "robustness_comparison.csv"
)
TEMPORAL_COMPARISON_PATH = (
    CONSOLIDATED_METRICS_DIR / "temporal_comparison.csv"
)
MAIN_EXPERIMENTAL_COMPARISON_PATH = (
    CONSOLIDATED_METRICS_DIR / "main_experimental_comparison.csv"
)
MODEL_PROFILES_PATH = CONSOLIDATED_METRICS_DIR / "model_profiles.csv"
RECALL_TARGET_SUMMARY_PATH = (
    CONSOLIDATED_METRICS_DIR / "recall_target_summary.csv"
)
REPRESENTATION_COMPARISON_PATH = (
    CONSOLIDATED_METRICS_DIR / "representation_comparison.csv"
)
SCENARIO_RECALL_MATRIX_PATH = (
    CONSOLIDATED_METRICS_DIR / "scenario_recall_matrix.csv"
)
CONSOLIDATION_MANIFEST_PATH = (
    CONSOLIDATED_METRICS_DIR / "consolidation_manifest.json"
)

# Relatorios de validacao
SPLIT_VALIDATION_REPORT_PATH = DATA_REPORTS_DIR / "split_validation.json"
LEXICAL_FEATURES_VALIDATION_REPORT_PATH = DATA_REPORTS_DIR / "lexical_features_validation.json"
TFIDF_VALIDATION_REPORT_PATH = DATA_REPORTS_DIR / "tfidf_validation.json"

# Semente para reprodutibilidade
RANDOM_STATE = 42
