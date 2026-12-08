# Resultados experimentais originais

Valores em percentual no ponto `recall95_tuned`. A coluna de robustez mede a proporção de URLs de origem com todas as variantes detectadas.

| Combinação | Validação | Teste interno | LegitPhish | PhishTank recente | Robustez por URL |
|---|---:|---:|---:|---:|---:|
| Regressão logística · lexical | 95,1178 | 93,8510 | 98,2375 | 92,9714 | 95,1077 |
| Regressão logística · TF-IDF | 95,0056 | 84,7397 | 95,5489 | 89,3151 | 69,5242 |
| SVM linear · lexical | 95,0056 | 94,0305 | 97,9524 | 93,2902 | 94,9731 |
| SVM linear · TF-IDF | 95,0056 | 87,7469 | 94,3550 | 89,9427 | 71,4542 |
| Random Forest · lexical | 95,0617 | 94,1652 | 98,1273 | 94,3811 | 93,6266 |
| XGBoost · lexical | 95,0617 | 93,4919 | 97,7855 | 94,1121 | 93,0880 |

[Recall por cenário](../reports/metrics/consolidated/scenario_recall_matrix.csv) · [Robustez](../reports/metrics/consolidated/robustness_comparison.csv)

O limiar selecionado reduziu falsos negativos nas seis combinações no teste oficial. Para Random Forest lexical, a contagem passou de 288 para 130. A maior PR-AUC no teste foi a do SVM linear TF-IDF (0,978306), que teve recall de 87,7469% no limiar escolhido. Cinco das seis combinações superaram 95% de recall na validação externa. No PhishTank recente, nenhuma atingiu esse patamar. [Falsos negativos e FNR](../reports/metrics/consolidated/false_negative_summary.csv) · [Ranking](../reports/metrics/consolidated/ranking_metrics_summary.csv) · [Teste oficial](../reports/metrics/test/official_test_results.csv)

A [comparação principal](../reports/metrics/consolidated/main_experimental_comparison.csv) relaciona recall, precision e PR-AUC. As matrizes de confusão ficam nas tabelas de [teste interno](../reports/metrics/test/official_test_results.csv) e [validação externa](../reports/metrics/external/external_validation_results.csv). No PhishTank recente, compare também [recall mensal](../reports/metrics/temporal/temporal_monthly_results.csv) e [faixas de idade](../reports/metrics/temporal/temporal_age_bucket_results.csv). Consulte a [auditoria de robustez](ROBUSTNESS_AUDIT.md) para as diferentes unidades de agregação. A comparação com as novas execuções está na [auditoria final](FINAL_AUDIT.md).
