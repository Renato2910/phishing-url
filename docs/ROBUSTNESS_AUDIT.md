# Auditoria das métricas de robustez

O gráfico avulso `grafico_robustez.png` rotula o eixo como “Pior recall por perturbação (%)”. As seis barras correspondem a `worst_case_url_robust_recall`. O menor recall por tipo tem outro denominador e é maior nos seis casos. Para SVM linear lexical, a distinção altera a leitura da referência de 95%: o menor recall por tipo é 95,0180% e o pior caso por URL é 94,9731%. [Script do gráfico avulso](../scripts/figures/grafico2.py) · [Figura original](../reports/figures/tcc/grafico_robustez.png)

## Valores no limiar selecionado na validação

Valores em percentual, calculados do ponto `recall95_tuned`. A coluna **Mín.** considera os cinco tipos e exclui `all`, que repete o agregado. As 11.093 variantes válidas partiram de 2.228 URLs de phishing do teste oficial. Os tamanhos por tipo foram 2.228, 2.220, 2.192, 2.225 e 2.228, na ordem da tabela.

| Combinação | Original | Agregado | Esquema | Hostname | Porta padrão | Fragmento vazio | Composta | Mín. | Pior caso por URL | Retenção | Evasão por URL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Regressão logística · lexical | 93,8510 | 97,1604 | 95,2873 | 95,5405 | 99,9088 | 95,1910 | 99,9102 | 95,1910 | 95,1077 | 100,0000 | 0,0000 |
| Regressão logística · TF-IDF | 84,7397 | 86,7664 | 70,1526 | 96,5315 | 85,6752 | 84,8539 | 96,6338 | 70,1526 | 69,5242 | 96,0511 | 17,9555 |
| SVM linear · lexical | 94,0305 | 97,0702 | 95,0180 | 95,0901 | 99,5438 | 95,9101 | 99,8205 | 95,0180 | 94,9731 | 100,0000 | 0,0000 |
| SVM linear · TF-IDF | 87,7469 | 88,4882 | 72,0377 | 96,3514 | 89,3704 | 88,0449 | 96,6786 | 72,0377 | 71,4542 | 95,8064 | 18,5678 |
| Random Forest · lexical | 94,1652 | 95,5918 | 95,7361 | 95,9459 | 95,4836 | 94,4719 | 96,3196 | 94,4719 | 93,6266 | 99,6556 | 1,0486 |
| XGBoost · lexical | 93,4919 | 95,2042 | 95,1077 | 95,5405 | 94,9818 | 94,0674 | 96,3196 | 94,0674 | 93,0880 | 99,7495 | 0,9121 |

[Recall por tipo e agregado](../reports/metrics/robustness/robustness_results.csv) · [Resumo por modelo](../reports/metrics/robustness/model_robustness_summary.csv)

## Definições e origem

Seja `U` o conjunto de URLs de origem com variantes válidas, `Vᵢ` o conjunto de variantes de `i ∈ U`, `Vᵢₜ` o subconjunto do tipo `t`, `aᵢ` a predição binária original e `bᵢᵥ` a predição da variante `v`. Neste estudo, `U` abrange as 2.228 URLs positivas do teste. O ponto de operação se aplica igualmente às predições originais e às variantes.

| Métrica | Fórmula | Origem |
|---|---|---|
| Recall original | `Σᵢ aᵢ / #U` | `source_original_recall` no resumo por modelo. O código compara com o recall oficial no mesmo ponto de operação. Nas linhas por tipo, `original_recall` tem o significado ponderado por variantes do subconjunto. |
| Recall agregado | `Σᵢ Σᵥ∈Vᵢ bᵢᵥ / Σᵢ #Vᵢ` | `aggregate_perturbed_recall`, também na linha `all`. URLs com mais variantes recebem mais peso. |
| Recall por tipo | `Rₜ = (Σᵢ Σᵥ∈Vᵢₜ bᵢᵥ) / Σᵢ #Vᵢₜ` | `perturbed_recall` de cada tipo, com denominador `variant_count`. |
| Mínimo entre tipos | `minₜ Rₜ` | Derivação desta auditoria das cinco linhas por tipo. |
| Pior caso por URL | `Σᵢ I(∀v ∈ Vᵢ: bᵢᵥ = 1) / #U` | `worst_case_url_robust_recall`, média de `all_variants_detected`. Inclui URLs cuja predição original era negativa. |
| Retenção | `Σᵢ aᵢ Σᵥ∈Vᵢ bᵢᵥ / Σᵢ aᵢ #Vᵢ` | `retained_detection_rate`. A unidade é a variante de uma URL originalmente detectada. |
| Evasão por URL | `Σᵢ aᵢ I(∃v ∈ Vᵢ: bᵢᵥ = 0) / Σᵢ aᵢ` | `any_variant_evasion_rate`, com numerador e denominador no resumo. A unidade é a URL originalmente detectada com variante válida. |

`I(·)` é uma indicadora. Retenção e evasão retornam valor ausente se o denominador for zero. Seus complementos têm unidades diferentes. O delta do resumo é `aggregate_perturbed_recall − variant_weighted_original_recall`, onde o segundo termo vale `Σᵢ aᵢ #Vᵢ / Σᵢ #Vᵢ`. Ele não pode ser obtido subtraindo diretamente as duas primeiras colunas da tabela. [Implementação das métricas](../src/evaluation/evaluate_robustness.py)

## Relatórios e figuras

| Fonte auditada | Definição usada e achados |
|---|---|
| `scripts/figures/grafico2.py` e `grafico_robustez.png` | Comentário e rótulo do eixo indicam mínimo por tipo. Os seis números embutidos e as barras usam pior caso por URL. A legenda de cores distingue as representações e está coerente com os valores. |
| `scripts/figures/gerar_graficos_tcc.py` e `reports/figures/tcc/figura2_recall_perturbacoes.png` | Uma série de `Rₜ` para cada combinação. Os 30 valores embutidos conferem à precisão exibida. O eixo anuncia 0,65 a 1,00 e o código limita a 0,65–1,02, com último tique em 1,00. A linha de 0,95 é referência visual. |
| `src/evaluation/consolidate_experimental_results.py` e `reports/figures/consolidated/figura_2_robustez.png` | Compara `source_original_recall` com `worst_case_url_robust_recall`. A legenda da figura corresponde às colunas usadas. |
| `reports/relatorios_finais/RELATORIO_FINAL_ROBUSTEZ.md` | A tabela por tipo usa `Rₜ`, e o resumo usa agregado, pior caso por URL, retenção e evasão. O cabeçalho “Delta” omite a ponderação pelo número de variantes. O texto “menor queda” é impreciso para os dois modelos lineares lexicais: o pior caso por URL supera o recall original em cerca de 1,26 e 0,94 ponto percentual. |
| `reports/relatorios_finais/RELATORIO_FINAL_CONSOLIDADO.md` e `RELATORIO_ETAPA_11_AJUSTE_ROBUSTEZ.md` | As definições de pior caso por URL e evasão por URL correspondem ao código. O relatório de ajuste explicita o delta ponderado. O relatório anterior `RELATORIO_ETAPA_11_ROBUSTEZ.md` deve ser lido com esse ajuste. |

O caso de 100% de retenção e 0% de evasão mostra preservação das detecções originais nas variantes avaliadas. Algumas URLs originalmente não detectadas também podem ser detectadas em todas as variantes, o que permite que o pior caso por URL supere o recall original. O teste usa apenas URLs de phishing e variantes sintéticas. A figura efetivamente inserida na versão aprovada do artigo ainda precisa ser identificada. Os gráficos e relatórios históricos foram preservados.
