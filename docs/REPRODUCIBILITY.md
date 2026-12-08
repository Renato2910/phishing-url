# Apêndice B – Procedimentos para reprodução dos experimentos

- **Trabalho** — Detecção de Phishing por URL usando Aprendizado de Máquina: Maximização de Recall, Robustez e Generalização em Dados Recentes.
- **Autor** — Renato Parra Silva.
- **Instituição** — Centro Universitário Filadélfia – UniFil.
- **Ano** — 2026.

Este apêndice complementa a [metodologia do artigo científico](METHODOLOGY.md) e apresenta os procedimentos para reproduzir os experimentos, desde a obtenção do código e a configuração do ambiente até a comparação com os resultados originais.

Use os arquivos históricos identificados em [Dados](DATASETS.md) e mantenha o conjunto original em uma árvore de referência. O executor copia os insumos para um diretório novo, executa sem consultar o feed PhishTank nem o Hugging Face e escreve as novas saídas nesse diretório.

## Obtenção do código-fonte

Obtenha com o autor acesso a uma origem Git que contenha a revisão de referência. O endereço da origem pode ser uma URL autorizada ou o caminho de uma cópia local. Substitua o valor de exemplo em `$origem` antes de clonar.

```powershell
$origem = '<URL autorizada ou caminho de uma cópia local>'
git clone "$origem" phishing-url
Set-Location phishing-url
git switch --detach ffc77ab7798c0507adb33b678b44f969ee47cec0
git rev-parse HEAD
```

O comando final deve retornar `ffc77ab7798c0507adb33b678b44f969ee47cec0`, o commit de referência da reorganização e da validação técnica. A revisão pública definitiva será identificada quando a publicação for definida. Execute os comandos das próximas seções na raiz do projeto, onde estão `requirements.txt` e `scripts/`. Confira, separadamente, a disponibilidade e a integridade dos insumos históricos.

## Ambiente

O TCC declara Windows 11 Pro, Intel Core i7-13650HX, 15,7 GB de RAM e Python 3.12.9. Os registros dos modelos e a reprodução local corroboram as versões Python 3.12.9, scikit-learn 1.7.0, pandas 2.2.1, NumPy 1.26.4, SciPy 1.16.0 e XGBoost 3.4.0. Processador e RAM do treinamento original constam da declaração do artigo. O [requirements.txt](../requirements.txt) fixa essas bibliotecas e as dependências diretas observadas para dados, persistência, figuras e testes.

Reserve espaço para os dados, os modelos e as saídas de cada execução. Como referência local, uma cópia com os artefatos ocupa centenas de MiB. O treinamento usa CPU e o paralelismo original pode ser bloqueado quando o sistema impede pools de threads.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -p no:cacheprovider tests
```

Se a política do PowerShell impedir a ativação, use `.venv\Scripts\python.exe` no lugar de `python`. As versões acima ficam sujeitas às rodas disponíveis para sua plataforma. Use Python 3.12.9 para reproduzir a configuração verificada.

## Insumos e comandos

`--source` aponta para a raiz de uma cópia que contém os insumos com os caminhos da tabela. `--output` deve apontar para um diretório novo. Execute os comandos a partir da raiz do código reorganizado.

| Rota | Insumos mínimos históricos |
|---|---|
| `full` | `data/processed/phreshphish_clean.csv`, `data/raw/legitphish/legitphish.csv`, `data/raw/phishtank/phishtank.csv`, o `data/processed/temporal/phishtank_temporal_final.csv` e `reports/data/temporal_snapshot_manifest.json`. |
| `frozen` | Os cinco arquivos em `data/processed/splits/`, as representações em `data/processed/features/`, os seis modelos e o vetorizador em `models/`, `reports/metrics/model_results.csv`, `reports/metrics/thresholds/threshold_selection.csv`, `reports/metrics/thresholds/frozen_thresholds.json` e os dois insumos temporais acima. Carregue apenas artefatos Joblib da cópia de origem confiável. |

```powershell
python -B scripts/reproduce.py full --source . --output .repro/retraining
python -B scripts/reproduce.py frozen --source . --output .repro/frozen-models
```

A rota `full` prepara novamente LegitPhish e PhishTank legado a partir dos CSVs brutos, reutiliza a amostra limpa do PhreshPhish, refaz as partições, treina os seis modelos e seleciona novos limiares na validação com o critério histórico. A rota `frozen` usa modelos, representações iniciais e limiares já registrados. Ambas geram novas predições para todas as avaliações e recalculam o recorte recente do PhishTank a partir do snapshot histórico processado.

### Sequência executada pelo script

Da raiz da cópia de execução, cada entrada abaixo usa `python -B -m src.<módulo>`. Rodar esses módulos manualmente exige preparar primeiro os insumos no diretório isolado.

| Etapa | Entradas, em ordem |
|---|---|
| Limpeza, preparação e partições (`full`) | `data_loader`, `validate_master_dataset`, `split_data`, `validate_splits` |
| Vetores (`full`) | `generate_lexical_features`, `validate_lexical_features`, `generate_tfidf_features`, `validate_tfidf_features` |
| Treinamento e avaliação inicial em validação (`full`) | `train_logistic_baselines`, `train_linear_svm_baselines`, `train_random_forest_baseline`, `train_xgboost_baseline` |
| Seleção na validação (`full`) | `select_recall_thresholds` |
| Congelamento/verificação e teste oficial | `evaluate_official_test` |
| Validação externa | `evaluate_external_legitphish` |
| Robustez | `evaluate_robustness --regenerate`, que prepara os insumos, calcula as predições e usa a agregação final existente. O comando sem a opção mantém a rota histórica de recalcular métricas de predições robustas já armazenadas. |
| PhishTank recente | `prepare_temporal_recent_dataset`, `generate_temporal_features`, `evaluate_temporal_generalization` |
| Consolidação e figuras | `consolidate_experimental_results` |

O ponto de entrada `prepare_temporal_snapshot` baixa a versão corrente do feed. Ele pertence à coleta histórica e fica fora das duas rotas de reprodução deste snapshot. Os scripts avulsos de figuras também ficam fora da execução automática. Eles preservam versões gráficas locais de números já consolidados, com a divergência de legenda descrita em [Auditoria de robustez](ROBUSTNESS_AUDIT.md).

## Verificação das saídas

- Compare `reports/data/split_validation.json` e os CSVs em `data/processed/splits/`. Confira as cinco contagens, a distribuição de classes, a ordem, as duplicatas e as interseções. O PhishTank recente deve conter 40.150 positivos na janela histórica.
- Compare `reports/data/lexical_features_validation.json`, `tfidf_validation.json` e `temporal_features_manifest.json`, incluindo ordem das 34 colunas lexicais, tamanho e impressão digital de vocabulário/IDF, dimensões e fingerprints das matrizes. A impressão digital de uma matriz esparsa usa seu conteúdo CSR e pode ser comparada independentemente dos bytes do contêiner `.npz`.
- Examine `reports/metrics/thresholds/frozen_thresholds.json` em precisão completa. Confira os SHA-256 de `models/` com os manifests daquela execução. Os modelos do retreinamento podem produzir serializações diferentes mesmo quando os resultados operacionais coincidem.
- Compare `reports/predictions/{test,external,robustness,temporal}/` por identificador e ordem de linha, escores e predições. As tabelas correspondentes de `reports/metrics/` registram recall, FNR e, nos cenários binários, matriz de confusão, precision, F1, Average Precision e PR-AUC. Para FPR, use `FP/(FP+TN)` a partir das contagens. Em robustez, confira o agregado, os resultados por tipo e a métrica por URL em colunas distintas. Em dados recentes, confira TP, FN, recall e FNR, inclusive por mês.
- Use as tabelas de `reports/metrics/consolidated/` para comparar o resultado final. Compare tempos e caminhos de execução separadamente dos resultados numéricos. Consulte [Resultados](RESULTS.md) e [Auditoria final](FINAL_AUDIT.md) para as diferenças efetivamente observadas.

```powershell
Get-FileHash data/processed/temporal/phishtank_temporal_final.csv -Algorithm SHA256
Get-FileHash reports/metrics/thresholds/frozen_thresholds.json -Algorithm SHA256
Compare-Object (Import-Csv reports/metrics/consolidated/scenario_recall_matrix.csv) `
  (Import-Csv .repro/frozen-models/reports/metrics/consolidated/scenario_recall_matrix.csv) `
  -Property Modelo,Validation,Test,External,Temporal
```

Os dois hashes acima devem conferir com os manifests da referência histórica. Variação de ponto flutuante, empates em métricas de ranking, serialização, finais de linha, CPU e bibliotecas nativas podem afetar a igualdade numérica ou binária. Arquivos históricos têm política de bytes em `.gitattributes` e devem ser transportados sem conversão. [Dados e hashes](DATASETS.md)

## Resultados esperados

Recall original em percentual, com os limiares selecionados na validação, arredondado a quatro casas decimais. [Matriz consolidada original](../reports/metrics/consolidated/scenario_recall_matrix.csv) · [Resultados](RESULTS.md)

| Combinação experimental | Validação | Teste interno | Validação externa | Dados recentes |
|---|---:|---:|---:|---:|
| Random Forest · lexical | 95,0617 | 94,1652 | 98,1273 | 94,3811 |
| XGBoost · lexical | 95,0617 | 93,4919 | 97,7855 | 94,1121 |
| SVM linear · lexical | 95,0056 | 94,0305 | 97,9524 | 93,2902 |
| Regressão logística · lexical | 95,1178 | 93,8510 | 98,2375 | 92,9714 |
| SVM linear · TF-IDF | 95,0056 | 87,7469 | 94,3550 | 89,9427 |
| Regressão logística · TF-IDF | 95,0056 | 84,7397 | 95,5489 | 89,3151 |

Na avaliação de robustez, o **menor recall entre tipos de perturbação** é o mínimo entre os recalls calculados separadamente para os cinco tipos. O **recall de pior caso por URL** é a proporção de URLs de origem com variantes válidas para as quais todas essas variantes foram detectadas. [Auditoria de robustez](ROBUSTNESS_AUDIT.md)

## Validação da reprodutibilidade

- **174 testes** passaram, e as rotas `full` e `frozen` foram concluídas em uma cópia limpa do projeto, com ambiente virtual recém-instalado.
- Os seis modelos retreinados, o vetorizador e o arquivo de limiares coincidiram por SHA-256 com os respectivos originais.
- As classes preditas coincidiram no teste interno, na validação externa, na robustez e na avaliação em dados recentes. A matriz consolidada de recall foi numericamente idêntica.
- As três figuras consolidadas coincidiram pixel a pixel. A conferência por SHA-256 confirmou a preservação de 210 artefatos científicos originais.
- A maior diferença absoluta de PR-AUC foi de **1,64 × 10⁻⁹**, no Random Forest lexical na validação externa.

Essas evidências correspondem à reprodução local efetivamente realizada. A igualdade binária depende do ambiente de execução, como mostram os PNGs regenerados, cujos pixels coincidiram apesar de os bytes dos arquivos diferirem. [Auditoria final](FINAL_AUDIT.md)

## Limitações e disponibilidade

A reprodução exata depende das cópias históricas dos insumos e da conferência dos hashes. A revisão exata do PhreshPhish permanece sem confirmação. O CSV local do LegitPhish tem o mesmo SHA-256 divulgado para o arquivo das versões 1 e 2. A avaliação em dados recentes exige o snapshot histórico do PhishTank de 24 de agosto de 2026. Uma coleta atual representa outro conjunto de dados. [Dados, versões e hashes](DATASETS.md)

As permissões de redistribuição do snapshot histórico do PhishTank e dos modelos permanecem pendentes. A reprodução independente requer acesso autorizado aos insumos e verificação de integridade. Diferenças de CPU, bibliotecas nativas e serialização podem afetar os escores, as métricas de ranking e os bytes dos arquivos gerados. A validação descrita neste apêndice foi realizada localmente. Uma reprodução por terceiros precisa de verificação própria. [Auditoria final](FINAL_AUDIT.md)
