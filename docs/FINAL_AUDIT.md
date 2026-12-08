# Auditoria final do repositório

## Referência e alterações

A referência é o commit `96c2522` mais os arquivos locais que existiam no início da implementação. Foram copiados 274 arquivos para `.repro/original-96c2522/` e conferidos com `.repro/reference-sha256.json`. A edição preexistente de `.gitignore`, a remoção local do app Streamlit e os scripts, gráficos e relatórios locais foram preservados. Os dez arquivos `.pyc` rastreados foram retirados do diretório de trabalho e permanecem recuperáveis pela referência original.

| Antes | Depois |
|---|---|
| Implementações de preparação, representações, treino e avaliação na raiz de `src/`; carregadores em `src/datasets/`. | Implementações em `src/datasets/`, `src/features/`, `src/training/` e `src/evaluation/`, com configuração em `src/config.py` e compatibilidade para os imports e módulos antigos. |
| Scripts avulsos de figuras; execução manual dos módulos. | Scripts locais de figuras preservados e executor `scripts/reproduce.py` com saídas em diretório novo. A opção `--regenerate` da avaliação de robustez liga as etapas existentes de preparação, representação, pontuação e resumo. |
| README vazio, dependências sem versão e documentação local ignorada. | README, dependências diretas verificadas, política de finais de linha, regras de cache e documentação técnica em `docs/`. |
| Um teste de consolidação escrevia em `reports/` durante a suíte. | O teste direciona as saídas para um diretório temporário, compara os hashes e verifica que as fontes e tabelas de referência permaneceram intactas. Foi incluída regressão para a proteção do diretório de insumos no executor. |

Durante a primeira passagem da suíte, o teste antigo regravou três PNGs consolidados e o manifest da consolidação. As quatro saídas dessa passagem foram guardadas em `.repro/initial-test-outputs/`. Os arquivos da árvore principal foram restaurados do backup e passaram na conferência de SHA-256. Nenhum hash original foi recalculado em substituição aos valores históricos.

## Integridade e ambiente limpo

- A conferência no fim da implementação abrangeu **210 arquivos originais** de dados, modelos, relatórios, figuras e scripts gráficos. A política `.gitattributes` declara `-text` nas árvores de artefatos, preservando LF ou CRLF conforme cada arquivo histórico. CSVs CRLF como `phishtank_temporal_final.csv` e JSONs como `frozen_thresholds.json` conservam o SHA-256 registrado.
- A comparação estrutural das 28 implementações reorganizadas confirmou a equivalência do corpo dos módulos após a atualização dos imports. A exceção é a entrada de robustez, que ganhou a etapa opcional de regeneração sem modificar as funções históricas de extração, pontuação ou cálculo das métricas.
- Foi preparado um índice Git descartável, separado do repositório principal. Um checkout com `core.autocrlf=false` reproduziu os bytes de **167 artefatos científicos** a partir dos blobs candidatos. A política vale para novas entradas preparadas a partir dos bytes verificados. O commit histórico continua com seus blobs LF e o índice principal ficou intacto. Em futura preparação de uma revisão privada, reaplique os atributos aos arquivos aprovados no índice e confira os hashes em novo checkout antes do commit.
- A instalação de `requirements.txt` a partir do PyPI em um novo venv Python 3.12.9 passou em `pip check`. **174 testes passaram** na cópia limpa final, com 14 avisos de descontinuação das dependências de renderização. O sandbox Windows bloqueou o pool de threads do Random Forest nas primeiras tentativas. As execuções offline foram repetidas com permissão para o pool de threads, mantendo `n_jobs` e os demais parâmetros originais.
- As execuções `full` e `frozen` foram concluídas a partir da cópia limpa e do venv recém-instalado, com saídas em `.repro/clean-full/` e `.repro/clean-frozen/`. A primeira retreinou os seis classificadores e selecionou os limiares na validação. A segunda pontuou novamente os cenários usando os artefatos congelados. Ambas reconstruíram os insumos de robustez, recortaram o snapshot temporal histórico e geraram as 12 tabelas e três figuras da consolidação.

## Resultado da comparação

Partições, esquema lexical, vocabulário, IDF, matrizes TF-IDF e hiperparâmetros conferiram. Os seis modelos retreinados, o vetorizador e o JSON com os seis limiares coincidiram por SHA-256 com os originais nestas execuções. Os três PNGs consolidados regenerados coincidiram pixel a pixel. Seus bytes diferiram dos PNGs históricos no venv novo.

Os identificadores e a ordem dos registros conferiram. Nenhuma classe prevista mudou no teste, LegitPhish, robustez ou PhishTank recente. Recall, FNR, matrizes de confusão, precision, F1 e a FPR derivada conferiram nos cenários aplicáveis. Os totais mensais, recall e FNR da avaliação recente também conferiram. A matriz consolidada de recall ficou numericamente idêntica.

| Diferença absoluta máxima observada | `full` | `frozen` |
|---|---:|---:|
| Escores e deltas de escore nas quatro avaliações | `4,44 × 10⁻¹⁶` | `5,55 × 10⁻¹⁶` |
| Average Precision externa (Random Forest lexical) | `1,03 × 10⁻¹⁰` | `1,03 × 10⁻¹⁰` |
| PR-AUC externa (Random Forest lexical) | `1,64 × 10⁻⁹` | `5,17 × 10⁻¹¹` |

As diferenças de ranking ocorreram no Random Forest lexical nos dois pontos de operação. Variações nos últimos bits do escore podem alterar empates. A comparação não adotou arredondamento dos escores nem ajuste de parâmetros para forçar igualdade. Caminhos, tempos de execução e metadados de ambiente podem diferir nos relatórios regenerados. A comparação detalhada está em `.repro/comparison-clean.txt`.

A diferença de definição na robustez é independente da reprodução. O PNG avulso usa os valores de pior caso por URL e rotula o eixo como mínimo por tipo de perturbação. As duas métricas e as legendas auditadas estão em [ROBUSTNESS_AUDIT.md](ROBUSTNESS_AUDIT.md). A decisão editorial sobre qual figura ou legenda entra no TCC permanece com o autor.

## Proposta para a versão pública

| Incluir na proposta pública | Manter em armazenamento separado até confirmar condições |
|---|---|
| Código, executor, documentação, dependências, política de bytes e testes que podem rodar sem insumos restritos. Tabelas agregadas e figuras revisadas que não revelem URLs por registro nem caminhos da máquina original. | Dumps históricos, CSVs de partições e features que carregam URLs, predições por registro, tabelas de robustez por URL, modelos e vetorizador. Manifests históricos com caminhos absolutos e relatórios de trabalho permanecem no arquivo de referência. |

Os testes de integração que consomem artefatos históricos podem ser usados na cópia de pesquisa com os insumos autorizados. A revisão pública deve declarar quais verificações dependem dessa cópia. Arquivos já alcançáveis no histórico não são removidos por `.gitignore`. Antes de publicar, revise a identidade do autor no histórico, o conteúdo por registro, as regras de atribuição das bases e as permissões para dados e modelos. A revisão pública pode partir de um conjunto de arquivos exportados e revisados, com autorização específica antes de qualquer publicação.

O LegitPhish local confere com o checksum publicado para as versões 1 e 2. O PhreshPhish tem uma revisão candidata no cache, mas a amostra inteira não está ligada a ela por um registro de coleta. O snapshot histórico do PhishTank foi verificado e seu uso local foi reproduzido. A distribuição desse snapshot e dos modelos, a licença do código, a autoria acadêmica completa e a inclusão de `CITATION.cff` exigem confirmação do autor. [Dados e licenças](DATASETS.md)

As bases técnicas para os apêndices são [LEXICAL_FEATURES.md](LEXICAL_FEATURES.md) e [REPRODUCIBILITY.md](REPRODUCIBILITY.md). Os resultados originais seguem em `reports/`. A árvore `.repro/` contém a referência, os logs e as novas saídas, localmente. O trabalho não fez commit, push, alteração de visibilidade ou reescrita do histórico principal.
