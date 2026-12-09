# Detecção de Phishing por URL usando Aprendizado de Máquina: Maximização de Recall, Robustez e Generalização em Dados Recentes

Implementação experimental de um Trabalho de Conclusão de Curso sobre detecção de phishing a partir do texto da URL. O estudo avalia quanto a seleção de limiar orientada a recall reduz falsos negativos e se esse desempenho se mantém no teste oficial, em uma base externa, sob perturbações controladas e em dados recentes.

## Experimento

- **Dados.** PhreshPhish com 16.000 URLs de treino, 4.000 de validação e 5.000 de teste. LegitPhish com 100.870 URLs na validação externa. PhishTank com 40.150 URLs positivas na janela histórica de 365 dias encerrada em 24 de agosto de 2026.
- **Representações.** 34 características lexicais e TF-IDF de caracteres com n-grams de 3 a 5, ajustado no treino, com até 100.000 termos. Regressão logística e SVM linear usam as duas representações. Random Forest e XGBoost usam características lexicais.
- **Protocolo.** Os limiares são escolhidos na validação com meta de recall de 0,95 e aplicados aos demais cenários. As combinações foram treinadas no PhreshPhish. [Metodologia](docs/METHODOLOGY.md)

As seis combinações atingiram recall de pelo menos 95% na validação. No teste interno, Random Forest lexical atingiu 94,17%; em dados recentes, 94,38%. A regressão logística lexical teve o maior recall na validação externa, com 98,24%, e o maior recall de pior caso por URL no teste de robustez, com 95,11%. [Resultados](docs/RESULTS.md)

## Reproduzir

Use Python 3.12.9 e os insumos históricos descritos no guia. Os comandos abaixo criam dois diretórios independentes. Em uma cópia sem os artefatos, aponte `--source` para a raiz do arquivo histórico autorizado.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$insumos = "<raiz do acervo autorizado>"
python -B scripts/reproduce.py full --source "$insumos" --output .repro/retraining
python -B scripts/reproduce.py frozen --source "$insumos" --output .repro/frozen-models
```

Na validação científica original, passaram 174 testes. O conjunto público tem 157 testes independentes do acervo, executáveis com `python -m pytest -q -p no:cacheprovider tests`.

A versão pública será disponibilizada no [endereço atual do GitHub](https://github.com/Renato2910/phishing-url). A tag `v1.0.0` será criada na etapa de publicação. O histórico científico original e os artefatos restritos permanecem em acervo privado.

## Estrutura

| Diretório | Responsabilidade |
|---|---|
| `data/` | Dados brutos e preparados, partições e representações históricas |
| `src/datasets/` | Carregamento, limpeza, partições e snapshot histórico |
| `src/features/` | Extração e validação lexical e TF-IDF |
| `src/training/` | Treinamento dos seis modelos e registro dos experimentos |
| `src/evaluation/` | Seleção de limiar, avaliações e consolidação |
| `scripts/reproduce.py` | Execução isolada do protocolo experimental |
| `scripts/figures/` | Scripts das figuras do TCC. Novas renderizações são gravadas em `.repro/figures-tcc/`. |
| `models/` e `reports/` | Modelos, vetorizador, métricas e demais artefatos científicos |
| `reports/figures/consolidated/` | Figuras geradas pela consolidação experimental |
| `tests/` e `docs/` | Verificações de regressão e documentação técnica |

## Documentação

- [Características lexicais — base do Apêndice A](docs/LEXICAL_FEATURES.md)
- [**Apêndice B – Procedimentos para reprodução dos experimentos**](docs/REPRODUCIBILITY.md)
- [Dados, versões e hashes](docs/DATASETS.md)
- [Metodologia](docs/METHODOLOGY.md), [resultados](docs/RESULTS.md), [auditoria de robustez](docs/ROBUSTNESS_AUDIT.md) e [auditoria final](docs/FINAL_AUDIT.md)

## Limitações e citação

O protocolo avalia classificadores de pesquisa baseados em texto. O cenário de URLs recentes contém apenas phishing e sustenta inferências sobre recall e falsos negativos. O experimento de robustez cobre as perturbações sintéticas do protocolo. O uso em produção requer validação própria de operação, prevalência e impactos de falsos positivos.

Renato Parra Silva é autor do software e do TCC, desenvolvido no curso de Ciência da Computação do Centro Universitário Filadélfia – UniFil em 2026, sob orientação de Marcelo Yukio Yamamoto. Cite a revisão utilizada e o trabalho acadêmico conforme o [CITATION.cff](CITATION.cff).

A [licença MIT](LICENSE) aplica-se ao código-fonte do projeto. Datasets, modelos treinados, vetorizador, figuras, artigo científico e resultados têm condições próprias. [Dados e licenças das bases](docs/DATASETS.md)
