# Dados e versões

Os CSVs padronizados de preparação usam `url`, `label`, `source` e `collected_at`. A classe positiva é `1` (phishing), e `0` indica URL legítima. As URLs são tratadas como texto. Preserve a ordem das linhas e os bytes dos insumos históricos ao copiar arquivos.

| Fonte | Arquivos e evidências da versão | Uso e contagem |
|---|---|---|
| PhreshPhish | Use `data/processed/phreshphish_clean.csv`. O carregador original solicita os primeiros 20.000 registros do `train` e 5.000 do `test` via streaming, sem `revision`, e retém URL e rótulo. O cache local registrava `eabec4b7a66324b79cc8a0ad856d1731dc26fe1a` em maio de 2026, antes do primeiro commit do projeto. O histórico oficial confirma que esse commit alterou o README em 09/02/2026. O cache e a cronologia são indícios. Falta um registro que vincule a amostra inteira a esse commit. | 16.000 treino, 4.000 validação e 5.000 teste oficial. [Catálogo e termos de uso](https://huggingface.co/datasets/phreshphish/phreshphish/raw/main/README.md) · [Histórico da fonte](https://huggingface.co/datasets/phreshphish/phreshphish/commits/main) |
| LegitPhish | `data/raw/legitphish/legitphish.csv` corresponde byte a byte ao checksum divulgado pelo catálogo para `url_features_extracted1.csv`. As versões **1 e 2** retornaram o mesmo ID `0ed51e4d-d160-4047-b650-3f0801eea4aa`, tamanho **8.963.838 bytes** e SHA-256. A referência à v1 no TCC é compatível com o arquivo. A identidade dos bytes impede deduzir qual versão foi aberta na coleta. | 101.219 registros brutos, um sem rótulo; 100.872 após limpeza; 100.870 após remover duas sobreposições com as partições internas. O carregador usa `URL` e `ClassLabel` e inverte os rótulos numéricos da fonte. [v1](https://data.mendeley.com/datasets/hx4m73v2sf/1) · [v2](https://data.mendeley.com/datasets/hx4m73v2sf/2) · [Metadados v1](https://data.mendeley.com/public-api/datasets/hx4m73v2sf/files?folder_id=root&version=1) · [Metadados v2](https://data.mendeley.com/public-api/datasets/hx4m73v2sf/files?folder_id=root&version=2) |
| PhishTank legado | `data/raw/phishtank/phishtank.csv`. O carregador filtra `verified` e `online` quando presentes e usa a data de submissão quando disponível. A data de coleta do arquivo bruto legado ficou sem confirmação. | 32.114 positivas na partição resultante. As matrizes iniciais incluem essa partição, separadamente do conjunto recente. |
| PhishTank recente | `data/raw/phishtank/snapshots/phishtank_20260824T215724Z_raw.csv`; `data/processed/temporal/phishtank_temporal_snapshot.csv`; `data/processed/temporal/phishtank_temporal_final.csv`; `reports/data/temporal_snapshot_manifest.json`. O snapshot auditado foi coletado em **24/08/2026 às 21:57:24 UTC**. | 73.318 registros brutos, 72.790 após deduplicação e remoção de interseções internas, 40.150 após o recorte de 365 dias por `verification_time`. A janela começa em 24/08/2025 às 21:57:24 UTC. [Manifest histórico](../reports/data/temporal_snapshot_manifest.json) · [Manifest da janela](../reports/data/temporal_recent_365d_manifest.json) |

## SHA-256 de referência

| Arquivo | SHA-256 |
|---|---|
| `data/processed/phreshphish_clean.csv` | `b03a6b331e71f8641c0c49a4561b5dc2f7628594c07f76a9e88a6ff3b340f8c2` |
| `data/raw/legitphish/legitphish.csv` | `8685e7901c3b4e73eb43c106cb166cc932dd14f76960a032c713c2c32f09dbcd` |
| `data/raw/phishtank/phishtank.csv` | `cc85a18d2444ab59ef72dc0e57be4fef5d05593133a320a43e2ea8831b9d3c57` |
| `data/raw/phishtank/snapshots/phishtank_20260824T215724Z_raw.csv` | `8944af333bf21160315fafc244692e547848b2aba60adbebb026b6969df133eb` |
| `data/processed/temporal/phishtank_temporal_snapshot.csv` | `406913269237f325a0d6fda5b8383e23c54170b4f6f95af21b57df55fb8c3d41` |
| `data/processed/temporal/phishtank_temporal_final.csv` | `694a8e61c48f0898e23919160ce478dff0ce3b88c425204db7b80a7e7c6c96dc` |
| `data/processed/temporal/phishtank_temporal_recent_365d.csv` | `e96710299c511f1aa20da164f6940a95311d56d021490e67a8226b5be225a1e4` |

O snapshot normalizado e o arquivo temporal final foram recalculados em memória com as funções originais e as partições arquivadas. Ambos reproduziram o SHA-256 dos CSVs históricos quando serializados com CRLF. A avaliação recente reutiliza o arquivo final e o manifest, sem baixar o feed atual.

## Licença e acesso

O PhreshPhish declara CC BY 4.0 e indica uso para pesquisa antiphishing. O catálogo do LegitPhish indica CC BY 4.0 para as duas versões. Preserve os créditos das fontes. O PhishTank remete aos termos vigentes da Cisco. A redistribuição do dump histórico e dos modelos fica pendente de confirmação. Sem os insumos históricos disponibilizados de forma autorizada, terceiros podem consultar o protocolo e os resultados agregados, mas não se pode garantir reprodução exata dos conjuntos. [Termos do PhishTank](https://phishtank.org/terms.php)
