# Características lexicais da URL

O vetor contém 34 colunas nesta ordem, determinada por `LEXICAL_FEATURE_NAMES`. `extract_lexical_features` devolve as chaves na mesma ordem, e `LexicalFeatureExtractor.transform` usa a lista como esquema explícito. O extrator é determinístico e não aprende parâmetros no `fit`. O escalonamento posterior pertence ao pipeline de classificação. [Implementação](../src/features/lexical_features.py)

## Convenções e exemplos

- `u` é o texto após `strip()`. `h`, `p`, `q` e `f` são `hostname`, caminho, query e fragmento de `urllib.parse.urlsplit`. Host ausente vira `“”`. Caminho, query e fragmento ausentes têm comprimento zero e seus delimitadores externos ficam fora do componente. `len` conta caracteres Python, sem medir bytes.
- `_safe_urlsplit` preserva uma entrada iniciada por `//` ou com esquema que casa com `^[A-Za-z][A-Za-z0-9+.-]*://`. Nos demais casos, antepõe `//` somente para o parse. `urlsplit` normaliza a caixa de esquema e `hostname`. O texto `u` conserva maiúsculas, minúsculas e escapes para as operações globais, exceto nas verificações explicitamente insensíveis a caixa.
- Entradas `None`, ausentes reconhecidas por `pandas.isna`, não textuais ou vazias após `strip()` geram `ValueError`. Uma string não vazia pode ser aceita com componentes vazios. Erros do parser, como colchetes malformados no host, podem propagar `ValueError`. A propriedade `port` é tratada à parte: uma porta inválida gera indicador zero. Nenhuma característica requer acessar o endereço.
- `L` é a lista de rótulos não vazios de `h.split('.')`. Para IPv4 ou IPv6 reconhecido por `ipaddress.ip_address`, `L` é vazia. O código continua contando caracteres e comprimento do host IP.

Os exemplos abaixo são strings fictícias. As letras da última coluna indicam a entrada usada.

| Exemplo | Texto |
|---|---|
| A | `https://a-b.example.test:443/login/42?q=%2F&x=#S` |
| B | `https://192.0.2.1/` |
| C | `https://xn--demo.test/` |
| D | `https://example.test/café` |
| E | `https://example.test/SECURE/VERIFY/account/update` |
| F | `https://demo@example.test/` |

`I(condição)` vale 1 quando a condição é verdadeira e 0 nos demais casos. Salvo indicação em contrário, os tipos são inteiros não negativos.

| Posição | Identificador | Nome | Categoria | Regra e casos especiais | Exemplo |
|---:|---|---|---|---|---|
| 1 | `url_length` | Comprimento da URL | Comprimento | `len(u)`; pelo menos 1 para entrada aceita. | A → 48 |
| 2 | `hostname_length` | Comprimento do host | Comprimento | `len(h)`; inclui o texto de IP, exclui credenciais, porta e colchetes do IPv6. | A → 16 |
| 3 | `path_length` | Comprimento do caminho | Comprimento | `len(p)`; inclui as barras do caminho. | A → 9 |
| 4 | `query_length` | Comprimento da consulta | Comprimento | `len(q)`; conta texto bruto, inclusive escapes, após `?`. | A → 8 |
| 5 | `fragment_length` | Comprimento do fragmento | Comprimento | `len(f)`; `#` final sozinho gera zero. | A → 1 |
| 6 | `tld_length` | Comprimento do último rótulo do host | Estrutura | Comprimento de `L[-1]`, ou zero se `L` estiver vazia. | A → 4; B → 0 |
| 7 | `hostname_label_count` | Número de rótulos do host | Estrutura | `len(L)`; ignora rótulos vazios. | A → 3; B → 0 |
| 8 | `estimated_subdomain_count` | Número estimado de subdomínios | Estrutura | `max(len(L) − 2, 0)`; aproximação sem lista de sufixos públicos. | A → 1 |
| 9 | `path_depth` | Profundidade do caminho | Estrutura | Número de segmentos não vazios em `p.split('/')`. | A → 2 |
| 10 | `query_param_count` | Número de parâmetros da consulta | Estrutura | `len(parse_qsl(q, keep_blank_values=True))`; conta pares repetidos e preserva valores vazios. | A → 2 |
| 11 | `dot_count` | Número de pontos | Caractere | `u.count('.')`; inclui qualquer componente. | A → 2 |
| 12 | `hyphen_count` | Número de hífens | Caractere | `u.count('-')`; conta o hífen ASCII em toda a URL. | A → 1 |
| 13 | `hostname_hyphen_count` | Número de hífens do host | Caractere | `h.count('-')`; zero se o host estiver ausente. | A → 1 |
| 14 | `digit_count` | Número de dígitos | Caractere | Soma de `I(c.isdigit())` sobre `u`; usa a classificação Unicode do Python. | A → 6 |
| 15 | `special_char_count` | Número de caracteres não alfanuméricos | Caractere | Soma de `I(not c.isalnum())` sobre `u`; inclui espaços internos, separadores e pontuação. | A → 15 |
| 16 | `slash_count` | Número de barras | Caractere | `u.count('/')`; inclui as barras de `://` quando presentes. | A → 4 |
| 17 | `percent_encoded_count` | Número de escapes percentuais | Caractere | Conta correspondências não sobrepostas de `%[0-9A-Fa-f]{2}`, sem decodificar. | A → 1 |
| 18 | `digit_ratio` | Proporção de dígitos | Proporção | `digit_count / len(u)`; real em `[0, 1]`. A proteção para `len(u)=0` devolve `0.0`; a validação rejeita essa entrada. | A → 0,125 |
| 19 | `url_entropy` | Entropia de Shannon | Entropia | `−Σ p(c) log₂ p(c)`, com `p(c) = contagem(c)/len(u)`, sobre os caracteres distintos de `u`. Real não negativo em bits. A função auxiliar retorna `0.0` para texto vazio. | A → ≈ 4,679 |
| 20 | `max_consecutive_digits` | Maior sequência de dígitos | Caractere | Maior comprimento entre correspondências de `\d+`, ou zero. A classe Unicode `\d` tem semântica diferente de `isdigit()`. | A → 3 |
| 21 | `max_token_length` | Maior sequência alfanumérica ASCII | Caractere | Maior comprimento entre correspondências de `[A-Za-z0-9]+`, ou zero. | A → 7 |
| 22 | `has_https` | Esquema HTTPS | Binária | `I(scheme == 'https')`; ausência de esquema vale zero. | A → 1 |
| 23 | `has_ip_host` | Endereço IP como host | Binária | `I(ipaddress.ip_address(h) aceita h)`; considera IPv4 e IPv6; host vazio ou rejeitado vale zero. | B → 1 |
| 24 | `has_at_symbol` | Presença de arroba | Binária | `I('@' in u)`; vale em qualquer componente, inclusive fora de credenciais. | F → 1 |
| 25 | `has_explicit_port` | Porta explícita válida | Binária | Exige host, separador explícito após retirar credenciais, e `parsed.port` válido e não nulo. IPv6 entre colchetes usa `]:`; porta omitida, vazia, inválida ou fora de faixa vale zero. | A → 1 |
| 26 | `has_punycode` | Marcador Punycode no host | Binária | `I('xn--' in h.lower())`; procura substring em qualquer posição do host, sem validar IDNA. | C → 1 |
| 27 | `has_non_ascii` | Presença de caractere não ASCII | Binária | `I(∃ c em u: ord(c) > 127)`; opera antes de qualquer decodificação. | D → 1 |
| 28 | `has_hyphen_in_hostname` | Presença de hífen no host | Binária | `I('-' in h)`; host ausente vale zero. | A → 1 |
| 29 | `suspicious_term_count` | Número de termos suspeitos distintos | Termos | Soma das cinco posições seguintes; inteiro em `[0, 5]`. | E → 4 |
| 30 | `has_login_term` | Presença de `login` | Termos | `I('login' in u.lower())`. | A → 1 |
| 31 | `has_secure_term` | Presença de `secure` | Termos | `I('secure' in u.lower())`. | E → 1 |
| 32 | `has_verify_term` | Presença de `verify` | Termos | `I('verify' in u.lower())`. | E → 1 |
| 33 | `has_account_term` | Presença de `account` | Termos | `I('account' in u.lower())`. | E → 1 |
| 34 | `has_update_term` | Presença de `update` | Termos | `I('update' in u.lower())`. | E → 1 |

Todas as posições são montadas em `extract_lexical_features`. A profundidade, a entropia, as maiores sequências, a detecção de IP e a porta delegam respectivamente a `_path_depth`, `_shannon_entropy`, `_max_regex_match_length`, `_is_ip_address` e `_has_valid_explicit_port`. [Código](../src/features/lexical_features.py)

## Limitações

`login`, `secure`, `verify`, `account` e `update` são a lista completa. A busca é por substring em toda a URL, insensível a caixa e sem limites de palavras, decodificação percentual ou contagem de repetições. Termos podem ocorrer naturalmente em URLs legítimas. A contagem de subdomínios supõe dois rótulos finais e é imprecisa para sufixos compostos como `co.uk`. As características descrevem apenas o texto e os componentes interpretados pelo parser, sem consultar DNS, disponibilidade, conteúdo ou reputação do site.
