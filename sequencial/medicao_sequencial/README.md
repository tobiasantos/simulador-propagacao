# Medição da versão sequencial no NPAD (linha de base)

Tempos de referência `T_seq(N)` para o speedup de todas as versões ([docs/07](../../docs/07-experimentos-e-metricas.md), seção 7.4).

## Ambiente

| Item | Valor |
|---|---|
| Data | 06/12/2026, 20:12–20:17 (BRT) |
| Job Slurm | 2317565 (`job_sequencial.sh`), COMPLETED, 5 min 07 s |
| Partição / nó | `amd-512` / `r2n20`, nó exclusivo (`--exclusive`) |
| Processador | AMD EPYC 7713 64-Core Processor |
| Módulo | `compilers/gnu/14.2.0` |
| Compilador | GCC 14.2.0, `gcc -O3 -std=c11 -Wall` (compilado no próprio nó, sem `-march=native`) |

## Validação

`validar.sh` no nó de computação: os 5 testes passaram (determinismo, conservação, frente determinística, anel determinístico e sem transmissão).

Exemplo `./sir_seq 512 300 0.3 0.1 42`: `Estado final: S = 33136 | I = 11411 | R = 217597`, igual ao valor esperado no [docs/03](../../docs/03-versao-sequencial.md) (seção 3.9).

## Tempos (500 iterações, 3 repetições)

| N | Média (s) | Desvio-padrão (s) | Mínimo (s) | Máximo (s) | Desvio relativo | Razão para o N anterior |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 1,162466 | 0,010498 | 1,150469 | 1,169971 | 0,90% | — |
| 2048 | 4,749014 | 0,001022 | 4,748030 | 4,750070 | 0,02% | 4,09 |
| 4096 | 19,115923 | 0,000977 | 19,114888 | 19,116828 | 0,01% | 4,03 |
| 8192 | 76,607452 | 0,016837 | 76,594714 | 76,626541 | 0,02% | 4,01 |

O tempo cresce cerca de 4× a cada vez que N dobra, como esperado para um trabalho proporcional a N². A variação entre repetições ficou abaixo de 1%.

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `tempos_sequencial.csv` | tempos por repetição, no formato do docs/07 (`versao,n,iteracoes,processos,threads,repeticao,tempo_s`) |
| `exemplo_serie.csv` | série S, I, R por iteração do exemplo 512 × 512, 300 iterações |
| `exemplo_final.ppm` | imagem do estado final do exemplo (ignorada pelo `.gitignore`, que exclui `*.ppm`) |
| `sir-seq-2317565.log` | saída completa do job (o `.out` do Slurm, renomeado para não ser ignorado pelo `.gitignore`); a saída de erro (`.err`) veio vazia |
