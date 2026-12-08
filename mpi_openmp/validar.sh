#!/bin/bash
#SBATCH --job-name=sir-mpi-omp
#SBATCH --partition=amd-512
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4          # P: processos MPI por nó
#SBATCH --cpus-per-task=8            # T: threads OpenMP por processo
#SBATCH --hint=compute_bound         # 1 thread por núcleo físico
#SBATCH --exclusive
#SBATCH --time=0-0:30
#SBATCH --output=sir-mpi-omp-%j.out
#SBATCH --error=sir-mpi-omp-%j.err
#
# Versão MPI + OpenMP no NPAD: compila, valida, gera um exemplo e mede os tempos.
# Submeter de dentro da pasta mpi_openmp/:   sbatch job_mpi_omp.sh
#
# Para varrer configurações, submeta um job por combinação (as opções do sbatch na
# linha de comando substituem as do script):
#   for P in 1 2 4 8; do for T in 1 2 4 8 16; do
#       sbatch --ntasks-per-node=$P --cpus-per-task=$T job_mpi_omp.sh
#   done; done
#
# --exclusive reserva o nó inteiro para que outros jobs não interfiram na medição.
# --time está no formato dias-horas:minutos; ajuste após o primeiro teste.

# 0) Este script deve ser SUBMETIDO (sbatch), não executado direto no nó de login:
#    as variáveis SLURM_* não existem fora de um job e a biblioteca xpmem do Open MPI
#    só está disponível nos nós de computação.
if [ -z "$SLURM_JOB_ID" ]; then
    echo "Erro: execute com 'sbatch job_mpi_omp.sh' (não com ./job_mpi_omp.sh)."
    exit 1
fi

# 1) Ambiente: mesmos módulos usados na versão sequencial (GCC 14.2.0) + Open MPI
module load compilers/gnu/14.2.0
module load libraries/openmpi/5.0.10-gnu14-ucxmt
echo "Nó: $(hostname) | Início: $(date)"
which mpicc && mpicc --version | head -n 1

P=$SLURM_NTASKS
T=$SLURM_CPUS_PER_TASK
echo "Configuração: P = $P processos MPI x T = $T threads OpenMP"

export OMP_NUM_THREADS=$T
export OMP_PLACES=cores
export OMP_PROC_BIND=close

# Lançador: o Slurm informa ao mpirun quantos processos usar (não precisa de -np);
# cada processo recebe T núcleos. Se --map-by slot:PE=... não for aceito pelo Open MPI
# carregado, troque por:  LANCADOR="srun --cpus-per-task=$T"
LANCADOR="mpirun --map-by slot:PE=$T --bind-to core --report-bindings"

# 2) Compilação (no próprio nó de computação, sem -march=native, mesmo -O3 do sequencial)
mpicc -O3 -std=c11 -Wall -fopenmp -o sir_mpi_omp sir_mpi_omp.c || exit 1

# 3) Testes de corretude e comparação com a versão sequencial (já compilada em ../sequencial)
if [ ! -x ../sequencial/sir_seq ]; then
    echo "Erro: compile ../sequencial/sir_seq antes (referência para a validação)."
    exit 1
fi
bash ../sequencial/validar.sh "$LANCADOR ./sir_mpi_omp" ../sequencial/sir_seq || exit 1

# 4) Execução de exemplo com série temporal (CSV) e imagem do estado final (PPM)
mkdir -p resultados
$LANCADOR ./sir_mpi_omp 512 300 0.3 0.1 42 resultados/exemplo
# Referência: S = 33136 | I = 11411 | R = 217597

# 4b) Compara os arquivos de resultado das duas versões (../sequencial/resultados x resultados):
#     exemplo_serie.csv e exemplo_final.ppm devem ser idênticos byte a byte.
bash ../sequencial/validar.sh --comparar ../sequencial/resultados resultados || exit 1

# 5) Tempos (sem gravar arquivos, para não medir E/S).
#    - tempos_mpi_omp.csv:  formato comum (docs/07)
#    - overhead_mpi_omp.csv: tempo de cálculo e de comunicação (máx/mín entre processos),
#      para a análise de overhead de comunicação e de balanceamento de carga
ITERACOES=500
REPETICOES=3
ARQUIVO=resultados/tempos_mpi_omp.csv
ARQUIVO_OVH=resultados/overhead_mpi_omp.csv
[ -f "$ARQUIVO" ] || echo "versao,n,iteracoes,processos,threads,repeticao,tempo_s" > "$ARQUIVO"
[ -f "$ARQUIVO_OVH" ] || echo "versao,n,iteracoes,processos,threads,repeticao,calculo_max_s,calculo_min_s,comunicacao_max_s,comunicacao_min_s" > "$ARQUIVO_OVH"
for N in 1024 2048 4096 8192; do
    for REP in $(seq 1 "$REPETICOES"); do
        SAIDA=$($LANCADOR ./sir_mpi_omp "$N" "$ITERACOES" 2>> "sir-mpi-omp-bindings-${SLURM_JOB_ID}.log")
        TEMPO=$(echo "$SAIDA" | awk '/^Tempo/ { print $NF }')
        CALC=$(echo "$SAIDA" | awk '/^Cálculo/ { print $5 "," $9 }')
        COM=$(echo "$SAIDA" | awk '/^Comunicação/ { print $5 "," $9 }')
        echo "mpi_openmp,$N,$ITERACOES,$P,$T,$REP,$TEMPO" >> "$ARQUIVO"
        echo "mpi_openmp,$N,$ITERACOES,$P,$T,$REP,$CALC,$COM" >> "$ARQUIVO_OVH"
    done
done
cat "$ARQUIVO"
cat "$ARQUIVO_OVH"
echo "Fim: $(date)"
