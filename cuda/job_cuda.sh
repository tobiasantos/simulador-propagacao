#!/bin/bash
#SBATCH --job-name=sir-cuda
#SBATCH --partition=gpu-4-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=0-0:30
#SBATCH --output=sir-cuda-%j.out
#SBATCH --error=sir-cuda-%j.err
#
# Versão CUDA no NPAD (~4 min):
#   1) compila a CUDA com 4 formatos de bloco (a entrega usa 16 x 16; os outros são cópias
#      com só a linha dim3 threads trocada) e, para a comparação da issue #11, a OpenMP-GPU
#      do grupo com as flags do openmp_gpu/job_omp_gpu.sh
#   2) valida a CUDA contra a sequencial (validar.sh)
#   3) mede N = 1024 a 16384, 500 iterações, 3 repetições: CUDA (4 blocos) e OpenMP-GPU,
#      intercaladas, na mesma GPU -> resultados/tempos_cuda.csv
#   4) perfil nsys em N = 8192 da CUDA e da OpenMP-GPU: tempo de kernel x tempo de cópia e
#      configuração de lançamento (blocos, threads por bloco, registradores)
#      -> resultados/perfil_sir_cuda_8192_* e resultados/perfil_omp_gpu_8192_*
# A sequencial só é compilada, como referência do validar.sh: o speedup usa a linha de base
# do grupo (issue #6, sequencial/medicao_sequencial/tempos_sequencial.csv, amd-512).
# Submeter de dentro da pasta cuda/:   sbatch job_cuda.sh

echo "Nó: $(hostname) | Início: $(date)"

# 1) Compilação. A sequencial usa o mesmo GCC do job_sequencial.sh; ele é descarregado
#    antes do nvcc, que não aceita GCC acima do 13.
module load compilers/gnu/14.2.0
gcc --version | head -n 1
gcc -O3 -std=c11 -Wall -o ../sequencial/sir_seq ../sequencial/sir_seq.c || exit 1
module unload compilers/gnu/14.2.0

module load compilers/nvidia/nvhpc/24.11
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
nvcc --version | grep release
nvc --version | grep -m 1 '^nvc'
BLOCOS="16x16 8x8 32x8 32x32"
for b in $BLOCOS; do
    bx=${b%x*}; by=${b#*x}
    sed "s/dim3 threads(16, 16);/dim3 threads($bx, $by);/" sir_cuda.cu > cuda_$b.cu
    # -Xptxas -v: registradores e pilha ("stack frame") por thread do kernel
    nvcc -O3 -arch=sm_80 -Xptxas -v -o cuda_$b cuda_$b.cu || exit 1
    rm cuda_$b.cu
done
cp cuda_16x16 sir_cuda
nvc -O3 -mp=gpu -gpu=cc80 -o omp_gpu ../openmp_gpu/sir_omp_gpu.c || exit 1

export OMP_TARGET_OFFLOAD=MANDATORY  # aborta se a OpenMP não puder usar a GPU
# carrega o kernel ao criar o contexto, e não no primeiro lançamento (dentro do cronômetro)
export CUDA_MODULE_LOADING=EAGER

# 2) Testes de corretude, inclusive o 6 (CSV e imagem idênticos aos da sequencial)
bash ../sequencial/validar.sh ./sir_cuda ../sequencial/sir_seq || exit 1

# 3) Bateria (sem PREFIXO_SAIDA, para não medir gravação de arquivos)
ITERACOES=500
medir() { # uso: medir versao bloco N rep comando...  -> uma linha do CSV
    local versao=$1 bloco=$2 n=$3 rep=$4
    shift 4
    "$@" "$n" "$ITERACOES" | awk -F'[=:|]' -v v="$versao" -v b="$bloco" -v n="$n" -v it="$ITERACOES" -v r="$rep" '
        /^Estado final/       { s = $3 + 0; i = $5 + 0; rr = $7 + 0 }
        /^Tempo da simula/    { t = $NF + 0 }
        /^Tempo de transfer/  { c = $NF + 0 }
        END { printf "%s,%s,%d,%d,%d,%.6f,%s,%d,%d,%d\n", v, b, n, it, r, t, (c == "" ? "" : sprintf("%.6f", c)), s, i, rr }'
}
mkdir -p resultados
ARQUIVO=resultados/tempos_cuda.csv
echo "versao,bloco,n,iteracoes,repeticao,tempo_s,transferencia_s,s,i,r" > "$ARQUIVO"
for N in 1024 2048 4096 8192 16384; do
    for REP in 1 2 3; do
        for b in $BLOCOS; do
            medir cuda "$b" "$N" "$REP" ./cuda_$b >> "$ARQUIVO"
        done
        medir omp_gpu auto "$N" "$REP" ./omp_gpu >> "$ARQUIVO"
    done
done
cat "$ARQUIVO"

# Estado final: deve haver uma única combinação (S, I, R) por N, em todas as versões e blocos
echo "Estados finais distintos por N (esperado: 1 em cada):"
awk -F, 'NR > 1 { k[$3 "," $8 "," $9 "," $10] = 1 } END { for (x in k) { split(x, a, ","); q[a[1]]++ } for (n in q) print "N = " n ": " q[n] }' "$ARQUIVO" | sort -t= -k2 -n

# 4) Perfil da GPU (Nsight Systems) em N = 8192: separa kernel, cópias e chamadas da API
for v in sir_cuda omp_gpu; do
    pre=resultados/perfil_${v}_8192
    nsys profile --trace=cuda --sample=none --cpuctxsw=none --force-overwrite true \
        -o $pre ./$v 8192 "$ITERACOES" > /dev/null
    nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum,cuda_gpu_trace \
        --format csv --output $pre --force-overwrite true $pre.nsys-rep > /dev/null
    # do traço completo, guarda só o cabeçalho e os 3 primeiros lançamentos do kernel de passo
    T=${pre}_cuda_gpu_trace.csv
    { head -n 1 "$T"; grep -m 3 'passo' "$T"; } > ${pre}_lancamento.csv
    rm "$T"
    echo "--- $v: configuração de lançamento (GrdX/GrdY = blocos, BlkX/BlkY = threads por bloco, Reg/Trd = registradores)"
    cat ${pre}_lancamento.csv
done
ls resultados
echo "Fim: $(date)"
