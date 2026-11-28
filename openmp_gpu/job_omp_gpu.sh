#!/bin/bash
#SBATCH --job-name=sir-omp-gpu
#SBATCH --partition=gpu-4-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=0-0:30
#SBATCH --output=sir-omp-gpu-%j.out
#SBATCH --error=sir-omp-gpu-%j.err


echo "Nó: $(hostname) | Início: $(date)"

# 1) Compilação ---------------------------------------------------------------------------
# A sequencial usa o mesmo GCC do job_sequencial.sh. Ele é descarregado antes de carregar o
# NVIDIA HPC SDK, como no job_cuda.sh.
module load compilers/gnu/14.2.0
gcc --version | head -n 1
gcc -O3 -std=c11 -Wall -o ../sequencial/sir_seq ../sequencial/sir_seq.c || exit 1
module unload compilers/gnu/14.2.0

module load compilers/nvidia/nvhpc/24.11
module list 2>&1
nvc --version | grep -m 1 '^nvc'
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader

# Arquitetura da GPU alocada: A100 = 8.0 -> cc80 (V100 = cc70; H100 e H200 = cc90).
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '.')
[[ $CC =~ ^[0-9]+$ ]] || CC=80

# Compila aqui, no nó da GPU: o nvc otimiza a parte da CPU para o processador da máquina em
# que compila (-tp=native), e o nó de login tem outro processador (docs/01, seção 1.5).
# -Minfo=mp lista o que foi gerado para a GPU: devem aparecer as linhas "Generating ... GPU
# kernel" das três regiões target (aquecimento, zerar 'proxima' e o laço de passo()).
FLAGS="-O3 -mp=gpu -gpu=cc$CC"
echo "Compilando: nvc $FLAGS -Minfo=mp"
nvc $FLAGS -Minfo=mp -o sir_omp_gpu sir_omp_gpu.c 2>&1 || exit 1
nvc $FLAGS -DCOPIA_POR_ITERACAO -o sir_omp_gpu_copia sir_omp_gpu.c || exit 1

# Na execução: aborta se não puder usar a GPU (em vez de rodar na CPU em silêncio) e carrega
# todo o código da GPU ao criar o contexto, e não no primeiro lançamento (dentro do cronômetro).
export OMP_TARGET_OFFLOAD=MANDATORY
export CUDA_MODULE_LOADING=EAGER

# 2) Testes de corretude, inclusive o 6 (CSV e imagem idênticos aos da sequencial) --------
bash ../sequencial/validar.sh ./sir_omp_gpu ../sequencial/sir_seq || exit 1
bash ../sequencial/validar.sh ./sir_omp_gpu_copia ../sequencial/sir_seq || exit 1

# Exemplo com série temporal (CSV) e imagem do estado final (PPM).
# Estado final esperado (igual ao da sequencial): S = 33136 | I = 11411 | R = 217597
mkdir -p resultados
./sir_omp_gpu 512 300 0.3 0.1 42 resultados/exemplo

# 3) Bateria (sem PREFIXO_SAIDA, para não medir gravação de arquivos) ---------------------
ITERACOES=500
REPETICOES=3
TAMANHOS="1024 2048 4096 8192 16384"
medir() { # uso: medir versao bloco N rep comando  -> uma linha do CSV (formato do job_cuda.sh)
    local versao=$1 bloco=$2 n=$3 rep=$4
    shift 4
    "$@" "$n" "$ITERACOES" | awk -F'[=:|]' -v v="$versao" -v b="$bloco" -v n="$n" -v it="$ITERACOES" -v r="$rep" '
        /^Estado final/       { s = $3 + 0; i = $5 + 0; rr = $7 + 0 }
        /^Tempo da simula/    { t = $NF + 0 }
        /^Tempo de transfer/  { c = $NF + 0 }
        END { printf "%s,%s,%d,%d,%d,%.6f,%s,%d,%d,%d\n", v, b, n, it, r, t, (c == "" ? "" : sprintf("%.6f", c)), s, i, rr }'
}
# bloco = auto: o tamanho das equipes (teams) e de threads é escolhido pelo runtime do OpenMP
ARQUIVO=resultados/tempos_omp_gpu.csv
echo "versao,bloco,n,iteracoes,repeticao,tempo_s,transferencia_s,s,i,r" > "$ARQUIVO"
for N in $TAMANHOS; do
    if [ "$N" -le 8192 ]; then
        medir sequencial - "$N" 1 ../sequencial/sir_seq >> "$ARQUIVO"
    fi
    for REP in $(seq 1 "$REPETICOES"); do
        medir omp_gpu auto "$N" "$REP" ./sir_omp_gpu >> "$ARQUIVO"
        medir omp_gpu_copia auto "$N" "$REP" ./sir_omp_gpu_copia >> "$ARQUIVO"
    done
done
cat "$ARQUIVO"

# Estado final: deve haver uma única combinação (S, I, R) por N, em todas as versões
echo "Estados finais distintos por N (esperado: 1 em cada):"
awk -F, 'NR > 1 { k[$3 "," $8 "," $9 "," $10] = 1 } END { for (x in k) { split(x, a, ","); q[a[1]]++ } for (n in q) print "N = " n ": " q[n] }' "$ARQUIVO" | sort -t '=' -k2 -n

# Médias das repetições e speedup sobre a sequencial deste nó, sem e com as transferências
echo "Médias (s) | versão, N, laço, transferência, laço + transferência, speedup (laço), speedup (total):"
awk -F, 'NR > 1 { c = $1 "," $3; t[c] += $6; x[c] += $7; q[c]++; if ($1 == "sequencial") seq[$3] = $6 }
    END { for (c in t) { split(c, a, ","); m = t[c] / q[c]; mx = x[c] / q[c]
              sl = (a[2] in seq) ? sprintf("%.1f", seq[a[2]] / m) : "-"
              st = (a[2] in seq) ? sprintf("%.1f", seq[a[2]] / (m + mx)) : "-"
              printf "%s,%s,%.6f,%.6f,%.6f,%s,%s\n", a[1], a[2], m, mx, m + mx, sl, st } }' "$ARQUIVO" |
    sort -t, -k2,2n -k1,1

# 4) Perfil da GPU (Nsight Systems), N = 8192: kernel, cópias (tempo e volume) e chamadas da
#    API. Em cuda_gpu_mem_size_sum, a versão residente deve mostrar cerca de uma grade em cada
#    sentido (mais as contagens de cada iteração); a _copia, três grades por iteração (duas
#    para a GPU e uma de volta).
if command -v nsys > /dev/null; then
    for v in sir_omp_gpu sir_omp_gpu_copia; do
        nsys profile --trace=cuda --sample=none --cpuctxsw=none --force-overwrite true \
            -o resultados/perfil_${v}_8192 ./$v 8192 "$ITERACOES" > /dev/null
        nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum,cuda_api_sum \
            --format csv --output resultados/perfil_${v}_8192 --force-overwrite true \
            resultados/perfil_${v}_8192.nsys-rep > /dev/null
        echo "--- $v (N = 8192): volume copiado entre CPU e GPU ---"
        cat resultados/perfil_${v}_8192_cuda_gpu_mem_size_sum.csv
    done
else
    echo "nsys não encontrado: perfil não gerado"
fi
ls resultados
echo "Fim: $(date)"
