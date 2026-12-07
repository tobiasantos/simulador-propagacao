/*
 * sir_cuda.cu - Simulador de propagação de infecção em grade (modelo SIR)
 * Versão CUDA do Projeto Final de Computação de Alto Desempenho (DIM1116).
 *
 * Feita a partir de sequencial/sir_seq.c. Todo trecho alterado ou novo tem o
 * comentário [CUDA]; o resto é igual ao da versão sequencial.
 *
 * Cada célula de uma grade N x N está em um de três estados:
 *     SUSCETIVEL (S)  ->  INFECTADO (I)  ->  RECUPERADO (R)
 *
 * A cada iteração, todas as células são atualizadas "ao mesmo tempo", olhando
 * apenas para o estado da iteração anterior (buffer duplo, como na difusão de calor):
 *   - S vira I com probabilidade 1 - (1 - beta)^k, onde k = número de vizinhas
 *     infectadas (vizinhança de Moore: as 8 células ao redor);
 *   - I vira R com probabilidade gama;
 *   - R não muda.
 *
 * [CUDA] Compilar:  nvcc -O3 -arch=sm_80 -o sir_cuda sir_cuda.cu
 * [CUDA] Executar:  ./sir_cuda N ITERACOES [BETA] [GAMA] [SEMENTE] [PREFIXO_SAIDA]
 * Exemplo:   ./sir_cuda 512 300 0.3 0.1 42 resultado
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <cuda_runtime.h> /* [CUDA] */

enum { SUSCETIVEL = 0, INFECTADO = 1, RECUPERADO = 2 };

typedef struct {
    int n;                   /* lado da grade (N x N células)                 */
    int iteracoes;           /* número de iterações simuladas                  */
    double beta;             /* prob. de transmissão por vizinha infectada     */
    double gama;             /* prob. de recuperação por iteração              */
    uint64_t semente;        /* semente do gerador pseudoaleatório             */
    double prob_infeccao[9]; /* prob_infeccao[k] = 1 - (1 - beta)^k, k = 0..8  */
} Parametros;

/* ------------------------------------------------------------------------
 * Gerador pseudoaleatório SEM ESTADO, baseado em hash.
 * O sorteio depende apenas de (semente, iteração, linha, coluna), e não da
 * ordem em que as células são processadas. Por isso as versões paralelas
 * conseguem reproduzir EXATAMENTE o resultado desta versão, desde que usem
 * estas mesmas funções com as coordenadas GLOBAIS da célula (base 0).
 * [CUDA] __device__: funções chamadas pelo kernel, executadas na GPU.
 * ---------------------------------------------------------------------- */
__device__ static uint64_t misturar(uint64_t x) /* função de mistura do splitmix64 */
{
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

/* Número uniforme em [0, 1). */
__device__ static double aleatorio(uint64_t semente, int iteracao, int linha, int coluna)
{
    uint64_t x = misturar(semente ^ (uint64_t)iteracao);
    x = misturar(x ^ (uint64_t)linha);
    x = misturar(x ^ (uint64_t)coluna);
    return (double)(x >> 11) / 9007199254740992.0; /* 53 bits aleatórios / 2^53 */
}

/* ------------------------------------------------------------------------
 * A grade é guardada em um vetor de (N + 2) x (N + 2) bytes: em volta das
 * N x N células existe uma BORDA FANTASMA de 1 célula, sempre SUSCETIVEL e
 * nunca atualizada. Ela representa "fora do mapa" (onde não há infectados) e
 * dispensa testes de limite no laço principal. A célula (i, j) do domínio,
 * com 1 <= i, j <= N, fica na posição i * (N + 2) + j.
 * ---------------------------------------------------------------------- */
__device__ static int vizinhas_infectadas(const unsigned char *grade, int largura, int i, int j)
{
    int k = 0;
    for (int di = -1; di <= 1; di++)
        for (int dj = -1; dj <= 1; dj++)
            if ((di != 0 || dj != 0) && grade[(size_t)(i + di) * largura + (j + dj)] == INFECTADO)
                k++;
    return k;
}

/* [CUDA] Uma iteração (um "superpasso" BSP), executada na GPU.
 * Os dois laços (i, j) da função passo() da versão sequencial viram uma grid 2D:
 * cada thread atualiza uma célula, lendo somente 'atual' e escrevendo somente em
 * 'proxima'. A contagem de S, I e R (agregação global) é somada primeiro dentro
 * do bloco e depois acumulada em 'contagem', na memória da GPU.
 * A tabela prob_infeccao chega por um ponteiro para a memória da GPU ('prob'), e não
 * pela struct 'p': como o índice k só é conhecido durante a execução, ler
 * p.prob_infeccao[k] obrigava o compilador a copiar a struct inteira (104 bytes) para
 * a memória local de cada thread, e o kernel ficava 3,5 vezes mais lento. */
__global__ void passo(const unsigned char *atual, unsigned char *proxima,
                      Parametros p, const double *prob, int iteracao,
                      unsigned long long *contagem)
{
    /* [CUDA] linha e coluna da célula desta thread (1..n, por causa da borda) */
    const int i = blockIdx.y * blockDim.y + threadIdx.y + 1;
    const int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int n = p.n, largura = n + 2;
    int estado = -1; /* [CUDA] -1: thread fora da grade, não conta em nenhum estado */

    /* [CUDA] descarta as threads que passam da grade no último bloco */
    if (i <= n && j <= n) {
        const size_t id = (size_t)i * largura + j;
        estado = atual[id];

        if (estado == SUSCETIVEL) {
            const int k = vizinhas_infectadas(atual, largura, i, j);
            if (k > 0 && aleatorio(p.semente, iteracao, i - 1, j - 1) < prob[k]) /* [CUDA] */
                estado = INFECTADO;
        } else if (estado == INFECTADO) {
            if (aleatorio(p.semente, iteracao, i - 1, j - 1) < p.gama)
                estado = RECUPERADO;
        }

        proxima[id] = (unsigned char)estado;
    }

    /* [CUDA] contagem do bloco: __syncthreads_count é uma barreira, como o
     * __syncthreads(), que também devolve em quantas threads do bloco a
     * condição foi verdadeira. Todas as threads do bloco precisam chegar aqui,
     * por isso as que estão fora da grade não saem antes (sem return). */
    const int s = __syncthreads_count(estado == SUSCETIVEL);
    const int inf = __syncthreads_count(estado == INFECTADO);
    const int r = __syncthreads_count(estado == RECUPERADO);

    /* [CUDA] uma thread por bloco soma o resultado do bloco no total da grade.
     * atomicAdd: vários blocos somam no mesmo endereço sem perder valores. */
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        atomicAdd(&contagem[SUSCETIVEL], (unsigned long long)s);
        atomicAdd(&contagem[INFECTADO], (unsigned long long)inf);
        atomicAdd(&contagem[RECUPERADO], (unsigned long long)r);
    }
}

static double agora(void) /* relógio de parede, em segundos */
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* Série temporal: uma linha por iteração (a iteração 0 é o estado inicial). */
static int salvar_csv(const char *arquivo, const long long *serie, int iteracoes)
{
    FILE *f = fopen(arquivo, "w");
    if (!f)
        return -1;
    fprintf(f, "iteracao,suscetiveis,infectados,recuperados\n");
    for (int t = 0; t <= iteracoes; t++)
        fprintf(f, "%d,%lld,%lld,%lld\n", t, serie[3 * t], serie[3 * t + 1], serie[3 * t + 2]);
    return fclose(f);
}

/* Imagem do estado final (PPM colorido): S = cinza claro, I = vermelho, R = azul. */
static int salvar_ppm(const char *arquivo, const unsigned char *grade, int n)
{
    static const unsigned char cor[3][3] = {{230, 230, 230}, {200, 30, 30}, {40, 90, 200}};
    FILE *f = fopen(arquivo, "wb");
    if (!f)
        return -1;
    fprintf(f, "P6\n%d %d\n255\n", n, n);
    for (int i = 1; i <= n; i++)
        for (int j = 1; j <= n; j++)
            fwrite(cor[grade[(size_t)i * (n + 2) + j]], 1, 3, f);
    return fclose(f);
}

static void uso(const char *programa)
{
    fprintf(stderr,
            "Uso: %s N ITERACOES [BETA] [GAMA] [SEMENTE] [PREFIXO_SAIDA]\n"
            "  N              lado da grade (N x N células), N >= 1\n"
            "  ITERACOES      número de iterações, >= 0\n"
            "  BETA           prob. de transmissão por vizinha infectada, em [0, 1] (padrão: 0.3)\n"
            "  GAMA           prob. de recuperação por iteração, em [0, 1] (padrão: 0.1)\n"
            "  SEMENTE        semente do gerador pseudoaleatório (padrão: 42)\n"
            "  PREFIXO_SAIDA  se informado, grava PREFIXO_serie.csv e PREFIXO_final.ppm\n",
            programa);
}

int main(int argc, char **argv)
{
    if (argc < 3 || argc > 7) {
        uso(argv[0]);
        return EXIT_FAILURE;
    }

    Parametros p;
    p.n = atoi(argv[1]);
    p.iteracoes = atoi(argv[2]);
    p.beta = (argc > 3) ? atof(argv[3]) : 0.3;
    p.gama = (argc > 4) ? atof(argv[4]) : 0.1;
    p.semente = (argc > 5) ? strtoull(argv[5], NULL, 10) : 42;
    const char *prefixo = (argc > 6) ? argv[6] : NULL;

    if (p.n < 1 || p.iteracoes < 0 || p.beta < 0.0 || p.beta > 1.0 || p.gama < 0.0 || p.gama > 1.0) {
        fprintf(stderr, "Erro: parâmetros inválidos.\n");
        uso(argv[0]);
        return EXIT_FAILURE;
    }

    /* Cada vizinha infectada transmite, de forma independente, com prob. beta:
       P(não ser infectada por nenhuma das k vizinhas) = (1 - beta)^k.
       [CUDA] A tabela é calculada aqui, na CPU, e vai pronta para a GPU (d_prob),
       como pede o docs/02, seção 2.4. */
    double escapa = 1.0;
    for (int k = 0; k <= 8; k++) {
        p.prob_infeccao[k] = 1.0 - escapa;
        escapa *= 1.0 - p.beta;
    }

    const int n = p.n, largura = n + 2;
    const size_t total = (size_t)largura * largura;
    /* [CUDA] conversões (unsigned char *) e (long long *): o nvcc compila como C++ */
    unsigned char *atual = (unsigned char *)calloc(total, 1); /* calloc zera: tudo SUSCETIVEL, inclusive a borda */
    long long *serie = (long long *)malloc(3 * ((size_t)p.iteracoes + 1) * sizeof(long long));

    /* [CUDA] as duas grades, a série de contagens e a tabela de probabilidades na GPU (prefixo d_) */
    unsigned char *d_atual = NULL, *d_proxima = NULL;
    unsigned long long *d_serie = NULL;
    double *d_prob = NULL;
    cudaMalloc((void **)&d_atual, total);
    cudaMalloc((void **)&d_proxima, total);
    cudaMalloc((void **)&d_serie, 3 * ((size_t)p.iteracoes + 1) * sizeof(unsigned long long));
    cudaMalloc((void **)&d_prob, sizeof p.prob_infeccao);

    if (!atual || !serie || !d_atual || !d_proxima || !d_serie || !d_prob) {
        fprintf(stderr, "Erro: memória insuficiente para N = %d.\n", n);
        return EXIT_FAILURE;
    }

    /* Condição inicial: um único "paciente zero" no centro da grade. */
    const int centro = n / 2; /* coordenada global, base 0 */
    atual[(size_t)(centro + 1) * largura + (centro + 1)] = INFECTADO;
    serie[SUSCETIVEL] = (long long)n * n - 1;
    serie[INFECTADO] = 1;
    serie[RECUPERADO] = 0;

    /* [CUDA] grid 2D no formato da grade: blocos de 16 x 16 = 256 threads e
     * blocos suficientes para cobrir N x N, arredondando para cima */
    dim3 threads(16, 16);
    dim3 blocos((n + threads.x - 1) / threads.x, (n + threads.y - 1) / threads.y);

    /* [CUDA] cópia CPU -> GPU: a grade inicial vai para d_atual e a tabela para d_prob;
     * d_proxima e a série são zeradas direto na GPU (bordas de d_proxima = SUSCETIVEL) */
    const double inicio_copia = agora();
    cudaMemcpy(d_atual, atual, total, cudaMemcpyHostToDevice);
    cudaMemcpy(d_prob, p.prob_infeccao, sizeof p.prob_infeccao, cudaMemcpyHostToDevice);
    cudaMemset(d_proxima, 0, total);
    cudaMemset(d_serie, 0, 3 * ((size_t)p.iteracoes + 1) * sizeof(unsigned long long));
    const double fim_copia = agora();

    /* Laço principal: somente ele é cronometrado.
     * [CUDA] As grades ficam na GPU o tempo todo: nenhum dado é copiado dentro do
     * laço. Cada iteração soma suas contagens na própria linha da série
     * (d_serie[3 * (t + 1)]), que só volta para a CPU no final. */
    const double inicio = agora();
    for (int t = 0; t < p.iteracoes; t++) {
        passo<<<blocos, threads>>>(d_atual, d_proxima, p, d_prob, t, &d_serie[3 * ((size_t)t + 1)]);
        unsigned char *troca = d_atual; /* [CUDA] troca só os ponteiros da GPU */
        d_atual = d_proxima;
        d_proxima = troca;
    }
    cudaDeviceSynchronize(); /* [CUDA] os kernels são assíncronos: espera o último terminar */
    const double tempo = agora() - inicio;

    /* [CUDA] um kernel que falha não para o programa: confere o erro uma vez,
     * para não imprimir tempo e contagens de uma simulação que não rodou */
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "Erro CUDA: %s\n", cudaGetErrorString(err));
        return EXIT_FAILURE;
    }

    /* [CUDA] cópia GPU -> CPU: grade final (para a imagem) e série (para as contagens e o CSV) */
    const double inicio_volta = agora();
    cudaMemcpy(atual, d_atual, total, cudaMemcpyDeviceToHost);
    cudaMemcpy(&serie[3], &d_serie[3], 3 * (size_t)p.iteracoes * sizeof(long long),
               cudaMemcpyDeviceToHost);
    const double tempo_copia = (fim_copia - inicio_copia) + (agora() - inicio_volta);

    const long long *ultimo = &serie[3 * (size_t)p.iteracoes];
    printf("Simulação SIR em grade - versão CUDA\n"); /* [CUDA] */
    printf("Grade: %d x %d | Iterações: %d\n", n, n, p.iteracoes);
    printf("Parâmetros: beta = %g | gama = %g | semente = %llu\n", p.beta, p.gama,
           (unsigned long long)p.semente);
    printf("Estado final: S = %lld | I = %lld | R = %lld\n", ultimo[SUSCETIVEL],
           ultimo[INFECTADO], ultimo[RECUPERADO]);
    printf("Tempo da simulação (s): %.6f\n", tempo);
    printf("Tempo de transferência CPU<->GPU (s): %.6f\n", tempo_copia); /* [CUDA] docs/07, 7.1 */

    int status = EXIT_SUCCESS;
    if (prefixo) {
        char arquivo[1024];
        snprintf(arquivo, sizeof arquivo, "%s_serie.csv", prefixo);
        if (salvar_csv(arquivo, serie, p.iteracoes) == 0) {
            printf("Arquivo gerado: %s\n", arquivo);
        } else {
            fprintf(stderr, "Erro ao gravar %s\n", arquivo);
            status = EXIT_FAILURE;
        }
        snprintf(arquivo, sizeof arquivo, "%s_final.ppm", prefixo);
        if (salvar_ppm(arquivo, atual, n) == 0) {
            printf("Arquivo gerado: %s\n", arquivo);
        } else {
            fprintf(stderr, "Erro ao gravar %s\n", arquivo);
            status = EXIT_FAILURE;
        }
    }

    free(atual);
    free(serie);
    cudaFree(d_atual);   /* [CUDA] */
    cudaFree(d_proxima); /* [CUDA] */
    cudaFree(d_serie);   /* [CUDA] */
    cudaFree(d_prob);    /* [CUDA] */
    return status;
}
