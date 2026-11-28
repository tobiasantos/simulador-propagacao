/*
 * sir_mpi_omp.c - Simulador de propagação de infecção em grade (modelo SIR)
 * Versão MPI + OpenMP do Projeto Final de Computação de Alto Desempenho (DIM1116).
 * Derivada de sequencial/sir_seq.c, seguindo docs/04-versao-mpi-openmp.md.
 *
 * - MPI (memória distribuída): decomposição 1D por linhas. Cada um dos P processos
 *   fica com um bloco de linhas consecutivas, com uma linha de halo em cima e outra
 *   embaixo (as linhas fantasmas da versão sequencial).
 * - OpenMP (memória compartilhada): dentro de cada processo, as linhas do bloco são
 *   divididas entre T threads.
 * - Agregação global: as contagens S, I e R de cada processo são somadas com MPI_Reduce.
 *
 * Compilar:  mpicc -O3 -std=c11 -Wall -fopenmp -o sir_mpi_omp sir_mpi_omp.c
 * Executar:  OMP_NUM_THREADS=2 mpirun -np 2 ./sir_mpi_omp N ITERACOES [BETA] [GAMA] [SEMENTE] [PREFIXO_SAIDA]
 * Exemplo:   OMP_NUM_THREADS=2 mpirun -np 2 ./sir_mpi_omp 512 300 0.3 0.1 42 teste
 */
#define _POSIX_C_SOURCE 199309L /* para clock_gettime */

#include <mpi.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
 * Gerador pseudoaleatório SEM ESTADO, baseado em hash (inalterado).
 * O sorteio depende apenas de (semente, iteração, linha, coluna) GLOBAIS.
 * ---------------------------------------------------------------------- */
static uint64_t misturar(uint64_t x) /* função de mistura do splitmix64 */
{
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

/* Número uniforme em [0, 1). */
static double aleatorio(uint64_t semente, int iteracao, int linha, int coluna)
{
    uint64_t x = misturar(semente ^ (uint64_t)iteracao);
    x = misturar(x ^ (uint64_t)linha);
    x = misturar(x ^ (uint64_t)coluna);
    return (double)(x >> 11) / 9007199254740992.0; /* 53 bits aleatórios / 2^53 */
}

/* ------------------------------------------------------------------------
 * A grade LOCAL tem (linhas + 2) x (N + 2) bytes. A linha local i
 * (1 <= i <= linhas) corresponde à linha global inicio + i - 1. As linhas 0 e
 * linhas + 1 são os halos; as colunas 0 e N + 1 são fantasmas (sempre S).
 * ---------------------------------------------------------------------- */
static int vizinhas_infectadas(const unsigned char *grade, int largura, int i, int j)
{
    int k = 0;
    for (int di = -1; di <= 1; di++)
        for (int dj = -1; dj <= 1; dj++)
            if ((di != 0 || dj != 0) && grade[(size_t)(i + di) * largura + (j + dj)] == INFECTADO)
                k++;
    return k;
}

/* Troca de halos. Com MPI_PROC_NULL a comunicação com um vizinho inexistente não
 * faz nada: o halo de cima do processo 0 e o de baixo do último continuam S. */
static void trocar_halos(unsigned char *g, int linhas, int largura, int cima, int baixo)
{
    /* envia a 1ª linha real para cima e recebe o halo de baixo */
    MPI_Sendrecv(&g[(size_t)1 * largura], largura, MPI_UNSIGNED_CHAR, cima, 0,
                 &g[(size_t)(linhas + 1) * largura], largura, MPI_UNSIGNED_CHAR, baixo, 0,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    /* envia a última linha real para baixo e recebe o halo de cima */
    MPI_Sendrecv(&g[(size_t)linhas * largura], largura, MPI_UNSIGNED_CHAR, baixo, 1,
                 &g[0], largura, MPI_UNSIGNED_CHAR, cima, 1,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
}

/* Uma iteração (um "superpasso" BSP) sobre as linhas deste processo: lê somente
 * 'atual', escreve somente em 'proxima' e conta os estados LOCAIS. */
static void passo(const unsigned char *atual, unsigned char *proxima, const Parametros *p,
                  int linhas, int inicio, int iteracao, long long contagem[3])
{
    const int n = p->n, largura = n + 2;
    long long s = 0, inf = 0, r = 0;

    #pragma omp parallel for reduction(+ : s, inf, r) schedule(static)
    for (int i = 1; i <= linhas; i++) {
        const int linha_global = inicio + i - 1;
        for (int j = 1; j <= n; j++) {
            const size_t id = (size_t)i * largura + j;
            unsigned char estado = atual[id];

            if (estado == SUSCETIVEL) {
                const int k = vizinhas_infectadas(atual, largura, i, j);
                if (k > 0 && aleatorio(p->semente, iteracao, linha_global, j - 1) < p->prob_infeccao[k])
                    estado = INFECTADO;
            } else if (estado == INFECTADO) {
                if (aleatorio(p->semente, iteracao, linha_global, j - 1) < p->gama)
                    estado = RECUPERADO;
            }

            proxima[id] = estado;
            if (estado == SUSCETIVEL)
                s++;
            else if (estado == INFECTADO)
                inf++;
            else
                r++;
        }
    }
    contagem[SUSCETIVEL] = s;
    contagem[INFECTADO] = inf;
    contagem[RECUPERADO] = r;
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
            "  N              lado da grade (N x N células), N >= nº de processos MPI\n"
            "  ITERACOES      número de iterações, >= 0\n"
            "  BETA           prob. de transmissão por vizinha infectada, em [0, 1] (padrão: 0.3)\n"
            "  GAMA           prob. de recuperação por iteração, em [0, 1] (padrão: 0.1)\n"
            "  SEMENTE        semente do gerador pseudoaleatório (padrão: 42)\n"
            "  PREFIXO_SAIDA  se informado, grava PREFIXO_serie.csv e PREFIXO_final.ppm\n"
            "  Threads por processo: variável de ambiente OMP_NUM_THREADS\n",
            programa);
}

int main(int argc, char **argv)
{
    int nivel, rank, nprocs;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &nivel); /* só a thread mestre chama MPI */
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    /* Todos os processos leem os mesmos argumentos (e saem juntos se forem inválidos);
       só o processo 0 imprime e grava arquivos. */
    if (argc < 3 || argc > 7) {
        if (rank == 0)
            uso(argv[0]);
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    Parametros p;
    p.n = atoi(argv[1]);
    p.iteracoes = atoi(argv[2]);
    p.beta = (argc > 3) ? atof(argv[3]) : 0.3;
    p.gama = (argc > 4) ? atof(argv[4]) : 0.1;
    p.semente = (argc > 5) ? strtoull(argv[5], NULL, 10) : 42;
    const char *prefixo = (argc > 6) ? argv[6] : NULL;

    if (p.n < 1 || p.iteracoes < 0 || p.beta < 0.0 || p.beta > 1.0 || p.gama < 0.0 || p.gama > 1.0 ||
        p.n < nprocs) { /* cada processo precisa de pelo menos uma linha */
        if (rank == 0) {
            fprintf(stderr, "Erro: parâmetros inválidos (é preciso N >= nº de processos).\n");
            uso(argv[0]);
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    /* Cada vizinha infectada transmite, de forma independente, com prob. beta:
       P(não ser infectada por nenhuma das k vizinhas) = (1 - beta)^k. */
    double escapa = 1.0;
    for (int k = 0; k <= 8; k++) {
        p.prob_infeccao[k] = 1.0 - escapa;
        escapa *= 1.0 - p.beta;
    }

    const int n = p.n, largura = n + 2;

    /* Divisão das linhas entre os processos. */
    const int base = n / nprocs, resto = n % nprocs;
    const int linhas = base + (rank < resto ? 1 : 0);                /* linhas deste processo */
    const int inicio = rank * base + (rank < resto ? rank : resto);   /* 1ª linha global (base 0) */

    /* Bloco local com halo. */
    const size_t total_local = (size_t)(linhas + 2) * largura;
    unsigned char *atual = calloc(total_local, 1); /* tudo S, inclusive halos e bordas */
    unsigned char *proxima = calloc(total_local, 1);
    long long *serie = NULL; /* a série completa só existe no processo 0 */
    if (rank == 0)
        serie = malloc(3 * ((size_t)p.iteracoes + 1) * sizeof(long long));
    if (!atual || !proxima || (rank == 0 && !serie)) {
        fprintf(stderr, "Erro (processo %d): memória insuficiente para N = %d.\n", rank, n);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    /* Condição inicial: um único "paciente zero" no centro da grade (coordenada global);
       só o processo dono da linha o coloca. */
    const int centro = n / 2; /* coordenada global, base 0 */
    if (centro >= inicio && centro < inicio + linhas)
        atual[(size_t)(centro - inicio + 1) * largura + (centro + 1)] = INFECTADO;
    if (rank == 0) {
        serie[SUSCETIVEL] = (long long)n * n - 1;
        serie[INFECTADO] = 1;
        serie[RECUPERADO] = 0;
    }

    /* Vizinhos (MPI_PROC_NULL nas pontas). */
    const int cima = (rank > 0) ? rank - 1 : MPI_PROC_NULL;
    const int baixo = (rank < nprocs - 1) ? rank + 1 : MPI_PROC_NULL;

    /* Laço principal: somente ele é cronometrado. Além do tempo total, cada processo
       acumula o tempo de comunicação (trocar_halos + MPI_Reduce) e o de cálculo (passo). */
    double t_comunicacao = 0.0, t_calculo = 0.0;
    MPI_Barrier(MPI_COMM_WORLD);
    const double inicio_tempo = MPI_Wtime();
    for (int t = 0; t < p.iteracoes; t++) {
        long long local[3], global[3];
        double t0 = MPI_Wtime();
        trocar_halos(atual, linhas, largura, cima, baixo); /* na grade 'atual', antes do cálculo */
        double t1 = MPI_Wtime();
        passo(atual, proxima, &p, linhas, inicio, t, local);
        double t2 = MPI_Wtime();
        MPI_Reduce(local, global, 3, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        double t3 = MPI_Wtime();
        if (rank == 0)
            memcpy(&serie[3 * ((size_t)t + 1)], global, sizeof global);
        t_comunicacao += (t1 - t0) + (t3 - t2);
        t_calculo += t2 - t1;

        unsigned char *troca = atual; /* o novo estado passa a ser o atual */
        atual = proxima;
        proxima = troca;
    }
    MPI_Barrier(MPI_COMM_WORLD);
    const double tempo = MPI_Wtime() - inicio_tempo; /* o processo 0 imprime */

    /* Métricas de overhead e balanceamento (docs/07). */
    double calc_max, calc_min, com_max, com_min;
    MPI_Reduce(&t_calculo, &calc_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_calculo, &calc_min, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_comunicacao, &com_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_comunicacao, &com_min, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);

    /* Grade completa no processo 0 para a imagem: MPI_Gatherv só se houver
       PREFIXO_SAIDA, fora da região cronometrada. */
    unsigned char *grade_total = NULL;
    if (prefixo) {
        int *qtd = NULL, *desl = NULL;
        if (rank == 0) {
            qtd = malloc((size_t)nprocs * sizeof(int));
            desl = malloc((size_t)nprocs * sizeof(int));
            grade_total = calloc((size_t)largura * largura, 1);
            if (!qtd || !desl || !grade_total) {
                fprintf(stderr, "Erro: memória insuficiente para a grade final.\n");
                MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
            }
            for (int q = 0; q < nprocs; q++) {
                int linhas_q = base + (q < resto ? 1 : 0);
                int inicio_q = q * base + (q < resto ? q : resto);
                qtd[q] = linhas_q * largura;
                desl[q] = (inicio_q + 1) * largura; /* +1: pula a linha fantasma de cima */
            }
        }
        MPI_Gatherv(&atual[largura], linhas * largura, MPI_UNSIGNED_CHAR,
                    grade_total, qtd, desl, MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
        free(qtd);
        free(desl);
    }

    int status = EXIT_SUCCESS;
    if (rank == 0) {
        const long long *ultimo = &serie[3 * (size_t)p.iteracoes];
        printf("Simulação SIR em grade - versão MPI + OpenMP\n");
        printf("Grade: %d x %d | Iterações: %d\n", n, n, p.iteracoes);
        printf("Processos MPI: %d | Threads por processo: %d\n", nprocs, omp_get_max_threads());
        printf("Parâmetros: beta = %g | gama = %g | semente = %llu\n", p.beta, p.gama,
               (unsigned long long)p.semente);
        printf("Estado final: S = %lld | I = %lld | R = %lld\n", ultimo[SUSCETIVEL],
               ultimo[INFECTADO], ultimo[RECUPERADO]);
        printf("Tempo da simulação (s): %.6f\n", tempo);
        printf("Cálculo (s): máx = %.6f | mín = %.6f\n", calc_max, calc_min);
        printf("Comunicação (s): máx = %.6f | mín = %.6f\n", com_max, com_min);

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
            if (salvar_ppm(arquivo, grade_total, n) == 0) {
                printf("Arquivo gerado: %s\n", arquivo);
            } else {
                fprintf(stderr, "Erro ao gravar %s\n", arquivo);
                status = EXIT_FAILURE;
            }
        }
    }

    free(grade_total);
    free(atual);
    free(proxima);
    free(serie);
    MPI_Finalize();
    return status;
}
