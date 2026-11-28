/*
 * sir_omp_gpu.c - Simulador de propagação de infecção em grade (modelo SIR)
 * Versão OPENMP EM GPU (offloading) do Projeto Final de Computação de Alto Desempenho (DIM1116).
 *
 * Feita a partir de sequencial/sir_seq.c. Todo trecho alterado ou novo tem o
 * comentário [OMP-GPU]; o resto é igual ao da versão sequencial.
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
 * [OMP-GPU] Ideia (docs/05):
 *   - o laço da função passo() vai para a GPU com "target teams distribute parallel for":
 *     cada célula é uma iteração independente, executada por uma thread da GPU;
 *   - as duas grades ficam na memória da GPU durante toda a simulação: vão para a
 *     GPU uma vez antes do laço e só a grade final volta, uma vez, depois dele;
 *   - a cada iteração, só as três contagens (S, I, R) voltam para a CPU (redução).
 *
 * [OMP-GPU] Compilar no NPAD (NVIDIA HPC SDK; cc80 = A100, cc70 = V100, cc90 = H100/H200):
 *     nvc -O3 -mp=gpu -gpu=cc80 -Minfo=mp -o sir_omp_gpu sir_omp_gpu.c
 * [OMP-GPU] Compilar com o GCC com offload para NVIDIA (ex.: teste local no Ubuntu, com o
 *     pacote gcc-offload-nvptx):
 *     gcc -O3 -std=c11 -Wall -fopenmp -foffload=nvptx-none -fcf-protection=none \
 *         -fno-stack-protector -foffload-options=nvptx-none=-latomic -o sir_omp_gpu sir_omp_gpu.c
 *   -fcf-protection=none e -fno-stack-protector desligam proteções que o GCC do Ubuntu
 *   liga por padrão e que o compilador da GPU não aceita; -latomic: o GCC combina as três
 *   contagens da redução com uma operação atômica de 16 bytes, que vem da libatomic.
 * [OMP-GPU] Variante que copia as grades CPU <-> GPU a cada iteração (docs/05, seção 5.9),
 *     para medir o custo da transferência: acrescente -DCOPIA_POR_ITERACAO.
 * [OMP-GPU] Executar:  ./sir_omp_gpu N ITERACOES [BETA] [GAMA] [SEMENTE] [PREFIXO_SAIDA]
 * Exemplo:   OMP_TARGET_OFFLOAD=MANDATORY ./sir_omp_gpu 512 300 0.3 0.1 42 resultado
 *     (MANDATORY: aborta se não puder usar a GPU, em vez de rodar na CPU em silêncio)
 */
#define _POSIX_C_SOURCE 199309L /* para clock_gettime */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <omp.h> /* [OMP-GPU] omp_get_num_devices, omp_is_initial_device */

enum { SUSCETIVEL = 0, INFECTADO = 1, RECUPERADO = 2 };

typedef struct {
    int n;                   /* lado da grade (N x N células)                 */
    int iteracoes;           /* número de iterações simuladas                  */
    double beta;             /* prob. de transmissão por vizinha infectada     */
    double gama;             /* prob. de recuperação por iteração              */
    uint64_t semente;        /* semente do gerador pseudoaleatório             */
    double prob_infeccao[9]; /* prob_infeccao[k] = 1 - (1 - beta)^k, k = 0..8  */
} Parametros;

/* [OMP-GPU] "declare target": as funções daqui até o "end declare target" são
 * compiladas também para a GPU, porque são chamadas dentro do laço que roda lá.
 * O código delas é exatamente o da versão sequencial (docs/02, seção 2.4). */
#pragma omp declare target

/* ------------------------------------------------------------------------
 * Gerador pseudoaleatório SEM ESTADO, baseado em hash.
 * O sorteio depende apenas de (semente, iteração, linha, coluna), e não da
 * ordem em que as células são processadas. Por isso as versões paralelas
 * conseguem reproduzir EXATAMENTE o resultado desta versão, desde que usem
 * estas mesmas funções com as coordenadas GLOBAIS da célula (base 0).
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
 * A grade é guardada em um vetor de (N + 2) x (N + 2) bytes: em volta das
 * N x N células existe uma BORDA FANTASMA de 1 célula, sempre SUSCETIVEL e
 * nunca atualizada. Ela representa "fora do mapa" (onde não há infectados) e
 * dispensa testes de limite no laço principal. A célula (i, j) do domínio,
 * com 1 <= i, j <= N, fica na posição i * (N + 2) + j.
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

#pragma omp end declare target /* [OMP-GPU] */

/* Uma iteração (um "superpasso" BSP): lê somente 'atual', escreve somente em
 * 'proxima' e conta quantas células ficaram em cada estado (agregação global).
 * [OMP-GPU] O laço roda na GPU:
 *   - target: executa a região na GPU; teams distribute: divide as iterações entre
 *     equipes de threads (equivalem aos blocos da CUDA); parallel for: divide as
 *     iterações de cada equipe entre as suas threads;
 *   - collapse(2): os laços i e j viram um só espaço de N x N iterações, uma por célula;
 *   - map: as grades e a tabela de probabilidades já estão na GPU (o main as colocou
 *     lá antes do laço de iterações), então o runtime só encontra as cópias que já
 *     estão lá e NADA é copiado. Na variante COPIA_POR_ITERACAO, que não faz isso,
 *     estas mesmas cláusulas copiam tudo a cada chamada. 'proxima' é tofrom, e não
 *     só from, porque a borda fantasma não é escrita aqui: a cópia na GPU precisa
 *     começar com a borda da CPU (S); com from, ela começaria sem valor definido e
 *     esse valor voltaria para a borda na CPU;
 *   - reduction: cada thread soma as suas células e o OpenMP combina as somas
 *     parciais; o resultado volta para a CPU no fim da região. O map(tofrom) das
 *     contagens é implícito no OpenMP 5.0; fica explícito para compiladores que
 *     seguem só o 4.5 (docs/05, passo 3);
 *   - p aponta para a memória da CPU e não pode ser usado na GPU: os escalares são
 *     copiados para variáveis locais, que vão para a GPU junto com o lançamento
 *     (firstprivate), e a tabela de probabilidades vai pelo map de 'prob'. */
static void passo(const unsigned char *atual, unsigned char *proxima,
                  const Parametros *p, int iteracao, long long contagem[3])
{
    const int n = p->n, largura = n + 2;
    const size_t total = (size_t)largura * largura; /* [OMP-GPU] tamanho das grades nos map */
    const uint64_t semente = p->semente;            /* [OMP-GPU] cópias locais dos parâmetros */
    const double gama = p->gama;                    /* [OMP-GPU] */
    const double *prob = p->prob_infeccao;          /* [OMP-GPU] tabela pronta, vinda da CPU */
    long long s = 0, inf = 0, r = 0;

    #pragma omp target teams distribute parallel for collapse(2) reduction(+ : s, inf, r) \
            map(to : atual[0:total], prob[0:9]) map(tofrom : proxima[0:total], s, inf, r)
    for (int i = 1; i <= n; i++) {
        for (int j = 1; j <= n; j++) {
            const size_t id = (size_t)i * largura + j;
            unsigned char estado = atual[id];

            if (estado == SUSCETIVEL) {
                const int k = vizinhas_infectadas(atual, largura, i, j);
                if (k > 0 && aleatorio(semente, iteracao, i - 1, j - 1) < prob[k]) /* [OMP-GPU] */
                    estado = INFECTADO;
            } else if (estado == INFECTADO) {
                if (aleatorio(semente, iteracao, i - 1, j - 1) < gama) /* [OMP-GPU] */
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
       [OMP-GPU] A tabela é calculada aqui, na CPU, e vai pronta para a GPU
       (docs/02, seção 2.4): recalculá-la lá poderia mudar sorteios raros. */
    double escapa = 1.0;
    for (int k = 0; k <= 8; k++) {
        p.prob_infeccao[k] = 1.0 - escapa;
        escapa *= 1.0 - p.beta;
    }

    const int n = p.n, largura = n + 2;
    const size_t total = (size_t)largura * largura;
    unsigned char *atual = calloc(total, 1); /* calloc zera: tudo SUSCETIVEL, inclusive a borda */
    unsigned char *proxima = calloc(total, 1);
    long long *serie = malloc(3 * ((size_t)p.iteracoes + 1) * sizeof(long long));
    if (!atual || !proxima || !serie) {
        fprintf(stderr, "Erro: memória insuficiente para N = %d.\n", n);
        return EXIT_FAILURE;
    }

    /* Condição inicial: um único "paciente zero" no centro da grade. */
    const int centro = n / 2; /* coordenada global, base 0 */
    atual[(size_t)(centro + 1) * largura + (centro + 1)] = INFECTADO;
    serie[SUSCETIVEL] = (long long)n * n - 1;
    serie[INFECTADO] = 1;
    serie[RECUPERADO] = 0;

    /* [OMP-GPU] Confere se há GPU e a inicializa fora da medição ("aquecimento"): a
     * primeira região target cria o contexto na GPU e carrega o código dela, o que
     * pode levar de décimos de segundo a alguns segundos. omp_is_initial_device()
     * devolve 0 quando a região roda mesmo na GPU, e não na CPU (o "host"). */
    const int dispositivos = omp_get_num_devices();
    int na_gpu = 0;
    #pragma omp target map(from : na_gpu)
    {
        na_gpu = !omp_is_initial_device();
    }
    if (!na_gpu)
        fprintf(stderr, "Aviso: nenhuma GPU em uso; as regiões target estão rodando na CPU. "
                        "Use OMP_TARGET_OFFLOAD=MANDATORY para abortar nesse caso.\n");

    /* [OMP-GPU] Grades e tabela de probabilidades ficam na memória da GPU durante toda a
     * simulação (docs/05, passo 4). Cada diretiva corresponde a uma chamada da versão CUDA:
     *     target enter data map(alloc:)   ->  cudaMalloc  (só aloca, não copia)
     *     target update to(...)           ->  cudaMemcpy CPU -> GPU
     *     laço que zera 'proxima' na GPU  ->  cudaMemset
     *     target update from(...)         ->  cudaMemcpy GPU -> CPU
     *     target exit data map(release:)  ->  cudaFree
     * Separar a alocação da cópia faz o "Tempo de transferência" medir só a movimentação
     * de dados, como na versão CUDA (comparação da docs/07, seção 7.7). */
    double tempo_copia = 0.0; /* [OMP-GPU] */
#ifndef COPIA_POR_ITERACAO
    const double *prob = p.prob_infeccao; /* o mesmo endereço que passo() usa no seu map */
    #pragma omp target enter data map(alloc : atual[0:total], proxima[0:total], prob[0:9])

    double inicio_copia = agora();
    #pragma omp target update to(atual[0:total], prob[0:9]) /* grade inicial e tabela */
    /* 'proxima' é zerada direto na GPU (tudo S): o passo nunca escreve a borda fantasma */
    #pragma omp target teams distribute parallel for map(alloc : proxima[0:total])
    for (size_t k = 0; k < total; k++)
        proxima[k] = SUSCETIVEL;
    tempo_copia += agora() - inicio_copia;
#endif

    /* Laço principal: somente ele é cronometrado.
     * [OMP-GPU] Cada chamada de passo() é uma região target síncrona: quando ela retorna,
     * a iteração terminou na GPU e as contagens já estão na CPU (é a sincronização do
     * superpasso BSP). A troca de ponteiros é feita na CPU e vale também na GPU, porque
     * o runtime associa cada endereço da CPU à sua cópia na GPU. */
    const double inicio = agora();
    for (int t = 0; t < p.iteracoes; t++) {
        passo(atual, proxima, &p, t, &serie[3 * ((size_t)t + 1)]);
        unsigned char *troca = atual; /* o novo estado passa a ser o atual */
        atual = proxima;
        proxima = troca;
    }
    const double tempo = agora() - inicio;

#ifndef COPIA_POR_ITERACAO
    /* [OMP-GPU] só a grade final ('atual', depois da última troca) volta para a CPU */
    inicio_copia = agora();
    #pragma omp target update from(atual[0:total])
    tempo_copia += agora() - inicio_copia;
    #pragma omp target exit data map(release : atual[0:total], proxima[0:total], prob[0:9])
    const char *modo = "residentes na GPU (copiadas só no início e no fim)";
#else
    const char *modo = "copiadas CPU <-> GPU a cada iteração (variante COPIA_POR_ITERACAO)";
#endif
    if (!na_gpu)
        modo = "na memória da CPU (sem GPU, nada foi copiado)";

    const long long *ultimo = &serie[3 * (size_t)p.iteracoes];
    printf("Simulação SIR em grade - versão OpenMP em GPU\n"); /* [OMP-GPU] */
    printf("Grade: %d x %d | Iterações: %d\n", n, n, p.iteracoes);
    printf("Parâmetros: beta = %g | gama = %g | semente = %llu\n", p.beta, p.gama,
           (unsigned long long)p.semente);
    printf("Dispositivos OpenMP: %d | Executado na GPU: %s | Grades: %s\n", dispositivos,
           na_gpu ? "sim" : "NÃO", modo); /* [OMP-GPU] */
    printf("Estado final: S = %lld | I = %lld | R = %lld\n", ultimo[SUSCETIVEL],
           ultimo[INFECTADO], ultimo[RECUPERADO]);
    printf("Tempo da simulação (s): %.6f\n", tempo);
    printf("Tempo de transferência CPU<->GPU (s): %.6f\n", tempo_copia); /* [OMP-GPU] docs/07, 7.1 */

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
    free(proxima);
    free(serie);
    return status;
}
