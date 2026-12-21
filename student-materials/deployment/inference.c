#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define NI 784
#define NH 100
#define NO 10
#define NP 79510
#define MAX_K 16777216ULL

static double W1[NH][NI], B1[NH];
static double W2[NO][NH], B2[NO];
static float *inputs;
static uint32_t n_inputs;
static volatile double checksum_sink;

static int load_weights(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        perror(path);
        return 0;
    }

    char magic[8];
    uint32_t dims[3];
    float values[NP];

    int ok = fread(magic, 1, 8, f) == 8 &&
             fread(dims, sizeof(uint32_t), 3, f) == 3 &&
             fread(values, sizeof(float), NP, f) == NP;

    int extra = fgetc(f);
    fclose(f);

    if (!ok || extra != EOF ||
        memcmp(magic, "INEMMLP1", 8) ||
        dims[0] != NI || dims[1] != NH || dims[2] != NO) {
        fprintf(stderr, "Format de poids invalide\n");
        return 0;
    }

    size_t k = 0;

    for (int h = 0; h < NH; h++)
        for (int j = 0; j < NI; j++)
            W1[h][j] = values[k++];

    for (int h = 0; h < NH; h++)
        B1[h] = values[k++];

    for (int i = 0; i < NO; i++)
        for (int h = 0; h < NH; h++)
            W2[i][h] = values[k++];

    for (int i = 0; i < NO; i++)
        B2[i] = values[k++];

    return 1;
}

/* Format des entrées :
   8 octets INEMINP1, uint32 n, puis n*784 float32. */
static int load_inputs(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        perror(path);
        return 0;
    }

    char magic[8];

    int ok = fread(magic, 1, 8, f) == 8 &&
             fread(&n_inputs, sizeof(uint32_t), 1, f) == 1;

    if (!ok || memcmp(magic, "INEMINP1", 8) || n_inputs == 0) {
        fprintf(stderr, "Format des entrées invalide\n");
        fclose(f);
        return 0;
    }

    inputs = malloc((size_t)n_inputs * NI * sizeof(float));

    if (!inputs) {
        perror("malloc");
        fclose(f);
        return 0;
    }

    ok = fread(inputs, sizeof(float),
               (size_t)n_inputs * NI, f) ==
         (size_t)n_inputs * NI;

    int extra = fgetc(f);
    fclose(f);

    if (!ok || extra != EOF) {
        fprintf(stderr, "Fichier d'entrées incomplet\n");
        free(inputs);
        return 0;
    }

    return 1;
}

static double sigmoid(double x) {
    if (x >= 0)
        return 1.0 / (1.0 + exp(-x));

    double e = exp(x);
    return e / (1.0 + e);
}

/* Propagation avant du réseau 784 -> 100 -> 10. */
static void forward(const float *x, double out[NO]) {
    double hidden[NH];

    for (int h = 0; h < NH; h++) {
        double u = B1[h];

        for (int j = 0; j < NI; j++)
            u += W1[h][j] * (double)x[j];

        hidden[h] = sigmoid(u);
    }

    for (int i = 0; i < NO; i++) {
        double v = B2[i];

        for (int h = 0; h < NH; h++)
            v += W2[i][h] * hidden[h];

        out[i] = sigmoid(v);
    }
}

/* Une inférence et une somme de contrôle des dix sorties. */
static double one_call(uint64_t index) {
    double out[NO];

    const float *x =
        inputs + (size_t)(index % n_inputs) * NI;

    forward(x, out);

    double checksum = 0.0;

    for (int i = 0; i < NO; i++)
        checksum += (i + 1) * out[i];

    return checksum;
}

static uint64_t to_ns(struct timespec t) {
    return (uint64_t)t.tv_sec * 1000000000ULL +
           (uint64_t)t.tv_nsec;
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr,
          "Usage: %s poids.bin entrees.bin K\n"
          "Ou: %s --check poids.bin entrees.bin\n",
          argv[0], argv[0]);
        return 2;
    }

    int check = strcmp(argv[1], "--check") == 0;

    const char *weight_file = check ? argv[2] : argv[1];
    const char *input_file = check ? argv[3] : argv[2];

    if (!load_weights(weight_file) ||
        !load_inputs(input_file))
        return 2;

    if (check) {
        double out[NO];
        forward(inputs, out);

        for (int i = 0; i < NO; i++)
            printf("%.17g\n", out[i]);

        free(inputs);
        return 0;
    }

    char *end = NULL;
    errno = 0;

    unsigned long long K = strtoull(argv[3], &end, 10);

    if (errno || !end || *end || K == 0 || K > MAX_K) {
        fprintf(stderr, "K invalide\n");
        free(inputs);
        return 2;
    }

    /* Échauffement : 100 appels hors chronométrage. */
    double warmup = 0.0;

    for (uint64_t i = 0; i < 100; i++)
        warmup += one_call(i);

    checksum_sink = warmup;

    struct timespec start, finish;

    if (clock_gettime(CLOCK_MONOTONIC, &start) != 0) {
        perror("clock_gettime");
        free(inputs);
        return 2;
    }

    double checksum = 0.0;

    for (uint64_t i = 0; i < K; i++)
        checksum += one_call(i + 100);

    if (clock_gettime(CLOCK_MONOTONIC, &finish) != 0) {
        perror("clock_gettime");
        free(inputs);
        return 2;
    }

    checksum_sink = checksum;

    uint64_t duration = to_ns(finish) - to_ns(start);

    /* K, durée totale en ns, checksum. */
    printf("%llu,%llu,%.17g\n",
           K, duration, checksum);

    free(inputs);
    return 0;
}