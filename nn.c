/*
> APLICAÇÃO DA BIBLIOTECA
: Construção da tabela verdade de XOR (OU exclusivo)
: Se os valores forem diferentes, retorna-se verdadeiro (1)
: Se os valores forem iguais, retorna-se falso (0)
*/

#include <time.h>

#define NN_IMPLEMENTATION
#include "nn.h"

// Dados de treinamento em formato "achatado" (row-major).
// Cada linha tem 3 valores: entrada x1, entrada x2 e saída esperada (target).
// Assim, ti (entradas) e to (saídas) são views sobre este mesmo array.
float td[] = {
    0, 0, 0,
    0, 1, 1,
    1, 0, 1,
    1, 1, 0,
}; // Training data / Dados para o treinamento

int main(void)
{
    srand(time(0)); // Inicializa a função rand() com a semente time(0)

    // Número de colunas por linha em td (2 entradas + 1 saída).
    size_t stride = 3;

    // Número de exemplos (linhas) contidos em td.
    size_t n = sizeof(td) / sizeof(td[0]) / stride;

    // Matriz de entradas: view sobre td, usando as 2 primeiras colunas de cada linha.
    Mat ti = {
        .rows = n,
        .cols = 2,
        .stride = stride,
        .es = td,
    };

    // Matriz de saídas esperadas: view sobre td, usando a 3ª coluna de cada linha.
    Mat to = {
        .rows = n,
        .cols = 1,
        .stride = stride,
        .es = td + 2,
    };

    // Arquitetura da rede: 2 entradas -> 2 neurônios na camada oculta -> 1 saída.
    size_t arch[] = {2, 2, 1}; // Arch -> Architecture -> Arquitetura
    NN nn = nn_alloc(arch, ARRAY_LEN(arch));

    float eps = 1e-1;  // Epsilon: perturbação usada nas diferenças finitas.
    float rate = 1e-1; // Learning rate / Taxa de aprendizado.
    NN g = nn_alloc(arch, ARRAY_LEN(arch)); // Gradient / Gradiente da rede.
    nn_rand(nn, 0, 1); // Inicializa pesos e vieses com valores em [0, 1).

    // Custo inicial antes do treinamento.
    printf("cost = %f\n", nn_cost(nn, ti, to));

    // Loop de treinamento: a cada iteração calcula o gradiente por
    // diferenças finitas e aplica um passo de gradiente descendente.
    for (size_t i = 0; i < 2000000; i++)
    {
        nn_finite_diff(nn, g, eps, ti, to);
        nn_learn(nn, g, rate);
        printf("cost%d = %f\n", i, nn_cost(nn, ti, to));
    }

    // Avaliação final: testa todas as 4 combinações de entrada e imprime a saída.
    for (size_t i = 0; i < 2; ++i)
    {
        for (size_t j = 0; j < 2; ++j)
        {
            MAT_AT(nn.as[0], 0, 0) = i;
            MAT_AT(nn.as[0], 0, 1) = j;
            nn_forward(nn);
            printf("%zu ^ %zu = %f\n", i, j, MAT_AT(nn.as[nn.count], 0, 0));
        }
    }

    return 0;
}