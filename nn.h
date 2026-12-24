/*
 * nn.h - Mini biblioteca de rede neural em C.
 *
 * Define estruturas para matrizes (Mat) e redes neurais (NN),
 * além de funções de alocação, operações matriciais, forward pass,
 * custo, gradiente por diferenças finitas e atualização de pesos.
 *
 * Para incluir a implementação em uma unidade de compilação,
 * defina NN_IMPLEMENTATION antes de incluir este arquivo.
 */

#include <stddef.h>
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

// Retorna o número de elementos de um array estático.
#define ARRAY_LEN(xs) sizeof((xs)) / sizeof((xs)[0])

// Acessa o elemento (i, j) de uma matriz Mat usando o stride.
#define MAT_AT(m, i, j) (m).es[(i) * (m).stride + (j)]

#ifndef NN_H_
#define NN_H_

// > MACROS / MACROS

// Aloca memória zerada. Usada como alocador padrão da biblioteca.
static void *nn_calloc(size_t size)
{
    return calloc(1, size);
}

// Permite substituir o alocador padrão da biblioteca.
#ifndef NN_MALLOC
#define NN_MALLOC nn_calloc
#endif // NN_MALLOC

// Permite substituir a macro de asserção padrão.
#ifndef NN_ASSERT
#define NN_ASSERT assert
#endif // NN_ASSERT

// > ESTRUTURAS / STRUCTS

// Matriz dinâmica em formato row-major.
// rows: número de linhas; cols: número de colunas;
// stride: distância entre o início de duas linhas; es: elementos.
typedef struct
{
    size_t rows;
    size_t cols;
    size_t stride;
    float *es;
} Mat; // Matrizes / Matrices

// Rede neural totalmente conectada.
// count: número de camadas com pesos/vieses;
// ws: pesos; bs: vieses; as: ativações.
typedef struct
{
    size_t count;
    Mat *ws;
    Mat *bs;
    Mat *as;
} NN; // Redes Neurais / Neural Networks

// > PROTÓTIPOS DAS FUNÇÕES / PROTOTYPES OF THE FUNCTIONS

// >> Funções que não estão diretamente vinculadas às estruturas /
//    Functions that are not directly linked to the structs

// Gera um número float aleatório no intervalo [0, 1].
float rand_float(void);

// Aplica a função de ativação sigmoide.
float sigmoidf(float x);

// >> Funções para matrizes / Matrices functions

// Aloca uma matriz com rows linhas e cols colunas.
Mat mat_alloc(size_t rows, size_t cols);

// Preenche todos os elementos da matriz com o valor x.
void mat_fill(Mat m, float x);

// Multiplica as matrizes a e b e armazena o resultado em dst.
void mat_dot(Mat dst, Mat a, Mat b);

// Soma a matriz a em dst: dst += a.
void mat_sum(Mat dst, Mat a);

// Aplica a função sigmoide elemento a elemento.
void mat_sig(Mat m);

// Retorna uma view de uma linha da matriz.
Mat mat_row(Mat m, size_t row);

// Imprime a matriz com um nome.
void mat_print(Mat m, const char *name);

// Preenche a matriz com valores aleatórios no intervalo [low, high).
void mat_rand(Mat m, float low, float high);

// Copia os valores de src para dst.
void mat_copy(Mat dst, Mat src);

// >> Funções para redes neurais / Neural networks functions

// Aloca uma rede neural com a arquitetura informada em arch.
NN nn_alloc(size_t *arch, size_t arch_count);

// Imprime os pesos e vieses da rede neural.
void nn_print(NN nn, const char *name);

// Inicializa pesos e vieses com valores aleatórios em [low, high).
void nn_rand(NN nn, float low, float high);

// Executa o forward pass da rede neural.
void nn_forward(NN nn);

// Calcula o custo (erro quadrático médio) da rede para os dados ti/to.
float nn_cost(NN nn, Mat ti, Mat to);

// Calcula o gradiente por diferenças finitas e armazena em g.
void nn_finite_diff(NN m, NN g, float eps, Mat ti, Mat to);

// Atualiza os parâmetros da rede usando gradiente descendente.
void nn_learn(NN nn, NN g, float rate);

#endif // NN_H_

#ifdef NN_IMPLEMENTATION

// > FUNÇÕES / FUNCTIONS

// >> Funções que não estão diretamente vinculadas às estruturas /
//    Functions that are not directly linked to the structs

// Gera um número float aleatório no intervalo [0, 1].
float rand_float(void)
{
    return (float)rand() / (float)RAND_MAX;
}

// Aplica a função sigmoide como função de ativação a números float.
float sigmoidf(float x)
{
    return 1.f / (1.f + expf(-x));
}

// >> Funções para matrizes / Matrices functions

// Aloca memória para uma matriz rows x cols.
Mat mat_alloc(size_t rows, size_t cols)
{
    Mat m;
    m.rows = rows;
    m.cols = cols;
    m.stride = cols;
    m.es = NN_MALLOC(sizeof(*m.es) * rows * cols);
    NN_ASSERT(m.es != NULL);
    return m;
}

// Multiplica as matrizes a e b e armazena o resultado em dst.
void mat_dot(Mat dst, Mat a, Mat b)
{
    NN_ASSERT(a.cols == b.rows && dst.rows == a.rows && dst.cols == b.cols);
    size_t n = a.cols;
    for (size_t i = 0; i < dst.rows; ++i)
    {
        for (size_t j = 0; j < dst.cols; ++j)
        {
            MAT_AT(dst, i, j) = 0;
            for (size_t k = 0; k < n; ++k)
            {
                MAT_AT(dst, i, j) += MAT_AT(a, i, k) * MAT_AT(b, k, j);
            }
        }
    }
}

// Soma a matriz a em dst: dst += a.
void mat_sum(Mat dst, Mat a)
{
    NN_ASSERT(dst.rows == a.rows && dst.cols == a.cols);
    for (size_t i = 0; i < dst.rows; ++i)
    {
        for (size_t j = 0; j < dst.cols; ++j)
        {
            MAT_AT(dst, i, j) += MAT_AT(a, i, j);
        }
    }
}

// Imprime a matriz com um nome.
void mat_print(Mat m, const char *name)
{
    printf("%s = [\n", name);
    for (size_t i = 0; i < m.rows; ++i)
    {
        for (size_t j = 0; j < m.cols; ++j)
        {
            printf("%f ", MAT_AT(m, i, j));
        }
        printf("\n");
    }
    printf("]\n\n");
}

// Preenche todos os elementos da matriz com o valor x.
void mat_fill(Mat m, float x)
{
    for (size_t i = 0; i < m.rows; ++i)
    {
        for (size_t j = 0; j < m.cols; ++j)
        {
            MAT_AT(m, i, j) = x;
        }
    }
}

// Preenche a matriz com valores aleatórios no intervalo [low, high).
void mat_rand(Mat m, float low, float high)
{
    for (size_t i = 0; i < m.rows; ++i)
    {
        for (size_t j = 0; j < m.cols; ++j)
        {
            MAT_AT(m, i, j) = rand_float() * (high - low) + low;
        }
    }
}

// Aplica a função sigmoide elemento a elemento.
void mat_sig(Mat m)
{
    for (size_t i = 0; i < m.rows; ++i)
    {
        for (size_t j = 0; j < m.cols; ++j)
        {
            MAT_AT(m, i, j) = sigmoidf(MAT_AT(m, i, j));
        }
    }
}

// Retorna uma view de uma linha da matriz.
Mat mat_row(Mat m, size_t row)
{
    return (Mat){
        .rows = 1,
        .cols = m.cols,
        .stride = m.stride,
        .es = &MAT_AT(m, row, 0)};
}

// Copia os valores de src para dst.
void mat_copy(Mat dst, Mat src)
{
    NN_ASSERT(dst.rows == src.rows && dst.cols == src.cols);
    for (size_t i = 0; i < dst.rows; ++i)
    {
        for (size_t j = 0; j < dst.cols; ++j)
        {
            MAT_AT(dst, i, j) = MAT_AT(src, i, j);
        }
    }
}

// >> Funções para redes neurais / Neural networks functions

// Aloca uma rede neural com a arquitetura informada em arch.
NN nn_alloc(size_t *arch, size_t arch_count)
{
    NN_ASSERT(arch_count > 0);
    NN nn;
    nn.count = arch_count - 1;

    nn.ws = malloc(sizeof(*nn.ws) * nn.count);
    NN_ASSERT(nn.ws != NULL);
    nn.bs = malloc(sizeof(*nn.bs) * nn.count);
    NN_ASSERT(nn.bs != NULL);
    nn.as = malloc(sizeof(*nn.as) * (nn.count + 1));
    NN_ASSERT(nn.as != NULL);

    nn.as[0] = mat_alloc(1, arch[0]);
    for (size_t i = 1; i < arch_count; ++i)
    {
        nn.ws[i - 1] = mat_alloc(nn.as[i - 1].cols, arch[i]);
        nn.bs[i - 1] = mat_alloc(1, arch[i]);
        nn.as[i] = mat_alloc(1, arch[i]);
    }

    return nn;
}

// Imprime os pesos e vieses da rede neural.
void nn_print(NN nn, const char *name)
{
    printf("%s = [\n", name);
    for (size_t i = 0; i < nn.count; ++i)
    {
        mat_print(nn.ws[i], "ws");
        mat_print(nn.bs[i], "bs");
    }
    printf("]\n\n");
}

// Inicializa pesos e vieses com valores aleatórios em [low, high).
void nn_rand(NN nn, float low, float high)
{
    for (size_t i = 0; i < nn.count; ++i)
    {
        mat_rand(nn.ws[i], low, high);
        mat_rand(nn.bs[i], low, high);
    }
}

// Executa o forward pass da rede neural.
void nn_forward(NN nn)
{
    for (size_t i = 0; i < nn.count; ++i)
    {
        mat_dot(nn.as[i + 1], nn.as[i], nn.ws[i]);
        mat_sum(nn.as[i + 1], nn.bs[i]);
        mat_sig(nn.as[i + 1]);
    }
}

// Calcula o custo (erro quadrático médio) da rede para os dados ti/to.
float nn_cost(NN nn, Mat ti, Mat to)
{
    assert(ti.rows == to.rows && to.cols == nn.as[nn.count].cols);
    size_t n = ti.rows;

    float c = 0;
    for (size_t i = 0; i < n; ++i)
    {
        Mat x = mat_row(ti, i);
        Mat y = mat_row(to, i);

        mat_copy(nn.as[0], x);
        nn_forward(nn);
        size_t k = to.cols;

        for (size_t j = 0; j < k; ++j)
        {
            float d = MAT_AT(nn.as[nn.count], 0, j) - MAT_AT(y, 0, j);
            c += d * d;
        }
    }

    return c / n;
}

// Calcula o gradiente por diferenças finitas e armazena em g.
void nn_finite_diff(NN nn, NN g, float eps, Mat ti, Mat to)
{
    float saved;
    float c = nn_cost(nn, ti, to);
    for (size_t i = 0; i < nn.count; ++i)
    {
        for (size_t j = 0; j < nn.ws[i].rows; ++j)
        {
            for (size_t k = 0; k < nn.ws[j].cols; ++k)
            {
                saved = MAT_AT(nn.ws[i], j, k);
                MAT_AT(nn.ws[i], j, k) += eps;
                MAT_AT(g.ws[i], j, k) = (nn_cost(nn, ti, to) - c) / eps;
                MAT_AT(nn.ws[i], j, k) = saved;
            }
        }
        for (size_t j = 0; j < nn.bs[i].rows; ++j)
        {
            for (size_t k = 0; k < nn.bs[j].cols; ++k)
            {
                saved = MAT_AT(nn.bs[i], j, k);
                MAT_AT(nn.bs[i], j, k) += eps;
                MAT_AT(g.bs[i], j, k) = (nn_cost(nn, ti, to) - c) / eps;
                MAT_AT(nn.bs[i], j, k) = saved;
            }
        }
    }

    // Mantido para evitar avisos de compilação em alguns ambientes.
    (void)nn;
    (void)g;
    (void)eps;
    (void)ti;
    (void)to;
}

// Atualiza os parâmetros da rede usando gradiente descendente.
void nn_learn(NN nn, NN g, float rate)
{
    for (size_t i = 0; i < nn.count; ++i)
    {
        for (size_t j = 0; j < nn.ws[i].rows; ++j)
        {
            for (size_t k = 0; k < nn.ws[j].cols; ++k)
            {
                MAT_AT(nn.ws[i], j, k) -= rate * MAT_AT(g.ws[i], j, k);
            }
        }
        for (size_t j = 0; j < nn.bs[i].rows; ++j)
        {
            for (size_t k = 0; k < nn.bs[j].cols; ++k)
            {
                MAT_AT(nn.bs[i], j, k) -= rate * MAT_AT(g.bs[i], j, k);
            }
        }
    }
}

#endif // NN_IMPLEMENTATION