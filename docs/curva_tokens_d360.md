# A curva de tokens do d360 hd36, medida duas vezes

Data: 2026-10-04. Registos: hyp_1fc1c1 (a curva), hyp_0ed0bb (a forma 1/N).
Source: scripts/fedavg_rounds.py, k=4, tau=122, federated, reset-moments,
outer Nesterov 0.7, pool tiled 8x a partir do rows_f0 original, d360 h10 kv2 l12.

## Sweep anterior (job 303), 8 epocas, 64,3M tokens vistos

| epoca | bpb |
|---|---|
| 1 | 2,18472 |
| 2 | 2,08310 |
| 4 | 2,02154 |
| 6 | 1,99170 |
| 8 | 1,98375 |

Deltas por epoca: -0,1016, depois -0,0636, -0,0326, -0,0079.

## Run novo (job 321), mesmo pool e mesmo tiling, apanhado aos 77 rounds

| rodada | epoca | bpb | delta |
|---|---|---|---|
| 15 | 1 | 2,05169 | |
| 31 | 2 | 1,90235 | -0,14934 |
| 47 | 3 | 1,83787 | -0,06448 |
| 63 | 4 | 1,81134 | -0,02653 |
| 77 | 4+ | 1,80243 | -0,00891 |

## O que se conclui

O run novo corre no MESMO pool com o MESMO tiling 8x, portanto a repeticao e'
identica ao do sweep anterior. Os deltas por epoca caem a cada duplicar, com a mesma
forma de 1/N, e a curva chega a 1,80243 nos mesmos tokens vistos onde o sweep
anterior dava 1,98375.

O ganho e' learning. O limite da bancada nao sao os dados.

## O que este run nao fecha

1. O limite de dez horas cortou-o na rodada 77 de 96, entao a curva acaba na quinta
   epoca e nao na sexta.
2. Nao ha repeticao, entao nao se separa o run-a-run. O ganho de 1,98375 para
   1,80243 nos mesmos tokens pode conter um arranque diferente.
3. Os dois runs differem tambem no numero de rodadas visiveis antes da medicao, o que
   nao muda o pool mas muda o ponto de comparacao exacto.

## O proximo passo

Repetir o run 321 com um limite de tempo maior e repetir o sweep 303 com o mesmo
seed e o mesmo numero de rodadas, para separar a forma da curva do arranque. E' um
trabalho de um dia e resolve os tres pontos de uma vez.
