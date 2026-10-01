# O braço de calibração que falta

## O que happened

O agente `l1-paradox` mediu três braços novos da curva de composição no job 305:

| braço | bpb |
|---|---|
| k1_c7808 | 2,46295 |
| k2_c7808 | 2,39743 |
| k8_c7808 | 2,56684 |
| k4_s1952 | 2,37462 |

O `docs/l1p_composition_curve.md` está **correcto**: diz que estes braços são NEW POOL
e que os seus bpb **não** são comparáveis com a tabela registada.

## O que eu fiz de errado

Eu li o log, vi `k4_s1952 = 2,37462` e o `K=4` registado de `2,33183`, misturei os
dois, e escrevi no registo que o pico da curva estava em K=2. Não era. O erro tem
duas partes:

1. Usei o bpb do K=4 do registo antigo como se fosse desta corrida.
2. Comparei braços de pools diferentes sem o braço de calibração.

Isto é a mesma classe de erro que a regra do `lda`: um número que eu li de um sítio
e apliquei a outro. O registo foi corrigido e hyp_9fc0b5 voltou a `under_test` a 0,3.

## O que falta

Um braço de calibração: **o mesmo K e a mesma receita nos dois pools**. O mais
barato é K=1 com os mesmos 7808 passos de worker, nos dois pools. A diferença entre
os dois bpb é o offset, e sem ele nenhum número da nova curva pode ser comparado com
a tabela registada.

Depois do offset, o que falta para fechar a curva:

1. **K=16 no pool novo**, para saber se o K=8 (pior que a máquina única) é um degrau
   ou um pico.
2. **Repetir o braço que invertido**, o da última época do sweep de tokens, para
   separar ruído de inversão da lei.

## Como correr

O `jobs/l1p_curve.sbatch` mede K=1, 2 e 4 ao compute fixo de 1952 passos, e depois
três braços ao compute fixo de 7808. Acrescentar o K=16 e o braço de calibração no
pool registado, e correr tudo no mesmo pool para que a curva seja interna.
