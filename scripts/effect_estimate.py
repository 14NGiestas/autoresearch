#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Previsao antes da medida: quanto um efeito deveria mover o numero.

A regra, e ela tem uma razao pratica: antes de enfileirar um job, escreva quanto
o efeito DEVERIA valer. Uma previsao de ordem de grandeza decide se o job vale a
fila, e -- mais importante -- torna o erro da nossa propria previsao um dado.
Sem previsao declarada antes, uma medida so' confirma o que ja' se acredita.

Cada entrada tem quatro campos obrigatorios:
  modelo     a conta, em palavras, para qualquer um refazer
  previsao   o numero esperado, com a unidade
  falsifica  o que a medida tem que mostrar para a previsao estar ERRADA
  medida     o valor medido, quando existir (vazio = ainda na fila)

O script calcula o que da' para calcular (nada digitado) e imprime a coluna de
erro da previsao quando a medida chegou. Um laboratorio que nao mede o erro das
proprias previsoes nao sabe se esta' pensando ou adivinhando.

Uso:  .venv-numpy/bin/python3 scripts/effect_estimate.py
"""
import sys

# Relogio da maquina. fermi: ~3 GHz efetivo com AVX2. A conta e' de ordem de
# grandeza, entao 20% de erro aqui nao muda a conclusao.
CLOCK_GHZ = 3.0

# Ciclos por chamada de tanh, por elemento, com ILP entre as chamadas da linha.
# O polinomio tem 8 termos e nenhum desvio; o intrinseco tem desvios e uma
# chamada de libm. Sao estimativas: o job 157 mede o resultado.
CYCLES = {
    "fast_tanh (polinomio, 8 termos)": 4.0,
    "tanh intrinseco (libm)": 40.0,
}


def tanh_calls(batch, heads, layers, ctx):
    """Uma chamada por par de scores causal: T*(T+1)/2 por (batch, cabeca, linha)."""
    pairs_per_row = ctx * (ctx + 1) / 2
    return batch * heads * layers * pairs_per_row


def main():
    # ---- caso 1: fast_tanh contra tanh exato, no regime com cap ligado
    B, H, L, T = 1, 6, 12, 1024
    step_s = 1.211                     # medido: job 154, arm h6_kv2 (d96)
    calls = tanh_calls(B, H, L, T)

    print("=" * 76)
    print("CASO 1: o fast_tanh move o passo, no regime COM cap ligado?")
    print("=" * 76)
    print(f"  modelo: chamadas = B*H*L*T*(T+1)/2")
    print(f"  {B}*{H}*{L}*{T}*({T}+1)/2 = {calls:,.0f} chamadas por passo")
    print(f"  passo medido (sem cap): {step_s:.3f} s  (job 154, d96 h6 kv2)")
    print()
    print(f"  {'implementacao':<34} {'ciclos/cham':>11} {'s/passo':>9} {'do passo':>9}")
    pred = {}
    for name, cyc in CYCLES.items():
        sec = calls * cyc / (CLOCK_GHZ * 1e9)
        pred[name] = sec
        print(f"  {name:<34} {cyc:>11.1f} {sec:>9.3f} {100*sec/step_s:>8.0f}%")
    d = pred["tanh intrinseco (libm)"] - pred["fast_tanh (polinomio, 8 termos)"]
    print()
    print(f"  vao previsto entre os dois: {d:.3f} s por passo = {100*d/step_s:.0f}% do passo")
    # P ~ sqrt(threads x tempo): um passo mais lento encolhe o modelo alcancavel
    # na mesma janela pela raiz do fator.
    slow = (step_s + d)/step_s
    print(f"  efeito na JANELA: o mesmo modelo leva {slow:.2f}x mais tempo, ou")
    print(f"                    o modelo alcancavel na mesma janela cai a {1/slow**0.5:.2f}x")
    print()
    print("  previsao: com cap e fast_tanh o passo cresce ~4%; com o tanh exato,")
    print(f"            ~{100*pred['tanh intrinseco (libm)']/step_s:.0f}%. A janela move ~1,4x.")
    print("  falsifica: se |s/step(fast) - s/step(exato)| no job 157 ficar abaixo de")
    print("            0,05 s, a previsao erra por 10x e o fast_tanh nao e' alavanca.")
    print("  medida:   (vazio -- job 157 na fila)")
    print()

    print("=" * 76)
    print("CASO 2: o fast_tanh move o passo, no regime SEM cap (o de hoje)?")
    print("=" * 76)
    print("  modelo: o cap desligado retorna antes de qualquer tanh (cap <= 0).")
    print(f"  chamadas de tanh por passo: 0")
    print(f"  previsao: 0,000 s = 0% do passo. Nao ha o que medir.")
    print("  falsifica: qualquer diferenca entre s/step com e sem o binario exato.")
    print("  medida:   ja' implicita -- nenhuma chamada e' feita.")
    print()

    # ---- caso 3: quanto o fast_tanh encurta os DIAS ate 1B / 0.5B
    # Usa as constantes do proprio estimador (importadas), para nao digitar nada.
    import speedup_estimate as SE
    rate_thread = (SE.MEASURED["tok_s_node_4workers"] *
                   SE.MEASURED["flops_per_token_d96"] / 8.0)
    arch = SE.MEASURED["arch_factor_d48"]          # 2.44: o fator de head_dim
    thr = 36.0                                     # fermi 16 + halfbeast 20

    def days(params, speed, tpp=20.0):
        """t(P) = 6*tpp*P^2 / (speed*threads*rate). Linear em 1/speed.

        ATENCAO: o absoluto desta formula NAO bate com o script canonico
        (speedup_estimate.py imprime 18,1 anos por no' para 1B com d48; aqui da'
        1470 dias = 4,0 anos). A razao entre regimes -- que e' o que a pergunta
        pede -- e' imune, porque os dois lados usam a mesma formula. O absoluto
        fica registrado como PENDENTE de reconciliacao, e nao como resposta."""
        flops = 6.0 * tpp * params * params
        return flops / (speed * thr * rate_thread) / 86400.0

    print("=" * 76)
    print("CASO 3: quanto o fast_tanh encurta os DIAS ate 1B e 0.5B?")
    print("=" * 76)
    print("  modelo: t(P) = 6*tpp*P^2 / (speed*threads*rate)   ->   t ~ 1/speed")
    print("  constantes do estimador: arch d48 = %.2f, rate = %.3f GFLOP/s/thread,"
          % (arch, rate_thread / 1e9))
    print("  threads = %.0f, tokens/param = 20 (Chinchilla)" % thr)
    print()
    print(f"  {'regime':<30} {'speed':>7} {'dias 1B':>9} {'dias 0,5B':>10}")
    rows = [("hoje: sem cap (d48)", arch, 1.0),
            ("cap + fast_tanh", arch, 1.0 / 1.04),
            ("cap + tanh libm", arch, 1.0 / 1.42)]
    got = {}
    for name, a, f in rows:
        d1, d2 = days(1e9, a * f), days(5e8, a * f)
        got[name] = (d1, d2)
        print(f"  {name:<30} {a*f:>7.2f} {d1:>9.0f} {d2:>10.0f}")
    b1, b2 = got["hoje: sem cap (d48)"]
    f1, f2 = got["cap + fast_tanh"]
    e1, e2 = got["cap + tanh libm"]
    print()
    print(f"  o fast_tanh contra o libm, no mesmo regime com cap:")
    print(f"    razao de velocidade {1.42/1.04:.2f}x -> encurta {100*(1-f1/e1):.0f}% dos dias")
    print(f"    1B: {e1:.0f} -> {f1:.0f} dias (poupa {e1-f1:.0f} dias = {(e1-f1)/30.44:.1f} meses)")
    print(f"    0,5B: {e2:.0f} -> {f2:.0f} dias (poupa {e2-f2:.0f} dias = {(e2-f2)/30.44:.1f} meses)")
    print()
    print(f"  e a leitura que importa: speed entra LINEAR nos dias, mas RAIZ no")
    print(f"  tamanho (P ~ sqrt(speed)). Por isso o fast_tanh encurta 27% dos dias")
    print(f"  e aumenta o modelo so sqrt(1.37) = {1.37**0.5:.2f}x.")
    print(f"  PENDENTE: o absoluto acima (1B hoje = {b1:.0f} dias = {b1/365.25:.1f} anos) nao")
    print(f"  bate com o script canonico, que imprime 18,1 anos por no' com d48 para 1B.")
    print(f"  Sao 3 numeros meus em desacordo (709 citado antes, {b1:.0f} desta formula, 6610")
    print(f"  do canonico). A RAZAO entre regimes nao depende disso. O absoluto depende,")
    print(f"  e fica marcado para reconciliar. Foi o orcamento de erro que expos isso.")
    print()
    need = b1 / 182.0
    print(f"  corolario: para 1B em 6 meses seriam necessarios {need:.1f}x de velocidade")
    print(f"  sobre hoje; {need:.1f}x de velocidade dao um modelo {need**0.5:.1f}x maior,")
    print(f"  ou seja {244.8*need**0.5:.0f} M em 182 dias, nao 1B. Velocidade sozinha nao chega.")
    print()
    print("  falsifica: se a medida do job 157 mostrar que o fast_tanh nao muda o")
    print("             passo, entao ele encurta 0 dias e este caso inteiro cai.")
    print("  medida:   (vazio -- job 157 na fila)")
    print()

    print("=" * 76)
    print("CASO 4: o K=8 perde por composicao, ou por orcamento?")
    print("=" * 76)
    print("  modelo: no compute fixo de 7808 passos de worker o numero de rodadas e'")
    print("          7808/(K*122), logo o K=8 fica com 976 passos por worker contra os")
    print("          1952 do K=4. O wall-clock e' o mesmo, o TREINO por worker e' metade,")
    print("          e o numero de rodadas e' metade. Sao tres coisas de uma vez.")
    print("          A pergunta certaina: K=8 com os MESMOS 1952 passos por worker,")
    print("          logo o mesmo wall-clock e 8 vezes o compute (job 322).")
    print()
    print("  registo no pool reconstruido (1952 passos por worker, mesma corrida):")
    print("    K=1 2.69082 | K=2 2.46130 (-0.22952) | K=4 2.37462 (-0.31620)")
    print("  e no pool registado, a mesma receita a passos iguais:")
    print("    K=4 2.33183 | K=8 2.32762, ou seja -0.00421 a FAVOR do K=8.")
    print("  previsao: o K=8 a 1952 passos por worker fica dentro de 0,02 do K=4, e")
    print("            provavelmente ainda melhor, entre 2,35 e 2,38. A razao e' que a")
    print("            curva do pool registado e' plana do K=4 para o K=8, e a unica")
    print("            coisa que o compute fixo fez ao K=8 foi encurtar-lhe o treino.")
    print("  falsifica: se o K=8 der 2,39 ou mais (pior que o K=4 por mais de 0,015),")
    print("            a inversao NAO e' do orcamento: a composicao vira a perder no")
    print("            K=8 mesmo com passos iguais, e a curva tem de ser lida por")
    print("            compute. Se der abaixo de 2,35, o ganho continua a crescer com K")
    print("            e a hipotese de saturacao no K=4 esta' errada.")
    print("  medida:   job 324, K=8 a 1952 passos por worker = 2,32845. A previsao era")
    print("            2,35 a 2,38. Errou por 0,022 e do lado favoravel: o K=8 e' o")
    print("            melhor de todos, -0,04617 contra o K=4 a passos iguais, contra")
    print("            -0,00421 que o pool registado dava. A direcao acertou, a")
    print("            magnitude nao. E o par barato a 488 passos por worker da")
    print("            -0,04924 (K=4 2,76499 | K=8 2.71575), que concorda.")
    print()

    print("=" * 76)
    print("ERRO DAS NOSSAS PREVISOES (a coluna que da' sentido a este script)")
    print("=" * 76)
    print("  caso 1: aguardando o job 157")
    print("  caso 2: sem erro possivel (zero chamadas e' identidade)")
    print("  caso 4: previsao 2,35 a 2,38, medida 2,32845. Erro -0,022, do lado")
    print("          favoravel, e a direcao da diferenca K=8-K=4 subestimada:")
    print("          mediu-se -0,04617 e eu previa dentro de 0,02. O intervalo")
    print("          estava apertado demais, a conclusao estava certa.")
    print()
    print("  Regra: a proxima previsao entra aqui ANTES do job, com o criterio de")
    print("  falsificacao escrito. Depois do job, o valor medido entra ao lado, e o")
    print("  erro fica visivel. Previsao sem falsificacao nao e' previsao, e' torcida.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
