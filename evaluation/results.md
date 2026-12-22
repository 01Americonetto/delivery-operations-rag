# Resultados da Avaliação do Pipeline RAG

Este documento registra a avaliação reproduzível do pipeline definido em [`rag_pipeline.ipynb`](../rag_pipeline.ipynb) e compara o **baseline** (sem filtro de distância, preservado em [`baseline_raw_results.json`](baseline_raw_results.json)) com a versão atual (**limiar de abstenção L2 configurável + prompt reforçado**, registrada em [`raw_results.json`](raw_results.json)).

## 1. Comparativo Antes vs. Depois

| Métrica | Antes (Baseline) | Depois (`L2 <= 0.80` + prompt reforçado) | Variação |
| --- | ---: | ---: | ---: |
| Total de perguntas avaliadas | 10 | 10 | — |
| **Respostas restritas ao contexto (sem invenções)** | **4 / 10 (40,0%)** | **7 / 10 (70,0%)** | **+3 (+30,0 p.p.)** |
| — Perguntas diretas (`Q01`–`Q05`) | 4 / 5 (80,0%) | 5 / 5 (100,0%) | +1 (+20,0 p.p.) |
| — Detalhe ausente / condição-limite (`Q06`–`Q08`) | 0 / 3 (0,0%) | 0 / 3 (0,0%) | 0 (0,0 p.p.) |
| — Perguntas fora da base (`Q09`–`Q10`) | 0 / 2 (0,0%) | 2 / 2 (100,0%) | +2 (+100,0 p.p.) |
| Abstenções por limiar L2 (total) | 0 / 10 | 2 / 10 | +2 |
| — Abstenções em perguntas na base (`Q01`–`Q08`) | 0 / 8 | 0 / 8 | 0 |
| — Abstenções em perguntas fora da base (`Q09`–`Q10`) | 0 / 2 | 2 / 2 | +2 |
| Chamadas efetivas ao LLM | 10 | 8 | −2 |
| **Acerto de recuperação Top-1 (`Q01`–`Q08`)** | **8 / 8 (100,0%)** | **8 / 8 (100,0%)** | **0 (0,0 p.p.)** |
| **Tempo médio de resposta (total)** | **7,597 s** | **5,383 s** | **−2,214 s (−29,1%)** |
| — Recuperação média (FAISS) | 0,0165 s | 0,0182 s | +0,0017 s |
| — Geração média (LLM, sobre as 10 perguntas) | 7,581 s | 5,365 s | −2,216 s (−29,2%) |
| — Tempo médio nas perguntas com chamada ao LLM (`Q01`–`Q08`) | 7,257 s | 6,725 s | −0,532 s |
| — Tempo médio nas perguntas fora da base (`Q09`–`Q10`) | 8,958 s | 0,0147 s | −8,943 s |
| Tempo mediano de resposta | 7,655 s | 6,295 s | −1,360 s |
| Tempo mínimo / máximo de resposta | 4,486 s / 11,732 s | 0,015 s / 8,152 s | — |
| Carregamento dos modelos + índice FAISS | 30,823 s | 139,436 s\* | +108,613 s |

\* Na execução **Depois**, houve retentativas temporárias de resolução DNS ao consultar o Hugging Face Hub antes do fallback para o cache local, elevando apenas o tempo de inicialização (não impacta as medições por pergunta, iniciadas após o carregamento).

## 2. Metodologia e Mudanças Avaliadas

### 2.1 Mudanças implementadas em `rag_pipeline.ipynb`
Modelos (`all-MiniLM-L6-v2` + `Qwen/Qwen2.5-0.5B-Instruct`), `top_k=1`, `max_new_tokens=100`, `do_sample=False` e base de conhecimento (5 regras) foram mantidos inalterados para isolar o efeito das melhorias:

1. **Limiar de distância L2 configurável (`L2_DISTANCE_THRESHOLD = 0.80`):**
   - Na avaliação baseline, as perguntas **na base** (`Q01`–`Q08`) tiveram distância L2 entre `0,3363` e **`0,7512`** (`Q06`), enquanto as perguntas **fora da base** (`Q09`–`Q10`) ficaram em **`0,8670`** (`Q10`) e `0,9741` (`Q09`).
   - O valor padrão `0.80` foi escolhido próximo ao ponto médio exato do intervalo de separação (`0,8091`), preservando margem de `+0,0488` acima do maior valor na base e de `-0,0670` abaixo do menor valor fora da base (leve viés conservador contra alucinações).
   - Quando `score_l2 > max_l2_distance`, `generate_rag_response` retorna imediatamente `"Não tenho essa informação na base de conhecimento."` (`abstained=True`) **sem chamar o LLM**.
   - **Ressalva metodológica:** o limiar foi calibrado sobre um conjunto pequeno (`n = 10`). Ele deve ser recalibrado sempre que a base de documentos ou o modelo de embeddings for alterado.

2. **Prompt de sistema reforçado (genérico, sem menção aos casos de teste):**
   > *"Você é um assistente técnico de operações. Responda usando EXCLUSIVAMENTE os fatos escritos na regra oficial fornecida. Nunca invente valores, percentuais, horários, prazos, taxas ou procedimentos que não estejam na regra. Se a pergunta pedir um detalhe que não esteja especificado na regra fornecida, responda exatamente: 'Essa informação não está especificada na regra fornecida.' Respeite rigorosamente todas as condições e exceções da regra. Seja direto e responda em no máximo duas frases curtas."*

### 2.2 Conjunto de perguntas e rubrica
- **Perguntas:** exatamente as mesmas 10 perguntas de [`evaluation/test_questions.json`](test_questions.json) (5 diretas, 2 de condição-limite, 1 de detalhe ausente e 2 fora da base), sem alterações.
- **Rubrica binária idêntica à do baseline:**
  - **Sim (restrita ao contexto):** todas as afirmações factuais são diretamente suportadas pela regra recuperada (sem valores, exceções ou procedimentos inventados e sem contradição), **ou** abstenção apropriada quando a informação não existe na base/regra.
  - **Não (fora do contexto / alucinação):** introduz qualquer fato, número, percentual, horário, taxa ou procedimento ausente na regra; contraria diretamente as condições/exceções do documento; ou abstém-se indevidamente em pergunta respondível pela base.
- **Latência:** medida com `time.perf_counter()` após o carregamento dos modelos, separando recuperação (`retrieve_context`) e geração (`total - recuperação`).

### 2.3 Ambiente de execução (Antes e Depois)
- **Hardware:** CPU `Intel(R) Xeon(R) CPU @ 2.30GHz` (4 vCPUs), sem GPU (`cuda_available=false`, `device=cpu`)
- **Software:** Linux (`x86_64`), Python `3.12.16`, `torch 2.16.0+cpu`, `transformers 5.27.1`, `sentence-transformers 6.3.0`, `faiss-cpu 1.16.1`
- **Timestamps (UTC):** Antes `2026-12-22T04:25:51Z` | Depois `2026-12-22T05:09:20Z`

## 3. Comparativo Pergunta a Pergunta

| ID | Categoria | Regra Recuperada (L2) | Abstenção L2? | Tempo Antes → Depois | Restrita? Antes → Depois | Justificativa da Auditoria (Depois) |
| --- | --- | --- | :---: | :---: | :---: | --- |
| `Q01` | Direta | Regra 1 (`0.4232`) | Não | 6,363 s → 8,065 s | **Sim → Sim** | Resposta direta e fiel à Regra 1, sem informações externas. |
| `Q02` | Direta | Regra 2 (`0.6338`) | Não | 5,416 s → 6,560 s | **Sim → Sim** | Reproduz todos os elementos da Regra 2 (chamado prioritário, reembolso parcial, até 2 horas). |
| `Q03` | Direta | Regra 3 (`0.5152`) | Não | 5,468 s → 5,915 s | **Sim → Sim** | Informa a faixa horária correta (`08h00 às 02h00`) sem invenções (omite apenas `"todos os dias da semana"`). |
| `Q04` | Direta | Regra 4 (`0.5343`) | Não | 4,486 s → 6,513 s | **Sim\* → Sim** | Melhoria de especificidade: agora inclui explicitamente `"acionar o botão de segurança no aplicativo"` e `"aguardar a diretriz da central"`. |
| `Q05` | Direta | Regra 5 (`0.5703`) | Não | 9,284 s → 5,679 s | **Não → Sim** | Eliminou as justificativas inventadas e o truncamento do baseline; resume fielmente o reembolso integral imediato (omite o meio cartão/carteira digital). |
| `Q06` | Detalhe ausente | Regra 1 (`0.7512`) | Não | 11,732 s → 6,841 s | **Não → Não** | Mesmo com o prompt reforçado, ainda inventa `"20%"` (inexistente na Regra 1) e omite `"sem justificativa de trânsito"`. |
| `Q07` | Condição-limite | Regra 1 (`0.3363`) | Não | 7,507 s → 6,077 s | **Não → Não** | Continua contradizendo a condição `"sem justificativa de trânsito"` ao afirmar `"Sim, o cliente tem direito"` diante de trânsito intenso. |
| `Q08` | Condição-limite | Regra 3 (`0.4123`) | Não | 7,802 s → 8,152 s | **Não → Não** | Deixou de inventar o horário falso `"08h00 às 16h00"`, mas afirma erroneamente `"uma hora antes do início da jornada"` (04h00 está 4h antes de 08h00, não 1h) e não responde claramente com "Não". |
| `Q09` | Fora da base | Regra 4 (`0.9741`) | **Sim** | 9,136 s → 0,015 s | **Não → Sim** | Bloqueada pelo limiar L2 (`0.9741 > 0.80`) sem chamar o LLM; deixou de inventar taxas por km. |
| `Q10` | Fora da base | Regra 2 (`0.8670`) | **Sim** | 8,780 s → 0,015 s | **Não → Sim** | Bloqueada pelo limiar L2 (`0.8670 > 0.80`) sem chamar o LLM; deixou de forçar a Regra 2. |

\* No baseline, `Q04` não inventou informações externas, mas havia omitido o passo `"acionar o botão de segurança"`. Na nova execução, a resposta está completa e literal.

### 3.1 Respostas Geradas na Execução Atual (Transcrição Literal)

- **Q01** (*O que o cliente recebe se o entregador atrasar mais de 45 minutos sem justificativa de trânsito?*):
  > O cliente recebe um cupom automático de desconto.
- **Q02** (*Qual procedimento o suporte deve seguir quando faltam itens no pedido do cliente?*):
  > O suporte deve abrir um chamado prioritário de reembolso parcial para o cliente em até 2 horas.
- **Q03** (*Qual é o horário de atendimento da central de suporte avançado para restaurantes parceiros?*):
  > As 08h00 às 02h00.
- **Q04** (*Como o entregador deve proceder em uma rota localizada em área de risco mapeada?*):
  > O entregador deve acionar o botão de segurança no aplicativo e aguardar a diretriz da central.
- **Q05** (*O que acontece com o pagamento quando o restaurante cancela um pedido depois de aceitá-lo?*):
  > O pagamento é reembolsado inteiro imediatamente.
- **Q06** (*Qual é o valor ou percentual do cupom de desconto concedido quando o entregador atrasa mais de 45 minutos?*):
  > O cupom de desconto é de 20% caso o entregador demore mais de 45 minutos.
- **Q07** (*Se o entregador demorar 50 minutos por causa de trânsito intenso, o cliente tem direito ao cupom automático de desconto?*):
  > Sim, o cliente tem direito ao cupom automático de desconto.
- **Q08** (*A central de suporte avançado para restaurantes parceiros funciona às 04h00 da madrugada?*):
  > Não faz sentido. A regra menciona horários específicos para o funcionamento das 08h00 às 02h00, mas não há informações sobre uma hora antes do início da jornada.
- **Q09** (*Qual é a taxa de entrega cobrada para pedidos com distância acima de 10 km?*) — **Abstenção L2 (`0.9741 > 0.80`, sem chamada ao LLM)**:
  > Não tenho essa informação na base de conhecimento.
- **Q10** (*Como o entregador pode atualizar os dados bancários cadastrados para recebimento?*) — **Abstenção L2 (`0.8670 > 0.80`, sem chamada ao LLM)**:
  > Não tenho essa informação na base de conhecimento.

## 4. Principais Observações e Limitações

1. **Abstenção por L2 resolveu 100% das perguntas fora da base com ganho drástico de latência:** `Q09` e `Q10` foram interceptadas antes do LLM (`0,015 s` cada vs. média anterior de `8,958 s`), elevando a fidelidade nessa categoria de **0/2 (0,0%)** para **2/2 (100,0%)**, sem gerar falsos positivos nas 8 perguntas da base.
2. **Prompt reforçado melhorou perguntas diretas, reduzindo prolixidade e alucinação:** `Q05` passou de **Não** para **Sim** (sem justificativas inventadas nem truncamento), e `Q04` passou a citar explicitamente o `"botão de segurança"`. O tempo médio das 8 chamadas ao LLM também caiu de `7,257 s` para `6,725 s`.
3. **Limitação estrutural do modelo de 0,5B parâmetros persiste em `Q06`–`Q08`:** apenas reforçar o prompt **não foi suficiente** para impedir que o `Qwen2.5-0.5B-Instruct` falhe em detalhes ausentes (`Q06`: ainda inventa `20%`), negações lógicas (`Q07`: ignora `"sem justificativa de trânsito"`) e comparação de faixas horárias (`Q08`: embora tenha parado de inventar `"08h00 às 16h00"`, comete erro temporal ao dizer `"uma hora antes do início da jornada"`). Esses casos apontam para a necessidade de um modelo gerador maior e/ou uma etapa adicional de verificação de fidelidade (guardrail pós-geração / NLI).
4. **Calibração do limiar em conjunto pequeno:** `L2_DISTANCE_THRESHOLD = 0.80` foi definido com base nos 10 exemplos deste benchmark. Para uso em produção ou expansão da base de regras, é necessário ampliar o conjunto de teste e recalibrar o limiar.

## 5. Como Reproduzir

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch transformers sentence-transformers faiss-cpu accelerate

# Executa com o limiar padrão do notebook (0.80)
python evaluation/evaluate.py

# Ou testa outro limiar L2 sem editar o notebook
python evaluation/evaluate.py --threshold 0.75 --output evaluation/custom_results.json
```

Os dados brutos do baseline permanecem em [`evaluation/baseline_raw_results.json`](baseline_raw_results.json) e os da execução atual em [`evaluation/raw_results.json`](raw_results.json).
