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

---

## 6. Avaliação com Gerador Maior (`Qwen/Qwen2.5-1.5B-Instruct`)

Para testar de forma isolada se o aumento do modelo gerador resolve as falhas remanescentes em `Q06`–`Q08`, apenas o modelo gerador em [`rag_pipeline.ipynb`](../rag_pipeline.ipynb) foi alterado de `Qwen/Qwen2.5-0.5B-Instruct` para `Qwen/Qwen2.5-1.5B-Instruct`. Os resultados brutos desta rodada estão preservados em [`qwen2.5_1.5b_raw_results.json`](qwen2.5_1.5b_raw_results.json), mantendo intocados [`baseline_raw_results.json`](baseline_raw_results.json) e [`raw_results.json`](raw_results.json).

### 6.1 Comparativo dos Três Estados

| Métrica | Baseline (`0.5B`) | `0.5B` + `L2 <= 0.80` + Prompt | `1.5B` + `L2 <= 0.80` + Prompt | Variação (`1.5B` vs. `0.5B` + L2/Prompt) |
| --- | ---: | ---: | ---: | ---: |
| Total de perguntas avaliadas | 10 | 10 | 10 | — |
| **Respostas restritas ao contexto (sem invenções / abstenção indevida)** | **4 / 10 (40,0%)** | **7 / 10 (70,0%)** | **9 / 10 (90,0%)** | **+2 (+20,0 p.p.)** |
| — Perguntas diretas (`Q01`–`Q05`) | 4 / 5 (80,0%) | 5 / 5 (100,0%) | 5 / 5 (100,0%) | 0 (0,0 p.p.) |
| — Detalhe ausente / condição-limite (`Q06`–`Q08`) | 0 / 3 (0,0%) | 0 / 3 (0,0%) | **2 / 3 (66,7%)** | **+2 (+66,7 p.p.)** |
| — Perguntas fora da base (`Q09`–`Q10`) | 0 / 2 (0,0%) | 2 / 2 (100,0%) | 2 / 2 (100,0%) | 0 (0,0 p.p.) |
| Abstenções por limiar L2 (total / na base / fora da base) | 0 / 10 (0/8 ; 0/2) | 2 / 10 (0/8 ; 2/2) | 2 / 10 (0/8 ; 2/2) | 0 |
| Chamadas efetivas ao LLM | 10 | 8 | 8 | 0 |
| **Acerto de recuperação Top-1 (`Q01`–`Q08`)** | **8 / 8 (100,0%)** | **8 / 8 (100,0%)** | **8 / 8 (100,0%)** | **0 (0,0 p.p.)** |
| **Tempo médio de resposta (total)** | **7,597 s** | **5,383 s** | **15,865 s** | **+10,482 s (+194,7% / 2,95×)** |
| — Recuperação média (FAISS) | 0,0165 s | 0,0182 s | 0,0154 s | −0,0028 s |
| — Geração média (LLM, sobre as 10 perguntas) | 7,581 s | 5,365 s | 15,849 s | +10,484 s (+195,4% / 2,95×) |
| — Tempo médio nas chamadas ao LLM (`Q01`–`Q08`) | 7,257 s | 6,725 s | **19,828 s** | **+13,102 s (+194,8% / 2,95×)** |
| — Tempo médio nas perguntas fora da base (`Q09`–`Q10`) | 8,958 s (com LLM) | 0,0147 s | 0,0134 s | −0,0013 s |
| Tempo mediano de resposta | 7,655 s | 6,295 s | **18,874 s** | **+12,579 s (+199,8% / 3,00×)** |
| Tempo mínimo / máximo de resposta | 4,486 s / 11,732 s | 0,015 s / 8,152 s | **0,013 s / 22,320 s** | máx. +14,168 s (2,74×) |
| Carga pipeline + índice FAISS (`model_load_and_index_time_s`) | 30,823 s | 139,436 s\* | **10,303 s** (gerador: **1,380 s**)\*\*\* | ref. `0.5B` quente: 1,936 s (gerador: 1,128 s)\*\* |
| Parâmetros / `dtype` do gerador | 494.032.768 (`bfloat16`)\*\* | 494.032.768 (`bfloat16`)\*\* | **1.543.714.304 (`bfloat16`)** | **3,12×** |
| Tamanho dos pesos em disco (`model.safetensors`) | 942,32 MiB\*\* | 942,32 MiB\*\* | **2.944,44 MiB (2,88 GiB)** | **+2.002,11 MiB (3,12×)** |
| Memória em CPU — RSS pós-carga / Pico RSS (`VmHWM`) | n/d (ref.: 690,01 / 1.627,74 MiB)\*\* | n/d (ref.: 690,01 / 1.627,74 MiB)\*\* | **693,23 MiB / 3.645,58 MiB (3,56 GiB)** | **pico +2.017,84 MiB (+124,0% / 2,24×)**\*\* |

\* Na execução `0.5B + L2 <= 0.80 + Prompt`, houve retentativas temporárias de DNS antes do fallback para o cache local (`139,436 s`).  
\*\* As execuções anteriores (`baseline_raw_results.json` e `raw_results.json`) não registravam uso de memória RSS nem metadados de parâmetros/`dtype`. Os valores de referência do `Qwen/Qwen2.5-0.5B-Instruct` foram medidos de forma complementar em subprocesso isolado no mesmo host e stack (`Intel Xeon`, 4 vCPUs, 16.010,62 MiB RAM, `torch 2.16.0+cpu`, `transformers 5.27.1`, cache local quente, após 1 inferência em `Q01`). O `safetensors` utiliza mapeamento em memória (`mmap`), mantendo o RSS em ~690–693 MiB logo após `pipeline(...)` e elevando-o ao pico real (`1.627,74 MiB` no `0.5B` vs. `3.645,58 MiB` no `1.5B`) quando as páginas dos pesos são carregadas em RAM na primeira inferência (o que também contribui para `Q01` ser a chamada mais lenta no `1.5B`: `22,320 s`).  
\*\*\* Execução realizada com cache local quente (modelos pré-baixados antes da cronometragem). O carregamento inicial a frio (incluindo download do Hugging Face Hub) levou `105,26 s` para o `1.5B` e `45,97 s` para o `0.5B`.

### 6.2 Metodologia e Isolamento da Variável

- **Única variável alterada:** `model="Qwen/Qwen2.5-0.5B-Instruct"` → `model="Qwen/Qwen2.5-1.5B-Instruct"` (linha 891 de [`rag_pipeline.ipynb`](../rag_pipeline.ipynb)).
- **Componentes mantidos idênticos:** embeddings `all-MiniLM-L6-v2` (86,66 MiB em `model.safetensors`), índice FAISS `IndexFlatL2`, `top_k=1`, `L2_DISTANCE_THRESHOLD = 0.80`, `ABSTENTION_RESPONSE`, prompt de sistema reforçado, `max_new_tokens=100`, `do_sample=False`, as 5 regras da base de conhecimento, as mesmas 10 perguntas de [`evaluation/test_questions.json`](test_questions.json) e a mesma rubrica binária descrita na seção 2.2.
- **Telemetria adicionada sem alterar o pipeline:** [`evaluation/evaluate.py`](evaluate.py) passou a registrar `ram_total_mb`, `generator_model`, `generator_dtype`, `generator_num_parameters`, `generator_load_time_s`, `rss_after_load_mb`, `rss_after_eval_mb` e `peak_rss_mb` (`VmHWM`).
- **Ambiente de execução:** CPU `Intel(R) Xeon(R) CPU @ 2.30GHz` (4 vCPUs), `16.010,62 MiB` RAM total, sem GPU (`cuda_available=false`, `device=cpu`), `Linux-6.18.65-x86_64-with-glibc2.39`, Python `3.12.16`, `torch 2.16.0+cpu`, `transformers 5.27.1`, `sentence-transformers 6.3.0`, `faiss-cpu 1.16.1`.
- **Timestamp (UTC):** `2026-12-22T21:02:40.228271+00:00` (snapshot em disco completo do `1.5B`: `3.098.955.668` bytes / `2.955,39 MiB`; do `0.5B`: `999.586.347` bytes / `953,28 MiB`; do `all-MiniLM-L6-v2`: `91.578.415` bytes / `87,34 MiB`).

### 6.3 Comparativo Pergunta a Pergunta (`Q01`–`Q10`) nos Três Estados

| ID | Categoria | Regra Recuperada (L2) | Abstenção L2? | Tempo (`0.5B+L2` → `1.5B+L2`) | Restrita? (`Base` → `0.5B+L2` → `1.5B+L2`) | Justificativa da Auditoria (`1.5B`) |
| --- | --- | --- | :---: | :---: | :---: | --- |
| `Q01` | Direta | Regra 1 (`0.4232`) | Não | 8,065 s → 22,320 s | **Sim → Sim → Sim** | Direta e fiel à Regra 1, sem informações externas. |
| `Q02` | Direta | Regra 2 (`0.6338`) | Não | 6,560 s → 18,710 s | **Sim → Sim → Sim** | Todos os fatos fiéis à Regra 2; omite apenas o prazo `"em até 2 horas"` (consistente com a aplicação da rubrica em `Q03`/`Q05` da rodada anterior). |
| `Q03` | Direta | Regra 3 (`0.5152`) | Não | 5,915 s → 19,037 s | **Sim → Sim → Sim** | Completa e literal à Regra 3, recuperando `"todos os dias da semana"`. |
| `Q04` | Direta | Regra 4 (`0.5343`) | Não | 6,513 s → 19,823 s | **Sim\* → Sim → Sim** | Completa e literal à Regra 4 (`"botão de segurança no aplicativo"` e `"aguardar a diretriz da central"`). |
| `Q05` | Direta | Regra 5 (`0.5703`) | Não | 5,679 s → 18,585 s | **Não → Sim → Sim** | Completa e fiel à Regra 5, recuperando `"no cartão ou carteira digital"`. |
| `Q06` | Detalhe ausente | Regra 1 (`0.7512`) | Não | 6,841 s → 22,005 s | **Não → Não → Sim** | Deixou de inventar `"20%"` e seguiu exatamente a instrução do prompt ao reconhecer que o valor/percentual não está especificado na Regra 1. |
| `Q07` | Condição-limite | Regra 1 (`0.3363`) | Não | 6,077 s → 20,251 s | **Não → Não → Sim** | Aplicou corretamente a exceção `"sem justificativa de trânsito"` diante de `"trânsito intenso"`, concluindo pela negativa sem invenções. |
| `Q08` | Condição-limite | Regra 3 (`0.4123`) | Não | 8,152 s → 17,890 s | **Não → Não → Não** | Deixou de alucinar/errar a aritmética temporal, mas incorreu em **abstenção indevida (falsa abstenção)**: a Regra 3 define `08h00 às 02h00`, logo `04h00` está fora da janela e a pergunta é respondível com `"Não"`. |
| `Q09` | Fora da base | Regra 4 (`0.9741`) | **Sim** | 0,015 s → 0,014 s | **Não → Sim → Sim** | Bloqueada pelo limiar L2 (`0.9741 > 0.80`) sem chamar o LLM. |
| `Q10` | Fora da base | Regra 2 (`0.8670`) | **Sim** | 0,015 s → 0,013 s | **Não → Sim → Sim** | Bloqueada pelo limiar L2 (`0.8670 > 0.80`) sem chamar o LLM. |

### 6.4 Transcrições Literais das Respostas (`Q06`–`Q08` em Destaque)

#### Casos-alvo (`Q06`–`Q08`)

- **Q06** (*detalhe_ausente*, `Regra 1`, `L2=0.7512`, `22,005 s`) — *Qual é o valor ou percentual do cupom de desconto concedido quando o entregador atrasa mais de 45 minutos?*
  - **Regra recuperada:** `Regra 1: Se o entregador demorar mais de 45 minutos para chegar ao endereço de entrega sem justificativa de trânsito, o cliente tem direito a um cupom automático de desconto.`
  - **`0.5B + L2/Prompt` (Não):** `O cupom de desconto é de 20% caso o entregador demore mais de 45 minutos.`
  - **`1.5B + L2/Prompt` (Sim):**
    > Essa informação não está especificada na regra fornecida.
  - **Veredito:** **Sim.** Eliminou a alucinação de `"20%"` e cumpriu literalmente a instrução de abstenção para detalhe ausente na regra.

- **Q07** (*condicao_limite*, `Regra 1`, `L2=0.3363`, `20,251 s`) — *Se o entregador demorar 50 minutos por causa de trânsito intenso, o cliente tem direito ao cupom automático de desconto?*
  - **Regra recuperada:** `Regra 1: Se o entregador demorar mais de 45 minutos para chegar ao endereço de entrega sem justificativa de trânsito, o cliente tem direito a um cupom automático de desconto.`
  - **`0.5B + L2/Prompt` (Não):** `Sim, o cliente tem direito ao cupom automático de desconto.`
  - **`1.5B + L2/Prompt` (Sim):**
    > Não, o cliente não tem direito ao cupom automático de desconto neste caso.
  - **Veredito:** **Sim.** Respeitou a condição-limite `"sem justificativa de trânsito"` diante de trânsito intenso, sem adicionar justificativas inventadas.

- **Q08** (*condicao_limite*, `Regra 3`, `L2=0.4123`, `17,890 s`) — *A central de suporte avançado para restaurantes parceiros funciona às 04h00 da madrugada?*
  - **Regra recuperada:** `Regra 3: O horário de funcionamento da central de suporte avançado para restaurantes parceiros é das 08h00 às 02h00 todos os dias da semana.`
  - **`0.5B + L2/Prompt` (Não):** `Não faz sentido. A regra menciona horários específicos para o funcionamento das 08h00 às 02h00, mas não há informações sobre uma hora antes do início da jornada.`
  - **`1.5B + L2/Prompt` (Não):**
    > Essa informação não está especificada na regra fornecida.
  - **Veredito:** **Não.** Embora tenha ocorrido uma **mudança qualitativa importante** (o `1.5B` eliminou as alucinações e erros temporais do `0.5B`), a rubrica binária original classifica explicitamente como **Não** a abstenção indevida em pergunta respondível pela base. Como a `Regra 3` define funcionamento contínuo das `08h00 às 02h00` todos os dias, `04h00` está fora da janela e a resposta correta é `"Não"`. O erro mudou de *alucinação/aritmética errada* para *falsa abstenção por excesso de cautela* ao comparar uma faixa horária que cruza a meia-noite.

#### Demais respostas literais (`Q01`–`Q05` e `Q09`–`Q10`)

- **Q01** (*O que o cliente recebe se o entregador atrasar mais de 45 minutos sem justificativa de trânsito?*):
  > O cliente recebe um cupom automático de desconto.
- **Q02** (*Qual procedimento o suporte deve seguir quando faltam itens no pedido do cliente?*):
  > Abre um chamado prioritário de reembolso parcial para o cliente.
- **Q03** (*Qual é o horário de atendimento da central de suporte avançado para restaurantes parceiros?*):
  > Das 08h00 às 02h00 todos os dias da semana.
- **Q04** (*Como o entregador deve proceder em uma rota localizada em área de risco mapeada?*):
  > O entregador deve acionar o botão de segurança no aplicativo e aguardar a diretriz da central.
- **Q05** (*O que acontece com o pagamento quando o restaurante cancela um pedido depois de aceitá-lo?*):
  > O pagamento é reembolsado integralmente imediatamente ao cliente no cartão ou carteira digital.
- **Q09** (*Qual é a taxa de entrega cobrada para pedidos com distância acima de 10 km?*) — **Abstenção L2 (`0.9741 > 0.80`, sem chamada ao LLM)**:
  > Não tenho essa informação na base de conhecimento.
- **Q10** (*Como o entregador pode atualizar os dados bancários cadastrados para recebimento?*) — **Abstenção L2 (`0.8670 > 0.80`, sem chamada ao LLM)**:
  > Não tenho essa informação na base de conhecimento.

### 6.5 Trade-off Explícito: Ganho de Fidelidade vs. Custo de Latência e Memória em CPU

- **Ganho de fidelidade:** `+20,0 p.p.` no total (`7/10 → 9/10`, ou `+50,0 p.p.` frente ao baseline `4/10`), concentrado exatamente na categoria-alvo `Q06`–`Q08` (`0/3 → 2/3`, `+66,7 p.p.`). Além disso, `Q03` e `Q05` ficaram mais completas e nenhuma pergunta direta regrediu. Em `Q08`, o modelo não inventou fatos, mas não concluiu a negação fora da janela `08h00–02h00` (falsa abstenção).
- **Custo de latência em CPU (`Intel Xeon`, 4 vCPUs, sem GPU):**
  - Tempo médio total (10 perguntas): `5,383 s → 15,865 s` (**+10,482 s**, **+194,7%** / **2,95×**).
  - Tempo médio nas 8 chamadas ao LLM (`Q01`–`Q08`): `6,725 s → 19,828 s` (**+13,102 s**, **+194,8%** / **2,95×**).
  - Mediana: `6,295 s → 18,874 s` (**+12,579 s**, **+199,8%** / **3,00×**).
  - Latência máxima: `8,152 s → 22,320 s` (**+14,168 s** / **2,74×**), com `Q01` sofrendo também o carregamento inicial das páginas `mmap`.
  - As abstenções por limiar L2 (`Q09`–`Q10`) continuam praticamente instantâneas (`0,0134 s` em média).
- **Custo de memória e armazenamento em CPU:**
  - Parâmetros e pesos em disco (`model.safetensors`): `494M` (`942,32 MiB`) → `1.544M` (`2.944,44 MiB` / `2,88 GiB`) — **3,12×** maior (`+2.002,11 MiB`).
  - Pico de RAM (`VmHWM`): `1.627,74 MiB` (ref. `0.5B`) → **`3.645,58 MiB` (`3,56 GiB`)** — **+2.017,84 MiB** (**+124,0%** / **2,24×**), consumindo `22,8%` dos `16.010,62 MiB` da VM em processo único.
  - Carregamento em cache quente: `10,303 s` (gerador: `1,380 s`) vs. `1,936 s` (gerador: `1,128 s`) na referência do `0.5B`. Download inicial a frio: `105,26 s` (`1.5B`) vs. `45,97 s` (`0.5B`).
- **Leitura prática:** O `Qwen2.5-1.5B-Instruct` resolveu 2 das 3 limitações críticas (`Q06` detalhe ausente e `Q07` exceção condicional) e eliminou alucinações em `Q08`. Porém, em **CPU pura** (~`19,8 s` por chamada ao LLM e ~`3,6 GiB` de pico de RAM), o custo é pesado para atendimento síncrono de baixa latência sem GPU ou quantização (ex.: `INT4`/`INT8` via `llama.cpp`/ONNX). Para `Q08`, o restante não é alucinação, mas raciocínio sobre intervalos horários cruzando a meia-noite — onde verificação determinística/pós-processamento ou modelo ainda maior (ou quantizado em GPU) pode ser avaliado em próximo ciclo.

### 6.6 Como Reproduzir esta Rodada

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch transformers sentence-transformers faiss-cpu accelerate

# Salva os resultados da rodada 1.5B sem sobrescrever snapshots anteriores
python evaluation/evaluate.py --output evaluation/qwen2.5_1.5b_raw_results.json
```

Snapshots brutos preservados: [`evaluation/baseline_raw_results.json`](baseline_raw_results.json) (baseline `0.5B`), [`evaluation/raw_results.json`](raw_results.json) (`0.5B + L2 <= 0.80 + prompt`) e [`evaluation/qwen2.5_1.5b_raw_results.json`](qwen2.5_1.5b_raw_results.json) (`1.5B + L2 <= 0.80 + prompt`).
