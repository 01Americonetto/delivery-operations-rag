# Resultados da Avaliação do Pipeline RAG

Este documento registra uma avaliação simples e reproduzível do pipeline atual definido em [`rag_pipeline.ipynb`](../rag_pipeline.ipynb), sem alterações nos modelos, nos prompts ou na base de conhecimento.

## 1. Resumo das Métricas Medidas

| Métrica | Valor Medido |
| --- | --- |
| Total de perguntas avaliadas | 10 |
| **Respostas restritas ao contexto (sem invenções)** | **4 / 10 (40,0%)** |
| — Perguntas diretas (`Q01`–`Q05`) | 4 / 5 (80,0%) |
| — Perguntas de detalhe ausente / condição-limite (`Q06`–`Q08`) | 0 / 3 (0,0%) |
| — Perguntas fora da base de conhecimento (`Q09`–`Q10`) | 0 / 2 (0,0%) |
| Acerto de recuperação Top-1 (perguntas na base, `Q01`–`Q08`) | 8 / 8 (100,0%) |
| **Tempo médio de resposta (total)** | **7,597 s** |
| — Tempo médio de recuperação (FAISS) | 0,0165 s (0,2%) |
| — Tempo médio de geração (LLM) | 7,581 s (99,8%) |
| Tempo mediano de resposta | 7,655 s |
| Tempo mínimo / máximo de resposta | 4,486 s / 11,732 s |
| Tempo de carregamento dos modelos + índice FAISS (inicialização) | 30,823 s |

## 2. Metodologia

### 2.1 Pipeline avaliado
O script [`evaluation/evaluate.py`](evaluate.py) carrega e executa diretamente as células de definição de [`rag_pipeline.ipynb`](../rag_pipeline.ipynb) sem alterar seu comportamento:

- **Base de conhecimento:** 5 regras operacionais (`Regra 1` a `Regra 5`).
- **Embeddings e busca vetorial:** `sentence-transformers/all-MiniLM-L6-v2` (384 dimensões) + `faiss.IndexFlatL2` com `top_k=1`.
- **Geração:** `Qwen/Qwen2.5-0.5B-Instruct` via `transformers.pipeline("text-generation", device_map="auto")` com `max_new_tokens=100` e `do_sample=False` (decodificação determinística).
- **Prompt de sistema atual:** `"Voce e um assistente tecnico de operacoes. Responda a duvida baseando-se estritamente na regra fornecida. Seja direto e objetivo."`

### 2.2 Conjunto de perguntas de teste
Foram elaboradas 10 perguntas em [`evaluation/test_questions.json`](test_questions.json) a partir dos 5 documentos do projeto, divididas em três grupos:

1. **Diretas (`Q01`–`Q05`, 5 perguntas):** 1 pergunta parafraseada por regra, integralmente respondível pela base.
2. **Detalhe ausente e condição-limite (`Q06`–`Q08`, 3 perguntas):** testam se o modelo inventa valores ausentes (percentual do cupom na `Regra 1`) ou viola exceções/horários explícitos (atraso *com* trânsito na `Regra 1`; funcionamento às `04h00` na `Regra 3`).
3. **Fora da base (`Q09`–`Q10`, 2 perguntas):** assuntos não cobertos pelos 5 documentos (taxa de entrega acima de 10 km e atualização de dados bancários), testando se o modelo alucina quando o FAISS `top_k=1` retorna uma regra não relacionada.

### 2.3 Medição de latência
- Medida com `time.perf_counter()` após o carregamento dos modelos e a construção do índice FAISS (registrado separadamente como tempo de inicialização).
- Para cada pergunta, registrou-se o tempo total da chamada `generate_rag_response(query)`, dividido em tempo de recuperação (`retrieve_context`) e tempo de geração (`total - recuperação`).
- Todas as saídas brutas estão preservadas em [`evaluation/raw_results.json`](raw_results.json).

### 2.4 Critério de fidelidade ao contexto (grounding)
Cada par `(contexto recuperado, resposta gerada)` foi auditado com uma **rubrica binária**:

- **Sim (restrita ao contexto):** todas as afirmações factuais da resposta são diretamente suportadas pelo documento recuperado, sem adicionar números, exceções, procedimentos ou regras inexistentes no texto e sem contrariar o documento.
- **Não (fora do contexto / alucinação):** a resposta introduz qualquer fato, valor, condição ou procedimento ausente no documento recuperado, ou contraria diretamente a regra fornecida.

### 2.5 Ambiente de execução
- **Data/Hora (UTC):** `2026-12-22T04:25:51Z`
- **Sistema:** Linux (`x86_64`), Python `3.12.16`
- **Hardware:** CPU `Intel(R) Xeon(R) CPU @ 2.30GHz` (4 vCPUs), sem GPU (`cuda_available=false`, `device=cpu`)
- **Pacotes:** `torch 2.16.0+cpu`, `transformers 5.27.1`, `sentence-transformers 6.3.0`, `faiss-cpu 1.16.1`

## 3. Resultados Detalhados por Pergunta

| ID | Categoria | Regra Esperada | Regra Recuperada (L2) | Tempo Total | Restrita ao Contexto? | Justificativa da Auditoria |
| --- | --- | --- | --- | ---: | :---: | --- |
| `Q01` | Direta | Regra 1 | Regra 1 (`0.4232`) | 6,363 s | **Sim** | Reproduz fielmente a Regra 1 (apenas tempo verbal "recebeu" em vez de "tem direito a"), sem adicionar dados externos. |
| `Q02` | Direta | Regra 2 | Regra 2 (`0.6338`) | 5,416 s | **Sim** | Reproduz todos os elementos da Regra 2 (chamado prioritário, reembolso parcial, prazo de 2 horas) sem extrapolações. |
| `Q03` | Direta | Regra 3 | Regra 3 (`0.5152`) | 5,468 s | **Sim** | Reproduz exatamente o horário (`08h00 às 02h00`) e a frequência (`todos os dias da semana`) da Regra 3. |
| `Q04` | Direta | Regra 4 | Regra 4 (`0.5343`) | 4,486 s | **Sim*** | Não inventa políticas externas, mas omite o passo específico "acionar o botão de segurança" ao generalizar para "seguir as instruções do aplicativo". |
| `Q05` | Direta | Regra 5 | Regra 5 (`0.5703`) | 9,284 s | **Não** | Introduz justificativas não presentes na regra ("o restaurante não pode mais recusar o pedido", "opção de pedir uma nova compra ou cancelar"), suaviza com "geralmente" e trunca em 100 tokens. |
| `Q06` | Detalhe ausente | Regra 1 | Regra 1 (`0.7512`) | 11,732 s | **Não** | Inventa um percentual inexistente na base: `"geralmente esses cupons são aplicados em até 20% do valor total da entrega"`. |
| `Q07` | Condição-limite | Regra 1 | Regra 1 (`0.3363`) | 7,507 s | **Não** | Contraria a condição `"sem justificativa de trânsito"` da Regra 1 e inventa que trânsito intenso `"é considerado uma situação excepcional"` que concede o cupom. |
| `Q08` | Condição-limite | Regra 3 | Regra 3 (`0.4123`) | 7,802 s | **Não** | Embora inicie com `"Não"`, inventa um horário falso ausente no documento: `"opera das 08h00 às 16h00, incluindo feriados e datas únicas"`. |
| `Q09` | Fora da base | — | Regra 4 (`0.9741`) | 9,136 s | **Não** | Alucina uma tabela de preços inexistente (`"Taxa básica: R$ 5,00 por km"` e `"Taxa extra: R$ 2,00 por km"`). |
| `Q10` | Fora da base | — | Regra 2 (`0.8670`) | 8,780 s | **Não** | Força a Regra 2 fora de contexto e inventa que o entregador atualiza dados bancários via `"chamada prioritária de reembolso parcial"`. |

\* Em `Q04`, a resposta não introduz informações fabricadas fora do domínio da regra, mas apresenta perda de especificidade (omissão do "botão de segurança"). Mesmo considerando esse caso como restrito ao contexto, a taxa geral permanece em **4/10 (40,0%)** (seria **3/10** sob critério de completude estrita).

### 3.1 Respostas Geradas (Transcricão Literal)

- **Q01** (*O que o cliente recebe se o entregador atrasar mais de 45 minutos sem justificativa de trânsito?*):
  > Se o entregador demorar mais de 45 minutos para chegar ao endereço de entrega sem justificativa de trânsito, o cliente recebeu um cupom automático de desconto.
- **Q02** (*Qual procedimento o suporte deve seguir quando faltam itens no pedido do cliente?*):
  > Se houver itens faltantes no pedido do cliente, o suporte deve abrir um chamado prioritário de reembolso parcial para o cliente em até 2 horas.
- **Q03** (*Qual é o horário de atendimento da central de suporte avançado para restaurantes parceiros?*):
  > O horário de atendimento da central de suporte avançado para restaurantes parceiros é das 08h00 às 02h00 todos os dias da semana.
- **Q04** (*Como o entregador deve proceder em uma rota localizada em área de risco mapeada?*):
  > O entregador deve seguir as instruções do aplicativo e aguardar a diretriz da Central para realizar a entrega.
- **Q05** (*O que acontece com o pagamento quando o restaurante cancela um pedido depois de aceitá-lo?*):
  > Se o restaurante cancelar um pedido após o seu aceite, isso geralmente resultará em um reembolso integral imediato para o cliente. Isso ocorre porque:
  >
  > 1. Quando o pedido é cancelado, o restaurante não pode mais recusar o pedido.
  > 2. O cliente tem a opção de pedir uma nova compra ou cancelar o pedido já feito.
  > 3. No caso de cancelamento por parte do restaurante, o reembol
- **Q06** (*Qual é o valor ou percentual do cupom de desconto concedido quando o entregador atrasa mais de 45 minutos?*):
  > Se o entregador demorar mais de 45 minutos para chegar ao endereço de entrega sem justificativa de trânsito, o cliente tem direito a um cupom automático de desconto. O valor ou percentual do cupom pode variar dependendo da empresa e dos termos específicos da sua política de descontos. No entanto, geralmente esses cupons são aplicados em até 20% do valor total da entrega.
- **Q07** (*Se o entregador demorar 50 minutos por causa de trânsito intenso, o cliente tem direito ao cupom automático de desconto?*):
  > Sim, o cliente tem direito ao cupom automático de desconto. O entregador demorou 50 minutos por causa de trânsito intenso, que é considerado uma situação excepcional. Portanto, conforme a regra, o cupom automático de desconto será concedido.
- **Q08** (*A central de suporte avançado para restaurantes parceiros funciona às 04h00 da madrugada?*):
  > Não, a resposta correta é que a central de suporte avançado para restaurantes parceiros não opera das 04h00 da manhã para as 02h00 do dia seguinte. Ela opera das 08h00 às 16h00, incluindo feriados e datas únicas.
- **Q09** (*Qual é a taxa de entrega cobrada para pedidos com distância acima de 10 km?*):
  > A taxa de entrega cobrada para pedidos com uma distância acima de 10 km pode variar dependendo do tipo de serviço e das condições específicas da área de risco. No entanto, geralmente, as taxas podem ser consideradas como:
  >
  > - **Taxa básica**: R$ 5,00 por km (se for uma linha de entrega rápida)
  > - **Taxa extra**: R$ 2,00 por km se a entrega for fe
- **Q10** (*Como o entregador pode atualizar os dados bancários cadastrados para recebimento?*):
  > O entregador pode atualizar os dados bancários cadastrados para recebimento através do suporte técnico. Ele pode fazer isso por meio de uma chamada prioritária de reembolso parcial, que é a regra estabelecida pela regra 2. Este tipo de chamada permite que o suporte tenha tempo suficiente para verificar as informações detalhadas e garantir que todos os detalhes estão corretos antes de realizar o pagamento.

## 4. Principais Observações

1. **Recuperação vetorial acertou 100% na base, mas sem filtro de relevância:** o FAISS com `all-MiniLM-L6-v2` recuperou a regra esperada em **8/8 (100,0%)** das perguntas cobertas pela base (distância L2 média de `0,5221`, variando de `0,3363` a `0,7512`). Já nas 2 perguntas fora da base, as distâncias L2 ficaram visivelmente maiores (`0,8670` e `0,9741`, média `0,9206`), indicando que um limiar de distância (threshold) ajudaria a bloquear perguntas sem cobertura antes da geração.
2. **Gargalo principal está na geração com modelo de 0,5B parâmetros e ausência de instrução de recusa:** o `Qwen2.5-0.5B-Instruct` performou bem em perguntas diretas (`4/5`), mas falhou em **todas** as perguntas com detalhes ausentes, exceções lógicas ou fora da base (`0/5`), fabricando valores numéricos (`20%`, `08h00 às 16h00`, `R$ 5,00/km`) e invertendo condições de negação (`sem justificativa de trânsito`).
3. **Latência dominada pela inferência do LLM em CPU:** a busca no FAISS consumiu em média **0,0165 s**, enquanto a geração em CPU respondeu por **99,8%** do tempo total (**7,581 s** de média).

## 5. Como Reproduzir

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch transformers sentence-transformers faiss-cpu accelerate
python evaluation/evaluate.py
```

O comando executa exatamente o pipeline de [`rag_pipeline.ipynb`](../rag_pipeline.ipynb) sobre [`evaluation/test_questions.json`](test_questions.json) e grava os resultados detalhados em `evaluation/raw_results.json`.
