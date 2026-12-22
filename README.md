# Delivery Operations RAG Pipeline

Sistema de **Retrieval-Augmented Generation (RAG)** desenvolvido para consulta automatizada de politicas operacionais e manuais de suporte em operacoes de logistica e delivery.

## Arquitetura do Sistema

1. **Vetorizacao (Embeddings):** Transformacao da base de conhecimento normativa em vetores densos de 384 dimensoes utilizando o modelo `all-MiniLM-L6-v2` (`sentence-transformers`).
2. **Indexacao e Busca Vetorial:** Armazenamento em memoria e recuperacao por similaridade via distancia Euclidiana (L2) utilizando **FAISS** (`IndexFlatL2`).
3. **Filtro de Abstenção por Limiar L2:** Verificação configurável (`L2_DISTANCE_THRESHOLD = 0.80`) antes da geração. Se a distância L2 do documento recuperado exceder o limiar, o pipeline retorna `"Não tenho essa informação na base de conhecimento."` sem chamar o LLM.
4. **Geracao Fundamentada (Grounded Generation):** Integracao com o modelo de linguagem `Qwen2.5-1.5B-Instruct` via **Hugging Face Transformers** e **PyTorch**, com prompt de sistema reforçado para usar exclusivamente fatos presentes na regra recuperada e não inventar detalhes ausentes.

## Stack Tecnologica

- **Python 3**
- **PyTorch**
- **Hugging Face (`transformers`, `sentence-transformers`)**
- **FAISS (`faiss-cpu`)**

## Como Executar

Clique no botao abaixo para abrir e executar o pipeline diretamente no Google Colab:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/150-qM9bCj0LTRX3QtH6_PtTR0oNdaa_C?usp=sharing)

## Resultados da Avaliação

O pipeline (`all-MiniLM-L6-v2` + `FAISS IndexFlatL2`, `top_k=1`, `do_sample=False`, `max_new_tokens=100`) foi avaliado em CPU (`Intel Xeon`, 4 vCPUs, sem GPU) sobre as mesmas **10 perguntas** derivadas das 5 regras do projeto (5 diretas, 3 de detalhe ausente/condição-limite e 2 fora da base), comparando os três estados medidos:

| Métrica | Baseline (`0.5B`) | `0.5B` + `L2 <= 0.80` + Prompt | `1.5B` + `L2 <= 0.80` + Prompt |
| --- | ---: | ---: | ---: |
| Respostas restritas ao contexto (sem invenções / abstenção indevida) | 4 / 10 (40,0%) | 7 / 10 (70,0%) | **9 / 10 (90,0%)** |
| — Perguntas diretas (`Q01`–`Q05`) | 4 / 5 (80,0%) | 5 / 5 (100,0%) | 5 / 5 (100,0%) |
| — Detalhe ausente / condição-limite (`Q06`–`Q08`) | 0 / 3 (0,0%) | 0 / 3 (0,0%) | **2 / 3 (66,7%)** |
| — Perguntas fora da base (`Q09`–`Q10`) | 0 / 2 (0,0%) | 2 / 2 (100,0%) | 2 / 2 (100,0%) |
| Abstenções por limiar L2 (na base / fora da base) | 0 / 10 (0/8 ; 0/2) | 2 / 10 (0/8 ; 2/2) | 2 / 10 (0/8 ; 2/2) |
| Acerto de recuperação Top-1 (`Q01`–`Q08`) | 8 / 8 (100,0%) | 8 / 8 (100,0%) | 8 / 8 (100,0%) |
| Tempo médio de resposta (total) | 7,597 s | **5,383 s** | 15,865 s |
| — Recuperação média (FAISS) / Geração média (LLM) | 0,0165 s / 7,581 s | 0,0182 s / 5,365 s | 0,0154 s / 15,849 s |
| — Tempo médio nas chamadas ao LLM (`Q01`–`Q08`) | 7,257 s | 6,725 s | 19,828 s |
| Tempo mediano / mínimo / máximo | 7,655 s / 4,486 s / 11,732 s | 6,295 s / 0,015 s / 8,152 s | 18,874 s / 0,013 s / 22,320 s |
| Carga pipeline + índice FAISS | 30,823 s | 139,436 s\* | 10,303 s (cache quente) |
| Pico de RAM em CPU (`VmHWM`) | n/d (ref.: 1.627,74 MiB)\*\* | n/d (ref.: 1.627,74 MiB)\*\* | 3.645,58 MiB (3,56 GiB) |
| Pesos em disco (`model.safetensors`) | 942,32 MiB\*\* | 942,32 MiB\*\* | 2.944,44 MiB (2,88 GiB) |

\* A rodada `0.5B + L2 <= 0.80 + Prompt` teve retentativas temporárias de DNS antes do fallback para o cache local.  
\*\* Medição complementar do `0.5B` em subprocesso isolado no mesmo host/stack (cache quente, após 1 inferência em `Q01`).

A troca isolada para `Qwen/Qwen2.5-1.5B-Instruct` resolveu `Q06` (detalhe ausente) e `Q07` (exceção de trânsito), elevando a fidelidade para **9/10 (90,0%)**. Em `Q08` (`04h00` vs. janela `08h00–02h00`), o modelo deixou de alucinar, mas respondeu `"Essa informação não está especificada na regra fornecida."` (falsa abstenção em pergunta respondível, pontuada como **Não** pela rubrica). O ganho de **+20,0 p.p.** sobre o `0.5B + L2/prompt` custou **2,95×** na latência média (`5,383 s` → `15,865 s`; `19,828 s` por chamada ao LLM) e **2,24×** no pico de RAM em CPU (`1.627,74 MiB` → `3.645,58 MiB`).

Para reproduzir a avaliação localmente (preservando os snapshots anteriores):

```bash
pip install torch transformers sentence-transformers faiss-cpu accelerate
python evaluation/evaluate.py --output evaluation/qwen2.5_1.5b_raw_results.json
```

A metodologia completa, a auditoria pergunta a pergunta, as transcrições literais e a análise de trade-off estão documentadas em [`evaluation/results.md`](evaluation/results.md) (baseline em [`evaluation/baseline_raw_results.json`](evaluation/baseline_raw_results.json), `0.5B + L2/prompt` em [`evaluation/raw_results.json`](evaluation/raw_results.json), `1.5B + L2/prompt` em [`evaluation/qwen2.5_1.5b_raw_results.json`](evaluation/qwen2.5_1.5b_raw_results.json) e perguntas em [`evaluation/test_questions.json`](evaluation/test_questions.json)).
