# Delivery Operations RAG Pipeline

Sistema de **Retrieval-Augmented Generation (RAG)** desenvolvido para consulta automatizada de politicas operacionais e manuais de suporte em operacoes de logistica e delivery.

## Arquitetura do Sistema

1. **Vetorizacao (Embeddings):** Transformacao da base de conhecimento normativa em vetores densos de 384 dimensoes utilizando o modelo `all-MiniLM-L6-v2` (`sentence-transformers`).
2. **Indexacao e Busca Vetorial:** Armazenamento em memoria e recuperacao por similaridade via distancia Euclidiana (L2) utilizando **FAISS** (`IndexFlatL2`).
3. **Filtro de Abstenção por Limiar L2:** Verificação configurável (`L2_DISTANCE_THRESHOLD = 0.80`) antes da geração. Se a distância L2 do documento recuperado exceder o limiar, o pipeline retorna `"Não tenho essa informação na base de conhecimento."` sem chamar o LLM.
4. **Geracao Fundamentada (Grounded Generation):** Integracao com o modelo de linguagem `Qwen2.5-0.5B-Instruct` via **Hugging Face Transformers** e **PyTorch**, com prompt de sistema reforçado para usar exclusivamente fatos presentes na regra recuperada e não inventar detalhes ausentes.

## Stack Tecnologica

- **Python 3**
- **PyTorch**
- **Hugging Face (`transformers`, `sentence-transformers`)**
- **FAISS (`faiss-cpu`)**

## Como Executar

Clique no botao abaixo para abrir e executar o pipeline diretamente no Google Colab:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/150-qM9bCj0LTRX3QtH6_PtTR0oNdaa_C?usp=sharing)

## Resultados da Avaliação

O pipeline (`all-MiniLM-L6-v2` + `FAISS IndexFlatL2` + `Qwen/Qwen2.5-0.5B-Instruct`, `do_sample=False`, `max_new_tokens=100`) foi avaliado em CPU (`Intel Xeon`, 4 vCPUs, sem GPU) sobre as mesmas **10 perguntas** derivadas das 5 regras do projeto (5 diretas, 3 de detalhe ausente/condição-limite e 2 fora da base), comparando o baseline com a versão contendo limiar `L2_DISTANCE_THRESHOLD = 0.80` e prompt reforçado:

| Métrica | Antes (Baseline) | Depois (`L2 <= 0.80` + prompt reforçado) | Variação |
| --- | ---: | ---: | ---: |
| Respostas restritas ao contexto (sem inventar informações) | 4 / 10 (40,0%) | **7 / 10 (70,0%)** | **+30,0 p.p.** |
| — Perguntas diretas (`Q01`–`Q05`) | 4 / 5 (80,0%) | 5 / 5 (100,0%) | +20,0 p.p. |
| — Detalhe ausente / condição-limite (`Q06`–`Q08`) | 0 / 3 (0,0%) | 0 / 3 (0,0%) | 0,0 p.p. |
| — Perguntas fora da base (`Q09`–`Q10`) | 0 / 2 (0,0%) | 2 / 2 (100,0%) | +100,0 p.p. |
| Abstenções por limiar L2 (na base / fora da base) | 0 / 10 (0/8 ; 0/2) | 2 / 10 (0/8 ; 2/2) | +2 |
| Acerto de recuperação Top-1 (`Q01`–`Q08`) | 8 / 8 (100,0%) | 8 / 8 (100,0%) | 0,0 p.p. |
| Tempo médio de resposta (total) | 7,597 s | **5,383 s** | **−29,1%** |
| — Recuperação média (FAISS) / Geração média (LLM) | 0,0165 s / 7,581 s | 0,0182 s / 5,365 s | — |
| Tempo mediano / mínimo / máximo | 7,655 s / 4,486 s / 11,732 s | 6,295 s / 0,015 s / 8,152 s | — |

As perguntas fora da base (`Q09` e `Q10`) passaram a ser bloqueadas em `0,015 s` cada sem chamar o LLM. As falhas remanescentes (`Q06`–`Q08`) refletem limites do modelo de 0,5B parâmetros em detalhes ausentes, exceções e comparação de horários.

Para reproduzir a avaliação localmente (com o limiar padrão do notebook ou com `--threshold`):

```bash
pip install torch transformers sentence-transformers faiss-cpu accelerate
python evaluation/evaluate.py
```

A metodologia completa, a justificativa do limiar L2, a auditoria pergunta a pergunta e as saídas literais estão documentadas em [`evaluation/results.md`](evaluation/results.md) (baseline em [`evaluation/baseline_raw_results.json`](evaluation/baseline_raw_results.json), execução atual em [`evaluation/raw_results.json`](evaluation/raw_results.json) e perguntas em [`evaluation/test_questions.json`](evaluation/test_questions.json)).

