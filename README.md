# Delivery Operations RAG Pipeline

Sistema de **Retrieval-Augmented Generation (RAG)** desenvolvido para consulta automatizada de politicas operacionais e manuais de suporte em operacoes de logistica e delivery.

## Arquitetura do Sistema

1. **Vetorizacao (Embeddings):** Transformacao da base de conhecimento normativa em vetores densos de 384 dimensoes utilizando o modelo `all-MiniLM-L6-v2` (`sentence-transformers`).
2. **Indexacao e Busca Vetorial:** Armazenamento em memoria e recuperacao por similaridade via distancia Euclidiana (L2) utilizando **FAISS** (`IndexFlatL2`).
3. **Geracao Fundamentada (Grounded Generation):** Integracao com o modelo de linguagem `Qwen2.5-0.5B-Instruct` via **Hugging Face Transformers** e **PyTorch**, restringindo a resposta estritamente ao contexto recuperado para mitigar alucinacoes.

## Stack Tecnologica

- **Python 3**
- **PyTorch**
- **Hugging Face (`transformers`, `sentence-transformers`)**
- **FAISS (`faiss-cpu`)**

## Como Executar

Clique no botao abaixo para abrir e executar o pipeline diretamente no Google Colab:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/150-qM9bCj0LTRX3QtH6_PtTR0oNdaa_C?usp=sharing)

## Resultados da Avaliação

O pipeline atual (`all-MiniLM-L6-v2` + `FAISS IndexFlatL2` + `Qwen/Qwen2.5-0.5B-Instruct`, `do_sample=False`, `max_new_tokens=100`) foi avaliado em CPU (`Intel Xeon`, 4 vCPUs, sem GPU) sobre um conjunto reproduzível de **10 perguntas** derivadas das 5 regras do projeto (5 diretas, 3 de detalhe ausente/condição-limite e 2 fora da base):

| Métrica | Resultado Medido |
| --- | --- |
| Respostas restritas ao contexto (sem inventar informações) | **4 / 10 (40,0%)** |
| — Perguntas diretas | 4 / 5 (80,0%) |
| — Detalhe ausente / condição-limite | 0 / 3 (0,0%) |
| — Perguntas fora da base | 0 / 2 (0,0%) |
| Acerto de recuperação Top-1 (perguntas na base) | **8 / 8 (100,0%)** |
| Tempo médio de resposta (total) | **7,597 s** (recuperação: 0,0165 s; geração: 7,581 s) |
| Tempo mediano / mínimo / máximo | 7,655 s / 4,486 s / 11,732 s |
| Carregamento dos modelos + índice FAISS (inicialização) | 30,823 s |

Para reproduzir a avaliação localmente:

```bash
pip install torch transformers sentence-transformers faiss-cpu accelerate
python evaluation/evaluate.py
```

A metodologia completa, a auditoria pergunta a pergunta e as saídas literais estão documentadas em [`evaluation/results.md`](evaluation/results.md) (dados brutos em [`evaluation/raw_results.json`](evaluation/raw_results.json) e perguntas em [`evaluation/test_questions.json`](evaluation/test_questions.json)).

