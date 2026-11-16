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
