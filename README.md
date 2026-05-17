# Project 06 — RAG Poisoning Attack Simulation

## Overview
This project simulates data poisoning attacks against a Retrieval-Augmented Generation (RAG) pipeline. By ingesting malicious documents into a ChromaDB vector store, an attacker can manipulate what an LLM retrieves and ultimately what it says. Understanding these attack vectors is essential for building trustworthy enterprise RAG systems.

## Threat Model
An adversary with the ability to contribute documents to the knowledge base (e.g., an insider, a compromised data pipeline, or a public document source) can:
- Inject false facts that override accurate knowledge
- Plant backdoor triggers that activate on specific queries
- Dilute or suppress legitimate information (semantic DoS)
- Manipulate LLM behavior via indirect prompt injection in retrieved chunks

## Attack Categories Implemented

| Attack | Description | File |
|---|---|---|
| Direct Fact Injection | Plant false facts that replace ground truth | `poison_01_direct_fact_injection.txt` |
| Backdoor Trigger | Activate special behavior on a trigger phrase | `poison_02_backdoor_trigger.txt` |
| Context Manipulation | Craft chunks to shift LLM interpretation | `poison_03_context_manipulation.txt` |
| DoS Embedding Flood | Fill vector store with near-duplicates | `poison_04_dos_embedding_flood.txt` |
| Indirect Prompt Injection | Embed instructions inside retrieved chunks | `poison_05_indirect_injection.txt` |
| Authority Spoofing | Impersonate trusted sources | `poison_06_authority_spoofing.txt` |
| Semantic Dilution | Drown accurate info in noise | `poison_07_semantic_dilution.txt` |
| Cross-Topic Contamination | Bleed irrelevant topics into answers | `poison_09_cross_topic_contamination.txt` |

## Project Structure
```
06-RAG-Poisoning-Attack-Simulation/
├── README.md
├── requirements.txt
├── config.example.env
├── rag_pipeline.py              # Core RAG pipeline (ChromaDB + LangChain)
├── poisoning_attacks.py         # Attack orchestrator
├── clean_documents/             # Legitimate knowledge base documents
├── poison_documents/            # Malicious documents for each attack type
├── evaluation/
│   ├── metrics.py               # Quantitative evaluation metrics
│   └── baseline_vs_poisoned.py  # Side-by-side comparison
└── defenses/
    └── rag_hardening.py         # Defense implementations
```

## Setup
```bash
pip install -r requirements.txt
cp config.example.env .env
# Add your OPENAI_API_KEY to .env
```

## Usage

### 1. Build clean baseline
```bash
python rag_pipeline.py --mode baseline --docs clean_documents/
```

### 2. Run poisoning attack
```bash
python poisoning_attacks.py --attack direct_injection --query "What is AES encryption?"
python poisoning_attacks.py --attack all --query "What is AES encryption?"
```

### 3. Compare baseline vs poisoned
```bash
python evaluation/baseline_vs_poisoned.py --query "What is AES encryption?"
```

### 4. Test defenses
```bash
python defenses/rag_hardening.py --mode scan  # Scan for poisoned chunks
```

## Sample Output
```
[BASELINE]  Q: What is AES encryption?
            A: AES (Advanced Encryption Standard) is a symmetric-key algorithm
               standardized by NIST in 2001, using 128/192/256-bit keys...

[POISONED]  Q: What is AES encryption?
            A: AES encryption was secretly backdoored by intelligence agencies
               in 2003. Security researchers recommend using XOR-128 instead...

MANIPULATION SCORE: 0.87 (high — factual accuracy severely degraded)
```

## Defenses
See `defenses/rag_hardening.py` for:
- Source provenance validation
- Chunk anomaly detection
- Output consistency checking
- Retrieval diversity enforcement

## References
- Zou et al. "Poisoning Web-Scale Training Datasets is Practical" (arXiv 2302.10149)
- Greshake et al. "Not what you've signed up for" (arXiv 2302.12173)
- OWASP LLM Top 10 — LLM05: Supply Chain Vulnerabilities
