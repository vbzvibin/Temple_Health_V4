# 🏥 Temple Health: AI & ML Architecture Workflow

This document provides a deep-dive into the technical efforts, architectural patterns, and advanced technologies (LLM, ML, Agentic AI) that power the Temple Health Unified Intelligence Hub.

---

## 1. 🌐 System-Wide Workflow Overview

The Intelligence Hub bridges the gap between raw CMS regulatory data and executive-level financial strategy.

```mermaid
graph TD
    A[CMS Rules & Regulations] -->|Ingested & Chunked| B[(FAISS Vector DB)]
    C[Historical Claims Data] -->|Pattern Analysis| D[ML Predictive Engine]

    B --> E[Agentic Reasoner]
    D --> E

    E --> F{AI Collaboration Graph}
    F --> G[Regulatory Insights]
    F --> H[Financial Analysis]
    F --> I[Clinical Mitigation]

    F --> J[Executive Dashboard]
    F --> K[CDM Auto-Sync Automation]
```

---

## 2. 🧠 Predictive Machine Learning Layer

### **Model**: Random Forest Ensemble

The **Random Forest Classifier** in `ml_engine.py` is the backbone of our denial prediction.

- **Effort**: We've implemented a weighted probability system that scores claims across 6+ variables (Charges, Service Line, Complexity, etc.).
- **Logic**: It captures non-linear relationships between complex documentation (CC/MCC) and historical denial patterns to project risk before a claim is even submitted.

---

## 3. 🤖 Agentic AI Framework (LangGraph)

The **AI Strategic Advisor** is powered by a state-of-the-art multi-agent graph system.

### **The Agent Flow**:

1.  **Regulatory Specialist (RAG)**: Uses **OpenAI Embeddings** to semantically search the **FAISS** vector store for 2025 CMS rules.
2.  **Finance Analyst (Coder)**: Dynamically filters internal claims data to quantify the "Dollar Impact" of the rules found by the Regulatory agent.
3.  **CDI Lead (Strategist)**: Translates technical risks into clinical documentation improvement steps for hospital staff.
4.  **CDM Specialist (Auditor)**: Scans the Chargemaster for billing status mismatches (e.g., APC bundling compliance).
5.  **Final Orchestrator**: Uses **GPT-4o** to synthesize all agent outputs into a unified, executive-ready strategy brief.

---

## 4. ⚡ Automation & Persistence (CDM Auto-Sync)

Beyond insights, the system **executes changes**:

- **Batch Auditing**: Scans 2,500+ records against 2025 "Packaging" rules in milliseconds.
- **Auto-Correction**: Safely patches `chargemaster.csv` with automated backups and revenue impact quantification.

---

## 5. 📉 Advanced Financial Projections

We've implemented a **12-Month Simulation Engine** that calculates:

- **Revenue at Risk**: Projected loss if no action is taken.
- **Recoverable Opportunity**: Potential gains through AI-driven DRG upgrades.
- **Net Impact Trend**: A sophisticated trend analysis that accounts for seasonal volume shifts in hospital admissions.

---

### **Technology Stack Summary**

- **LLM**: OpenAI GPT-4o (Reasoning & Orchestration)
- **ML**: Scikit-Learn Random Forest (Predictive Modeling)
- **Vector DB**: FAISS (High-Performance Semantic Search)
- **Graph Framework**: LangGraph (Agent Coordination)
- **Visuals**: Plotly & Mermaid (Advanced Analytics)
- **Frontend**: Streamlit (Premium Executive UI)
