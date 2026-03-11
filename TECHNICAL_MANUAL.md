# 🧠 Technical AI/ML Manual: Implementation Details

This document complements the **[ARCHITECTURE.md](ARCHITECTURE.md)** by providing implementation-specific details for developers.

### **1. Predictive ML Engine (Denial Risk)**

- **File**: `ml_engine.py` -> `_train_denial_model()`
- **Technology**: `RandomForestClassifier` (Scikit-Learn).
- **Features**: One-hot encoded categorical variables (Payer, Service Line) + Numerical charges/age.
- **Output**: 0-1 probability score for claim denial.

### **2. Agentic RAG Pipeline**

- **File**: `agent_graph.py`
- **Retrieval**: FAISS Index stored in `Data/`.
- **LLM**: GPT-4o via LangChain.
- **Agents**: Collaborative graph-based reasoning with shared state.

### **3. CDM Automation logic**

- **File**: `ml_engine.py` -> `apply_cdm_patches()`
- **Safety**: Automated CSV backups with timestamped IDs.
- **Logic**: Rule-based auditing matched against regulatory semantic search results.

---

_Internal Technical Reference_
