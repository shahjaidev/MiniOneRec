# MiniOneRec Complete Pipeline Flow Diagram

## 📊 Overview
MiniOneRec is a generative recommendation framework that transforms items into semantic tokens (SIDs), trains language models to predict user preferences, and refines them with reinforcement learning.

---

## 🔄 Complete Pipeline Flow

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         PHASE 0: DATA PREPARATION                           │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
        ┌──────────────────────────────────────────────────┐
        │  Download Amazon Reviews Dataset                 │
        │  (2014/2018/2023 versions)                      │
        │  Sources: Amazon Reviews official pages         │
        └──────────────────────────────────────────────────┘
                                      │
                                      ▼
        ┌──────────────────────────────────────────────────┐
        │  Filter & Preprocess Data                       │
        │  Script: data/amazon18_data_process.sh          │
        │  • Filter by user_k=5, item_k=5                 │
        │  • Filter by date range (2017-10 to 2018-11)    │
        │  • Generate interaction files                    │
        │  Output: .inter files (user-item interactions)  │
        └──────────────────────────────────────────────────┘
                                      │
                                      ▼
        ┌──────────────────────────────────────────────────┐
        │  Generate Item Embeddings                        │
        │  Script: rq/amazon_text2emb.sh                  │
        │  • Concatenate: title + description             │
        │  • Encode with frozen text encoder (Qwen)       │
        │  Output: .emb-qwen-td.npy files                 │
        └──────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                     PHASE 1: SID CONSTRUCTION                               │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                        ┌─────────────┴─────────────┐
                        ▼                           ▼
        ┌───────────────────────────┐   ┌───────────────────────────┐
        │  Option A: RQ-VAE         │   │  Option B: RQ-Kmeans      │
        │  Script: rq/rqvae.sh      │   │  Script: rq/rqkmeans_     │
        │                           │   │         faiss.py          │
        │  • Train variational      │   │  • Clustering-based       │
        │    autoencoder            │   │    quantization           │
        │  • 3-level quantization   │   │  • FAISS acceleration     │
        │  • Epochs: 10000          │   │  • Higher collision rate  │
        │  • Batch: 20480           │   │                           │
        │  Output: best_collision_  │   │  Output: quantized codes  │
        │          model.pth        │   │                           │
        └───────────────────────────┘   └───────────────────────────┘
                        │                           │
                        └─────────────┬─────────────┘
                                      ▼
        ┌──────────────────────────────────────────────────┐
        │  Generate Semantic Indices (SIDs)               │
        │  Script: rq/generate_indices.py                 │
        │  • Convert embeddings → discrete tokens         │
        │  • Format: ['<a_X>', '<b_Y>', '<c_Z>']         │
        │  • Collision detection & resolution             │
        │  Output: {dataset}.index.json                   │
        │          (item_id → SID mapping)                │
        └──────────────────────────────────────────────────┘
                                      │
                                      ▼
        ┌──────────────────────────────────────────────────┐
        │  Convert Dataset Format                          │
        │  Script: convert_dataset.py                      │
        │  • Load .item.json (item metadata)              │
        │  • Load .index.json (item → SID mapping)        │
        │  • Load .inter files (interactions)             │
        │  • Create train/valid/test CSV files            │
        │  • Create info.txt (SID → title → item_id)      │
        │  Output Structure:                               │
        │    - train/{category}.csv                        │
        │    - valid/{category}.csv                        │
        │    - test/{category}.csv                         │
        │    - info/{category}.txt                         │
        └──────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                  PHASE 2: SUPERVISED FINE-TUNING (SFT)                      │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
        ┌──────────────────────────────────────────────────┐
        │  SFT Training                                    │
        │  Script: sft.sh → sft.py                        │
        │  • Base model: Pre-trained LLM                   │
        │  • Input: User history (SID sequence)           │
        │  • Task: Next-token prediction                   │
        │  • Co-training objectives:                       │
        │    - Language → SID mapping                      │
        │    - SID → Language mapping                      │
        │  • Distributed training: 8 GPUs (torchrun)      │
        │  • Batch size: 1024 (micro: 16)                 │
        │                                                  │
        │  Input Format:                                   │
        │    history_item_sid: ['<a_1><b_2><c_3>', ...]  │
        │    item_sid: '<a_5><b_7><c_9>'                 │
        │                                                  │
        │  Output: SFT checkpoint (model weights)         │
        └──────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│              PHASE 3: RECOMMENDATION-ORIENTED RL (GRPO)                     │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
        ┌──────────────────────────────────────────────────┐
        │  RL Training with GRPO                           │
        │  Script: rl.sh → rl.py                          │
        │  Trainer: minionerec_trainer.py                 │
        │                                                  │
        │  Key Components:                                 │
        │  • Policy: SFT model (from Phase 2)             │
        │  • Reference: Frozen copy of SFT model          │
        │  • Constrained Beam Search:                      │
        │    - LogitProcessor.py ensures valid SIDs       │
        │    - num_beams: 16 generations per prompt       │
        │    - Temperature: 1.0                            │
        │  • Reward Function:                              │
        │    - Binary correctness (hit/miss)              │
        │    - Rank-aware penalty (higher prob errors)    │
        │    - Optional: CF scores                         │
        │  • Group-wise normalization                      │
        │  • KL divergence penalty (beta=1e-3)            │
        │                                                  │
        │  Training Setup:                                 │
        │  • Accelerate + DeepSpeed Zero-2                │
        │  • 4 GPUs, epochs: 2                            │
        │  • Batch: 64 train, 128 eval                    │
        │  • Learning rate: 1e-5                          │
        │                                                  │
        │  Output: RL-refined checkpoint                   │
        └──────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                        PHASE 4: EVALUATION                                  │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
        ┌──────────────────────────────────────────────────┐
        │  Parallel Evaluation Setup                       │
        │  Script: evaluate.sh                             │
        │  • Split test data across 8 GPUs                │
        │  • Script: split.py                             │
        └──────────────────────────────────────────────────┘
                                      │
                                      ▼
        ┌──────────────────────────────────────────────────┐
        │  Generate Recommendations                        │
        │  Script: evaluate.py (parallel on 8 GPUs)       │
        │  • Load fine-tuned model                        │
        │  • Input: User history (SID sequence)           │
        │  • Constrained beam search (num_beams=50)       │
        │  • Generate Top-K predictions                    │
        │  • max_new_tokens: 256                          │
        │  Output: {gpu_id}.json per GPU                  │
        └──────────────────────────────────────────────────┘
                                      │
                                      ▼
        ┌──────────────────────────────────────────────────┐
        │  Merge Results                                   │
        │  Script: merge.py                               │
        │  • Combine all GPU results                       │
        │  Output: final_result_{category}.json           │
        └──────────────────────────────────────────────────┘
                                      │
                                      ▼
        ┌──────────────────────────────────────────────────┐
        │  Calculate Metrics                               │
        │  Script: calc.py                                │
        │  Metrics:                                        │
        │  • HR@K (Hit Rate @ K)                          │
        │  • NDCG@K (Normalized Discounted Cumulative     │
        │            Gain @ K)                            │
        │  • Typical K values: 1, 5, 10, 20               │
        │                                                  │
        │  Output: Performance metrics                     │
        └──────────────────────────────────────────────────┘
```

---

## 📁 Key Data Structures

### 1. **SID Format**
```
Item → Embedding → Quantization → Semantic ID (SID)
Example: ['<a_42>', '<b_17>', '<c_99>'] → concatenated: '<a_42><b_17><c_99>'
```

### 2. **Training Data Format (CSV)**
```
user_id: 'A2013JDMPUV6D9'
history_item_title: ['Product A', 'Product B', ...]
item_title: 'Product C'
history_item_id: [123, 456, ...]
item_id: 789
history_item_sid: ['<a_1><b_2><c_3>', '<a_4><b_5><c_6>']
item_sid: '<a_7><b_8><c_9>'
```

### 3. **Index Files**
- **{dataset}.index.json**: Maps item_id → SID tokens
- **{dataset}.item.json**: Maps item_id → metadata (title, description)
- **{category}.txt**: Maps SID → title → item_id (for lookup)

---

## 🔑 Key Techniques Summary

| Phase | Technique | Purpose |
|-------|-----------|---------|
| **SID Construction** | RQ-VAE / RQ-Kmeans | Transform items into compact semantic tokens |
| **SFT** | Next-token prediction + Language alignment | Learn item prediction with LLM knowledge |
| **RL** | GRPO + Constrained beam search | Optimize for recommendation metrics |
| **Evaluation** | HR@K, NDCG@K | Measure recommendation quality |

---

## 💡 Important Parameters

### SFT Stage
- **GPUs**: 8 (torchrun)
- **Batch size**: 1024 (micro: 16)
- **Seed**: 42
- **Train from scratch**: False (fine-tune existing LLM)

### RL Stage
- **GPUs**: 4 (Accelerate + DeepSpeed)
- **Epochs**: 2
- **Num generations**: 16 per prompt
- **Reward type**: ranking
- **Beta (KL penalty)**: 1e-3
- **Learning rate**: 1e-5
- **Temperature**: 1.0

### Evaluation
- **GPUs**: 8 (parallel)
- **Num beams**: 50
- **Batch size**: 8
- **Max new tokens**: 256

---

## 🎯 End-to-End Example

```bash
# 1. Environment Setup
conda create -n MiniOneRec python=3.11 -y
conda activate MiniOneRec
pip install -r requirements.txt

# 2. Quick Start (using pre-built SIDs)
bash sft.sh              # Supervised Fine-Tuning
bash rl.sh               # Reinforcement Learning
bash evaluate.sh         # Evaluation

# 3. Full Pipeline (from scratch)
# Step 1: Prepare data
bash data/amazon18_data_process.sh --dataset Industrial_and_Scientific

# Step 2: Generate embeddings
bash rq/amazon_text2emb.sh --dataset Industrial_and_Scientific

# Step 3: Train RQ-VAE and generate SIDs
bash rq/rqvae.sh
python rq/generate_indices.py

# Step 4: Convert to training format
python convert_dataset.py --dataset_name Industrial_and_Scientific

# Step 5-7: Train and evaluate
bash sft.sh
bash rl.sh
bash evaluate.sh
```

---

## 📊 Model Architecture Flow

```
User History (Items)
    → Item IDs: [123, 456, 789]
    → SIDs: ['<a_1><b_2><c_3>', '<a_4><b_5><c_6>', '<a_7><b_8><c_9>']
    → LLM Input: Token sequence
    → LLM Processing: Transformer layers
    → Constrained Decoding: LogitProcessor filters invalid SIDs
    → Output: Next SID '<a_10><b_11><c_12>'
    → Lookup: SID → Item ID → Item Title
    → Recommendation: "Product X"
```

---

## 🔄 Files & Their Roles

| File | Role | Phase |
|------|------|-------|
| `data/amazon18_data_process.sh/py` | Filter & preprocess raw data | Data Prep |
| `rq/amazon_text2emb.sh/py` | Generate item embeddings | Data Prep |
| `rq/rqvae.sh/py` | Train RQ-VAE quantization | SID Construction |
| `rq/rqkmeans_faiss.py` | Alternative: RQ-Kmeans | SID Construction |
| `rq/generate_indices.py` | Generate SID index files | SID Construction |
| `convert_dataset.py` | Convert to training format | SID Construction |
| `sft.sh/py` | Supervised fine-tuning | SFT |
| `rl.sh/py` | Reinforcement learning (GRPO) | RL |
| `minionerec_trainer.py` | GRPO trainer implementation | RL |
| `LogitProcessor.py` | Constrained decoding | RL + Eval |
| `data.py` | Data loading pipeline | SFT + RL |
| `evaluate.sh` | Orchestrate evaluation | Evaluation |
| `split.py` | Split test data for parallel eval | Evaluation |
| `evaluate.py` | Generate recommendations | Evaluation |
| `merge.py` | Merge parallel results | Evaluation |
| `calc.py` | Calculate HR@K, NDCG@K | Evaluation |

---

## ✨ Innovation Highlights

1. **Semantic Item IDs (SIDs)**: Compact, meaningful item representations that bridge language and recommendation spaces

2. **Language Alignment**: Co-training allows the model to inherit LLM world knowledge while grounding it in item codes

3. **Constrained Beam Search**: Guarantees valid, unique recommendations by restricting generation to known SIDs

4. **GRPO Optimization**: Group-relative policy optimization with rank-aware rewards tailored for recommendation tasks

5. **End-to-End Framework**: First fully open-source generative recommendation system with complete pipeline

---

Generated: 2026-02-01
