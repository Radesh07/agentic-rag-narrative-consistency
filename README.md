# 📚 Agentic RAG for Narrative Consistency Detection

A sophisticated RAG (Retrieval-Augmented Generation) system that verifies whether fictional backstories are consistent with long-form narratives (novels). Built for the **Kharagpur Data Science Hackathon 2026 - Track A**.

## 🏗 Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      Agentic RAG Pipeline                       │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────┐  │
│  │   Pathway    │───▶│  Character   │───▶│   ReAct Judge    │  │
│  │ VectorStore  │    │   Profiler   │    │  (Claim Verify)  │  │
│  └──────────────┘    └──────────────┘    └──────────────────┘  │
│         │                   │                     │             │
│         ▼                   ▼                     ▼             │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────┐  │
│  │  Embeddings  │    │   Timeline   │    │ Refutation Filter│  │
│  │ (MiniLM-L6)  │    │   + Aliases  │    │ (Soft vs Hard)   │  │
│  └──────────────┘    └──────────────┘    └──────────────────┘  │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install requirements
pip install -r requirements.txt
```

### 2. Set Up Environment Variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key_here
GROQ_API_KEY=your_groq_api_key_here  # Optional
```

### 3. Prepare Data

Place your novel text files in the `Books/` directory:
```
Books/
├── The Count of Monte Cristo.txt
└── In search of the castaways.txt
```

### 4. Run the Pathway Server

In Terminal 1, start the vector store server:
```bash
python pathway_server.py
```

You should see:
```
Loading embedding model...
Reading books...
Created 2413 chunks from 2 books
Creating embeddings (this may take a minute)...
Batches: 100%|████████| 76/76 [00:13<00:00, 5.72it/s]
Server ready! Use POST /query with {"query": "...", "k": 10}
```

### 5. Run Predictions

In Terminal 2, run the test predictions:
```bash
python test_run.py
```

This will:
- Read all examples from `test.csv`
- Query Pathway for relevant passages
- Use Gemini to verify each backstory claim
- Save predictions to `Results.csv`

### 6. Evaluate on Training Set (Optional)

To run evaluation on training data and see accuracy:
```bash
python test_agentic.py
```

This will:
- Run on all examples from `train.csv`
- Show running accuracy as it processes
- Print final accuracy breakdown (Consistent vs Contradiction)
- Save detailed results to `train_results.csv`

## 📁 Project Structure

```
RAG2/
├── Books/                    # Novel text files
├── rag/                     # Core library
│   ├── retrieve.py          # Retriever (Local + Pathway)
│   ├── llm_judge.py         # ReAct Judge + Refutation Filter
│   ├── config.py            # Configuration
│   └── utils.py             # Utilities
├── pathway_server.py         # Pathway VectorStore HTTP Server
├── test_run.py              # Run predictions on test.csv
├── test_agentic.py          # Evaluate on train.csv with accuracy
├── requirements.txt         # Python dependencies
├── REPORT.md                # Technical report
├── .env                     # API keys (create this)
├── train.csv                # Training data with labels
├── test.csv                 # Test data (no labels)
├── Results.csv              # Test predictions output
└── train_results.csv        # Training evaluation results
```

## 🔧 Configuration

### Using Pathway (Default)

The system uses Pathway VectorStore for retrieval. Set in `test_run.py`:
```python
USE_PATHWAY = True
```

### Using Local Retriever (Fallback)

For faster development without Pathway server:
```python
USE_PATHWAY = False
```

## 📊 Output Format

The system produces `results.csv` with:

| id | prediction |
|:---|:-----------|
| 95 | 0          |
| 136| 0          |
| 59 | 1          |

- `1` = Backstory is CONSISTENT with the novel
- `0` = Backstory CONTRADICTS the novel

## 🎯 Key Features

1. **Pathway Integration**: Uses Pathway's vector store for efficient retrieval over 100k+ word novels
2. **Character Profiling**: Builds comprehensive profiles (Timeline, Aliases, Traits)
3. **ReAct Verification**: Multi-step reasoning with search → evaluate → conclude
4. **Refutation Filter**: Distinguishes "Hard" contradictions from "Soft" fictional embellishments

## 📈 Performance

| Metric | Score |
|:-------|:------|
| Consistent Accuracy  | ~80% |
| Contradiction Detection  | ~70% |

## 🛠 Troubleshooting

### "Connection refused" when running test_run.py
→ Make sure `pathway_server.py` is running in another terminal first.

### Profile generation errors
→ These are normal - the system has retry logic. Wait for it to complete.

### Slow embedding creation
→ First run takes ~15s to embed all book chunks. Subsequent queries are fast.

## 📝 License

MIT License - Built for KDSH 2026

## 👥 Team

Built with ❤️ using Pathway, Google Gemini, and SentenceTransformers
