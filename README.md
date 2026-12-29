# RAG & Fine-Tuning Learning Project

Comprehensive learning materials and implementation guides for Retrieval-Augmented Generation (RAG) and Large Language Model (LLM) fine-tuning.

## 📚 Contents

### Interview Preparation
- **AI_Engineering_Interview_Enhanced_Complete.md** - 200 AI engineering interview questions with deep technical answers, implementation examples, production gotchas, and corrections

### Learning Materials
- **learning-plan-sept12-20.md** - Structured learning plan for RAG and fine-tuning
- **rag-best-practices-checklist.md** - Production checklist for RAG systems

### Implementation
- **RAG/** - RAG implementation examples and experiments
- **Fine Tune/** - Fine-tuning scripts and experiments

## 🎯 Quick Start

### Run the RAG pipeline (Windows PowerShell)

Run these commands from the repository root unless a step says otherwise.

1. **Create and activate a virtual environment** (skip creation if you already have one):

	```powershell
	python -m venv .venv
	.\.venv\Scripts\Activate.ps1
	```

	If you already activated a different project environment, use that instead.

2. **Install dependencies:**

	```powershell
	python -m pip install tiktoken boto3 python-dotenv numpy faiss-cpu rank-bm25 sentence-transformers fastapi "uvicorn[standard]"
	```

3. **Configure AWS:**

	```powershell
	Set-Location .\RAG
	if (-not (Test-Path .env)) { Copy-Item .env.example .env }
	```

	In `.env`, set `AWS_REGION` and set `AWS_PROFILE` to your configured AWS profile, or remove `AWS_PROFILE` to use the default credential chain. You need Bedrock access to Titan Text Embeddings v2 and, for generation and the sample configuration's HyDE query transformation, Claude Haiku 4.5. The configured EU inference profile requires suitable region and IAM permissions. Bedrock calls incur AWS charges; keep credentials out of `.env` and version control.

4. **Add Markdown notes** to `RAG/data/` (the supplied notes can be used to try the pipeline). From the `RAG` directory, create parent and child chunks:

	```powershell
	python .\step01_chunking.py
	```

	This writes `output/chunks.jsonl` and `output/child_chunks.jsonl`.

5. **Embed the children** using Bedrock:

	```powershell
	python .\step02_embed.py
	```

	This writes `output/embedded_child_chunks.jsonl`.

6. **Build the local FAISS index:**

	```powershell
	python .\step03_faiss_search.py --build
	```

	Optionally, try vector search (the query embedding uses Bedrock):

	```powershell
	python .\step03_faiss_search.py "How do I use Docker Compose?"
	```

7. **Try hybrid search:**

	```powershell
	python .\step04_hybrid_search.py "How do I use Docker Compose?"
	```

	This searches child chunks, reranks matches, and returns parent context. The default local reranker downloads a model on first use; the sample `.env` also enables HyDE, which calls Bedrock. Set `TOOL_RAG_QUERY_TRANSFORM=none` in `.env` to disable HyDE.

8. **Generate an answer:**

	```powershell
	python .\step05_generate.py "How do I use Docker Compose?"
	```

	This retrieves context and calls Bedrock to generate a cited answer.

9. **Optionally start the API:**

	```powershell
	python -m uvicorn step06_api:app --reload
	```

	Open http://127.0.0.1:8000/docs to try `POST /ask`. Stop the server with `Ctrl+C`.

When notes change, rerun steps 4–6 in order before searching or generating answers. These steps overwrite the corresponding generated output files.

### Debug the RAG pipeline in VS Code

1. Install the VS Code Python and Python Debugger extensions, select the environment containing the dependencies using **Python: Select Interpreter**, and complete the AWS setup above.
2. Open a stage's Python file and click beside a line number to set a breakpoint. Start with `main()` in `step01_chunking.py`.
3. Open **Run and Debug** (`Ctrl+Shift+D`), select the matching launch configuration, and press `F5`. Run **RAG 01**, **RAG 02**, and **FAISS: Build Index** in order; then try **FAISS: Search Query**, **RAG 04**, **RAG 05**, or **RAG 06: API**.
4. When execution pauses, use `F10` to step over a line, `F11` to step into a function, `Shift+F11` to step out, and `F5` to continue. Inspect variables in the debug sidebar.

Change the search question in the relevant configuration's `args` in `.vscode/launch.json`. For the API, set a breakpoint in `step06_api.py`, start **RAG 06: API**, and submit a request at http://127.0.0.1:8000/docs. Debugging ingestion overwrites its output files; Bedrock-backed stages can incur charges.

### Interview Prep
1. Read `AI_Engineering_Interview_Enhanced_Complete.md`
2. Focus on sections most relevant to your target role
3. Run code examples to understand implementations

### Learning Path
1. Start with `learning-plan-sept12-20.md`
2. Work through RAG fundamentals first
3. Then tackle fine-tuning
4. Implement with code in `RAG/` and `Fine Tune/` folders

## 📖 Document Guide

### Enhanced Interview Guide
- **LLM Fundamentals (Q1-20)** - Core concepts, tokenization, embeddings
- **Prompt Engineering (Q21-40)** - CoT, ReAct, prompt injection
- **RAG & Retrieval (Q41-60)** - Full RAG pipeline, chunking, vector DBs
- **AI Agents (Q61-80)** - Agent loops, tool use, frameworks
- **Training & Fine-Tuning (Q81-100)** - LoRA, QLoRA, DPO, PEFT
- **Inference & Serving (Q101-120)** - Optimization, quantization, batching
- **AI Automation (Q121-140)** - No-code tools and workflows
- **ML Fundamentals (Q141-160)** - Classical ML, evaluation metrics
- **Deep Learning (Q161-180)** - Architectures, optimization
- **Career & Products (Q181-200)** - Production systems, responsible AI

## 🔧 Technologies

- **LLMs**: Claude, GPT-4, Llama
- **RAG**: LangChain, LlamaIndex, vector databases
- **Fine-tuning**: Hugging Face, PEFT, QLoRA
- **Frameworks**: Transformers, Accelerate, TRL
- **Infrastructure**: Pinecone, Qdrant, Weaviate

## ✅ Key Corrections

The enhanced guide includes corrections to common misconceptions:

1. **Q87 - Chinchilla Scaling Laws** - Clarified optimal allocation formula
2. **Q96 - Learning Rate in Fine-tuning** - Separated by fine-tuning method (full/LoRA/QLoRA)
3. **Q183 - AI Tech Stack 2025** - Clarified serving libraries vs. compute platforms

## 📝 Notes

- All code examples use Python unless specified
- For Windows/PowerShell, adjust commands accordingly
- Testing on your specific use cases is always recommended
- Keep learning materials updated as the field evolves

## 🚀 Next Steps

1. [ ] Read enhanced interview guide
2. [ ] Work through RAG implementation
3. [ ] Implement fine-tuning pipeline
4. [ ] Build evaluation metrics
5. [ ] Deploy to production

---

**Last Updated:** September 16, 2026
**Status:** Active learning project
