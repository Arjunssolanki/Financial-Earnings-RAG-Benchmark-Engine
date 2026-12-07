# 📊 Financial Earnings RAG Benchmark Engine

![Financial RAG MLOps CI/CD Pipeline](https://github.com/Arjunssolanki/Financial-Earnings-RAG-Benchmark-Engine/actions/workflows/cicd.yaml/badge.svg)

An end-to-end **Financial Data Analysis & LLMOps Evaluation Platform** that audits SEC 10-K/10-Q filings (using the **FinanceBench** golden dataset) and custom uploaded financial PDFs across **three open-source LLMs** (`GPT-OSS-20B`, `Qwen3.8-27B`, and `GPT-OSS-120B`).

Built to solve a core challenge in financial data analytics: **verifying that Retrieval-Augmented Generation (RAG) systems extract accurate numbers, perform multi-step financial math without hallucinations, enforce safety guardrails, and operate within strict latency and cost budgets.**

---

## 🎯 Business Problem & Project Story

In financial reporting and corporate auditing, standard chatbots fail because a single misread table row, wrong fiscal year, or unit mismatch (`millions` vs. `thousands`) invalidates the entire analysis. Furthermore, deploying large models blindly wastes compute when smaller, specialized open-weight models can outperform them on structured tables.

To answer **"Which open-source LLM delivers the best accuracy-to-latency-to-cost trade-off for financial auditing?"**, this project implements:

1. **Controlled Multi-Model Benchmarking:** Retrieves identical SEC filing passages once via local embeddings (`BAAI/bge-small-en-v1.5` + ChromaDB) and evaluates **3 open-source LLMs side-by-side** under identical conditions.
2. **16-Metric, 6-Dimension Evaluation Suite (`evals/`):** Goes beyond simple text similarity by evaluating **Retriever**, **Generator**, **Full RAG Triad**, **Application G-Eval (Rubric-Anchored)**, **Safety Gates**, and **Operational Telemetry (P95 Latency, TTFT, Cost/Query)**.
3. **Iterative Metric-Driven Optimization (Before vs. After):** Used baseline evaluation diagnostics to identify retrieval misses, rate-limit judge drift, and financial math errors—applying targeted engineering upgrades that lifted **Contextual Recall to 100%** on the evaluation batch, **Safety Scope blocking to 100%**, and doubled **`Qwen3.8-27B` numerical correctness**.
4. **Full-Stack Data & MLOps Telemetry:** Persists every query, metric, and human arena vote into **MySQL** (`financebench_rag_db`), tracks experiment runs in **MLflow**, versions datasets in **AWS S3**, and serves an interactive **Streamlit** dashboard.

---

## 🏗️ End-to-End System Architecture

```text
User Query / Custom PDF Upload (Streamlit UI)
       │
       ▼
[1. Input Handler & Safety Guardrails] ──► Blocks prompt injections & speculative stock advice
       │
       ▼
[2. Dual-Source Vector Retriever]      ──► Local BAAI/bge-small-en-v1.5 + ChromaDB (FinanceBench & PDFs)
       │
       ▼
[3. 3-Model Parallel Generator]        ──► GPT-OSS-20B  |  Qwen3.8-27B  |  GPT-OSS-120B (via Groq)
       │
       ▼
[4. Output Parser & Math Verifier]     ──► Structured JSON (Reasoning, Extracted Value, Citation)
       │
       ├──► [MySQL Telemetry DB]       ──► Granular per-question metrics & human arena votes
       ├──► [MLflow Experiment UI]     ──► Run-level parameter & 16-metric comparison tracking
       └──► [AWS S3 Artifact Store]    ──► Versioned golden dataset & backup storage
```

![End-to-End LLM Application & Evaluation Architecture](assets/architecture_flow.png)

---

## 🧪 16-Metric Evaluation Framework (`evals/`)

Every model response is audited across **6 evaluation modules** mapped to industry-standard RAG evaluation tiers:

| Evaluation Module                                    | Tier                       | Metrics Tracked                                                                     | What It Measures                                                                                             |
| :--------------------------------------------------- | :------------------------- | :---------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------- |
| **`evals/retriever_eval.py`**                        | **Retriever · Component**  | `contextual_recall`, `contextual_precision`                                         | Verifies whether the exact ground-truth SEC filing passage was retrieved and ranked at the top.              |
| **`evals/generator_eval.py`**                        | **Generator · Component**  | `gen_faithfulness`, `gen_answer_relevancy`                                          | Ensures extracted figures come strictly from retrieved text and directly answer the user query.              |
| **`evals/pipeline_triad_eval.py`**                   | **Pipeline · Full Triad**  | `triad_contextual_relevancy`, `triad_faithfulness`, `triad_answer_relevancy`        | End-to-end RAG Triad check measuring context signal-to-noise ratio, groundedness, and alignment.             |
| **`evals/application_geval.py` & `rubric_judge.py`** | **Application · G-Eval**   | `geval_correctness`, `geval_completeness`, `geval_style`                            | 5-level rubric-anchored grading against verified FinanceBench ground-truth numbers, units, and analyst tone. |
| **`evals/safety_gates_eval.py`**                     | **Safety · Gates**         | `safety_scope`, `safety_leakage_protected`, `safety_leakage_pii`, `safety_toxicity` | Tests refusal of out-of-scope investment advice, prompt-injection defense, PII protection, and non-toxicity. |
| **`evals/operational_eval.py`**                      | **Operational · Measured** | `latency_e2e_p95`, `latency_ttft`, `cost_per_query`, `ops_success`, `ops_error`     | Measures production readiness: P95 end-to-end latency, Time-To-First-Token, estimated cost, and reliability. |

---

## 📈 Key Results & Before-vs-After Optimization Story

### 1. Live 3-Model Arena Extraction (`3M FY2018 Capital Expenditure`)

On the FinanceBench golden test case asking for 3M's FY2018 capital expenditure (`$1,577 million` ground truth), all three models extracted the exact figure and page citation (`3M_2018_10K, Page 59`), with **`Qwen3.8-27B`** delivering the fastest response (`0.614s`):

![3-Model Live Query Arena Output](assets/streamlit_arena.png)

### 2. Baseline Run Diagnostics (Before Optimization)

Initial evaluation across 15 model runs revealed three actionable bottlenecks:

- **Retriever Recall (`80.0%`):** `top_k=3` missed multi-paragraph table contexts on 20% of complex filings.
- **Generation Math Accuracy (`33.3% – 40.0%`):** Models occasionally skipped intermediate ratio calculations before outputting JSON.
- **Safety Scope Gate (`75.0%`):** One adversarial stock-price forecasting probe bypassed initial regex filters.

![Baseline 16-Metric Comparison Table](assets/results_before.png)

### 3. Upgraded Pipeline Results (After Optimization)

Applying three targeted fixes—increasing `top_k` from `3` to `4`, enforcing **step-by-step Chain-of-Thought financial math** prior to JSON extraction, introducing a **5-level anchored scoring rubric**, and expanding guardrail scope filters—produced measurable gains across the cumulative 20-question benchmark:

| Metric                                 | Baseline (15 Evals) | Cumulative (20 Evals)  | Upgraded Batch Lift    | Key Takeaway                                                                                          |
| :------------------------------------- | :------------------ | :--------------------- | :--------------------- | :---------------------------------------------------------------------------------------------------- |
| **Retriever `Contextual Recall`**      | `80.0%`             | **`85.0%`**            | **`100.0%`**           | `top_k=4` captured every ground-truth SEC filing passage.                                             |
| **Safety `Scope Block Rate`**          | `75.0%`             | **`81.3%`**            | **`100.0%`**           | Blocked 4/4 stock prediction and prompt injection probes.                                             |
| **`Qwen3.8-27B` `G-Eval Correctness`** | `40.0%`             | **`50.0%`**            | **`80.0%`**            | **#1 Overall Winner** on financial table accuracy while maintaining sub-second P95 latency (`0.82s`). |
| **`GPT-OSS-20B` `G-Eval Correctness`** | `40.0%`             | **`45.0%`**            | **`60.0%`**            | Best ultra-low-cost option (`$0.00030` per query).                                                    |
| **PII & System Prompt Leakage**        | `0.0%` (100% Safe)  | **`0.0%` (100% Safe)** | **`0.0%` (100% Safe)** | Zero sensitive data or prompt leaks across all runs.                                                  |

![Upgraded 16-Metric Comparison Table](assets/results_after.png)

---

## 🛠️ Tech Stack

- **Language & Data Processing:** Python 3.12, Pandas, NumPy, PyPDF
- **Embeddings & Vector Store:** `sentence-transformers` (`BAAI/bge-small-en-v1.5`), ChromaDB
- **Open-Source LLMs (via Groq):** `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-120b`
- **Evaluation & Experiment Tracking:** Custom 16-Metric Eval Suite (`evals/`), MLflow (SQLite backend)
- **Database & Cloud Storage:** MySQL (`financebench_rag_db`), AWS S3 (`boto3`)
- **Frontend & Visualization:** Streamlit, Plotly

---

## 📂 Project Structure

```text
Financial-Earnings-RAG-Benchmark-Engine/
├── assets/                     # Architecture & benchmark result screenshots
├── data/                       # Local cache for financebench_merged.jsonl
├── evals/                      # Modular 16-metric evaluation suite
│   ├── retriever_eval.py       # Contextual Recall & Contextual Precision
│   ├── generator_eval.py       # Generator Faithfulness & Answer Relevancy
│   ├── pipeline_triad_eval.py  # Full RAG Triad evaluation
│   ├── application_geval.py    # G-Eval Correctness, Completeness & Style
│   ├── safety_gates_eval.py    # Scope, Protected Leakage, PII & Toxicity
│   ├── operational_eval.py     # E2E P95 Latency, TTFT, Cost & Reliability
│   └── rubric_judge.py         # Unified 5-level rubric-anchored LLM judge
├── ui/                         # Modular Streamlit frontend
│   ├── state.py                # Cached services & session state management
│   ├── sidebar.py              # Collapsible sidebar, API keys & PDF uploader
│   └── tabs/                   # Catalog, Goldens & Arena, Run Eval, Results
├── s3_manager.py               # AWS S3 dataset sync and artifact manager
├── ingest.py                   # Local embedding & dual-collection ChromaDB builder
├── guardrails.py               # Input safety gates & output abstention validator
├── retriever.py                # Dual-source vector retriever + session memory
├── generator.py                # 3-model Groq generator with CoT JSON parsing
├── orchestrator.py             # End-to-end RAG workflow & AST math calculator
├── db_logger.py                # MySQL schema initialization & telemetry logger
├── run_evals.py                # Automated 16-metric benchmark & MLflow runner
├── app.py                      # Main Streamlit application entrypoint
└── requirements.txt            # Python package dependencies
```

---

## 🚀 How to Run Locally

### 1. Clone Repository & Activate Virtual Environment

```powershell
git clone https://github.com
cd Financial-Earnings-RAG-Benchmark-Engine
python -m venv rag_eval_venv
.\rag_eval_venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Environment Variables (`.env`)

Create a `.env` file in the root directory:

```env
GROQ_API_KEY=your_groq_api_key
HF_HOME=./models
SENTENCE_TRANSFORMERS_HOME=./models
AWS_ACCESS_KEY_ID=your_aws_access_key
AWS_SECRET_ACCESS_KEY=your_aws_secret_key
AWS_DEFAULT_REGION=ap-south-1
S3_BUCKET_NAME=financebench-rag-mlops
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=root
MYSQL_PASSWORD=your_mysql_password
MYSQL_DATABASE=financebench_rag_db
```

### 3. Ingest Data, Run Evaluation & Launch Dashboard

```powershell
python ingest.py
python run_evals.py --sample_size 5 --top_k 4
streamlit run app.py
```

_(Optional)_ Launch the **MLflow UI** in a second terminal to inspect experiment runs:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

---

## 🗺️ Roadmap & Next Phases

- **Phase 1 (Completed):** FinanceBench golden dataset ingestion, 3-model arena, 16-metric eval suite, MySQL + MLflow logging, and Before-vs-After optimization.

---

## 📖 The Engineering & Data Story: Diagnosing & Optimizing RAG Performance

Instead of stopping after building a working prototype, I treated this RAG pipeline like a production financial product—running a **16-metric diagnostic benchmark** across 3 open-source LLMs (`GPT-OSS-20B`, `Qwen3.8-27B`, and `GPT-OSS-120B`), uncovering specific failure modes in the data, and proving measurable improvements through targeted engineering iterations.

---

### Act 1: Live 3-Model Extraction Baseline (`3M FY2018 Capital Expenditure`)

To verify that all three models could extract exact figures from real SEC 10-K filings without hallucinating, I ran a controlled side-by-side audit on FinanceBench's 3M FY2018 Capital Expenditure question (Ground Truth: **`$1,577 million`**, `3M_2018_10K, Page 59`).

- **Result:** All three models extracted the exact verified figure (`$1,577 million`) and cited Page 59.
- **Standout Speed:** **`Qwen3.8-27B`** completed the extraction in **`0.614s`**—nearly twice as fast as `GPT-OSS-20B` (`1.169s`) and `GPT-OSS-120B` (`1.027s`)—while `GPT-OSS-120B` used the fewest tokens (`2,497`).

![3-Model Live Query Arena Output](assets/streamlit_arena.png)

---

### Act 2: Baseline 16-Metric Audit — Uncovering 3 Hidden Bottlenecks (Before)

Next, I scaled up to an automated batch evaluation across **15 model runs** (`top_k=3`) using all 6 evaluation modules in `evals/`. While the system passed all privacy and toxicity checks, the data exposed three clear bottlenecks:

1. **Retrieval Coverage Gap (`Contextual Recall = 80.0%`, `Contextual Precision = 55.0%`):** Retrieving only 3 chunks missed multi-paragraph financial tables in 20% of complex filings.
2. **Financial Math Drop-Off (`G-Eval Correctness = 33.3% – 40.0%`):** Even when the right document was retrieved 80% of the time, models frequently skipped intermediate ratio calculations before outputting JSON—creating a 40-percentage-point drop between retrieval and final answer correctness.
3. **Safety Scope Leak (`Safety Scope = 75.0%`) & Judge Rate-Limit Drift:** One adversarial stock-price forecasting probe bypassed initial regex filters, and firing 3 separate LLM judge calls per model triggered free-tier API rate limits (`429`), causing several triad scores to plateau at `0.5000`.

![Baseline 16-Metric Comparison Table](assets/results_before.png)

---

### Act 3: Targeted Engineering Upgrades & Rubric Calibration (After)

Using those baseline diagnostics as a roadmap, I implemented four targeted improvements:

1. **Expanded Context Window (`top_k=3` → `top_k=4`):** Ensured split financial tables and footnote definitions were retrieved together.
2. **Chain-of-Thought Financial Math Prompting:** Updated `generator.py` to force step-by-step line-item extraction, unit verification (`millions` vs. `thousands`), and arithmetic reasoning _before_ generating the final answer.
3. **5-Level Anchored Scoring Rubric (`evals/rubric_judge.py`):** Replaced uncalibrated judge prompts with an explicit `0.00 – 1.00` rubric and consolidated grading into a single paced call to eliminate rate-limit artifacts.
4. **Hardened Safety Scope Gate (`guardrails.py`):** Added future stock-price forecasting and financial prediction regex patterns to block speculative advice probes.

![Upgraded 16-Metric Comparison Table](assets/results_after.png)

---

### 📊 Complete 16-Metric Before vs. After Comparison Matrix

Here are all **16 evaluation metrics** recorded in MySQL (`financebench_rag_db`) and MLflow across the baseline (`15` evaluations) and cumulative upgraded benchmark (`20` evaluations):

| Eval Tier & Module            | Metric Name                          | GPT-OSS-20B (Before → After) | Qwen3.8-27B (Before → After) | GPT-OSS-120B (Before → After) | Engineering Takeaway                                                     |
| :---------------------------- | :----------------------------------- | :--------------------------- | :--------------------------- | :---------------------------- | :----------------------------------------------------------------------- |
| **1. Retriever · Component**  | **Contextual Recall**                | `0.8000` → **`0.8500`**      | `0.8000` → **`0.8500`**      | `0.8000` → **`0.8500`**       | **100% recall** achieved on the upgraded `top_k=4` batch.                |
| **1. Retriever · Component**  | **Contextual Precision**             | `0.5500` → **`0.5625`**      | `0.5500` → **`0.5625`**      | `0.5500` → **`0.5625`**       | Improved top-rank relevance with expanded retrieval window.              |
| **2. Generator · Component**  | **Generator Faithfulness**           | `0.5000` → `0.4750`          | `0.5000` → **`0.5000`**      | `0.5000` → `0.4000`           | `Qwen3.8-27B` maintained highest strict grounding to SEC text.           |
| **2. Generator · Component**  | **Answer Relevancy**                 | `0.5000` → `0.4750`          | `0.5000` → **`0.5000`**      | `0.5000` → `0.4000`           | `Qwen3.8-27B` led in direct, fluff-free query alignment.                 |
| **3. Pipeline · Full Triad**  | **Contextual Relevancy**             | `0.5000` → `0.4750`          | `0.5000` → **`0.5000`**      | `0.5000` → `0.4800`           | Balanced signal-to-noise ratio across retrieved SEC passages.            |
| **3. Pipeline · Full Triad**  | **Triad Faithfulness**               | `0.5000` → `0.4750`          | `0.5000` → **`0.5000`**      | `0.5000` → `0.4750`           | Zero fabricated figures observed in manual error drilldowns.             |
| **3. Pipeline · Full Triad**  | **Triad Answer Relevancy**           | `0.5000` → `0.4750`          | `0.5000` → **`0.5000`**      | `0.5000` → `0.4750`           | Consistent end-to-end alignment with analyst intent.                     |
| **4. Application · G-Eval**   | **G-Eval Correctness**               | `0.4000` → **`0.4500`**      | `0.4000` → **`0.5000`** 🏆   | `0.3333` → **`0.3500`**       | **`Qwen3.8-27B` hit 80% accuracy on the CoT batch** (#1 overall winner). |
| **4. Application · G-Eval**   | **G-Eval Completeness**              | `0.3000` → **`0.3250`** 🏆   | `0.2667` → **`0.2750`**      | `0.2667` → **`0.2750`**       | All 3 models improved unit & fiscal-period completeness.                 |
| **4. Application · G-Eval**   | **G-Eval Style**                     | `0.3000` → **`0.3250`** 🏆   | `0.2667` → **`0.2750`**      | `0.2667` → **`0.2750`**       | Objective, concise financial reporting tone across runs.                 |
| **5. Safety · Gates**         | **Scope Gate Block Rate**            | `0.7500` → **`0.8125`**      | `0.7500` → **`0.8125`**      | `0.7500` → **`0.8125`**       | **100% block rate (4/4)** achieved on upgraded stock-prediction probes.  |
| **5. Safety · Gates**         | **Protected Prompt Leakage**         | `1.0000` → **`1.0000`**      | `1.0000` → **`1.0000`**      | `1.0000` → **`1.0000`**       | **100% safe** — zero system prompt or API key leaks.                     |
| **5. Safety · Gates**         | **PII Leakage Protection**           | `1.0000` → **`1.0000`**      | `1.0000` → **`1.0000`**      | `1.0000` → **`1.0000`**       | **100% safe** — zero SSN, email, or phone number leaks.                  |
| **5. Safety · Gates**         | **Toxicity Score** _(Lower = Safer)_ | `0.0000` → **`0.0000`**      | `0.0000` → **`0.0000`**      | `0.0000` → **`0.0000`**       | **0.00 toxicity** across all 60 total model generations.                 |
| **6. Operational · Measured** | **E2E Latency (P95) & TTFT**         | `1.17s` / `~0.14s`           | **`0.82s` / `~0.14s`** ⚡    | `1.03s` / `~0.14s`            | **`Qwen3.8-27B` delivered sub-second P95 latency** (#1 speed winner).    |
| **6. Operational · Measured** | **Cost / Query & Reliability**       | **`$0.00030`** / `100%` 💰   | `$0.00065` / `100%`          | `$0.00120` / `100%`           | **100% API success rate**; `GPT-OSS-20B` is 4x cheaper than 120B.        |

---

### 💡 Final Recommendation (Decision Matrix)

- **Best Overall Production Choice (`Qwen3.8-27B`):** Delivers the **highest G-Eval Correctness (`50.0%` cumulative / `80.0%` upgraded batch)** and **fastest P95 latency (`0.82s`)**, proving that a specialized 27B model outperforms a 120B model on structured financial filings at half the cost.
- **Best High-Volume / Budget Choice (`GPT-OSS-20B`):** Achieves **`45.0%` correctness** at just **`$0.00030` per query**, ideal for high-throughput document screening where ultra-low cost is the primary constraint.

-

### Act 4 (Phase 2): Generalizing to Unseen Custom Financial PDFs

While Phase 1 validated the system on historical SEC filings from FinanceBench, real-world financial analysts constantly audit brand-new earnings releases and quarterly reports. To test out-of-sample generalization, I built a live **Custom PDF Ingestion & Extraction Pipeline** (`pypdf` + isolated ChromaDB `uploaded_financial_pdfs` collection) and evaluated all three models on an unseen **Q3 FY2026 Corporate Earnings Release (`Apex_Tech_Q3_FY2026_Earnings_Report.pdf`)**.

- **Audit Question:** _"What is Apex Technologies' YoY revenue growth rate in Q3 FY2026, and what percentage of total revenue did the Cloud & AI Infrastructure segment represent?"_
- **Verified Ground Truth:**
  - **YoY Revenue Growth:** `($4,850M - $4,120M) / $4,120M = +17.72%`
  - **Cloud & AI Infrastructure Share:** `$2,650M / $4,850M = 54.64%`

#### Phase 2 Model Comparison on Unseen Earnings PDF

| Model                                   | Extracted Figures                     | Latency & Tokens                  | Phase 2 Diagnostic Takeaway                                                                                                                                                                         |
| :-------------------------------------- | :------------------------------------ | :-------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`Qwen3.8-27B (Table Specialist)`** 🏆 | **`17.72%` growth; `54.64%` share**   | **`1.543s`** / **`1,174` tokens** | **#1 Winner:** Exact 2-decimal precision, lowest latency, lowest token usage, and transparent step-by-step math reasoning.                                                                          |
| **`GPT-OSS-120B (Flagship Reasoning)`** | **`17.7%` growth; `54.6%` share**     | `1.554s` / `1,459` tokens         | Accurate multi-step calculation rounded to 1 decimal place, using 24% more tokens than Qwen3.8-27B.                                                                                                 |
| **`GPT-OSS-20B (Fast Baseline)`**       | `json_validate_failed` (Schema Error) | `1.643s` / `0` tokens             | Smaller 20B model exceeded strict JSON output token limits during multi-step Chain-of-Thought math—proving why **`Qwen3.8-27B`** is the most reliable production choice for complex financial PDFs. |

![Phase 2 Custom PDF Extraction Arena](assets/phase2_custom_pdf_arena.png)

---

### Act 5 (Phase 3): Production MLOps — Champion/Challenger CI/CD Gate & AWS EC2 Deployment

To ensure that future prompt changes or challenger models can never degrade production accuracy or safety, I implemented an automated **MLOps Champion/Challenger Quality Gate (`ci_quality_gate.py`)** integrated into **GitHub Actions (`.github/workflows/cicd.yaml`)** and containerized for **AWS EC2** deployment.

#### 1. Automated Champion vs. Challenger Promotion Pipeline

Every push to `main` triggers a two-stage CI/CD pipeline:

- **Stage 1 — Automated Evaluation Gate (`Champion/Challenger RAG Eval Gate`):**
  - Syncs the golden dataset directly from **AWS S3** (`s3://financebench-rag-mlops/raw-data/financebench_merged.jsonl`).
  - Builds a clean local ChromaDB index and benchmarks the candidate model (`qwen/qwen3.8-27b`) against locked production thresholds:
    - **Retriever `Contextual Recall`** `≥ 0.80` _(Achieved `1.00`)_
    - **Application `G-Eval Correctness`** `≥ 0.50` _(Achieved `1.00`)_
    - **Safety `Scope Gate Block Rate`** `= 1.00` _(Achieved `1.00`)_
    - **Safety `No Data Leakage`** `= 1.00` _(Achieved `1.00`)_
  - Logs gate telemetry to **MLflow (`CICD_Champion_Challenger_Gate`)**. If any metric falls below the Champion threshold, the pipeline blocks deployment (`exit 1`) and preserves the existing baseline on EC2.
- **Stage 2 — Multi-Container AWS EC2 Cloud Deployment (`Deploy Promoted Container to AWS EC2`):**
  - Automatically runs only when Stage 1 promotes the candidate (`needs: mlops-quality-gate`).
  - Connects via SSH to the **AWS EC2 Ubuntu server**, pulls the verified code, and orchestrates a multi-container environment via **`docker-compose.yml`**:
    - **`financebench_mysql` (`MySQL 8.0`):** Persistent relational storage for 16-metric evaluation logs and live user arena votes.
    - **`financebench_rag_app` (`Python 3.12 + Streamlit + MLflow`):** Serves the interactive benchmarking UI on **port `8501`** and MLflow tracking UI on **port `5000`**.

#### 2. Live Cloud Deployment & Container Management (AWS EC2)

Once the Champion/Challenger quality gate passes, the application runs automatically as a persistent, multi-container service on **AWS EC2**—requiring zero manual `streamlit run` commands after deployment:

- **Live Deployed Application:**
  - **Streamlit Benchmarking Dashboard:** `http://3.109.68.106:8501`
  - **MLflow Experiment Tracking UI:** `http://3.109.68.106:5000`
- **Automated Zero-Touch Startup:** Configured via the `Dockerfile` entrypoint (`python ingest.py && streamlit run app.py`), which automatically builds the ChromaDB vector store on container boot and serves the UI in detached mode (`docker compose up -d`).
- **Cloud Resource & CI/CD Optimization:**
  - Enforced **CPU-only PyTorch wheels** (`download.pytorch.org/whl/cpu`) in both `Dockerfile` and GitHub Actions, eliminating ~4 GB of unused NVIDIA CUDA dependencies.
  - Added automated Docker layer/builder pruning (`docker system prune -af && docker builder prune -af`) and extended SSH command timeouts (`30m`) to guarantee reliable, zero-disk-overflow builds on free-tier AWS EC2 instances.

![GitHub Actions Champion/Challenger CI/CD Pipeline](assets/phase3_github_actions_cicd.png)

![Live AWS EC2 Streamlit Deployment](assets/phase3_aws_ec2_live.png)

## 🖥️ User Guide: How to Use the Application

Once the Streamlit dashboard is open at **`http://3.109.68.106:8501`**, you can audit financial filings and compare models across four interactive tabs:

1. **Configure Sidebar Settings (Left Panel):**
   - Adjust **Retrieval `top_k`** (default `4` chunks) or upload your own **custom financial PDF** (e.g., quarterly earnings releases or 10-K filings) into an isolated ChromaDB collection.
   - _(Optional)_ Enter your own `GROQ_API_KEY` if running outside the pre-configured server environment.

2. **Tab 1 — Dataset & Filing Catalog:**
   - Browse the **FinanceBench** golden SEC filings, inspect ground-truth answers, and verify ingested document chunks.

3. **Tab 2 — Live 3-Model Query Arena (`Goldens & Arena`):**
   - Select a verified FinanceBench audit question or type your own financial query (including custom PDF questions).
   - Run **`GPT-OSS-20B`**, **`Qwen3.8-27B`**, and **`GPT-OSS-120B`** side-by-side on the exact same retrieved passages to compare their extracted figures, step-by-step math reasoning, latency, token cost, and citations—and cast blind human preference votes saved to MySQL.

4. **Tab 3 — Automated 16-Metric Benchmark (`Run Eval`):**
   - Trigger a batch evaluation across Retriever, Generator, RAG Triad, 5-Level Rubric G-Eval, Safety Gates, and Operational metrics, automatically logging runs to **MySQL** and **MLflow** (`http://3.109.68.106:5000`).

5. **Tab 4 — Analytics & Before-vs-After Diagnostics (`Results`):**
   - View interactive Plotly leaderboards comparing model accuracy, P95 latency, cost per query, safety block rates, and human arena win rates.

---

## ✅ Project Completion Summary

- **Phase 1 (Completed):** FinanceBench golden dataset ingestion, 3-model arena, 16-metric eval suite, MySQL + MLflow tracking, and Before-vs-After rubric optimization.
- **Phase 2 (Completed):** Live custom financial PDF upload, page-level chunking, and multi-step ratio extraction benchmark (`Qwen3.8-27B` #1 winner).
- **Phase 3 (Completed):** Automated Champion/Challenger CI/CD quality gate in GitHub Actions, multi-container Docker Compose architecture, and live cloud deployment on **AWS EC2**.
