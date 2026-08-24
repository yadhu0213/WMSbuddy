# WMSbuddy

WMSbuddy is a prototype Agentic RAG assistant for warehouse operations. It combines operational procedures stored in JSON with structured reference data stored in Excel, then routes each part of a user question to the appropriate retrieval tool.

The project includes:

- A LangChain agent powered by `openai:gpt-4.1`.
- OpenAI `text-embedding-3-small` embeddings.
- Persistent Chroma semantic retrieval.
- BM25 lexical retrieval with reciprocal-rank fusion.
- Metadata filtering with process and title aliases.
- Read-only natural-language analysis of Excel sheets through PandasAI.
- A notebook for inspecting and tracing the complete pipeline.
- A Streamlit web application named WMSbuddy.

## Architecture

```text
User question
    |
    v
LangChain create_agent (openai:gpt-4.1)
    |
    +-- search_warehouse_knowledge
    |      +-- Chroma semantic search
    |      +-- BM25 lexical search
    |      +-- metadata normalization and filtering
    |      +-- reciprocal-rank fusion
    |
    +-- query_warehouse_tables
           +-- read-only PandasAI analysis
           +-- Excel DataFrames
```

The system prompt decomposes compound questions into smaller subquestions and calls exactly one tool for each subquestion. The final response synthesizes the resulting evidence and preserves concrete counts, quantities, SKUs, dates, codes, and safety instructions.

## Data sources

### JSON knowledge base

The notebook and app automatically load every numbered JSON file matching `[0-9][0-9]_*.json`:

| File | Subject |
|---|---|
| `01_inventory_mismatch_resolution.json` | Inventory discrepancies, counts, labels, lots, and reconciliation |
| `02_wms_errors_and_device_support.json` | WMS errors, system support, and handheld devices |
| `03_receiving_putaway_picking_shipping.json` | Receiving, putaway, picking, packing, loading, and shipping |
| `04_safety_quality_and_escalation.json` | Safety, quality holds, temperature events, and incident severity |
| `05_training_and_microguides.json` | Operator training and short procedural guides |

Each JSON entry becomes a LangChain `Document`. Its title is included in both `page_content` and metadata, and its original metadata is preserved in a Chroma-compatible scalar form. Documents are chunked with `RecursiveCharacterTextSplitter` using a 750-character target and 100-character overlap.

### Excel reference data

`warehouse_rag_reference_data.xlsx` is loaded into a dictionary of pandas DataFrames keyed by sheet name:

- `Error Codes`
- `Reason Codes`
- `Inventory Audit Samples`

PandasAI receives deep copies of these tables and is restricted to read-only lookup, filtering, sorting, grouping, counting, comparison, aggregation, and join questions.

## Retrieval behavior

The knowledge tool combines two retrieval methods:

1. Chroma semantic retrieval using `text-embedding-3-small`.
2. BM25 keyword retrieval over the same chunks.

Results are deduplicated and fused using reciprocal-rank fusion.

Metadata filtering supports fields such as:

- `id`
- `error_code`
- `title`
- `source`
- `doc_type`
- `process`
- `role`
- `severity`
- `system`
- `owner`
- `status`

Chroma metadata comparisons are exact. WMSbuddy therefore normalizes common process aliases and title phrases before applying filters. For example:

```text
shipment loading -> shipping
cycle count -> inventory_control
blocked lot error -> Error WMS-LOT-417: Lot is blocked or expired
loading and departure -> Shipment loading and departure
```

If an inferred filter matches no canonical metadata, the filter is relaxed and the text query runs across the full knowledge base.

## Requirements

- Windows, macOS, or Linux
- Python 3.11
- [uv](https://docs.astral.sh/uv/)
- An OpenAI API key with access to `gpt-4.1`, `gpt-4.1-mini`, and `text-embedding-3-small`

Python 3.11 is required because the PandasAI version used by this project does not support Python 3.14.

## Setup

From the repository root:

```powershell
uv python install 3.11
uv venv .venv311 --python 3.11
$env:UV_PROJECT_ENVIRONMENT = ".venv311"
uv sync
```

Activate the environment in PowerShell:

```powershell
& .\.venv311\Scripts\Activate.ps1
```

Copy the environment template:

```powershell
Copy-Item .env.demo .env
```

Set your key in `.env`:

```dotenv
OPENAI_API_KEY=your-openai-api-key
```

Only `OPENAI_API_KEY` is required. The commented Pinecone settings in `.env.demo` are not used; this project uses local persistent Chroma.

Do not commit `.env` or expose the API key in notebook output.

## Run the Streamlit app

```powershell
$env:UV_PROJECT_ENVIRONMENT = ".venv311"
uv run streamlit run wmsbuddy_app.py
```

Open [http://localhost:8501](http://localhost:8501) and keep the terminal running.

The UI provides:

- A sample-question dropdown populated from `sample_ques.txt`.
- A custom-question input mode.
- Mutually exclusive sample and custom inputs.
- A **Refined answer** tab.
- A **Tracer details** tab showing decomposition, tool routing, arguments, metadata filters, retrieved evidence, and the final response.

Add or edit one question per line in `sample_ques.txt`, save the file, and refresh the page to update the dropdown.

## Run the notebook

Open `prepare_warehouse_documents.ipynb` and select:

```text
Python 3.11 (whchatbot)
```

Run the notebook from top to bottom. It demonstrates:

- Excel DataFrame creation.
- JSON document loading and chunking.
- Visual inspection of chunks from the longest document.
- Chroma indexing.
- Hybrid retrieval and metadata filtering.
- Read-only PandasAI analysis.
- Agent construction.
- Full agent tracing.

Example:

```python
trace_agent(
    "Which SKU goes into LOT-B04? I am getting error WMS-LOT-417. What should I do?"
)
```

The tracer displays:

- The user question.
- The visible decomposition plan.
- Tool names and arguments.
- Requested and effective metadata filters.
- Retrieved source IDs, titles, content, and table evidence.
- The final synthesized answer.

## Worker processes

Run only the notebook or Streamlit app. Do not launch the worker files manually.

### `chroma_worker.py`

Runs Chroma in a separate Python process. On this Windows environment, loading pandas and Chroma's Rust backend in the same process caused native access violations. Process isolation prevents that native crash from terminating the notebook or web app.

The worker stores its index under `.chroma/warehouse`. It fingerprints chunk IDs, content, and metadata. When JSON content changes, it automatically rebuilds the derived collection. With an unchanged corpus, it reuses the existing index and avoids repeat embedding calls.

### `pandasai_readonly_worker.py`

Runs PandasAI in a temporary subprocess, reads the Excel workbook, analyzes copies of the DataFrames, checks that source data was not mutated, and returns a textual result. Requests for writes, exports, mutations, filesystem operations, or command execution are rejected.

## Updating the knowledge base

1. Add or edit entries in a numbered JSON file.
2. Keep each entry's `id` stable and unique.
3. Use canonical metadata values where practical.
4. Restart/rerun the notebook or Streamlit app.

The Chroma worker detects the changed corpus fingerprint and rebuilds the index. Rebuilding makes new OpenAI embedding API calls.

For a new JSON file to load automatically, use the numbered naming convention:

```text
06_additional_warehouse_guidance.json
```

## Project files

| File | Purpose |
|---|---|
| `wmsbuddy_app.py` | Streamlit application and agent runtime |
| `prepare_warehouse_documents.ipynb` | Interactive pipeline construction, inspection, testing, and tracing |
| `chroma_worker.py` | Isolated Chroma indexing and semantic-search worker |
| `pandasai_readonly_worker.py` | Isolated read-only PandasAI worker |
| `sample_ques.txt` | Streamlit dropdown questions |
| `warehouse_rag_reference_data.xlsx` | Structured warehouse reference and audit data |
| `01_*.json` through `05_*.json` | Warehouse knowledge documents |
| `pyproject.toml` | Project metadata and dependencies |
| `uv.lock` | Reproducible dependency lockfile |
| `.env.demo` | Environment-variable template |

## Troubleshooting

### `ModuleNotFoundError: pandasai`

Confirm that VS Code or the terminal uses:

```text
C:\codebase\WarehouseChatBot\.venv311\Scripts\python.exe
```

Then sync the correct environment:

```powershell
$env:UV_PROJECT_ENVIRONMENT = ".venv311"
uv sync
```

### Notebook cell remains pending

Select **Python 3.11 (whchatbot)** as the notebook kernel. Restart the kernel and verify:

```python
import sys
print(sys.executable)
print(sys.version)
```

### Streamlit shows a blank page

Keep the Streamlit terminal open and wait for:

```text
Local URL: http://localhost:8501
```

The project-local `.streamlit/config.toml` disables the first-run email prompt.

### Chroma reports a changed chunk count

Rerun the JSON/chunking and Chroma setup. The current worker automatically rebuilds the derived index when its corpus fingerprint changes.

### Responses omit or misinterpret evidence

Use the tracer tab to inspect:

- The decomposed subquestions.
- Which tool was selected.
- Tool arguments.
- Requested and effective metadata filters.
- Raw structured or retrieved evidence.

Temporal phrases such as "latest audit" can be ambiguous. Specify either the maximum audit date, all rows in the current month, or the latest record per SKU.

## Prototype limitations

- The data is local prototype/reference data, not a live WMS connection.
- PandasAI uses an LLM to generate analytical code; it is isolated and guarded but should still be treated as prototype functionality.
- The Chroma index is local and intended for single-project development use.
- OpenAI calls incur API usage and require network access.
- Operational answers must not override site procedures, trained supervision, Quality, EHS, or emergency response requirements.
