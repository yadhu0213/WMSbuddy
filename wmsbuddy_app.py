from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, ToolMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field


APP_DIR = Path(__file__).resolve().parent
EXCEL_PATH = APP_DIR / "warehouse_rag_reference_data.xlsx"
CHROMA_DIR = APP_DIR / ".chroma" / "warehouse"
SAMPLE_QUESTIONS_PATH = APP_DIR / "sample_ques.txt"

TABLE_DESCRIPTIONS = {
    "Error Codes": "WMS error catalog with causes, checks, resolution, severity, owner, and guardrail.",
    "Reason Codes": "Transaction reason codes with usage, required action, and approval rules.",
    "Inventory Audit Samples": "Inventory audit facts with dates, SKUs, quantities, variances, and results.",
}

PROCESS_ALIASES = {
    "inventory": "inventory_control",
    "inventory count": "inventory_control",
    "cycle count": "inventory_control",
    "stock discrepancy": "inventory_control",
    "inventory reconciliation": "inventory_reconciliation",
    "wms erp reconciliation": "inventory_reconciliation",
    "goods receipt": "receiving",
    "inbound": "receiving",
    "inbound receiving": "receiving",
    "bin placement": "putaway",
    "stock placement": "putaway",
    "order picking": "picking",
    "short picking": "picking",
    "picking inventory": "picking_inventory",
    "available stock": "picking_inventory",
    "pack verification": "packing",
    "order packing": "packing",
    "shipment loading": "shipping",
    "outbound loading": "shipping",
    "shipment departure": "shipping",
    "handling unit": "warehouse_execution",
    "blocked stock": "quality_status",
    "expired lot": "quality_status",
    "quality hold": "quality_hold",
    "held inventory": "quality_hold",
    "wms support": "systems_support",
    "system outage": "systems_support",
    "erp interface": "systems_support",
    "scanner support": "device_support",
    "rf device": "device_support",
    "safety": "warehouse_safety",
    "warehouse safety": "warehouse_safety",
    "temperature": "temperature_control",
    "cold storage": "temperature_control",
    "incident": "incident_management",
    "incident severity": "incident_management",
    "training": "system_training",
    "rf training": "system_training",
    "label verification": "label_control",
    "barcode control": "label_control",
    "escalate": "escalation",
    "stop work": "escalation",
}

TITLE_ALIASES = {
    "system stock higher than physical": "System quantity is higher than physical quantity",
    "physical stock but wms zero": "Physical quantity exists but WMS shows zero",
    "physical quantity greater than system": "Physical quantity exists but WMS shows zero",
    "physical quantity higher than system": "Physical quantity exists but WMS shows zero",
    "physical more than system": "Physical quantity exists but WMS shows zero",
    "excess physical stock": "Physical quantity exists but WMS shows zero",
    "wms erp mismatch": "WMS and ERP inventory do not match",
    "lot expiry mismatch": "Lot or expiry date mismatch",
    "duplicate pallet label": "Duplicate handling-unit or pallet label",
    "invalid location error": "Error WMS-LOC-104: Location not valid for item",
    "handling unit assigned error": "Error WMS-HU-208: Handling unit already assigned",
    "quantity exceeds stock error": "Error WMS-QTY-311: Quantity exceeds available stock",
    "blocked lot error": "Error WMS-LOT-417: Lot is blocked or expired",
    "erp interface error": "Error WMS-IF-503: ERP interface unavailable",
    "scanner barcode problem": "Handheld scanner will not read a barcode",
    "receiving procedure": "Inbound receiving standard process",
    "receiving damage shortage overage": "Overage, shortage, and damage at receiving",
    "putaway procedure": "Putaway execution and confirmation",
    "short pick procedure": "Picking and short-pick procedure",
    "packing procedure": "Packing verification",
    "shipment loading procedure": "Shipment loading and departure",
    "loading and departure": "Shipment loading and departure",
    "unstable pallet": "Damaged pallet or unstable load",
    "spill procedure": "Spill response",
    "quality hold procedure": "Quality hold handling",
    "temperature alarm": "Temperature excursion in storage",
    "severity levels": "Warehouse incident severity levels",
    "scanner login": "RF scanner login and task basics",
    "barcode verification": "Barcode and label verification",
    "fefo training": "FEFO picking basics",
    "blind count": "Blind cycle count technique",
    "when to escalate": "When to stop and escalate",
}

SYSTEM_PROMPT = """You are WMSbuddy, a precise warehouse operations assistant using Agentic RAG.
Decompose each request into the smallest independent subquestions. For each subquestion select exactly one tool: search_warehouse_knowledge for narrative procedures, policies, troubleshooting, safety, quality, training, or escalation; query_warehouse_tables for structured lookups, filters, counts, comparisons, aggregations, audit calculations, or joins. Never call both tools for the same subquestion. Process subquestions one at a time. Use exact metadata filters only when a canonical value, error code, or record ID is known. Keep table access read-only.

Grounding requirements:
- Carry every concrete count, SKU, quantity, date, code, and status returned by a tool into the final answer exactly.
- Never replace a returned value with X, N, a placeholder, or instructions to the user to fill it in.
- If a tool returns a bare number, treat it as the exact answer to that subquestion and state it explicitly.
- Do not claim evidence is missing when a tool returned a value.
- Cite the table name for structured results and record IDs for knowledge results.

Synthesize one concise answer and preserve safety and escalation meaning. If evidence is genuinely insufficient, state what is missing; never invent policy or values."""


def normalize_phrase(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def safe_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
    result = {}
    for key, value in metadata.items():
        if isinstance(value, (str, int, float, bool)):
            result[key] = value
        elif value is not None:
            result[key] = ", ".join(map(str, value)) if isinstance(value, (list, tuple, set)) else json.dumps(value)
    return result


def metadata_matches(metadata: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    if not filters:
        return True
    if "$and" in filters:
        return all(metadata_matches(metadata, item) for item in filters["$and"])
    if "$or" in filters:
        return any(metadata_matches(metadata, item) for item in filters["$or"])
    for key, expected in filters.items():
        actual = metadata.get(key)
        if isinstance(expected, dict):
            if "$eq" in expected and actual != expected["$eq"]:
                return False
            if "$in" in expected and actual not in expected["$in"]:
                return False
        elif actual != expected:
            return False
    return True


def normalize_filter_aliases(filters: dict[str, Any] | None) -> dict[str, Any] | None:
    if not filters:
        return filters
    normalized = {}
    for key, value in filters.items():
        if key in {"$and", "$or"}:
            normalized[key] = [normalize_filter_aliases(item) for item in value]
        elif key == "process" and isinstance(value, str):
            phrase = normalize_phrase(value)
            normalized[key] = PROCESS_ALIASES.get(phrase, phrase.replace(" ", "_"))
        elif key == "title" and isinstance(value, str):
            normalized[key] = TITLE_ALIASES.get(normalize_phrase(value), value)
        else:
            normalized[key] = value
    return normalized


def resolve_title_alias(query: str) -> str | None:
    normalized_query = normalize_phrase(query)
    for alias in sorted(TITLE_ALIASES, key=len, reverse=True):
        if alias in normalized_query:
            return TITLE_ALIASES[alias]
    return None


def run_worker(script_name: str, payload: dict[str, Any], *, timeout: int = 180, cwd: Path = APP_DIR) -> dict[str, Any]:
    completed = subprocess.run(
        [sys.executable, str(APP_DIR / script_name)],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        timeout=timeout,
        cwd=cwd,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"{script_name} failed: {completed.stderr[-3000:]}")
    response_line = next((line for line in reversed(completed.stdout.splitlines()) if line.startswith("{")), None)
    if response_line is None:
        raise RuntimeError(f"{script_name} returned no result: {completed.stdout[-2000:]}")
    return json.loads(response_line)


class HybridSearchInput(BaseModel):
    query: str = Field(description="Focused warehouse policy, procedure, troubleshooting, or safety question.")
    metadata_filter: dict[str, Any] | None = Field(
        default=None,
        description="Optional exact metadata filter. WMS codes belong in error_code. Invalid inferred filters are relaxed.",
    )
    k: int = Field(default=5, ge=1, le=10)


class DataframeQueryInput(BaseModel):
    question: str = Field(description="One focused, strictly read-only analytical question about the Excel tables.")


@st.cache_resource(show_spinner="Preparing WMSbuddy knowledge and tools...")
def build_runtime() -> dict[str, Any]:
    load_dotenv(APP_DIR / ".env")
    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError("Add OPENAI_API_KEY to .env before starting WMSbuddy.")

    json_paths = sorted(APP_DIR.glob("[0-9][0-9]_*.json"))
    documents: list[Document] = []
    for json_path in json_paths:
        records = json.loads(json_path.read_text(encoding="utf-8"))
        for row_number, record in enumerate(records):
            title = str(record.get("title", "")).strip()
            content = str(record.get("content", "")).strip()
            metadata = safe_metadata(record.get("metadata", {}))
            metadata.update({
                "id": str(record.get("id", f"{json_path.stem}-{row_number}")),
                "title": title,
                "source": json_path.name,
            })
            documents.append(Document(page_content=f"{title}\n\n{content}".strip(), metadata=metadata))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=750,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)
    chunk_ids = [
        hashlib.sha256(
            f"{chunk.metadata['source']}|{chunk.metadata['id']}|{chunk.metadata['start_index']}".encode()
        ).hexdigest()
        for chunk in chunks
    ]
    index_result = run_worker("chroma_worker.py", {
        "action": "index",
        "persist_directory": str(CHROMA_DIR),
        "ids": chunk_ids,
        "documents": [
            {"page_content": chunk.page_content, "metadata": chunk.metadata}
            for chunk in chunks
        ],
    })

    sheet_dfs = pd.read_excel(EXCEL_PATH, sheet_name=None, engine="openpyxl")
    table_schema = "\n".join(
        f"- {name}: {TABLE_DESCRIPTIONS[name]} Columns: {', '.join(map(str, frame.columns))}."
        for name, frame in sheet_dfs.items()
    )

    @tool("search_warehouse_knowledge", args_schema=HybridSearchInput)
    def search_warehouse_knowledge(
        query: str, metadata_filter: dict[str, Any] | None = None, k: int = 5
    ) -> str:
        """Hybrid Chroma semantic plus BM25 search for warehouse procedures and policies."""
        metadata_filter = normalize_filter_aliases(metadata_filter)
        error_match = re.search(r"\bWMS-[A-Z0-9]+-[0-9]+\b", query.upper())
        if error_match:
            error_code = error_match.group(0)
            if metadata_filter == {"id": error_code} or metadata_filter is None:
                metadata_filter = {"error_code": error_code}
            elif "error_code" not in json.dumps(metadata_filter):
                metadata_filter = {"$and": [metadata_filter, {"error_code": error_code}]}
        title_match = resolve_title_alias(query)
        if title_match and not error_match:
            metadata_filter = {"title": title_match}

        requested_filter = metadata_filter
        candidates = [chunk for chunk in chunks if metadata_matches(chunk.metadata, metadata_filter)]
        filter_note = "Requested metadata filter applied." if metadata_filter else "No metadata filter requested."
        if metadata_filter and not candidates:
            metadata_filter = None
            candidates = chunks
            filter_note = "Invalid inferred filter relaxed; searched all chunks."

        semantic = run_worker("chroma_worker.py", {
            "action": "search",
            "persist_directory": str(CHROMA_DIR),
            "query": query,
            "k": min(max(k * 2, 8), 20),
            "metadata_filter": metadata_filter,
        })
        semantic_docs = [
            Document(page_content=item["page_content"], metadata=item["metadata"])
            for item in semantic["documents"]
        ]
        lexical_docs = []
        if candidates:
            bm25 = BM25Retriever.from_documents(candidates)
            bm25.k = min(max(k * 2, 8), len(candidates))
            lexical_docs = bm25.invoke(query)

        scores: dict[tuple[str, str, int], float] = {}
        lookup: dict[tuple[str, str, int], Document] = {}
        for result_list in (semantic_docs, lexical_docs):
            for rank, document in enumerate(result_list, start=1):
                key = (
                    document.metadata["source"],
                    document.metadata["id"],
                    int(document.metadata.get("start_index", 0)),
                )
                lookup[key] = document
                scores[key] = scores.get(key, 0.0) + 1.0 / (60 + rank)
        ranked = sorted(scores, key=scores.get, reverse=True)[:k]
        results = [
            {
                "rank": rank,
                "rrf_score": round(scores[key], 6),
                "content": lookup[key].page_content,
                "metadata": lookup[key].metadata,
            }
            for rank, key in enumerate(ranked, start=1)
        ]
        return json.dumps({
            "requested_metadata_filter": requested_filter,
            "effective_metadata_filter": metadata_filter,
            "filter_note": filter_note,
            "results": results,
        }, ensure_ascii=False)

    @tool(
        "query_warehouse_tables",
        args_schema=DataframeQueryInput,
        description=(
            "Strictly read-only PandasAI analysis over Error Codes, Reason Codes, and Inventory Audit Samples. "
            "Use for exact structured lookups, unique-SKU counts, filters, comparisons, calculations, aggregations, "
            "and joins. Preserve every returned number or value exactly in the final answer."
        ),
    )
    def query_warehouse_tables(question: str) -> str:
        """Read-only PandasAI analysis over Error Codes, Reason Codes, and Inventory Audit Samples."""
        payload = {
            "question": question,
            "excel_path": str(EXCEL_PATH),
            "table_schema": table_schema,
        }
        with tempfile.TemporaryDirectory(prefix="warehouse_pandasai_") as sandbox_dir:
            worker_result = run_worker(
                "pandasai_readonly_worker.py",
                payload,
                timeout=180,
                cwd=Path(sandbox_dir),
            )["result"]
        return f"Structured table evidence (Excel workbook): {worker_result}"

    agent = create_agent(
        model="openai:gpt-4.1",
        tools=[search_warehouse_knowledge, query_warehouse_tables],
        system_prompt=SYSTEM_PROMPT,
    )
    return {
        "agent": agent,
        "document_count": len(documents),
        "chunk_count": len(chunks),
        "index_status": index_result["status"],
    }


def load_sample_questions() -> list[str]:
    if not SAMPLE_QUESTIONS_PATH.exists():
        return []
    questions = []
    for line in SAMPLE_QUESTIONS_PATH.read_text(encoding="utf-8").splitlines():
        question = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        if question:
            questions.append(question)
    return questions


def run_agent_with_trace(agent: Any, question: str) -> tuple[str, str]:
    traced_question = (
        f"{question}\n\nBefore tools, state a short numbered decomposition plan. "
        "Use exactly one tool per subquestion, then synthesize the evidence."
    )
    result = agent.invoke({"messages": [{"role": "user", "content": traced_question}]})
    trace_lines = ["USER QUERY", question]
    final_answer = ""
    for message in result["messages"]:
        if isinstance(message, AIMessage) and message.tool_calls:
            if message.content:
                trace_lines.extend(["", "DECOMPOSITION PLAN", str(message.content)])
            for call in message.tool_calls:
                trace_lines.extend([
                    "",
                    "ROUTING / TOOL CALL",
                    f"Tool: {call['name']}",
                    json.dumps(call["args"], indent=2, ensure_ascii=False),
                ])
        elif isinstance(message, ToolMessage):
            trace_lines.extend(["", "RETRIEVED EVIDENCE", f"Tool: {message.name}"])
            if message.name == "search_warehouse_knowledge":
                try:
                    evidence = json.loads(str(message.content))
                except json.JSONDecodeError:
                    evidence = None
                if isinstance(evidence, dict) and "results" in evidence:
                    trace_lines.extend([
                        f"Requested filter: {json.dumps(evidence.get('requested_metadata_filter'), ensure_ascii=False)}",
                        f"Effective filter: {json.dumps(evidence.get('effective_metadata_filter'), ensure_ascii=False)}",
                        f"Filter note: {evidence.get('filter_note')}",
                    ])
                    for item in evidence["results"]:
                        metadata = item.get("metadata", {})
                        trace_lines.append(
                            f"Rank {item.get('rank')}: {metadata.get('id')} | {metadata.get('title')} | {metadata.get('source')}"
                        )
                        trace_lines.append(item.get("content", ""))
                else:
                    trace_lines.append(str(message.content))
            else:
                trace_lines.append(str(message.content))
        elif isinstance(message, AIMessage) and message.content:
            final_answer = str(message.content)
    trace_lines.extend(["", "FINAL ANSWER", final_answer])
    return final_answer, "\n".join(trace_lines)


st.set_page_config(page_title="WMSbuddy", page_icon="📦", layout="wide")
st.title("📦 WMSbuddy")
st.caption("Agentic warehouse operations assistant")

try:
    runtime = build_runtime()
except Exception as error:
    st.error(f"WMSbuddy could not initialize: {error}")
    st.stop()

with st.sidebar:
    st.subheader("Knowledge status")
    st.write(f"Documents: {runtime['document_count']}")
    st.write(f"Chunks: {runtime['chunk_count']}")
    st.caption(runtime["index_status"])

sample_questions = load_sample_questions()
source = st.radio("Question source", ["Sample question", "Custom question"], horizontal=True)
if source == "Sample question":
    if sample_questions:
        question = st.selectbox("Choose a sample question", sample_questions)
    else:
        st.selectbox("Choose a sample question", ["No questions saved in sample_ques.txt"], disabled=True)
        question = ""
        st.info("Add one question per line to sample_ques.txt, save it, and refresh this page.")
else:
    question = st.text_area("Ask WMSbuddy", placeholder="Ask about inventory, WMS errors, safety, shipping, or audit data...")

if st.button("Ask WMSbuddy", type="primary", disabled=not question.strip()):
    with st.spinner("WMSbuddy is investigating..."):
        try:
            answer, trace = run_agent_with_trace(runtime["agent"], question.strip())
            st.session_state["answer"] = answer
            st.session_state["trace"] = trace
        except Exception as error:
            st.error(f"The agent run failed: {error}")

answer_tab, trace_tab = st.tabs(["Refined answer", "Tracer details"])
with answer_tab:
    if st.session_state.get("answer"):
        st.markdown(st.session_state["answer"])
    else:
        st.caption("Submit a question to see WMSbuddy's synthesized answer.")
with trace_tab:
    if st.session_state.get("trace"):
        st.code(st.session_state["trace"], language="text", wrap_lines=True)
    else:
        st.caption("Tool routing and retrieval evidence will appear here.")
