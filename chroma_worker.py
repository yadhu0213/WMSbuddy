import faulthandler
import hashlib
import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings


faulthandler.enable()
load_dotenv()


def open_store(persist_directory: str) -> Chroma:
    return Chroma(
        collection_name="warehouse_knowledge",
        embedding_function=OpenAIEmbeddings(model="text-embedding-3-small"),
        persist_directory=persist_directory,
    )


def main() -> None:
    request = json.loads(sys.stdin.read())
    store = open_store(request["persist_directory"])

    if request["action"] == "index":
        documents = [
            Document(page_content=item["page_content"], metadata=item["metadata"])
            for item in request["documents"]
        ]
        ids = request["ids"]
        count = store._collection.count()
        manifest_path = Path(request["persist_directory"]) / "corpus_manifest.json"
        fingerprint_payload = [
            {"id": document_id, "page_content": document.page_content, "metadata": document.metadata}
            for document_id, document in zip(ids, documents)
        ]
        corpus_fingerprint = hashlib.sha256(
            json.dumps(fingerprint_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        previous_fingerprint = None
        if manifest_path.exists():
            try:
                previous_fingerprint = json.loads(manifest_path.read_text(encoding="utf-8")).get("fingerprint")
            except (OSError, json.JSONDecodeError):
                previous_fingerprint = None

        corpus_changed = count != len(documents) or previous_fingerprint != corpus_fingerprint
        if corpus_changed and count:
            store.delete_collection()
            store = open_store(request["persist_directory"])
            count = 0

        if count == 0:
            for start in range(0, len(documents), 16):
                store.add_documents(documents[start:start + 16], ids=ids[start:start + 16])
            count = store._collection.count()
            manifest_path.write_text(
                json.dumps({"fingerprint": corpus_fingerprint, "chunk_count": count}, indent=2),
                encoding="utf-8",
            )
            status = f"Rebuilt Chroma from the current corpus with {count} chunks."
        else:
            status = f"Skipped indexing: all {count} chunks match the current corpus fingerprint."
        print(json.dumps({"status": status, "count": count}))
        return

    if request["action"] == "search":
        documents = store.similarity_search(
            query=request["query"],
            k=request["k"],
            filter=request.get("metadata_filter"),
        )
        print(json.dumps({
            "documents": [
                {"page_content": document.page_content, "metadata": document.metadata}
                for document in documents
            ]
        }, ensure_ascii=False))
        return

    raise ValueError(f"Unsupported action: {request['action']}")


if __name__ == "__main__":
    main()
