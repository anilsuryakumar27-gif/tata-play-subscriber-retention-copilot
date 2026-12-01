"""Ticket classification, validated extraction, and retrieval-grounded policy support."""

from __future__ import annotations

import json
import re
import zlib
from pathlib import Path
from typing import Literal

import chromadb
import mock_llm
import pandas as pd
from chromadb.utils import embedding_functions
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

import llm_client

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
POLICY_DIR = ROOT / "data" / "policies"
OUT = ROOT / "outputs"
FALLBACK = "I don't have enough information to answer that."
_DEFAULT_COLLECTION = None


class TicketRecord(BaseModel):
    """Validated extraction schema for one support ticket."""
    subscriber_id: str | None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def _langchain_call(prompt_value) -> str:
    """Pass a LangChain prompt value through the shared retrying API client."""
    return llm_client.call_llm(prompt_value.to_messages())


def _few_shot_text(examples: pd.DataFrame) -> str:
    """Format labelled examples exactly as the mock classifier reads them."""
    return "\n".join(f"Ticket: {row.text}\nLabel: {row.label}" for row in examples.itertuples(index=False))


def _classifier_chain(system_prompt: str):
    """Build a system/user classifier chain using ChatPromptTemplate and the pipe operator."""
    prompt = ChatPromptTemplate.from_messages([("system", system_prompt), ("human", "{ticket}")])
    return prompt | _langchain_call | StrOutputParser()


def _count_correct(outputs: list[str], truth: list[str]) -> int:
    """Count exact label matches against the labelled ticket categories."""
    return sum(prediction == actual for prediction, actual in zip(outputs, truth))


def run_classifier() -> dict:
    """Run weak, zero-shot, and few-shot ticket classification and write the required CSV."""
    tickets = pd.read_csv(RAW / "tickets.csv")
    readable = tickets[tickets["text"].astype(str) != "..."].copy()
    examples = pd.read_csv(RAW / "few_shot_examples.csv")
    labels = ["billing", "signal", "plan_change", "cancellation"]
    strong = ("TICKET CLASSIFIER. You are a support ticket classifier. Classify the ticket into exactly one of "
              "billing, signal, plan_change, cancellation. Respond with only the label. Do not create new labels.")
    few_shot = strong + "\n\nExamples:\n" + _few_shot_text(examples)
    prompts = {"weak": "TICKET CLASSIFIER. Classify the ticket.", "zero_shot": strong, "few_shot": few_shot}
    outputs: dict[str, list[str]] = {}
    metrics = {}
    truth = readable["true_category"].astype(str).tolist()
    for name, system_prompt in prompts.items():
        mock_llm.reset()
        llm_client.reset_client_metrics()
        chain = _classifier_chain(system_prompt)
        predictions = [str(chain.invoke({"ticket": ticket})) for ticket in readable["text"].astype(str)]
        outputs[name] = predictions
        valid = sum(prediction in labels for prediction in predictions)
        metrics[name] = {
            "valid_labels": valid, "total": len(predictions),
            "accuracy": round(_count_correct(predictions, truth) / len(truth), 4),
            "correct": _count_correct(predictions, truth),
            "rate_limits_recovered": llm_client.RECOVERED_RATE_LIMITS,
        }
    classification = pd.DataFrame({"ticket_id": readable["ticket_id"], "true_category": readable["true_category"],
                                   "zero_shot": outputs["zero_shot"], "few_shot": outputs["few_shot"]})
    classification.to_csv(OUT / "ticket_classification.csv", index=False)
    wrong = classification[classification["few_shot"] != classification["true_category"]]
    metrics["few_shot_wrong_tickets"] = wrong.merge(tickets[["ticket_id", "text"]], on="ticket_id").to_dict(orient="records")
    return metrics


def _first_failure_kind(reply: str) -> str:
    """Classify a failed first extraction as invalid JSON or JSON schema failure."""
    try:
        payload = json.loads(reply)
    except json.JSONDecodeError:
        return "invalid_json"
    try:
        TicketRecord.model_validate(payload)
    except ValidationError:
        return "schema_invalid_json"
    return "none"


def _validation_demonstrations() -> list[dict]:
    """Show coercion and the two required Pydantic validation failures."""
    demonstrations = []
    accepted = TicketRecord.model_validate({"subscriber_id": None, "category": "billing", "urgency": "3", "wants_refund": False})
    demonstrations.append({"input": "urgency='3'", "result": accepted.urgency, "type": "int"})
    for payload in [
        {"subscriber_id": None, "category": "billing", "urgency": 9, "wants_refund": False},
        {"subscriber_id": None, "category": "refund", "urgency": 3, "wants_refund": False},
    ]:
        try:
            TicketRecord.model_validate(payload)
        except ValidationError as exc:
            error = exc.errors()[0]
            demonstrations.append({"field": ".".join(str(part) for part in error["loc"]),
                                  "error_type": error["type"]})
    return demonstrations


def run_extractions() -> dict:
    """Extract all tickets with Pydantic parsing, bounded correction retries, and manual review."""
    tickets = pd.read_csv(RAW / "tickets.csv")
    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    template = ChatPromptTemplate.from_messages([
        ("system", "TICKET EXTRACTOR. Extract the ticket fields.\n{format_instructions}"),
        ("human", "{ticket}"),
    ]).partial(format_instructions=parser.get_format_instructions())
    records = []
    first_failures = {"invalid_json": 0, "schema_invalid_json": 0}
    failure_details = {"chatty_non_json": 0, "unreadable_non_json": 0,
                       "urgency_out_of_range": 0, "category_outside_literal": 0}
    outcomes = {"valid_first_attempt": 0, "valid_after_one_retry": 0, "manual_review": 0}
    mock_llm.reset()
    llm_client.reset_client_metrics()
    for row in tickets.itertuples(index=False):
        ticket = str(row.text)
        messages = template.format_messages(ticket=ticket)
        first_reply = None
        record = None
        attempts = 0
        for attempt in range(3):
            attempts += 1
            reply = llm_client.call_llm(messages)
            if attempt == 0:
                first_reply = reply
            try:
                record = parser.parse(reply)
                break
            except (OutputParserException, ValidationError, ValueError) as exc:
                if attempt == 0:
                    kind = _first_failure_kind(reply)
                    if kind in first_failures:
                        first_failures[kind] += 1
                    if kind == "invalid_json":
                        failure_details["unreadable_non_json" if ticket.strip() == "..." else "chatty_non_json"] += 1
                    elif kind == "schema_invalid_json":
                        payload = json.loads(reply)
                        if payload.get("urgency", 1) not in range(1, 6):
                            failure_details["urgency_out_of_range"] += 1
                        elif payload.get("category") not in {"billing", "signal", "plan_change", "cancellation", "other"}:
                            failure_details["category_outside_literal"] += 1
                if attempt >= 2:
                    break
                messages = list(messages) + [
                    {"role": "assistant", "content": reply},
                    {"role": "user", "content": f"VALIDATION ERROR: {exc}"},
                ]
        if record is None:
            status = "manual_review"
            outcomes[status] += 1
            record_json = None
        else:
            status = "valid_first_attempt" if attempts == 1 else "valid_after_one_retry"
            outcomes[status] += 1
            record_json = json.loads(record.model_dump_json())
        records.append({"ticket_id": row.ticket_id, "status": status, "attempts": attempts,
                        "record": record_json})
    with (OUT / "ticket_extractions.jsonl").open("w", encoding="utf-8") as handle:
        for item in records:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    valid_records = [item["record"] for item in records if item["record"] is not None]
    return {
        "outcomes": outcomes, "first_attempt_failures": first_failures,
        "first_attempt_failure_details": failure_details,
        "rate_limits_recovered": llm_client.RECOVERED_RATE_LIMITS,
        "valid_records": len(valid_records),
        "wants_refund_true": sum(bool(item["wants_refund"]) for item in valid_records),
        "null_subscriber_ids": sum(item["subscriber_id"] is None for item in valid_records),
        "pydantic_demonstrations": _validation_demonstrations(),
    }


def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    """Split text into fixed character windows using the specified overlap and start rule."""
    if size <= overlap:
        raise ValueError("size must be greater than overlap")
    chunks = []
    stride = size - overlap
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += stride
    return chunks


def _policy_documents(size: int = 400, overlap: int = 60) -> list[dict]:
    """Load all policy files and return character chunks with source and index metadata."""
    documents = []
    for path in sorted(POLICY_DIR.glob("*.txt")):
        for index, chunk in enumerate(chunk_text(path.read_text(encoding="utf-8"), size, overlap)):
            documents.append({"id": f"{path.name}::{index:03d}", "source": path.name,
                              "chunk": index, "text": chunk})
    return documents


def build_policy_collection(size: int = 400, overlap: int = 60):
    """Create an in-memory cosine Chroma collection using Sentence Transformers MiniLM."""
    global _DEFAULT_COLLECTION
    client = chromadb.Client()
    collection = client.create_collection(
        name=f"policy_{size}_{overlap}_{zlib.crc32(str(ROOT).encode()) % 100000}",
        embedding_function=embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2", device="cpu"),
        metadata={"hnsw:space": "cosine"},
    )
    docs = _policy_documents(size, overlap)
    if docs:
        collection.add(ids=[d["id"] for d in docs], documents=[d["text"] for d in docs],
                       metadatas=[{"source": d["source"], "chunk": d["chunk"]} for d in docs])
    if size == 400 and overlap == 60:
        _DEFAULT_COLLECTION = collection
    return collection


def retrieve(query: str, k: int = 3, collection=None) -> list[dict]:
    """Return the nearest policy chunks with cosine similarity, source filename, and text."""
    global _DEFAULT_COLLECTION
    if collection is None:
        if _DEFAULT_COLLECTION is None:
            _DEFAULT_COLLECTION = build_policy_collection()
        collection = _DEFAULT_COLLECTION
    result = collection.query(query_texts=[query], n_results=k,
                              include=["documents", "metadatas", "distances"])
    return [{"source": meta["source"], "similarity": 1.0 - float(distance), "text": document,
             "chunk": int(meta["chunk"])}
            for meta, document, distance in zip(result["metadatas"][0], result["documents"][0], result["distances"][0])]


def answer(question: str, collection=None, threshold: float = 0.32) -> tuple[str, list[str]]:
    """Answer from retrieved context only, or return the exact fallback below the threshold."""
    chunks = retrieve(question, 3, collection)
    sources = [item["source"] for item in chunks]
    if not chunks or chunks[0]["similarity"] < threshold:
        return FALLBACK, sources
    context = "\n\n".join(f"[{item['source']}]\n{item['text']}" for item in chunks)
    messages = [
        {"role": "system", "content": "POLICY ASSISTANT. Answer using only the context below; say you do not have enough information otherwise."},
        {"role": "user", "content": f"CONTEXT:\n{context}\nQUESTION:\n{question}"},
    ]
    return llm_client.call_llm(messages), sources


def _normalise_fact(value: str) -> str:
    """Normalize whitespace and case for expected-fact checks across chunk boundaries."""
    return " ".join(str(value).casefold().split())


def run_llm_demonstrations() -> dict:
    """Run the required HTTP status, truncation, memory, and retry demonstrations."""
    mock_llm.reset()
    no_auth = mock_llm.post(mock_llm.URL, headers={"Content-Type": "application/json"},
                            json={"model": llm_client.MODEL, "messages": [{"role": "user", "content": "Hi"}]})
    mock_llm.reset()
    wrong_url = mock_llm.post("https://example.invalid/wrong", headers={
        "Authorization": "Bearer demo", "Content-Type": "application/json"},
        json={"model": llm_client.MODEL, "messages": [{"role": "user", "content": "Hi"}]})
    mock_llm.reset()
    llm_client.reset_client_metrics()
    llm_client.call_llm([{"role": "system", "content": "CHAT ASSISTANT."},
                         {"role": "user", "content": "Please explain in detail why good customer support matters."}], max_tokens=3)
    length_reason = llm_client.LAST_FINISH_REASON
    mock_llm.reset()
    unknown_name = llm_client.call_llm([{"role": "user", "content": "What is my name?"}])
    mock_llm.reset()
    remembered_name = llm_client.call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Nice to meet you."},
        {"role": "user", "content": "What is my name?"},
    ])
    mock_llm.reset()
    llm_client.reset_client_metrics()
    for _ in range(30):
        llm_client.call_llm([{"role": "user", "content": "Say hello."}])
    return {"no_authorization_status": no_auth.status_code, "wrong_url_status": wrong_url.status_code,
            "max_tokens_finish_reason": length_reason, "name_alone": unknown_name,
            "name_with_history": remembered_name, "simple_calls": 30,
            "rate_limits_recovered": llm_client.RECOVERED_RATE_LIMITS,
            "post_calls_total": mock_llm._state["calls"]}


def _keyword_baseline(question: str) -> str:
    """Choose the policy with the most shared non-stopword tokens and alphabetical tie-break."""
    words = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP
    scores = {}
    for path in sorted(POLICY_DIR.glob("*.txt")):
        policy_words = set(re.findall(r"[a-z]+", path.read_text(encoding="utf-8").lower())) - mock_llm.STOP
        scores[path.name] = len(words & policy_words)
    return min(scores, key=lambda name: (-scores[name], name))


def run_retrieval() -> dict:
    """Evaluate semantic retrieval, grounded answers, ungrounded answers, and smaller chunks."""
    global _DEFAULT_COLLECTION
    collection = build_policy_collection(400, 60)
    policy_eval = pd.read_csv(RAW / "policy_eval.csv").fillna("")
    answerable_sims = []
    unanswerable_sims = []
    baseline_correct = 0
    top3_correct = 0
    top1_correct = 0
    intermediate = []
    for row in policy_eval.itertuples(index=False):
        question, expected_file, expected_fact = str(row.question), str(row.expected_file), str(row.expected_fact)
        chunks = retrieve(question, 3, collection)
        top1 = chunks[0]
        if expected_file:
            answerable_sims.append(top1["similarity"])
            top3_correct += int(any(chunk["source"] == expected_file for chunk in chunks))
            top1_correct += int(top1["source"] == expected_file)
            baseline_correct += int(_keyword_baseline(question) == expected_file)
        else:
            unanswerable_sims.append(top1["similarity"])
        intermediate.append({"question": question, "expected_file": expected_file,
                             "expected_fact": expected_fact, "chunks": chunks,
                             "top1_source": top1["source"], "top1_similarity": top1["similarity"]})
    threshold = (min(answerable_sims) + max(unanswerable_sims)) / 2
    mock_llm.reset()
    llm_client.reset_client_metrics()
    rag_rows = []
    grounded_facts = 0
    fallback_correct = 0
    for item in intermediate:
        grounded, sources = answer(item["question"], collection, threshold)
        mock_llm.reset()
        ungrounded = llm_client.call_llm([
            {"role": "system", "content": "POLICY ASSISTANT. Answer the question."},
            {"role": "user", "content": f"CONTEXT:\n" + "\n\n".join(
                f"[{c['source']}]\n{c['text']}" for c in item["chunks"]) + f"\nQUESTION:\n{item['question']}"},
        ])
        if item["expected_file"]:
            grounded_facts += int(_normalise_fact(item["expected_fact"]) in _normalise_fact(grounded))
        else:
            fallback_correct += int(grounded == FALLBACK)
        rag_rows.append({"question": item["question"], "expected_file": item["expected_file"],
                         "top1_source": item["top1_source"], "top1_similarity": item["top1_similarity"],
                         "hit_at_3": any(c["source"] == item["expected_file"] for c in item["chunks"]) if item["expected_file"] else False,
                         "grounded_answer": grounded, "ungrounded_answer": ungrounded})
    pd.DataFrame(rag_rows).to_csv(OUT / "rag_eval.csv", index=False)

    small_collection = build_policy_collection(200, 30)
    small_fact_hits = 0
    small_answer_hits = 0
    answerable_rows = [item for item in intermediate if item["expected_file"]]
    for item in answerable_rows:
        small_chunks = retrieve(item["question"], 3, small_collection)
        if item["expected_fact"].casefold() in " ".join(c["text"] for c in small_chunks).casefold():
            small_fact_hits += 1
        small_answer, _ = answer(item["question"], small_collection, threshold)
        small_answer_hits += int(_normalise_fact(item["expected_fact"]) in _normalise_fact(small_answer))
    docs_large = _policy_documents(400, 60)
    docs_small = _policy_documents(200, 30)
    metrics = {
        "chunks_400_60": {"total": len(docs_large), "per_file": pd.Series([d["source"] for d in docs_large]).value_counts().sort_index().to_dict()},
        "retrieval": {"answerable_top3_file_hits": top3_correct, "answerable_top1_file_hits": top1_correct,
                      "answerable_top1_similarity_min": min(answerable_sims), "answerable_top1_similarity_max": max(answerable_sims),
                      "answerable_top1_similarity_mean": sum(answerable_sims) / len(answerable_sims),
                      "unanswerable_top1_similarities": unanswerable_sims,
                      "keyword_baseline_top1_correct": baseline_correct,
                      "rejection_threshold": threshold,
                      "grounded_expected_facts": grounded_facts, "unanswerable_fallbacks": fallback_correct,
        "ungrounded_unique_answers": len({r["ungrounded_answer"] for r in rag_rows}),
        "closest_unanswerable_question": max((item for item in intermediate if not item["expected_file"]),
            key=lambda item: item["top1_similarity"])["question"]},
        "chunks_200_30": {"total": len(docs_small), "expected_facts_in_top3": small_fact_hits,
                          "grounded_answers_with_fact": small_answer_hits},
        "rate_limits_recovered_during_rag": llm_client.RECOVERED_RATE_LIMITS,
    }
    return metrics


def main() -> None:
    """Write classifier, extraction, and RAG outputs with reproducible metrics."""
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = {"llm_demonstrations": run_llm_demonstrations(),
               "classifier": run_classifier(), "ticket_extraction": run_extractions(),
               "retrieval": run_retrieval()}
    (OUT / "part_d_metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")
    print(json.dumps(metrics, indent=2, default=float))


if __name__ == "__main__":
    main()
