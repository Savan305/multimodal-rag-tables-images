"""Evaluation: text-only RAG baseline vs the multimodal pipeline.

Runs the 20 questions in evaluation/questions.json against
  (a) a TEXT-ONLY baseline: plain page text cut into fixed-size chunks (tables flattened,
      no table items, no image items, no OCR), and
  (b) the real multimodal pipeline (the same code the API uses).

Everything in the report comes from actually running this script - nothing is hard-coded.
Run from the project root:

    python evaluation/run_evaluation.py                     # uses providers from .env (default: offline)
    python evaluation/run_evaluation.py --llm-provider ollama --embedding-provider ollama

Outputs (folder evaluation/results/):
    results_per_question.csv   one row per question and system
    results_summary.csv        accuracy / number match / source correctness per category
    results_performance.csv    parse time and cost per page
    report.md                  all of the above in readable form + how to read it
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import re
import shutil
import statistics
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pymupdf  # noqa: E402

from backend.config import Settings  # noqa: E402
from backend.database.vector_store import VectorStore  # noqa: E402
from backend.errors import ProviderError  # noqa: E402
from backend.models import AskResult, ContextItem, SourceInfo  # noqa: E402
from backend.rag.pipeline import RagPipeline  # noqa: E402
from backend.rag.retrieval import (  # noqa: E402
    OFFLINE_MIN_COVERAGE, coverage, missing_year,
)
from backend.services.llm_service import NOT_FOUND_TEXT  # noqa: E402

DEFAULT_PDF = ROOT / "sample_documents" / "acme_annual_report_sample.pdf"
DEFAULT_QUESTIONS = ROOT / "evaluation" / "questions.json"
DEFAULT_OUT = ROOT / "evaluation" / "results"

BASELINE_CHUNK_CHARS = 400  # typical naive "split every N characters" chunking
BASELINE_OVERLAP = 50


# ----------------------------------------------------------------------------
# System (a): the text-only baseline
# ----------------------------------------------------------------------------
class TextOnlyBaseline:
    """Plain-text RAG: page text -> fixed-size character chunks -> embed -> search.

    Tables become plain lines of text and can be cut in the middle (that is the point of the
    comparison). No images, no OCR, no table summaries.
    """

    def __init__(self, pipeline: RagPipeline, vectors: VectorStore) -> None:
        self.p = pipeline
        self.vectors = vectors
        self.key = "baseline_" + pipeline.embedder.collection_key
        self.doc_name = ""
        self.pages = 0
        self.chunks: dict[str, tuple[int, str]] = {}  # id -> (page, text)

    @staticmethod
    def _split(text: str) -> list[str]:
        step = BASELINE_CHUNK_CHARS - BASELINE_OVERLAP
        return [text[i : i + BASELINE_CHUNK_CHARS] for i in range(0, max(len(text), 1), step) if text[i : i + BASELINE_CHUNK_CHARS].strip()]

    def index(self, pdf_path: Path) -> dict[str, float]:
        self.doc_name = pdf_path.name
        t0 = time.perf_counter()
        ids, texts, metas = [], [], []
        with pymupdf.open(str(pdf_path)) as doc:
            self.pages = doc.page_count
            for number, page in enumerate(doc, start=1):
                for n, chunk in enumerate(self._split(page.get_text("text")), start=1):
                    cid = f"p{number}-x{n}"
                    self.chunks[cid] = (number, chunk)
                    ids.append(cid)
                    texts.append(chunk)
                    metas.append({"document_id": "baseline", "page_number": number, "item_id": cid})
        parse = time.perf_counter() - t0
        t0 = time.perf_counter()
        vectors = self.p.embedder.embed_documents(texts)
        self.vectors.add(self.key, ids, vectors, texts, metas)
        return {"parse": parse, "embed": time.perf_counter() - t0}

    def ask(self, question: str) -> AskResult:
        s = self.p.settings
        hits = self.vectors.query(self.key, self.p.embedder.embed_query(question), s.top_k)
        offline = self.p.embedder.name == "offline"
        kept = []
        for hit in hits:
            if hit.score < s.resolved_min_score:
                continue
            if offline and (coverage(question, hit.text) < OFFLINE_MIN_COVERAGE or missing_year(question, hit.text)):
                continue  # same relevance policy as the multimodal pipeline
            kept.append(hit)
        if not kept:
            return AskResult(NOT_FOUND_TEXT, False, [])
        contexts = [
            ContextItem(i, "baseline", self.doc_name, h.metadata["page_number"], h.metadata["item_id"], "text", h.text, h.score)
            for i, h in enumerate(kept[: s.max_context_items], start=1)
        ]
        if self.p.llm.generation_enabled:
            try:
                answer, _ = self.p.llm.answer(question, contexts)
            except ProviderError as exc:
                answer = f"(LLM error: {exc.message})"
            if answer == NOT_FOUND_TEXT:
                return AskResult(answer, False, [])
        else:
            answer = contexts[0].text  # offline: the best matching chunk, as-is
        sources = [SourceInfo(c.document_name, c.page_number, "text", c.item_id, c.text[:300]) for c in contexts]
        return AskResult(answer, True, sources)


# ----------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------
def normalise(text: str) -> str:
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text.lower())
    return text.replace("%", "").replace("$", "")


def value_in(value: str, answer: str) -> bool:
    """Exact match of a number as a whole number token (so '3' does not match '38' or '3.5')."""
    v, a = normalise(value), normalise(answer)
    if re.fullmatch(r"[\d.]+", v):
        return re.search(rf"(?<![\d.]){re.escape(v)}(?!\d|\.\d)", a) is not None
    return v in a


def family(content_type: Optional[str]) -> str:
    return "figure" if content_type in ("image", "chart") else (content_type or "")


@dataclass
class Row:
    system: str
    q: dict
    found: bool
    answer: str
    top: Optional[SourceInfo]
    seconds: float

    @property
    def positive(self) -> bool:
        return bool(self.q["expected_found"])

    @property
    def number_match(self) -> Optional[bool]:
        if not self.positive or not self.q["expected_values"]:
            return None
        return self.found and all(value_in(v, self.answer) for v in self.q["expected_values"])

    @property
    def correct(self) -> bool:
        return self.number_match is True if self.positive else not self.found

    @property
    def page_ok(self) -> Optional[bool]:
        if not self.positive:
            return None
        return bool(self.found and self.top and self.top.page_number == self.q["expected_page"])

    @property
    def page_type_ok(self) -> Optional[bool]:
        if not self.positive:
            return None
        return bool(self.page_ok and family(self.top.content_type) == family(self.q["expected_type"]))


def pct(values: list[Optional[bool]]) -> str:
    vals = [v for v in values if v is not None]
    return f"{100 * sum(1 for v in vals if v) / len(vals):.0f}% ({sum(1 for v in vals if v)}/{len(vals)})" if vals else "n/a"


def summarise(rows: list[Row], label: str) -> dict[str, str]:
    return {
        "group": label,
        "questions": str(len(rows)),
        "accuracy": pct([r.correct for r in rows]),
        "exact_number_match": pct([r.number_match for r in rows]),
        "source_page_correct": pct([r.page_ok for r in rows]),
        "source_page_and_type_correct": pct([r.page_type_ok for r in rows]),
        "not_found_correct": pct([(not r.found) if not r.positive else None for r in rows]),
    }


# ----------------------------------------------------------------------------
# Running
# ----------------------------------------------------------------------------
def make_pipeline(overrides: dict, workdir: Path) -> RagPipeline:
    settings = Settings(data_dir=str(workdir), chroma_persist_dir=str(workdir / "chroma"), **overrides)
    return RagPipeline.from_settings(settings)


def cost_columns(pipeline: RagPipeline, pages: int, llm_usage, emb_usage) -> dict[str, str]:
    llm_name, emb_name = pipeline.llm.provider.name, pipeline.embedder.name
    llm_calls = 0 if llm_name == "offline" else llm_usage[0]
    emb_calls = 0 if emb_name == "offline" else emb_usage[0]
    tokens = (0 if llm_name == "offline" else llm_usage[1]) + (0 if emb_name == "offline" else emb_usage[1])
    paid = "gemini" in (llm_name, emb_name)
    return {
        "llm_calls_per_page": f"{llm_calls / pages:.2f}",
        "embedding_calls_per_page": f"{emb_calls / pages:.2f}",
        "est_tokens_per_page": f"{tokens / pages:.0f}",
        "est_cost_usd_per_page": "n/a (free tier; paid price not configured)" if paid else "0.00",
    }


def usage_now(pipeline: RagPipeline) -> tuple[tuple[int, int], tuple[int, int]]:
    l, e = pipeline.llm.provider.usage, pipeline.embedder.usage
    return (l.calls, l.est_tokens), (e.calls, e.est_tokens)


def run(args: argparse.Namespace) -> int:
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    overrides: dict = {}
    if args.llm_provider:
        overrides["llm_provider"] = args.llm_provider
    if args.embedding_provider:
        overrides["embedding_provider"] = args.embedding_provider
    pdf = Path(args.pdf)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="mmrag_eval_"))
    print(f"Working in temporary folder {work} (your real data/ folder is not touched)")

    # ---- timing: repeat the indexing a few times, report the median -------
    mm_parse, mm_total, bl_parse, bl_total = [], [], [], []
    pages = 0
    mm_cost: dict[str, str] = {}
    bl_cost: dict[str, str] = {}
    pipeline = baseline = None
    for repeat in range(args.repeats):
        run_dir = work / f"run{repeat}"
        pipe = make_pipeline(overrides, run_dir / "mm")
        before = usage_now(pipe)
        t0 = time.perf_counter()
        result = pipe.ingest(pdf.read_bytes(), pdf.name)
        mm_total.append(time.perf_counter() - t0)
        mm_parse.append(pipe.last_timings.get("parse", 0.0))
        after = usage_now(pipe)
        pages = result.pages
        if repeat == 0:
            pipeline, warnings = pipe, result.warnings
            mm_cost = cost_columns(pipe, pages, (after[0][0] - before[0][0], after[0][1] - before[0][1]),
                                   (after[1][0] - before[1][0], after[1][1] - before[1][1]))
            doc_id = result.document_id

        bpipe = make_pipeline(overrides, run_dir / "bl")
        base = TextOnlyBaseline(bpipe, VectorStore(run_dir / "bl_chroma"))
        before = usage_now(bpipe)
        t0 = time.perf_counter()
        timing = base.index(pdf)
        bl_total.append(time.perf_counter() - t0)
        bl_parse.append(timing["parse"])
        after = usage_now(bpipe)
        if repeat == 0:
            baseline = base
            bl_cost = cost_columns(bpipe, pages, (0, 0), (after[1][0] - before[1][0], after[1][1] - before[1][1]))
    assert pipeline is not None and baseline is not None

    # ---- run the questions ----------------------------------------------------
    rows: list[Row] = []
    query_tokens = {"multimodal": 0, "text-only baseline": 0}
    for q in questions:
        for name, system in (("text-only baseline", baseline), ("multimodal", pipeline)):
            owner = system.p if isinstance(system, TextOnlyBaseline) else system
            before = usage_now(owner)
            t0 = time.perf_counter()
            res = system.ask(q["question"]) if isinstance(system, TextOnlyBaseline) else system.ask(q["question"], doc_id)
            seconds = time.perf_counter() - t0
            after = usage_now(owner)
            if owner.llm.provider.name != "offline":
                query_tokens[name] += after[0][1] - before[0][1]
            if owner.embedder.name != "offline":
                query_tokens[name] += after[1][1] - before[1][1]
            rows.append(Row(name, q, res.found, res.answer, res.sources[0] if res.sources else None, seconds))
        print(f"  {q['id']} done")

    # ---- write CSVs --------------------------------------------------------------
    with (out / "results_per_question.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["system", "id", "category", "needs_llm", "question", "expected_found", "found", "correct",
                    "number_match", "top_source_page", "top_source_type", "top_source_item", "page_ok",
                    "page_and_type_ok", "seconds", "answer"])
        for r in rows:
            w.writerow([r.system, r.q["id"], r.q["category"], r.q["needs_llm"], r.q["question"], r.q["expected_found"],
                        r.found, r.correct, r.number_match, r.top.page_number if r.top else "",
                        r.top.content_type if r.top else "", r.top.item_id if r.top else "", r.page_ok, r.page_type_ok,
                        f"{r.seconds:.3f}", re.sub(r"\s+", " ", r.answer)[:300]])

    summary: list[dict[str, str]] = []
    for system in ("text-only baseline", "multimodal"):
        mine = [r for r in rows if r.system == system]
        entries = [("ALL questions", mine), ("ALL except needs_llm questions", [r for r in mine if not r.q["needs_llm"]])]
        for cat in ("table", "chart", "text", "scanned", "not_found"):
            entries.append((f"category: {cat}", [r for r in mine if r.q["category"] == cat]))
        for label, subset in entries:
            summary.append({"system": system, **summarise(subset, label)})
    with (out / "results_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    med = statistics.median
    perf = []
    for system, parse_t, total_t, cost in (("text-only baseline", bl_parse, bl_total, bl_cost), ("multimodal", mm_parse, mm_total, mm_cost)):
        perf.append({
            "system": system, "pages": str(pages), "timing_repeats": str(args.repeats),
            "parse_seconds_per_document": f"{med(parse_t):.2f}", "parse_seconds_per_page": f"{med(parse_t) / pages:.3f}",
            "index_total_seconds_per_document": f"{med(total_t):.2f}", "index_total_seconds_per_page": f"{med(total_t) / pages:.3f}",
            **cost, "est_tokens_per_question": f"{query_tokens[system] / len(questions):.0f}",
        })
    with (out / "results_performance.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(perf[0].keys()))
        w.writeheader()
        w.writerows(perf)

    # ---- Markdown report ------------------------------------------------------
    def md_table(items: list[dict[str, str]]) -> str:
        keys = list(items[0].keys())
        lines = ["| " + " | ".join(keys) + " |", "| " + " | ".join("---" for _ in keys) + " |"]
        lines += ["| " + " | ".join(i[k] for k in keys) + " |" for i in items]
        return "\n".join(lines)

    p = pipeline
    mode = f"LLM={p.llm.provider.name}, embeddings={p.embedder.name}, vision={p.llm.has_vision}, OCR={'available' if p.ocr_available else 'NOT available'}"
    failures = [r for r in rows if r.system == "multimodal" and not r.correct]
    lines = [
        "# Evaluation report", "",
        f"*Generated by `evaluation/run_evaluation.py` on {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}. "
        f"Python {platform.python_version()} on {platform.system()}. Nothing in this file is typed by hand.*", "",
        f"**Run mode:** {mode}", f"**Document:** `{pdf.name}` ({pages} pages), {len(questions)} questions.", "",
        "## How to read this", "",
        "* **accuracy** = right behaviour: for answerable questions the answer text contains the ground-truth value; for not-in-document questions the system said *not found*.",
        "* **exact_number_match** = answerable questions only: every expected value appears as a whole token in the answer text (so `3` does not match `38`).",
        "* **source_page_correct / source_page_and_type_correct** = the FIRST returned source is on the right page (and is the right kind: table / figure / text).",
        "* **not_found_correct** = not-in-document questions answered with found=false.",
        "* `needs_llm` questions (comparisons such as 'which region is highest') cannot be answered by simply showing matching content. In offline mode they are expected to fail or pass by luck; judge them only with a real LLM.",
        "",
        "**What offline mode can and cannot show.** Offline mode has no language model: the answer text is the matching content itself "
        "(the best table rows for the multimodal pipeline, the best text chunk for the baseline). So `exact_number_match` in offline mode "
        "means *the number is inside the content that was retrieved*. It does NOT show that a model would read the right number. "
        "Offline results are valid for **retrieval, source correctness and the not-found gate**. Answer correctness, chart reading and "
        "reasoning need a real LLM (and a vision model for charts) - run this script again with `--llm-provider ollama` or `gemini`.", "",
        "## Accuracy and source correctness", "", md_table(summary), "",
        "## Parse time and cost per page", "",
        f"Timing is the median of {args.repeats} runs. 'parse' = reading the PDF only; 'index total' = parse + describing images/summarising tables + embedding. "
        "Cost: tokens are estimated as characters / 4; offline and local (Ollama) runs cost no money. "
        "The text-only baseline has no image or table descriptions to pay for.", "", md_table(perf), "",
        "## Multimodal answers that were not correct", "",
    ]
    if failures:
        lines += ["| id | question | found | note |", "| --- | --- | --- | --- |"]
        for r in failures:
            note = "needs an LLM" if r.q["needs_llm"] else ("should be not-found" if not r.positive else "expected value not in answer")
            lines.append(f"| {r.q['id']} | {r.q['question']} | {r.found} | {note} |")
    else:
        lines.append("None.")
    if warnings:
        lines += ["", "## Upload warnings", ""] + [f"* {w}" for w in warnings]
    lines += [
        "", "## Honest limitations", "",
        "* One small synthetic document with 20 questions: it is a demonstration and a regression check, not a benchmark. Differences of one question are noise.",
        "* The offline relevance rules (word coverage, 'year must appear in the item') and the score threshold were chosen while looking at these questions, so offline not-found results are optimistic.",
        "* The text-only baseline cuts each page's text into 400-character chunks. A different chunk size would change its numbers.",
        "* Offline, the baseline's answer is a whole chunk, so on table questions it only has to contain the number somewhere; the multimodal answer shows just the matching rows. "
        "This flatters the baseline on tables. A real LLM reading flattened table text (numbers on separate lines, columns lost) is the case the multimodal design targets, and it is NOT measured here.",
        "* The baseline's source type is always 'text' by construction, so its 'page and type' score on table/chart questions is 0% by definition; compare the 'page' column instead.",
        "* Gemini and Ollama paths share this code but were not run when this report was produced unless the run mode above says so.",
        "",
    ]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    shutil.rmtree(work, ignore_errors=True)
    print(f"\nResults written to {out}")
    for entry in summary:
        if entry["group"] == "ALL questions":
            print(f"  {entry['system']:<20} accuracy {entry['accuracy']}  source page+type {entry['source_page_and_type_correct']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdf", default=str(DEFAULT_PDF))
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--llm-provider", choices=["offline", "ollama", "gemini"])
    parser.add_argument("--embedding-provider", choices=["offline", "ollama", "gemini"])
    parser.add_argument("--repeats", type=int, default=3, help="how many times to time the indexing (median is reported)")
    args = parser.parse_args()
    if not Path(args.pdf).is_file():
        print(f"Sample PDF not found: {args.pdf}\nCreate it with: python evaluation/generate_sample_pdf.py")
        return 1
    try:
        return run(args)
    except ProviderError as exc:
        print(f"\nA model provider failed: {exc.message}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
