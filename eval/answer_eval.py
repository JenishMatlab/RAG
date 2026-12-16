"""
Run from the project root (next to retrival.py / llm.py):

    python eval/answer_eval.py --self-test      # 2 judge calls: is the judge model trustworthy?
    python eval/answer_eval.py --limit 3        # smoke test on 3 questions
    python eval/answer_eval.py                  # all questions
    python eval/answer_eval.py --skip-rag       # reuse saved answers; only missing ones are generated

Parallelism and rate limits
---------------------------
Groq limits are per model, so the generator and the judge each get their own limiter
(sliding 60 s window for tokens and requests, kept at 80% of the limit). Workers wait for
budget instead of hitting 429. The judge's token limit is read from Groq's response
headers after the first call. Retries use a fixed 5-second delay, with 5 maximum attempts.
Judge results are cached in eval/results/judge_cache.json, so re-running (for example with
different thresholds) costs no judge tokens.

Metrics
-------
Answer (LLM judge, reference-based):
  similarity          0-1 semantic similarity to the reference answer
  verdict / accuracy  correct | partially_correct | incorrect
  answer_recall       share of the reference key points the answer states
  answer_precision    share of the answer's claims supported by the reference answer / gold evidence
  faithfulness        share of the answer's claims supported by the retrieved chunks

Retrieval (deterministic, no LLM; compares retrieved chunks with the gold passages):
  retrieval_hit       1 if at least one retrieved chunk is relevant
  retrieval_precision relevant retrieved chunks / retrieved chunks
  retrieval_recall    gold passages covered by the retrieved chunks / gold passages
  mrr(Mean Reciprocal Rank)              1 / rank of the first relevant chunk
"""

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")


DEFAULT_DATASET = os.getenv("DEFAULT_DATASET") or str(
    PROJECT_ROOT / "eval" / "rag_eval_dataset.json"
)
DEFAULT_OUTDIR = os.getenv("DEFAULT_OUTDIR") or str(PROJECT_ROOT / "eval" / "results")

VERDICT_SCORE = {"correct": 1.0, "partially_correct": 0.5, "incorrect": 0.0}

CHARS_PER_TOKEN = float(os.getenv("CHARS_PER_TOKEN") or "3.5")  # conservative estimate for English legal text
GEN_OUT_EST = int(os.getenv("GEN_OUT_EST") or "600")
JUDGE_OUT_EST = int(os.getenv("JUDGE_OUT_EST") or "600")
GEN_CALL_EST = int(os.getenv("GEN_CALL_EST") or "2200")
JUDGE_CALL_EST = int(os.getenv("JUDGE_CALL_EST") or "2800")
PROMPT_VERSION = os.getenv("PROMPT_VERSION")        # bump when the judge prompt changes (invalidates the cache)

_print_lock = threading.Lock()


def log(msg):
    with _print_lock:
        print(msg, flush=True)


# --------------------------------------------------------------------------------------
# Rate limiter (one per model)
# --------------------------------------------------------------------------------------
class DailyBudgetExceeded(Exception):
    pass


class RateLimiter:
    """
    Thread-safe sliding-window limiter for tokens-per-minute and requests-per-minute.
    acquire(tokens) blocks until the call fits in the window; settle() replaces the
    estimate with the real usage; pause() blocks everyone (used after a 429).
    """

    def __init__(self, name, tpm, rpm, tpd=None, safety=0.8, window=60.0):
        self.name, self.tpm, self.rpm, self.tpd = name, tpm, rpm, tpd
        self.safety, self.window = safety, window
        self._lock = threading.Lock()
        self._events = deque()            # [timestamp, tokens]
        self._blocked_until = 0.0
        self.daily_used = 0
        self.calls = 0

    def set_limits(self, tpm=None, rpm=None):
        with self._lock:
            if tpm:
                self.tpm = int(tpm)
            if rpm:
                self.rpm = int(rpm)

    def acquire(self, tokens):
        tokens = int(tokens)
        while True:
            wait = 0.0
            with self._lock:
                now = time.monotonic()
                if self.tpd and self.daily_used + tokens > self.tpd * 0.95:
                    raise DailyBudgetExceeded(
                        f"{self.name}: daily token budget reached "
                        f"({self.daily_used} used of {self.tpd})")
                while self._events and now - self._events[0][0] >= self.window:
                    self._events.popleft()

                if now < self._blocked_until:
                    wait = self._blocked_until - now
                else:
                    token_budget = int(self.tpm * self.safety)
                    request_budget = max(1, int(self.rpm * self.safety))
                    used = sum(e[1] for e in self._events)
                    fits_tokens = (used + tokens <= token_budget) or not self._events
                    fits_requests = len(self._events) < request_budget
                    if fits_tokens and fits_requests:
                        event = [now, tokens]
                        self._events.append(event)
                        self.daily_used += tokens
                        self.calls += 1
                        return event
                    if not fits_tokens:
                        need, freed = used + tokens - token_budget, 0
                        for ts, t in self._events:
                            freed += t
                            if freed >= need:
                                wait = max(wait, ts + self.window - now)
                                break
                    if not fits_requests:
                        idx = len(self._events) - request_budget
                        wait = max(wait, self._events[idx][0] + self.window - now)
            time.sleep(min(max(wait, 0.05) + 0.05, 30))

    def settle(self, event, actual_tokens):
        with self._lock:
            self.daily_used += int(actual_tokens) - event[1]
            event[1] = int(actual_tokens)

    def pause(self, seconds):
        with self._lock:
            self._blocked_until = max(self._blocked_until, time.monotonic() + seconds)


def est_tokens(*texts):
    return sum(len(t) for t in texts) / CHARS_PER_TOKEN


def format_context_chunk(chunk):
    source_value = chunk.get("source")
    source = Path(str(source_value)).name if source_value else "unknown source"
    page_start = chunk.get("page_start", chunk.get("page"))
    page_end = chunk.get("page_end")
    if page_start is None:
        page = "unknown"
    elif page_end is not None and page_end != page_start:
        page = f"{page_start}-{page_end}"
    else:
        page = str(page_start)
    content = chunk.get("content", chunk.get("text", ""))
    return f"Source: {source}\nPage: {page}\nContent:\n{content}"


def _handle_failure(exc, attempt, limiter, label):
    """Decide whether to retry after a failed API call. Returns after waiting, or raises."""
    status = getattr(exc, "status_code", None)
    msg = str(exc).lower()
    if "tokens per day" in msg or "requests per day" in msg:
        raise DailyBudgetExceeded(f"{label}: Groq daily limit reached: {str(exc)[:200]}")
    retryable = (status == 429 or (status or 0) >= 500
                 or "connection" in type(exc).__name__.lower()
                 or "timeout" in type(exc).__name__.lower())
    if not retryable or attempt >= 4:
        raise RuntimeError(f"{label} call failed: {type(exc).__name__}: {str(exc)[:300]}")
    wait = 5.0
    log(f"   {label}: {type(exc).__name__} (status {status}), waiting {wait:.1f}s then retrying")
    if status == 429:
        limiter.pause(wait)          # every worker of this model waits
    else:
        time.sleep(wait)


# --------------------------------------------------------------------------------------
# 1. RAG: retrieval (sequential, local) and generation (parallel, rate limited)
# --------------------------------------------------------------------------------------
def retrieve_all(questions, top_k, use_reranker=True):
    """Run the real retriever once per question and return {id: record}."""
    from app.services.auth_services import get_user
    from embed import EmbeddingStore   # imported lazily so a fully cached run needs no DB/model
    from retrival import Retriever

    owner_username = os.getenv("RAG_OWNER_USERNAME")
    owner = get_user(owner_username) if owner_username else None
    if owner is None:
        raise RuntimeError("Set RAG_OWNER_USERNAME to an existing account for retrieval evaluation")

    store = EmbeddingStore()           # load the embedding model once
    retriever = Retriever(store.model, use_reranker=use_reranker)
    retrieval_mode = "cross_encoder" if use_reranker else "hybrid_rrf"

    records = {}
    for n, q in enumerate(questions, 1):
        log(f"[RETRIEVE {n}/{len(questions)}] {q['id']}: {q['question'][:70]}")
        rec = {"id": q["id"], "question": q["question"],
             "retrieved_chunks": [], "sources": [], "answer": "", "error": None,
             "retrieval_mode": retrieval_mode}
        try:
            results = retriever.search(
                q["question"], user_id=owner.id, top_k=top_k
            )
            rec["retrieved_chunks"] = results
            rec["sources"] = sorted({r["source"] for r in results})
        except Exception as exc:
            rec["error"] = f"retrieval failed: {type(exc).__name__}: {exc}"
            log(f"   ! {rec['error']}")
        records[q["id"]] = rec
    return records


def generate_answer(rec, gen, limiter):
    """Call your llm.generator for one question, rate limited, with retries."""
    context = [format_context_chunk(c) for c in rec["retrieved_chunks"]]
    estimate = est_tokens(gen["system_prompt"], rec["question"], *context) + GEN_OUT_EST
    for attempt in range(5):
        limiter.acquire(estimate)
        try:
            return gen["fn"](context, rec["question"])
        except DailyBudgetExceeded:
            raise
        except Exception as exc:
            _handle_failure(exc, attempt, limiter, "generator")
    return None


# --------------------------------------------------------------------------------------
# 2. Retrieval metrics (deterministic)
# --------------------------------------------------------------------------------------
def _norm_name(path):
    return re.sub(r"[^a-z0-9]", "", os.path.basename(str(path)).lower())


def _same_source(a, b):
    a, b = _norm_name(a), _norm_name(b)
    return bool(a) and bool(b) and (a == b or a in b or b in a)


def _bigrams(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < 2:
        return set(words)
    return {(words[i], words[i + 1]) for i in range(len(words) - 1)}


def retrieval_metrics(gold_passages, retrieved, rel_threshold=0.5, cover_threshold=0.5):
    """
    A retrieved chunk is RELEVANT if it comes from the right file and shares at least
    `rel_threshold` of the word-pairs of a gold passage (overlap coefficient, so it works
    whether the passage sits inside a long chunk or the chunk sits inside a long passage).
    A gold passage is COVERED if at least `cover_threshold` of its word-pairs appear in the
    union of the retrieved chunks from that file (so a passage split across chunks counts).
    """
    gold = [{"source": g["source"], "bigrams": _bigrams(g["text"])} for g in gold_passages]
    chunk_info = []
    for c in retrieved:
        chunk_info.append({"source": c.get("source", ""), "bigrams": _bigrams(c.get("content", ""))})

    relevant_flags = []
    for c in chunk_info:
        is_rel = False
        for g in gold:
            if not _same_source(g["source"], c["source"]) or not g["bigrams"] or not c["bigrams"]:
                continue
            overlap = len(g["bigrams"] & c["bigrams"]) / min(len(g["bigrams"]), len(c["bigrams"]))
            if overlap >= rel_threshold:
                is_rel = True
                break
        relevant_flags.append(is_rel)

    covered = 0
    for g in gold:
        union = set()
        for c in chunk_info:
            if _same_source(g["source"], c["source"]):
                union |= c["bigrams"]
        if g["bigrams"] and len(g["bigrams"] & union) / len(g["bigrams"]) >= cover_threshold:
            covered += 1

    k = len(retrieved)
    first = next((i for i, f in enumerate(relevant_flags, 1) if f), None)
    return {
        "retrieval_hit": 1.0 if any(relevant_flags) else 0.0,
        "retrieval_precision": (sum(relevant_flags) / k) if k else 0.0,
        "retrieval_recall": (covered / len(gold)) if gold else None,
        "mrr": (1.0 / first) if first else 0.0,
        "source_hit": 1.0 if any(_same_source(g["source"], c["source"])
                                 for g in gold for c in chunk_info) else 0.0,
        "relevant_chunk_ranks": [i for i, f in enumerate(relevant_flags, 1) if f],
    }


# --------------------------------------------------------------------------------------
# 3. LLM judge (Groq)
# --------------------------------------------------------------------------------------
JUDGE_SYSTEM = """You are a strict, impartial evaluator of a question-answering system that answers questions about legal property documents (leases, deeds, licences).
You compare a CANDIDATE answer with a REFERENCE answer and score it. Use ONLY the material provided, never outside knowledge. Ignore style and length; judge facts. Numbers, dates, amounts, durations and party names must match exactly to count as correct.
Source and page labels identify each chunk's provenance. When judging context support, only treat a fact as supported by a chunk from the document relevant to the question; matching wording in a different document is not sufficient.

Return ONLY a JSON object with exactly these fields, nothing else:
{
  "similarity": <number 0.0-1.0>,
  "verdict": "correct" | "partially_correct" | "incorrect",
  "key_points_covered": [<true|false for EACH key point, same order and same count as KEY POINTS>],
  "claims": [{"claim": "<short atomic factual claim made by the candidate>", "supported_by_reference": <true|false>, "supported_by_context": <true|false>}]
}

Rules:
- similarity: how close the candidate is in meaning to the reference. 1.0 = same meaning, all key facts. 0.75 = mostly the same, minor omission or harmless extra detail. 0.5 = about half the key facts, or right but with a notable error. 0.25 = mostly different or only loosely related. 0.0 = unrelated, contradicts the reference, or says it cannot answer.
- verdict: "correct" = all main facts right and nothing contradicts the reference. "partially_correct" = some main facts right but others missing or wrong. "incorrect" = main facts wrong, contradictory, or no real answer.
- key_points_covered: true only if the candidate actually states that key point.
- claims: the candidate's most important atomic factual claims, at most 8, each under 20 words. supported_by_reference = true if the claim is stated in or clearly implied by the REFERENCE ANSWER or REFERENCE EVIDENCE; false if it contradicts them or is not found there. supported_by_context = true if the claim is stated in or clearly implied by the RETRIEVED CONTEXT; false otherwise. If the candidate makes no factual claims (for example it refuses), return an empty list."""


def judge_prompt(q, rag):
    key_points = "\n".join(f"{i}. {kp}" for i, kp in enumerate(q["key_points"], 1))
    evidence = "\n---\n".join(format_context_chunk(g) for g in q["ground_truth_chunks"])
    context = "\n---\n".join(format_context_chunk(c) for c in rag["retrieved_chunks"]) or "(nothing retrieved)"
    return (
        f"QUESTION:\n{q['question']}\n\n"
        f"REFERENCE ANSWER:\n{q['reference_answer']}\n\n"
        f"KEY POINTS ({len(q['key_points'])}):\n{key_points}\n\n"
        f"REFERENCE EVIDENCE (verbatim from the source document):\n{evidence}\n\n"
        f"RETRIEVED CONTEXT (what the RAG system was given):\n{context}\n\n"
        f"CANDIDATE ANSWER:\n{rag['answer'] or '(empty)'}\n"
    )


def judge_settings():
    """Judge model and reasoning effort. The model name comes ONLY from .env (GROQ_JUDGE_MODEL)."""
    model = (os.environ.get("GROQ_JUDGE_MODEL") or "").strip()
    if not model:
        sys.exit("GROQ_JUDGE_MODEL is not set. Add it to .env, e.g. GROQ_JUDGE_MODEL=qwen/qwen3.8-27b")
    effort = (os.environ.get("JUDGE_REASONING_EFFORT") or "").strip().lower()
    if not effort:
        name = model.lower()
        effort = "none" if "qwen" in name else "low" if "gpt-oss" in name else "omit"
    return model, (None if effort == "omit" else effort)


def get_judge_client():
    from groq import Groq
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        sys.exit("GROQ_API_KEY is not set (put it in .env).")
    return Groq(api_key=key, max_retries=0)   # retries are handled here, with the limiter


def _groq_chat(client, model, effort, system, user, dropped_params):
    """One raw chat call. Returns (text, total_tokens, response_headers)."""
    params = {"temperature": 0, "max_completion_tokens": 1500}
    if "response_format" not in dropped_params:
        params["response_format"] = {"type": "json_object"}
    if effort and "reasoning_effort" not in dropped_params:
        params["reasoning_effort"] = effort

    for _ in range(3):
        try:
            raw = client.chat.completions.with_raw_response.create(
                model=model,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
                **params,
            )
            resp = raw.parse()
            tokens = getattr(getattr(resp, "usage", None), "total_tokens", None)
            return resp.choices[0].message.content, tokens, dict(raw.headers)
        except Exception as exc:
            msg = str(exc).lower()
            if getattr(exc, "status_code", None) == 400:
                # the model does not accept one of the optional parameters: drop it, retry
                for name in ("reasoning_effort", "response_format"):
                    if name in params and (name in msg or (name == "response_format" and "json" in msg)):
                        params.pop(name)
                        dropped_params.add(name)
                        log(f"   judge model rejected '{name}', retrying without it")
                        break
                else:
                    raise
                continue
            raise
    raise RuntimeError("judge call failed after dropping unsupported parameters")


def call_judge(ctx, system, user):
    """Rate-limited judge call with retries. Returns raw text."""
    limiter = ctx["judge_limiter"]
    estimate = est_tokens(system, user) + int(JUDGE_OUT_EST)
    for attempt in range(5):
        event = limiter.acquire(estimate)
        try:
            text, tokens, headers = _groq_chat(ctx["judge_client"], ctx["judge_model"], ctx["judge_effort"],
                                               system, user, ctx["dropped_params"])
        except DailyBudgetExceeded:
            raise
        except Exception as exc:
            _handle_failure(exc, attempt, limiter, "judge")
            continue
        limiter.settle(event, tokens or estimate)
        try:                                   # learn the real tokens-per-minute limit
            real_tpm = int(headers.get("x-ratelimit-limit-tokens", 0))
            if real_tpm and real_tpm != limiter.tpm:
                limiter.set_limits(tpm=real_tpm)
        except (TypeError, ValueError):
            pass
        return text
    raise RuntimeError("judge call failed after retries")


def parse_json(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*}", text, re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def judge_one(ctx, q, rag):
    """Judge one answer. Uses the disk cache; returns (judgement_dict, from_cache)."""
    user = judge_prompt(q, rag)
    key = hashlib.sha256(
        f"{ctx['judge_model']}|{PROMPT_VERSION}|{JUDGE_SYSTEM}|{user}".encode()).hexdigest()

    cache = ctx["cache"]
    with ctx["cache_lock"]:
        if key in cache and not ctx["no_cache"]:
            return cache[key], True

    last = None
    for _ in range(3):                         # re-ask if the JSON is malformed
        raw = call_judge(ctx, JUDGE_SYSTEM, user)
        try:
            judgement = parse_json(raw)
            break
        except Exception as exc:
            last = exc
    else:
        raise RuntimeError(f"Judge returned invalid JSON: {last}")

    with ctx["cache_lock"]:
        cache[key] = judgement
        tmp = ctx["cache_path"].with_suffix(".tmp")
        tmp.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        tmp.replace(ctx["cache_path"])
    return judgement, False


def answer_scores(judgement, n_key_points):
    """Turn the judge's raw JSON into numeric scores."""
    similarity = max(0.0, min(1.0, float(judgement.get("similarity", 0.0))))
    verdict = str(judgement.get("verdict", "incorrect")).strip().lower()
    if verdict not in VERDICT_SCORE:
        verdict = "incorrect"

    covered = [bool(x) for x in judgement.get("key_points_covered", [])]
    covered = (covered + [False] * n_key_points)[:n_key_points]   # pad / trim
    claims = [c for c in judgement.get("claims", []) if isinstance(c, dict)]

    if claims:
        precision = sum(bool(c.get("supported_by_reference")) for c in claims) / len(claims)
        faithfulness = sum(bool(c.get("supported_by_context")) for c in claims) / len(claims)
    else:
        precision = faithfulness = None     # nothing was claimed (e.g. a refusal)

    return {
        "similarity": round(similarity, 3),
        "verdict": verdict,
        "accuracy": VERDICT_SCORE[verdict],
        "answer_recall": round(sum(covered) / n_key_points, 3) if n_key_points else None,
        "answer_precision": None if precision is None else round(precision, 3),
        "faithfulness": None if faithfulness is None else round(faithfulness, 3),
        "key_points_covered": covered,
        "claims": claims,
        "judge_reasoning": judgement.get("reasoning", ""),
    }


# --------------------------------------------------------------------------------------
# 4. Aggregate + report
# --------------------------------------------------------------------------------------
METRICS = ["similarity", "accuracy", "answer_precision", "answer_recall", "faithfulness",
           "retrieval_hit", "retrieval_precision", "retrieval_recall", "mrr"]


def mean(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 3) if values else None


def summarize(rows):
    def block(subset):
        out = {m: mean([r.get(m) for r in subset]) for m in METRICS}
        out["questions"] = len(subset)
        out["fully_correct"] = sum(r["verdict"] == "correct" for r in subset)
        out["partially_correct"] = sum(r["verdict"] == "partially_correct" for r in subset)
        out["incorrect"] = sum(r["verdict"] == "incorrect" for r in subset)
        out["judge_errors"] = sum(r["verdict"] == "judge_error" for r in subset)
        return out

    by_source, by_difficulty = defaultdict(list), defaultdict(list)
    for r in rows:
        by_source[r["source"]].append(r)
        by_difficulty[r["difficulty"]].append(r)
    return {
        "overall": block(rows),
        "by_source": {k: block(v) for k, v in by_source.items()},
        "by_difficulty": {k: block(v) for k, v in by_difficulty.items()},
    }


def fmt(v):
    return "  -  " if v is None else f"{v:.2f}"


def print_report(rows, summary):
    print("\n" + "=" * 118)
    print(f"{'id':<5}{'verdict':<18}{'sim':>6}{'prec':>6}{'rec':>6}{'faith':>7}"
          f"{'| hit':>7}{'r-prec':>8}{'r-rec':>7}{'mrr':>6}  difficulty")
    print("-" * 118)
    for r in rows:
        print(f"{r['id']:<5}{r['verdict']:<18}{fmt(r['similarity']):>6}{fmt(r['answer_precision']):>6}"
              f"{fmt(r['answer_recall']):>6}{fmt(r['faithfulness']):>7}"
              f"{'|':>3}{fmt(r['retrieval_hit']):>4}{fmt(r['retrieval_precision']):>8}"
              f"{fmt(r['retrieval_recall']):>7}{fmt(r['mrr']):>6}  {r['difficulty']}")
    o = summary["overall"]
    print("=" * 118)
    print(f"OVERALL over {o['questions']} questions")
    print(f"  Answer    similarity {fmt(o['similarity'])} | accuracy {fmt(o['accuracy'])} "
          f"(correct {o['fully_correct']}, partial {o['partially_correct']}, wrong {o['incorrect']}"
          f"{', NOT JUDGED ' + str(o['judge_errors']) if o['judge_errors'] else ''}) | "
          f"precision {fmt(o['answer_precision'])} | recall {fmt(o['answer_recall'])} | "
          f"faithfulness {fmt(o['faithfulness'])}")
    print(f"  Retrieval hit {fmt(o['retrieval_hit'])} | precision {fmt(o['retrieval_precision'])} | "
          f"recall {fmt(o['retrieval_recall'])} | MRR {fmt(o['mrr'])}")
    for name, s in summary["by_source"].items():
        print(f"  [{name[:48]}] sim {fmt(s['similarity'])}  acc {fmt(s['accuracy'])}  "
              f"hit {fmt(s['retrieval_hit'])}  (n={s['questions']})")


# --------------------------------------------------------------------------------------
# Self-test: is the judge model trustworthy?
# --------------------------------------------------------------------------------------
def run_self_test(ctx, dataset):
    qs = dataset["questions"]
    if len(qs) < 2:
        sys.exit("Self-test needs at least 2 questions in the dataset.")
    a, b = qs[0], qs[1]
    context = [
        {
            "source": g.get("source"),
            "page": g.get("page"),
            "content": g["text"],
        }
        for g in a["ground_truth_chunks"]
    ]
    cases = [
        ("reference answer judged against itself", a["reference_answer"], True),
        ("answer to a DIFFERENT question", b["reference_answer"], False),
    ]
    ok_all = True
    log(f"Judge model: {ctx['judge_model']} (reasoning_effort={ctx['judge_effort']})")
    for label, candidate, should_pass in cases:
        rag = {"answer": candidate, "retrieved_chunks": context}
        judgement, _ = judge_one(ctx, a, rag)
        s = answer_scores(judgement, len(a["key_points"]))
        passed = (s["verdict"] == "correct" and s["similarity"] >= 0.8) if should_pass \
            else (s["verdict"] == "incorrect" and s["similarity"] <= 0.3)
        ok_all &= passed
        log(f"  [{'PASS' if passed else 'FAIL'}] {label}: similarity {s['similarity']}, "
            f"verdict {s['verdict']}, recall {fmt(s['answer_recall'])}")
    log("Judge looks trustworthy." if ok_all else
        "Judge scored unexpectedly. Try another GROQ_JUDGE_MODEL or JUDGE_REASONING_EFFORT before a full run.")
    sys.exit(0 if ok_all else 1)


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def load_json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def main():
    ap = argparse.ArgumentParser(description="Evaluate the RAG with an LLM judge (Groq), in parallel.")
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--outdir", default=str(DEFAULT_OUTDIR))
    ap.add_argument("--top-k", type=int, default=5, help="chunks retrieved per question")
    ap.add_argument("--no-rerank", action="store_true",
                    help="disable cross-encoder reranking and use the hybrid RRF order")
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions")
    ap.add_argument("--skip-rag", action="store_true",
                    help="reuse saved outputs in outdir/rag_outputs.json; generate only missing/failed ones")
    ap.add_argument("--workers", type=int, default=4, help="parallel workers (generate + judge per question)")
    ap.add_argument("--gen-tpm", type=int, default=8000, help="tokens/min limit of the generator model")
    ap.add_argument("--gen-rpm", type=int, default=30, help="requests/min limit of the generator model")
    ap.add_argument("--gen-tpd", type=int, default=200000, help="tokens/day limit of the generator model")
    ap.add_argument("--judge-tpm", type=int, default=8000,
                    help="tokens/min limit of the judge model (updated from response headers)")
    ap.add_argument("--judge-rpm", type=int, default=30, help="requests/min limit of the judge model")
    ap.add_argument("--judge-tpd", type=int, default=200000, help="tokens/day limit of the judge model")
    ap.add_argument("--no-cache", action="store_true", help="ignore cached judge results")
    ap.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    ap.add_argument("--self-test", action="store_true", help="check the judge model on 2 known cases and exit")
    ap.add_argument("--rel-threshold", type=float, default=0.5)
    ap.add_argument("--cover-threshold", type=float, default=0.5)
    args = ap.parse_args()

    judge_model, judge_effort = judge_settings()
    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    questions = dataset["questions"][: args.limit] if args.limit else dataset["questions"]
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rag_path, cache_path = outdir / "rag_outputs.json", outdir / "judge_cache.json"

    ctx = {
        "judge_model": judge_model, "judge_effort": judge_effort,
        "judge_client": get_judge_client(),
        "judge_limiter": RateLimiter("judge", args.judge_tpm, args.judge_rpm, args.judge_tpd),
        "dropped_params": set(),
        "cache": load_json(cache_path, {}), "cache_lock": threading.Lock(),
        "cache_path": cache_path, "no_cache": args.no_cache,
    }
    if args.self_test:
        run_self_test(ctx, dataset)

    # ---- saved answers (resume) and retrieval for the rest --------------------------------
    saved = {r["id"]: r for r in load_json(rag_path, [])} if args.skip_rag else {}
    retrieval_mode = "hybrid_rrf" if args.no_rerank else "cross_encoder"
    records = {}
    for q in questions:
        rec = saved.get(q["id"])
        saved_mode = rec.get("retrieval_mode", "hybrid_rrf") if rec else None
        if rec and saved_mode == retrieval_mode and rec.get("answer") and not rec.get("error"):
            records[q["id"]] = rec
    to_generate = [q for q in questions if q["id"] not in records]
    if to_generate:
        records.update(retrieve_all(to_generate, args.top_k, use_reranker=not args.no_rerank))

    # ---- generator (your llm.py) ---------------------------------------------------------
    gen = None
    if any(not records[q["id"]]["answer"] and not records[q["id"]]["error"] for q in questions):
        from llm import generator, SYSTEM_PROMPT
        gen = {"fn": generator, "system_prompt": SYSTEM_PROMPT}
    gen_limiter = RateLimiter("generator", args.gen_tpm, args.gen_rpm, args.gen_tpd)

    # ---- budget estimate -----------------------------------------------------------------
    n_gen = sum(1 for q in questions if not records[q["id"]]["answer"] and not records[q["id"]]["error"])
    n_judge = 0
    for q in questions:
        rec = records[q["id"]]
        if rec["error"]:
            continue
        if not rec["answer"]:
            n_judge += 1
            continue
        key = hashlib.sha256(f"{judge_model}|{PROMPT_VERSION}|{JUDGE_SYSTEM}|{judge_prompt(q, rec)}".encode()).hexdigest()
        n_judge += 0 if (key in ctx["cache"] and not args.no_cache) else 1
    gen_tok, judge_tok = n_gen * GEN_CALL_EST, n_judge * JUDGE_CALL_EST
    minutes = max(gen_tok / (args.gen_tpm * gen_limiter.safety),
                  judge_tok / (args.judge_tpm * ctx["judge_limiter"].safety))
    log("\nPlan")
    log(f"  generator : {os.environ.get('GROQ_MODEL_NAME', '(llm.py)')}   calls {n_gen:>3}   ~{gen_tok:,} tokens"
        f"   ({gen_tok / args.gen_tpd} of {args.gen_tpd:,}/day)")
    log(f"  judge     : {judge_model}   calls {n_judge:>3}   ~{judge_tok:,} tokens"
        f"   ({judge_tok / args.judge_tpd} of {args.judge_tpd:,}/day)")
    log(f"  workers {args.workers}, at least ~{minutes:.1f} min at the token limits "
        f"(the real judge limit is read from Groq's headers after the first call)")
    if (n_gen or n_judge) and not args.yes and sys.stdin.isatty():
        if input("Continue? [y/N] ").strip().lower() not in ("y", "yes"):
            sys.exit("Cancelled.")

    # ---- worker pool: generate -> judge, per question -------------------------------------
    order = {q["id"]: i for i, q in enumerate(questions)}
    rag_lock = threading.Lock()
    done = {"n": 0, "cache_hits": 0}

    def persist_rag():
        with rag_lock:
            finished = [records[q["id"]] for q in questions
                        if records[q["id"]]["answer"] or records[q["id"]]["error"]]
            tmp = rag_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(finished, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(rag_path)

    def work(q):
        t0 = time.monotonic()
        rec = records[q["id"]]
        try:
            if not rec["answer"] and not rec["error"]:
                rec["answer"] = generate_answer(rec, gen, gen_limiter) or ""
                persist_rag()
        except DailyBudgetExceeded as exc:
            rec["error"] = f"generation skipped: {exc}"
        except Exception as exc:
            rec["error"] = f"generation failed: {exc}"
            persist_rag()
        t_gen = time.monotonic() - t0

        retr = retrieval_metrics(q["ground_truth_chunks"], rec["retrieved_chunks"],
                                 args.rel_threshold, args.cover_threshold)
        from_cache = False
        if rec.get("error") or not rec.get("answer"):
            scores = {"similarity": 0.0, "verdict": "incorrect", "accuracy": 0.0,
                      "answer_recall": 0.0, "answer_precision": None, "faithfulness": None,
                      "key_points_covered": [False] * len(q["key_points"]), "claims": [],
                      "judge_reasoning": f"RAG produced no answer. {rec.get('error') or ''}".strip()}
        else:
            try:
                judgement, from_cache = judge_one(ctx, q, rec)
                scores = answer_scores(judgement, len(q["key_points"]))
            except Exception as exc:
                log(f"   ! judge failed for {q['id']}: {exc}")
                scores = {"similarity": None, "verdict": "judge_error", "accuracy": None,
                          "answer_recall": None, "answer_precision": None, "faithfulness": None,
                          "key_points_covered": [], "claims": [],
                          "judge_reasoning": f"JUDGE ERROR: {exc}"}
        with _print_lock:
            done["n"] += 1
            done["cache_hits"] += from_cache
            n = done["n"]
        log(f"[{n}/{len(questions)}] {q['id']} {scores['verdict']} sim {fmt(scores['similarity'])}"
            f"  (generate {t_gen:.1f}s, total {time.monotonic() - t0:.1f}s{', judge cached' if from_cache else ''})")

        row = {"id": q["id"], "source": q["source"], "difficulty": q.get("difficulty", ""),
               **{k: scores[k] for k in ("similarity", "verdict", "accuracy", "answer_precision",
                                         "answer_recall", "faithfulness")},
               **{k: (None if retr[k] is None else round(retr[k], 3))
                  for k in ("retrieval_hit", "retrieval_precision", "retrieval_recall", "mrr")}}
        detail = {
            **row,
            "question": q["question"],
            "reference_answer": q["reference_answer"],
            "rag_answer": rec.get("answer", ""),
            "rag_sources": rec.get("sources", []),
            "expected_source": q["source"],
            "source_hit": retr["source_hit"],
            "relevant_chunk_ranks": retr["relevant_chunk_ranks"],
            "key_points": q["key_points"],
            "key_points_covered": scores["key_points_covered"],
            "claims": scores["claims"],
            "judge_reasoning": scores["judge_reasoning"],
            "retrieved_chunks": rec.get("retrieved_chunks", []),
            "error": rec.get("error"),
        }
        return row, detail

    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        results = list(pool.map(work, questions))
    persist_rag()
    results.sort(key=lambda rd: order[rd[0]["id"]])
    rows = [r for r, _ in results]
    details = [d for _, d in results]
    elapsed = time.monotonic() - start

    summary = summarize(rows)
    usage = {
        "wall_time_seconds": round(elapsed, 1),
        "generator_calls": gen_limiter.calls, "generator_tokens_estimated": gen_limiter.daily_used,
        "judge_calls": ctx["judge_limiter"].calls, "judge_tokens": ctx["judge_limiter"].daily_used,
        "judge_cache_hits": done["cache_hits"],
    }
    result = {"judge_model": judge_model, "judge_reasoning_effort": judge_effort,
              "generator_model": os.environ.get("GROQ_MODEL_NAME"), "top_k": args.top_k,
              "retrieval_mode": retrieval_mode,
              "thresholds": {"relevant": args.rel_threshold, "covered": args.cover_threshold},
              "usage": usage, "summary": summary, "questions": details}
    (outdir / "eval_results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    with open(outdir / "eval_scores.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print_report(rows, summary)
    print(f"\nFinished in {elapsed / 60:.1f} min | generator calls {usage['generator_calls']} "
          f"(~{usage['generator_tokens_estimated']:,} tokens) | judge calls {usage['judge_calls']} "
          f"({usage['judge_tokens']:,} tokens, {usage['judge_cache_hits']} cached)")
    print(f"Saved: {outdir / 'eval_results.json'}\n       {outdir / 'eval_scores.csv'}\n       {rag_path}")


if __name__ == "__main__":
    main()