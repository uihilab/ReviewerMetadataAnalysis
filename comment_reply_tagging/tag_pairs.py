"""
Tags the comment/reply pairs of comment-reply-pairs/<file>.json with an OpenAI-compatible chat API (OpenAI, vLLM, LM Studio, Ollama, ...).

The pairs of a file are sent in windows of at most PAIRS_PER_REQUEST pairs and about WINDOW_MAX_CHARS characters, in document order, each
window preceded by CONTEXT_PAIRS earlier pairs shown as context only (so replies such as "see above" can be understood). The pairs to tag
are always sent in full; only the context-only pairs are shortened (to CONTEXT_TEXT_CHARS each). The model returns one tag record per pair; each
record is validated against the JSON schema below (jsonschema; also unique request types and an id within the window) and every violation is
written to the log; invalid or missing records are re-requested, up to MAX_RETRIES times. The categories are an initial draft:
edit the dictionaries TOPICS, NATURES, REQUEST_TYPES, STANCES and the scale anchors, and the prompt and the JSON schema follow.

Settings (command line overrides environment/.env overrides the defaults; the .env file sits next to this script):
  --model                         model name as the server knows it (default DEFAULT_MODEL below)
  OPENAI_BASE_URL  (--base-url)   e.g. http://localhost:1234/v1 or https://api.openai.com/v1
  OPENAI_API_KEY                  any text for local servers
  TOKEN_PARAM                     max_tokens (default) or max_completion_tokens (newer OpenAI models)
Modes (exactly one): --all | --file NAME | --random N | --part K/N. Files whose output exists are skipped unless --force is given.
--part K/N splits the sorted list of pair files into N consecutive slices of (nearly) equal file count and runs the K-th, so that
--part 1/2 on one computer and --part 2/2 on another tag every file once; copy the two tagged-pairs folders together afterwards.

Writes to comment-reply-tagging/tagged-pairs/<file>.json (array of {"comment", "reply", "tags"}; "tags" is null for a pair that could not
be tagged), tagged-pairs/tagging_log.csv (one row per file: pairs, characters, requests, retries, failed pairs, tokens, seconds) and
tagged-pairs/request_log.csv (one row per request: pairs, input characters, tokens, seconds, generation speed). At the end of a run it
prints a performance summary (wall time, seconds per request, tokens per second, pairs per minute) and projects the time the whole dataset
would take with the same settings from the characters and pairs processed, so a small test run (e.g. --random 10) gives an estimate.

Everything it prints is also appended to tagged-pairs/tagging.log (start settings, one line per finished file with elapsed time and an ETA,
request errors, the summary, and the traceback if the run crashes), and the progress bar is only shown in an interactive terminal, so it can
run in the background:
  nohup python mineru_conversion/comment-reply-tagging/tag_pairs.py --part 1/2 > /dev/null 2>&1 &
  tail -f mineru_conversion/comment-reply-tagging/tagged-pairs/tagging.log

Run: python comment-reply-tagging/tag_pairs.py --random 5 --base-url http://localhost:1234/v1
"""

import argparse
import copy
import csv
import json
import logging
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
from jsonschema import Draft202012Validator
from openai import OpenAI
from tqdm import tqdm

HERE = Path(__file__).parent
PAIRS_DIR = HERE / "comment-reply-pairs"
OUT_DIR = HERE / "tagged-pairs"
LOG_CSV = OUT_DIR / "tagging_log.csv"
LOG_FIELDS = ["file", "pairs", "pair_chars", "requests", "retries", "failed_pairs", "prompt_tokens", "completion_tokens", "request_seconds", "seconds"]
REQUEST_LOG_CSV = OUT_DIR / "request_log.csv"
REQUEST_FIELDS = ["file", "pairs", "input_chars", "prompt_tokens", "completion_tokens", "seconds", "completion_tokens_per_second"]
LOG_FILE = OUT_DIR / "tagging.log"

DEFAULT_MODEL = "gemma4:26b"  # model name as the server knows it; --model overrides it
PAIRS_PER_REQUEST = 20
CONTEXT_PAIRS = 2
WINDOW_MAX_CHARS = 40_000
CONTEXT_TEXT_CHARS = None
MAX_RETRIES = 2
MAX_OUTPUT_TOKENS = 8000
TEMPERATURE = 0
# Reasoning switches (which one works depends on the server and model; leave both unset if the model does not reason):
REASONING_EFFORT = "none"  # "none", "minimal" or "low": sent as reasoning_effort (OpenAI reasoning models, Ollama, some compatible servers)
EXTRA_BODY = {}  # server-specific fields merged into the request, e.g. {"chat_template_kwargs": {"enable_thinking": False}} (vLLM, LM Studio
#                  with Qwen-style chat templates) or {"think": False} (Ollama)
WORKERS = 2
TIMEOUT_SECONDS = 600

TOPICS = {
    "novelty_significance": "novelty, significance, contribution of the work, fit to the journal",
    "research_question_framing": "aims, hypotheses, motivation, framing of the study, claims in title or abstract",
    "methodology_design": "study design, choice of methods, field, laboratory or sampling design",
    "data_quality": "data sources, data quality, sample size, representativeness, preprocessing",
    "statistics_analysis": "statistical methods, tests, fitting, uncertainty quantification, error estimates",
    "model_simulation": "numerical or process models, parameterisation, validation, sensitivity of models",
    "results_interpretation": "interpretation of results, causality, alternative explanations",
    "conclusions_support": "whether conclusions are supported or overstated, discussion",
    "literature_context": "missing references, positioning relative to earlier work, citation requests",
    "figures_tables": "figures, tables, captions, legends, axes, units shown in them",
    "text_clarity": "clarity, structure, organisation, definitions, terminology, missing explanations",
    "language_typos": "grammar, typos, wording, formatting, reference style",
    "reproducibility_availability": "code or data availability, supplementary material, documentation",
    "limitations_uncertainty": "assumptions, caveats, discussion of limitations",
    "general_assessment": "overall remarks, praise, recommendation, editorial or process remarks",
    "other": "anything that fits none of the above",
}
NATURES = {
    "substantive": "points to a possible error, gap or flaw in the science (data, methods, analysis, inference)",
    "interpretive": "questions or offers another reading of results, framing or significance",
    "presentation": "asks for clearer or better organised explanation, figures or structure",
    "cosmetic": "typos, wording, formatting, or other small edits",
}
REQUEST_TYPES = {
    "data": "asks for more data, observations or data access",
    "code": "asks for code or software to be shared or documented",
    "additional_analysis": "asks for a new or different analysis, test or comparison",
    "additional_experiments": "asks for new experiments, simulations or measurements",
    "citations": "asks to add or discuss specific references",
    "rewrite": "asks to rewrite, restructure, shorten or extend text",
    "clarification": "asks for an explanation or definition",
    "error_correction": "points out a specific mistake to fix",
    "justification": "asks the authors to justify a choice or claim",
}
STANCES = {
    "accept": "the authors do what was asked (change made or promised)",
    "partial": "the authors do part of it, or do it differently",
    "rebut": "the authors disagree and explain why, without making the change",
    "decline": "the authors decline to do it (out of scope, not possible)",
    "explain_only": "the authors only explain or answer, no change was requested or made",
    "unclear": "the reply does not show what the authors did about the comment",
}
SPECIFICITY = {1: "general remark, no concrete location or detail", 2: "names a topic or section but not exactly what is wrong",
               3: "points to the exact place, value or statement and what is wrong"}
ACTIONABILITY = {1: "nothing the authors could do with it", 2: "authors must work out what to do",
                 3: "clear what change or answer is wanted"}


def describe(options):
    """Return the options of a category list as prompt lines of the form '- name: meaning'."""
    return "\n".join(f"- {name}: {meaning}" for name, meaning in options.items())


INSTRUCTIONS = f"""You tag pairs from author responses to peer review. Each pair is one reviewer (or editor) comment and the authors' reply to it, in document order. Tag every pair under "Pairs to tag", using the earlier pairs only as context. Judge each pair on its own text.

Return JSON: {{"tags": [one record per pair]}} with these fields in each record:
- id: the number of the pair
- topic: the main subject of the comment, one of:
{describe(TOPICS)}
- nature: one of:
{describe(NATURES)}
- request_types: every kind of action the comment asks for (an empty list if it asks for none), from:
{describe(REQUEST_TYPES)}
- specificity: 1 to 3 for the comment: {'; '.join(f'{k} = {v}' for k, v in SPECIFICITY.items())}
- actionability: 1 to 3 for the comment: {'; '.join(f'{k} = {v}' for k, v in ACTIONABILITY.items())}
- reply_stance: how the authors answer, one of:
{describe(STANCES)}

Return exactly one record for every numbered pair, with its number as the id: never add, split or merge records. If one pair contains several comments or questions, still give a single record for the whole pair: the topic of the most prominent comment, every request type that applies to any of them, and scores and a reply stance for the pair as a whole.

Use only the listed values. Output only the JSON object."""

SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["tags"],
    "properties": {"tags": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["id", "topic", "nature", "request_types", "specificity", "actionability", "reply_stance"],
        "properties": {
            "id": {"type": "integer"},
            "topic": {"type": "string", "enum": list(TOPICS)},
            "nature": {"type": "string", "enum": list(NATURES)},
            "request_types": {"type": "array", "items": {"type": "string", "enum": list(REQUEST_TYPES)}},
            "specificity": {"type": "integer", "enum": list(SPECIFICITY)},
            "actionability": {"type": "integer", "enum": list(ACTIONABILITY)},
            "reply_stance": {"type": "string", "enum": list(STANCES)}}}}}}

# Replies are validated record by record against the item schema; uniqueItems is checked here but not sent to the server (strict structured
# outputs do not support it).
ITEM_SCHEMA = copy.deepcopy(SCHEMA["properties"]["tags"]["items"])
ITEM_SCHEMA["properties"]["request_types"]["uniqueItems"] = True
ITEM_VALIDATOR = Draft202012Validator(ITEM_SCHEMA)

logger = logging.getLogger("tag_pairs")
log_lock = threading.Lock()
request_times = []  # duration in seconds of every request of this run, for the summary


def clip(text, limit):
    """Return the text cut to the limit with a marker when it was longer (the whole text when limit is None)."""
    return text if limit is None or len(text) <= limit else text[:limit] + " [...]"


def render_pairs(pairs, limit=None, numbered=True):
    """Return the pairs as prompt text, numbered from 1 when numbered is True and labelled c1, c2, ... for context; texts are cut only if a limit is given."""
    return "\n\n".join(f"[{i if numbered else 'c' + str(i)}] COMMENT: {clip(p['comment'], limit)}\n    REPLY: {clip(p['reply'], limit)}"
                       for i, p in enumerate(pairs, 1))


def make_windows(pairs):
    """Return (start, end) pair ranges of at most PAIRS_PER_REQUEST pairs and about WINDOW_MAX_CHARS characters (a long pair gets a window of its own, never cut)."""
    windows, start, size = [], 0, 0
    for i, p in enumerate(pairs):
        length = len(p["comment"]) + len(p["reply"])
        if i > start and (i - start >= PAIRS_PER_REQUEST or size + length > WINDOW_MAX_CHARS):
            windows.append((start, i))
            start, size = i, 0
        size += length
    if start < len(pairs):
        windows.append((start, len(pairs)))
    return windows


def build_messages(context, window):
    """Return the chat messages for one window: the instructions, the context-only pairs and the pairs to tag."""
    parts = []
    if context:
        parts.append("Earlier pairs (context only, do not tag):\n" + render_pairs(context, CONTEXT_TEXT_CHARS, numbered=False))
    parts.append("Pairs to tag:\n" + render_pairs(window))
    return [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": "\n\n".join(parts)}]


def parse_json(content):
    """Return the JSON object in the model's reply (the whole text, else the part between the first { and the last }), or None."""
    for candidate in (content, content[content.find("{"):content.rfind("}") + 1] if "{" in (content or "") else ""):
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                return data
        except (TypeError, ValueError):
            pass
    return None


def record_errors(record, n):
    """Return the ways a tag record violates the schema (or has an id outside 1..n) as short strings; an empty list means it complies."""
    errors = [f"{'/'.join(map(str, e.absolute_path)) or 'record'}: {e.message}" for e in ITEM_VALIDATOR.iter_errors(record)]
    if not errors and record["id"] not in range(1, n + 1):
        errors.append(f"id: {record['id']} is outside 1..{n}")
    return errors


def call_model(client, args, messages, usage, n_pairs):
    """Send one chat request, record its duration and token usage (in the usage dict and request_log.csv), and return the reply text."""
    options = {args.token_param: MAX_OUTPUT_TOKENS}
    if REASONING_EFFORT:
        options["reasoning_effort"] = REASONING_EFFORT
    if EXTRA_BODY:
        options["extra_body"] = EXTRA_BODY
    started = time.perf_counter()
    response = client.chat.completions.create(
        model=args.model, messages=messages, temperature=TEMPERATURE, **options,
        response_format={"type": "json_schema", "json_schema": {"name": "pair_tags", "strict": True, "schema": SCHEMA}})
    seconds = time.perf_counter() - started
    prompt = (response.usage.prompt_tokens or 0) if response.usage else 0
    completion = (response.usage.completion_tokens or 0) if response.usage else 0
    usage["requests"] += 1
    usage["prompt_tokens"] += prompt
    usage["completion_tokens"] += completion
    usage["request_seconds"] += seconds
    request_times.append(seconds)
    append_csv(REQUEST_LOG_CSV, REQUEST_FIELDS, {
        "file": usage["file"], "pairs": n_pairs, "input_chars": sum(len(m["content"]) for m in messages), "prompt_tokens": prompt,
        "completion_tokens": completion, "seconds": round(seconds, 2), "completion_tokens_per_second": round(completion / seconds, 1) if seconds else ""})
    return response.choices[0].message.content


def parse_records(text, n, name):
    """Return {pair number: tags} for the records of a reply that comply with the schema, logging every way the reply or a record does not comply."""
    data = parse_json(text)
    if data is None:
        logger.warning(f"{name}: reply is not a JSON object: {clip(repr(text), 200)}")
        return {}
    if set(data) - {"tags"}:
        logger.warning(f"{name}: reply has fields the schema does not allow: {sorted(set(data) - {'tags'})}")
    if not isinstance(data.get("tags"), list):
        logger.warning(f"{name}: reply has no 'tags' array")
        return {}
    good = {}
    for record in data["tags"]:
        errors = record_errors(record, n)
        if errors:
            logger.warning(f"{name}: record does not comply with the schema: {clip('; '.join(errors), 300)} | record {clip(json.dumps(record, ensure_ascii=False), 200)}")
        elif int(record["id"]) in good:
            logger.warning(f"{name}: more than one record for pair {int(record['id'])}")
        else:
            good[int(record["id"])] = {**{k: v for k, v in record.items() if k != "id"},
                                       "specificity": int(record["specificity"]), "actionability": int(record["actionability"])}
    return good


def tag_window(client, args, context, window, usage):
    """Return {pair number: tags} for a window, re-requesting the pairs that came back missing or invalid up to MAX_RETRIES times."""
    done, todo = {}, list(range(1, len(window) + 1))
    for attempt in range(MAX_RETRIES + 1):
        if not todo:
            break
        usage["retries"] += attempt > 0
        subset = [window[i - 1] for i in todo]
        name = f"{usage['file']} (attempt {attempt + 1}, {len(subset)} pairs)"
        try:
            text = call_model(client, args, build_messages(context, subset), usage, len(subset))
        except Exception as error:
            logger.warning(f"{name}: request failed: {type(error).__name__}: {error}")
            continue
        good = parse_records(text, len(subset), name)
        done.update({todo[number - 1]: tags for number, tags in good.items()})
        if len(good) < len(subset):
            logger.warning(f"{name}: {len(subset) - len(good)} of {len(subset)} pairs have no compliant record")
        todo = [i for i in todo if i not in done]
    if todo:
        logger.warning(f"{usage['file']}: {len(todo)} pairs of a window left untagged after {MAX_RETRIES + 1} attempts")
    return done


def tag_file(client, args, path):
    """Tag all pairs of one file window by window, write its output JSON, and return its log row."""
    started = time.perf_counter()
    pairs = json.loads(path.read_text(encoding="utf-8"))
    usage = {"file": path.stem, "requests": 0, "retries": 0, "prompt_tokens": 0, "completion_tokens": 0, "request_seconds": 0.0}
    tagged = []
    for start, end in make_windows(pairs):
        window = pairs[start:end]
        tags = tag_window(client, args, pairs[max(0, start - CONTEXT_PAIRS):start], window, usage)
        tagged += [{"comment": p["comment"], "reply": p["reply"], "tags": tags.get(i)} for i, p in enumerate(window, 1)]
    (OUT_DIR / path.name).write_text(json.dumps(tagged, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"file": path.stem, "pairs": len(pairs), "pair_chars": sum(len(p["comment"]) + len(p["reply"]) for p in pairs),
            "requests": usage["requests"], "retries": usage["retries"], "failed_pairs": sum(t["tags"] is None for t in tagged),
            "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"],
            "request_seconds": round(usage["request_seconds"], 1), "seconds": round(time.perf_counter() - started, 1)}


def append_csv(path, fields, row):
    """Append a row to a CSV file (thread-safe), writing the header first; an older file with a different header is renamed to <name>.old.csv."""
    with log_lock:
        if path.exists():
            with open(path, encoding="utf-8") as f:
                header = f.readline().strip()
            if header != ",".join(fields):
                path.replace(path.with_suffix(".old.csv"))
        new = not path.exists()
        with open(path, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            if new:
                writer.writeheader()
            writer.writerow(row)


def dataset_size():
    """Return (pairs, characters of comment and reply text) over every pair file, the basis of the projection to the whole dataset."""
    pairs = chars = 0
    for path in PAIRS_DIR.glob("*.json"):
        for p in json.loads(path.read_text(encoding="utf-8")):
            pairs += 1
            chars += len(p["comment"]) + len(p["reply"])
    return pairs, chars


def print_summary(totals, n_files, wall):
    """Print this run's timing and speed figures and a projection of the time the whole dataset would take with the same settings."""
    if not request_times or not totals["pair_chars"]:
        return
    times = sorted(request_times)
    pct = lambda q: times[min(len(times) - 1, int(len(times) * q))]
    logger.info(f"--- performance ({WORKERS} workers) ---")
    logger.info(f"wall time {wall:.0f} s for {n_files} files, {totals['pairs']} pairs, {totals['requests']} requests ({totals['retries']} retries), "
                f"{totals['failed_pairs']} pairs left untagged")
    logger.info(f"per request: median {pct(0.5):.1f} s, 95th percentile {pct(0.95):.1f} s, {totals['pairs'] / max(1, totals['requests']):.1f} pairs per request")
    logger.info(f"tokens: {totals['prompt_tokens']} prompt, {totals['completion_tokens']} completion; generation "
                f"{totals['completion_tokens'] / max(0.1, totals['request_seconds']):.0f} tokens/s per request, {totals['completion_tokens'] / wall:.0f} tokens/s overall")
    logger.info(f"throughput: {totals['pairs'] / wall * 60:.1f} pairs/min, {totals['pair_chars'] / wall:.0f} characters/s")
    all_pairs, all_chars = dataset_size()
    logger.info(f"whole dataset ({all_pairs} pairs, {all_chars} characters): about {wall * all_chars / totals['pair_chars'] / 3600:.1f} h by characters, "
                f"{wall * all_pairs / totals['pairs'] / 3600:.1f} h by pairs; with --part K/N on N computers divide by N")
    if n_files < 20:
        logger.info("(small sample: the first requests include model loading and warm-up, so the estimate gets better with more files)")


def setup_logging():
    """Send log lines, with timestamps, both to the terminal and to the log file in the output folder."""
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    for handler in (logging.FileHandler(LOG_FILE, encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        handler.setFormatter(formatter)
        logger.addHandler(handler)


def part_of(files, part):
    """Return the K-th of N consecutive slices of the sorted files for a part given as 'K/N' (the slices cover every file exactly once)."""
    k, n = (int(x) for x in part.split("/"))
    if not 1 <= k <= n:
        raise SystemExit(f"--part must be K/N with 1 <= K <= N, got {part}")
    return files[len(files) * (k - 1) // n:len(files) * k // n]


def pick_files(args):
    """Return the pair files selected by the command-line mode, leaving out those already tagged unless --force."""
    files = sorted(PAIRS_DIR.glob("*.json"))
    if args.file:
        name = re.sub(r"(_file)?\.(txt|pdf|md|json)$", "", Path(args.file).name)
        files = [p for p in files if p.stem == name]
    elif args.random:
        files = random.sample(files, min(args.random, len(files)))
    elif args.part:
        files = part_of(files, args.part)
    return files if args.force else [p for p in files if not (OUT_DIR / p.name).exists()]


def main():
    parser = argparse.ArgumentParser(description="Tag comment/reply pairs with an OpenAI-compatible API.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--all", action="store_true", help="every pair file")
    mode.add_argument("--file", help="one file name")
    mode.add_argument("--random", type=int, metavar="N", help="N random files")
    mode.add_argument("--part", metavar="K/N", help="the K-th of N consecutive slices of the sorted files, e.g. 1/2 and 2/2 on two computers")
    parser.add_argument("--force", action="store_true", help="redo files that already have output")
    parser.add_argument("--base-url")
    parser.add_argument("--model", help=f"model name as the server knows it (default {DEFAULT_MODEL})")
    args = parser.parse_args()

    load_dotenv(HERE / ".env")
    args.base_url = args.base_url or os.environ.get("OPENAI_BASE_URL", "http://localhost:1234/v1")
    args.model = args.model or DEFAULT_MODEL
    args.token_param = os.environ.get("TOKEN_PARAM", "max_tokens")
    client = OpenAI(base_url=args.base_url, api_key=os.environ.get("OPENAI_API_KEY", "not-needed"), timeout=TIMEOUT_SECONDS)

    OUT_DIR.mkdir(exist_ok=True)
    setup_logging()
    files = pick_files(args)
    logger.info(f"start: {len(files)} files to tag | model {args.model} at {args.base_url} | {WORKERS} workers, {PAIRS_PER_REQUEST} pairs per request, "
                f"reasoning_effort {REASONING_EFFORT}, extra_body {EXTRA_BODY} | args {' '.join(sys.argv[1:])}")
    totals = {"pairs": 0, "pair_chars": 0, "requests": 0, "retries": 0, "request_seconds": 0.0, "prompt_tokens": 0, "completion_tokens": 0,
              "failed_pairs": 0}
    done = [0]
    started = time.perf_counter()
    total_chars = sum(len(p["comment"]) + len(p["reply"]) for f in files for p in json.loads(f.read_text(encoding="utf-8")))

    def work(path):
        """Tag one file, log it, add its numbers to the totals, and log the progress with an estimated time left."""
        row = tag_file(client, args, path)
        append_csv(LOG_CSV, LOG_FIELDS, row)
        with log_lock:
            for key in totals:
                totals[key] += row[key]
            done[0] += 1
            elapsed = time.perf_counter() - started
            logger.info(f"[{done[0]}/{len(files)}] {row['file']}: {row['pairs']} pairs, {row['requests']} requests, {row['failed_pairs']} untagged, "
                        f"{row['seconds']} s | elapsed {elapsed / 60:.1f} min, about "
                        f"{elapsed * (total_chars - totals['pair_chars']) / max(1, totals['pair_chars']) / 60:.1f} min left (by text size)")
        return row

    with ThreadPoolExecutor(WORKERS) as pool:
        list(tqdm(pool.map(work, files), total=len(files), unit="file", disable=not sys.stderr.isatty()))
    print_summary(totals, len(files), time.perf_counter() - started)
    logger.info("finished")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.warning("interrupted")
        raise
    except Exception:
        logger.exception("run failed")
        raise
