"""
Extracts reviewer-comment / author-reply pairs from the MinerU Markdown files with the Anthropic Citations API and the Batch API.

Each Markdown file (embedded images removed) is parsed with markdown-it-py into logical blocks: paragraphs, list items, quotes,
code blocks, and one block per table cell (HTML and pipe tables); each block's text is the exact source text (sliced by the parser's
line ranges). A heading is merged into the block that follows it, so "## Answer:" travels with the reply it introduces. The blocks are
sent as a custom-content document with citations enabled; a file longer than CHUNK_CHARS is split into chunks that end before the last
heading in their final part, with the next chunk starting OVERLAP_CHARS earlier so that a pair at the cut is complete in one chunk.
The model answers with one line per pair:
    comment: <short label> | reply: <short label or NONE>
The text of each comment and reply is NOT taken from the model's words but from the citations' `cited_text` (verbatim block text,
not billed as output) and the block range it points to. A comment and its reply may point at the same block; that is accepted.
Pairs are checked (citation present, reply after comment, partial range overlap, contiguous citations), pairs from overlapping chunks
are merged, and each file gets a coverage figure.

Caching: the instructions are a shared system prompt with a 1-hour cache breakpoint (the only part repeated across requests;
documents are used once, so they are not cached). Cache hits inside batches are best-effort.

Cost: the API returns token counts (`usage`) with every response, not dollars; the dollar cost is only available org-wide through
the Admin API cost report (needs an admin key, no per-run view). So the cost report here is computed from the returned token counts and the
PRICES table below (batch prices are 50% of standard). Check PRICES against the pricing page before relying on it.

Modes (exactly one):
  --all                 every Markdown file in mineru_conversion/markdown
  --file NAME           one file (egusphere-2023-84-AR1, or with .md / _file.txt)
  --random N            N randomly chosen files (a different draw every run; the chosen files are saved in config.json)
  --resume RUN_DIR      collect and process the batches of an earlier run (e.g. after --submit-only or an interruption)
  --rerun-full RUN_DIR  re-run every file of an earlier run in the same folder, with the current prompt and settings; the previous
                        results move to RUN_DIR/old (replacing any earlier old/, so only the last run is kept)
  --rerun-failed RUN_DIR  re-run only the chunks of an earlier (processed) run that fail the quality gate, in a new batch added to
                        the same folder; the other chunks keep their results. A chunk fails if its request failed or expired, its
                        response stopped before end_turn, it contains lines that are not pairs (e.g. a stray correction), or more than
                        MAX_UNCITED_SHARE of its pairs lack a comment or reply citation (chunk_report.csv shows this in needs_rerun).
                        A re-run replaces the chunk's earlier result even if it is no better. The cost report then counts only the
                        latest result of each chunk, so tokens spent on the earlier attempts are not included.
Options: --model MODEL (default claude-haiku-5-5; reruns use the model of the earlier run), --submit-only (create the batches, then stop).

The API key is read from a .env file next to this script: ANTHROPIC_API_KEY=sk-ant-...

Writes to pair_extraction/runs/<run id>/: config.json, manifest.json, batches.json, raw/<batch id>.jsonl (full API responses),
pairs/<file>.jsonl, chunk_report.csv, file_report.csv, cost_report.json. Pair ranges are block indices (end exclusive) into
split_blocks(load_text(file)), so runs made by an older version of this script cannot be resumed.

Run: python pair_extraction/extract_pairs.py --random 20
"""

import argparse
import csv
import json
import os
import random
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request
from dotenv import load_dotenv
from markdown_it import MarkdownIt

HERE = Path(__file__).parent
MARKDOWN_DIR = HERE.parent / "mineru_conversion" / "markdown"
RUNS_DIR = HERE / "runs"

DEFAULT_MODEL = "claude-haiku-5-5"
EFFORT = "low"
MAX_TOKENS = 64000
LABEL_WORDS = 6
CHUNK_CHARS = 150_000
OVERLAP_CHARS = 8_000
CUT_SEARCH_SHARE = 0.3
MAX_BLOCKS_PER_CHUNK = 2000
MAX_BATCH_REQUESTS = 100_000
MAX_BATCH_BYTES = 200_000_000
POLL_SECONDS = 60
MAX_UNCITED_SHARE = 0.3
ARCHIVE_ITEMS = ["config.json", "manifest.json", "batches.json", "raw", "pairs", "chunk_report.csv", "file_report.csv", "cost_report.json"]

# model -> (input $/MTok, output $/MTok, cache-read $/MTok); cache writes are 1.25x (5 min) or 2x (1 hour) input; batch is 50% off all
PRICES = {"claude-haiku-5-5": (0.10, 0.50, 0.01), "claude-sonnet-5-5": (2.0, 10.0, 0.10), "claude-opus-5-5": (4.0, 20.0, 0.20)}
BATCH_DISCOUNT = 0.5
CACHE_WRITE_5M, CACHE_WRITE_1H = 1.25, 2.0

INSTRUCTIONS = f"""You extract reviewer comment / author reply pairs from an author response to peer review. The document was converted from a PDF to Markdown and may be messy: tables can appear as HTML or pipe tables, speaker labels may be missing, and manuscript line numbers or page headers can appear inside the text.

The document is a list of blocks. A block is a paragraph, a list item, a quote, one table cell, or a heading together with the paragraph that follows it. You cite whole blocks.

Definitions
- A reviewer comment is a point raised by a reviewer or editor. It is often labelled (RC, Comment, Reviewer), quoted, bold, italic, or placed in the first column of a table. Include the whole comment, even if it spans several blocks.
- An author reply is the authors' answer to that comment. It is often labelled (AR, AC, Reply, Response, Answer, Author response) or placed in the second column. Include the whole reply, including quoted manuscript changes that belong to it, even if it spans many blocks.
- Pair every reviewer comment with the reply that answers it. If one reply answers several comments, repeat it for each of them. If a comment has no reply in this document, write NONE as the reply.
- Ignore headers, greetings, thanks, general introductions, summaries of changes, reference lists, and any text that is neither a comment nor a reply.

Output
- One line per pair, in document order, exactly in this form: comment: <label> | reply: <label>
- Each label has at most {LABEL_WORDS} words and describes the cited text. When there is no reply write: reply: NONE
- Cite the document for the comment label and for the reply label. The citations must together cover the complete comment or reply, from its first block to its last block. When a comment or reply spans several blocks, cite every one of its blocks as a separate citation on the label; do not skip blocks in the middle and do not cite only the first block. Do not cite only a heading or only a comment number. When a comment and its reply are in the same block, cite that block for both.
- Every comment label and every reply label (except NONE) must carry a citation. If you cannot cite the comment, leave the pair out entirely. If you cannot cite the reply, write reply: NONE instead of an uncited label.
- The document may be an excerpt of a longer file and may begin or end in the middle of an item. Skip any pair whose comment or reply is cut off by the start or the end of the excerpt, because the neighbouring excerpt contains it in full.
- Never copy or quote text from the document in your answer. The citations return the document text for you, so write only the short labels; do not repeat any comment or reply text, before or after a label.
- Write nothing else: no introduction, notes, numbering, or JSON. If the document contains no complete pair, write the single line: NONE

Example output (labels only):
comment: sampling method unclear | reply: added method details to section 2
comment: units on figure 3 axis | reply: NONE
"""

IMAGE_MD_RE = re.compile(r"!\[[^\]]*\]\(data:image/[^)]*\)")
IMAGE_SRC_RE = re.compile(r'src="data:image/[^"]*"')
LINE_RE = re.compile(r"comment:\s*(?P<comment>.*?)\s*\|\s*reply:\s*(?P<reply>.*)", re.I)
LEAF_TOKENS = {"paragraph_open", "fence", "code_block"}
PARSER = MarkdownIt("commonmark").enable("table")


def strip_images(text):
    """Replace embedded base64 images (Markdown or HTML) with a short placeholder."""
    return IMAGE_SRC_RE.sub('src="[image]"', IMAGE_MD_RE.sub("[image]", text))


def load_text(stem):
    """Return the text of one Markdown file with embedded images removed and Unix line endings."""
    return strip_images((MARKDOWN_DIR / f"{stem}.md").read_text(encoding="utf-8").replace("\r\n", "\n"))


def split_html_table(html):
    """Split one HTML table into blocks that each hold one cell, keeping the row and table tags with their neighbouring cells."""
    pieces = re.split(r"(?=<t[dh][\s>])", html)
    if len(pieces) > 1 and not re.search(r"<t[dh]", pieces[0]):
        pieces = [pieces[0] + pieces[1]] + pieces[2:]
    return [p for p in pieces if p.strip()]


def split_pipe_table(table):
    """Split a Markdown pipe table into blocks that each hold one cell (with its leading pipe); the header rule row stays whole."""
    blocks = []
    for row in table.split("\n"):
        row = row.strip()
        if re.fullmatch(r"\|?[\s:|-]+\|?", row):
            blocks.append(row)
            continue
        cells = [c for c in re.split(r"(?<!\\)(?=\|)", row) if c.strip()]
        if len(cells) > 1 and cells[-1].strip() == "|":
            closing = cells.pop()
            cells[-1] += closing
        blocks.extend(cells)
    return blocks


def raw_blocks(text):
    """Parse the Markdown and return (is_heading, text) leaf blocks in order, each sliced from the source by the parser's line range."""
    lines, blocks, tokens, i = text.split("\n"), [], PARSER.parse(text), 0
    while i < len(tokens):
        t = tokens[i]
        i += 1
        if not t.map:
            continue
        source = "\n".join(lines[t.map[0]:t.map[1]])
        if t.type == "heading_open":
            blocks.append((True, source))
        elif t.type == "table_open":
            blocks.extend((False, b) for b in split_pipe_table(source))
            while tokens[i].type != "table_close":
                i += 1
        elif t.type == "html_block":
            blocks.extend((False, b) for b in (split_html_table(source) if source.lstrip().startswith("<table") else [source]))
        elif t.type in LEAF_TOKENS:
            blocks.append((False, source))
    return blocks


def split_blocks(text):
    """Return the document's blocks: leaf blocks from the parser, with every heading merged into the block that follows it."""
    blocks, headings = [], []
    for is_heading, source in raw_blocks(text):
        if not source.strip():
            continue
        if is_heading:
            headings.append(source.strip())
        else:
            blocks.append("\n\n".join(headings + [source.strip()]))
            headings = []
    if headings:
        blocks.append("\n\n".join(headings))
    return blocks


def make_chunks(blocks):
    """Return (start, end) block ranges of about CHUNK_CHARS characters: each ends before the last heading block of its final part, and overlaps the previous by about OVERLAP_CHARS."""
    chunks, start, n = [], 0, len(blocks)
    while True:
        end, size = start, 0
        while end < n and size < CHUNK_CHARS and end - start < MAX_BLOCKS_PER_CHUNK:
            size += len(blocks[end])
            end += 1
        if end >= n:
            chunks.append((start, n))
            return chunks
        floor = start + int((end - start) * (1 - CUT_SEARCH_SHARE))
        headings = [i for i in range(floor, end) if blocks[i].startswith("#") and i > start]
        cut = headings[-1] if headings else end
        chunks.append((start, cut))
        nxt, back = cut, 0
        while nxt - 1 > start and back + len(blocks[nxt - 1]) <= OVERLAP_CHARS and cut - nxt < MAX_BLOCKS_PER_CHUNK // 4:
            nxt -= 1
            back += len(blocks[nxt])
        start = nxt


def pick_files(args):
    """Return the Markdown file paths selected by the command-line mode."""
    files = sorted(MARKDOWN_DIR.glob("*.md"))
    if args.all:
        return files
    if args.random:
        return random.sample(files, min(args.random, len(files)))
    stem = re.sub(r"(_file)?\.(txt|pdf|md)$", "", Path(args.file).name)
    path = MARKDOWN_DIR / f"{stem}.md"
    if not path.exists():
        sys.exit(f"{path.name} not found in {MARKDOWN_DIR}")
    return [path]


def build_request(custom_id, stem, blocks, index, total, model):
    """Return one batch request: the chunk's blocks as a citations-enabled custom-content document plus the cached instructions."""
    document = {"type": "document", "title": stem, "citations": {"enabled": True},
                "source": {"type": "content", "content": [{"type": "text", "text": b} for b in blocks]}}
    note = f"This is excerpt {index} of {total} of the file. List the complete comment/reply pairs."
    params = MessageCreateParamsNonStreaming(
        model=model, max_tokens=MAX_TOKENS, output_config={"effort": EFFORT},
        system=[{"type": "text", "text": INSTRUCTIONS, "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
        messages=[{"role": "user", "content": [document, {"type": "text", "text": note}]}])
    return Request(custom_id=custom_id, params=params)


def build_requests(files, model):
    """Return the batch requests, the manifest (custom id -> file and block range) and the per-file character counts."""
    requests, manifest, file_chars = [], {}, {}
    for path in files:
        text = load_text(path.stem)
        blocks = split_blocks(text)
        file_chars[path.stem] = len(text)
        chunks = make_chunks(blocks)
        for k, (start, end) in enumerate(chunks, 1):
            custom_id = f"c{len(manifest)}"
            manifest[custom_id] = {"file": path.stem, "chunk": k, "n_chunks": len(chunks), "start": start, "end": end}
            requests.append(build_request(custom_id, path.stem, blocks[start:end], k, len(chunks), model))
    return requests, manifest, file_chars


def submit_batches(client, requests, run_dir, batches=None):
    """Create the batches (split by request count and size) and add them to the given earlier ones, saving all ids to batches.json as soon as each exists."""
    batches = list(batches or [])
    groups, current, size = [], [], 0
    for r in requests:
        r_size = len(json.dumps(r))
        if current and (len(current) >= MAX_BATCH_REQUESTS or size + r_size > MAX_BATCH_BYTES):
            groups.append(current)
            current, size = [], 0
        current.append(r)
        size += r_size
    groups.append(current)
    for group in groups:
        batch = client.messages.batches.create(requests=group)
        batches.append({"id": batch.id, "requests": len(group)})
        (run_dir / "batches.json").write_text(json.dumps(batches, indent=1), encoding="utf-8")
        print(f"created batch {batch.id} with {len(group)} requests")
    return batches


def wait_for_batches(client, batches):
    """Block until every batch has ended, printing the request counts each poll."""
    for b in batches:
        while True:
            batch = client.messages.batches.retrieve(b["id"])
            c = batch.request_counts
            print(f"{b['id']}: {batch.processing_status} (processing {c.processing}, succeeded {c.succeeded}, errored {c.errored}, expired {c.expired})")
            if batch.processing_status == "ended":
                break
            time.sleep(POLL_SECONDS)


def download_results(client, batches, run_dir):
    """Download every batch's results, save the full responses under raw/, and return {custom_id: (message or None, status)}."""
    (run_dir / "raw").mkdir(exist_ok=True)
    results = {}
    for b in batches:
        with open(run_dir / "raw" / f"{b['id']}.jsonl", "w", encoding="utf-8") as f:
            for r in client.messages.batches.results(b["id"]):
                kind = r.result.type
                message = r.result.message if kind == "succeeded" else None
                results[r.custom_id] = (message, kind)
                f.write(json.dumps({"custom_id": r.custom_id, "type": kind,
                                    "message": message.model_dump(mode="json") if message else None}) + "\n")
    return results


def message_lines(message):
    """Rebuild the response's text lines, attaching each text block's citations to the comment or reply part of its line."""
    lines = [{"text": "", "comment": [], "reply": []}]
    for block in message.content:
        if block.type != "text":
            continue
        cites = [c for c in getattr(block, "citations", None) or [] if c.type == "content_block_location"]
        for i, part in enumerate(block.text.split("\n")):
            if i:
                lines.append({"text": "", "comment": [], "reply": []})
            line = lines[-1]
            line["text"] += part
            if part.strip():
                line["reply" if "reply:" in line["text"].lower() else "comment"].extend(cites)
    return lines


def cited_range(cites, offset):
    """Return (start, end, text, contiguous) for a list of citations: the covering block range in file numbering (end exclusive), the cited text, and whether the cited ranges leave no uncited block between them."""
    if not cites:
        return None, None, "", True
    start = min(c.start_block_index for c in cites)
    end = max(c.end_block_index for c in cites)
    covered = set().union(*(range(c.start_block_index, c.end_block_index) for c in cites))
    text = "\n\n".join(c.cited_text for c in sorted(cites, key=lambda c: c.start_block_index))
    return start + offset, end + offset, text, len(covered) == end - start


def parse_pairs(message, file, chunk, offset):
    """Return the validated pair records found in one response (lines that do not match the pair format are ignored)."""
    pairs = []
    for line in message_lines(message):
        m = LINE_RE.search(line["text"])
        if not m:
            continue
        c_start, c_end, c_text, c_contig = cited_range(line["comment"], offset)
        r_start, r_end, r_text, r_contig = cited_range(line["reply"], offset)
        reply_none = m["reply"].strip().rstrip(".").upper() == "NONE"
        flags = []
        if c_start is None:
            flags.append("no_comment_citation")
        if r_start is None and not reply_none:
            flags.append("no_reply_citation")
        if not (c_contig and r_contig):
            flags.append("non_contiguous_citation")
        if c_start is not None and r_start is not None:
            if r_start < c_start:
                flags.append("reply_before_comment")
            if (c_start, c_end) != (r_start, r_end) and r_start < c_end and c_start < r_end:
                flags.append("ranges_overlap")
        pairs.append({"file": file, "chunk": chunk, "comment_label": m["comment"], "reply_label": m["reply"],
                      "comment_start": c_start, "comment_end": c_end, "reply_start": r_start, "reply_end": r_end,
                      "comment_text": c_text, "reply_text": r_text, "flags": flags})
    return pairs


def unparsed_line_count(message):
    """Return how many non-empty lines of the response are neither a pair line nor NONE (for example a stray apology or correction)."""
    return sum(1 for line in message_lines(message)
               if line["text"].strip() and not LINE_RE.search(line["text"]) and line["text"].strip().rstrip(".").upper() != "NONE")


def chunk_failed(row):
    """Return True if a chunk needs a re-run: its request did not succeed, its response stopped before end_turn or has lines that are not pairs, or more than MAX_UNCITED_SHARE of its pairs lack a comment or reply citation."""
    pairs, uncited = int(row["pairs"] or 0), int(row.get("uncited_pairs") or 0)
    return (row["status"] != "succeeded" or row["stop_reason"] != "end_turn" or int(row.get("unparsed_lines") or 0) > 0
            or (pairs > 0 and uncited / pairs > MAX_UNCITED_SHARE))


def pair_size(p):
    """Return the number of blocks a pair's comment and reply span."""
    reply = p["reply_end"] - p["reply_start"] if p["reply_start"] is not None else 0
    return p["comment_end"] - p["comment_start"] + reply


def merge_pairs(pairs):
    """Merge pairs from overlapping chunks: of two pairs from different chunks whose comment ranges overlap, keep the one spanning more blocks."""
    ranged = sorted((p for p in pairs if p["comment_start"] is not None), key=lambda p: (p["comment_start"], p["comment_end"]))
    kept = []
    for p in ranged:
        twin = next((k for k in kept if k["chunk"] != p["chunk"] and p["comment_start"] < k["comment_end"] and k["comment_start"] < p["comment_end"]), None)
        if twin is None:
            kept.append(p)
        elif pair_size(p) > pair_size(twin):
            kept[kept.index(twin)] = p
    return kept + [p for p in pairs if p["comment_start"] is None]


def coverage(blocks, pairs):
    """Return the share of the file's block characters that lie inside some pair's comment or reply range."""
    covered = set()
    for p in pairs:
        for s, e in ((p["comment_start"], p["comment_end"]), (p["reply_start"], p["reply_end"])):
            if s is not None:
                covered.update(range(s, e))
    total = sum(map(len, blocks))
    return round(sum(len(blocks[i]) for i in covered if i < len(blocks)) / total, 3) if total else ""


def usage_tokens(message):
    """Return (input, cache write 5m, cache write 1h, cache read, output) token counts of a response."""
    u = message.usage
    write_total = u.cache_creation_input_tokens or 0
    write_1h = getattr(getattr(u, "cache_creation", None), "ephemeral_1h_input_tokens", 0) or 0
    return u.input_tokens, write_total - write_1h, write_1h, u.cache_read_input_tokens or 0, u.output_tokens


def estimate_cost(model, tokens):
    """Return the estimated batch cost in dollars for (input, write 5m, write 1h, read, output) tokens, or None for an unpriced model."""
    if model not in PRICES:
        return None
    p_in, p_out, p_read = PRICES[model]
    inp, w5, w1, read, out = tokens
    standard = (inp * p_in + w5 * p_in * CACHE_WRITE_5M + w1 * p_in * CACHE_WRITE_1H + read * p_read + out * p_out) / 1e6
    return standard * BATCH_DISCOUNT


def corpus_chars():
    """Return the total characters of every Markdown file (images stripped), used to project the cost of a full run."""
    return sum(len(strip_images(p.read_text(encoding="utf-8"))) for p in MARKDOWN_DIR.glob("*.md"))


def write_csv(path, rows):
    """Write dict rows to a CSV file using the first row's keys as columns."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)


def process(run_dir, config, manifest, results):
    """Parse every response, merge and write the pairs per file, and write the chunk, file and cost reports."""
    by_file, chunk_rows, totals = {}, [], [0] * 5
    for custom_id, info in manifest.items():
        message, status = results.get(custom_id, (None, "missing"))
        row = {"custom_id": custom_id, "file": info["file"], "chunk": info["chunk"], "n_chunks": info["n_chunks"], "status": status,
               "stop_reason": "", "pairs": 0, "flagged": 0, "uncited_pairs": 0, "unparsed_lines": 0, "input": 0, "cache_write_5m": 0,
               "cache_write_1h": 0, "cache_read": 0, "output": 0, "needs_rerun": ""}
        by_file.setdefault(info["file"], {"pairs": [], "failed": 0})
        if message is None:
            by_file[info["file"]]["failed"] += 1
        else:
            pairs = parse_pairs(message, info["file"], info["chunk"], info["start"])
            by_file[info["file"]]["pairs"] += pairs
            tokens = usage_tokens(message)
            totals = [a + b for a, b in zip(totals, tokens)]
            uncited = sum(bool({"no_comment_citation", "no_reply_citation"} & set(p["flags"])) for p in pairs)
            row.update(stop_reason=message.stop_reason, pairs=len(pairs), flagged=sum(bool(p["flags"]) for p in pairs),
                       uncited_pairs=uncited, unparsed_lines=unparsed_line_count(message),
                       **dict(zip(["input", "cache_write_5m", "cache_write_1h", "cache_read", "output"], tokens)))
            if message.stop_reason != "end_turn":
                by_file[info["file"]]["failed"] += 1
        row["needs_rerun"] = "yes" if chunk_failed(row) else ""
        chunk_rows.append(row)
    (run_dir / "pairs").mkdir(exist_ok=True)
    file_rows = []
    for stem, data in by_file.items():
        merged = merge_pairs(data["pairs"])
        with open(run_dir / "pairs" / f"{stem}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in merged)
        file_rows.append({"file": stem, "pairs": len(merged), "flagged": sum(bool(p["flags"]) for p in merged),
                          "no_reply": sum(p["reply_start"] is None for p in merged),
                          "coverage": coverage(split_blocks(load_text(stem)), merged), "problem_chunks": data["failed"]})
    write_csv(run_dir / "chunk_report.csv", chunk_rows)
    write_csv(run_dir / "file_report.csv", file_rows)
    write_cost_report(run_dir, config, totals, file_rows, chunk_rows)


def write_cost_report(run_dir, config, totals, file_rows, chunk_rows):
    """Write cost_report.json and print a summary: token totals, estimated cost, and a projection to the full corpus."""
    cost = estimate_cost(config["model"], totals)
    sent_chars = sum(config["file_chars"].values())
    report = {"model": config["model"], "files": len(file_rows), "chunks": len(chunk_rows),
              "tokens": dict(zip(["input", "cache_write_5m", "cache_write_1h", "cache_read", "output"], totals)),
              "estimated_cost_usd": round(cost, 4) if cost is not None else "model not in PRICES",
              "pairs": sum(r["pairs"] for r in file_rows), "flagged_pairs": sum(r["flagged"] for r in file_rows),
              "problem_chunks": sum(r["problem_chunks"] for r in file_rows)}
    if cost is not None and sent_chars:
        report["usd_per_million_file_chars"] = round(cost / sent_chars * 1e6, 3)
        if config["mode"] != "all":
            report["projected_full_corpus_usd"] = round(cost / sent_chars * corpus_chars(), 2)
    (run_dir / "cost_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


def archive_previous(run_dir):
    """Move the previous results into run_dir/old, replacing any earlier archive so that only the last run is kept."""
    old = run_dir / "old"
    if old.exists():
        shutil.rmtree(old)
    old.mkdir()
    for name in ARCHIVE_ITEMS:
        if (run_dir / name).exists():
            shutil.move(run_dir / name, old / name)


def failed_chunk_ids(run_dir):
    """Return the custom ids of the processed run's chunks that fail the quality gate (see chunk_failed), judged from chunk_report.csv."""
    report = run_dir / "chunk_report.csv"
    if not report.exists():
        sys.exit(f"{report} not found; process the run first with --resume {run_dir}")
    with open(report, encoding="utf-8", newline="") as f:
        return [r["custom_id"] for r in csv.DictReader(f) if chunk_failed(r)]


def start_run(client, run_dir, files, model, mode_name, archive):
    """Build the requests for the files, optionally archive the folder's previous results, write config and manifest, submit the batches, and return (config, manifest, batches)."""
    requests, manifest, file_chars = build_requests(files, model)
    if archive:
        archive_previous(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {"mode": mode_name, "model": model, "files": [p.stem for p in files], "file_chars": file_chars,
              "document_type": "blocks", "chunk_chars": CHUNK_CHARS, "overlap_chars": OVERLAP_CHARS, "effort": EFFORT,
              "label_words": LABEL_WORDS}
    (run_dir / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"{len(files)} files, {len(requests)} requests, run folder {run_dir}")
    return config, manifest, submit_batches(client, requests, run_dir)


def rerun_failed(client, run_dir, config, manifest):
    """Rebuild the requests of the failed chunks (same ids, files and block ranges), submit them as a new batch added to the run's batches, and return all batches (None if nothing failed)."""
    ids = failed_chunk_ids(run_dir)
    if not ids:
        print("no failed chunks to re-run")
        return None
    texts, requests = {}, []
    for custom_id in ids:
        info = manifest[custom_id]
        blocks = texts.setdefault(info["file"], split_blocks(load_text(info["file"])))
        requests.append(build_request(custom_id, info["file"], blocks[info["start"]:info["end"]], info["chunk"], info["n_chunks"], config["model"]))
    print(f"re-running {len(ids)} failed chunks")
    return submit_batches(client, requests, run_dir, json.loads((run_dir / "batches.json").read_text(encoding="utf-8")))


def main():
    parser = argparse.ArgumentParser(description="Extract comment-reply pairs with the Anthropic Citations and Batch APIs.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--all", action="store_true", help="every Markdown file")
    mode.add_argument("--file", help="one file name")
    mode.add_argument("--random", type=int, metavar="N", help="N random files")
    mode.add_argument("--resume", metavar="RUN_DIR", help="collect and process an earlier run")
    mode.add_argument("--rerun-full", metavar="RUN_DIR", help="re-run all files of an earlier run; previous results go to RUN_DIR/old")
    mode.add_argument("--rerun-failed", metavar="RUN_DIR", help="re-run only the failed chunks of an earlier run")
    parser.add_argument("--model", help=f"model for a new run or --rerun-full (default {DEFAULT_MODEL}; --rerun-full defaults to the earlier run's model)")
    parser.add_argument("--submit-only", action="store_true", help="create the batches and stop")
    args = parser.parse_args()

    load_dotenv(HERE / ".env")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit(f"ANTHROPIC_API_KEY not found; put it in {HERE / '.env'}")
    client = anthropic.Anthropic()

    earlier = args.resume or args.rerun_full or args.rerun_failed
    previous = Path(earlier) if earlier else None
    if previous:
        config = json.loads((previous / "config.json").read_text(encoding="utf-8"))
        manifest = json.loads((previous / "manifest.json").read_text(encoding="utf-8"))
    if args.rerun_failed and args.model:
        sys.exit("--model cannot be changed for --rerun-failed; the whole run keeps one model")

    if args.resume:
        run_dir = previous
        batches = json.loads((run_dir / "batches.json").read_text(encoding="utf-8"))
    elif args.rerun_failed:
        run_dir = previous
        batches = rerun_failed(client, run_dir, config, manifest)
        if batches is None:
            return
    elif args.rerun_full:
        run_dir = previous
        files = [MARKDOWN_DIR / f"{stem}.md" for stem in config["files"]]
        config, manifest, batches = start_run(client, run_dir, files, args.model or config["model"], config["mode"], archive=True)
    else:
        files = pick_files(args)
        mode_name = "all" if args.all else "file" if args.file else "random"
        run_dir = RUNS_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_{mode_name}"
        config, manifest, batches = start_run(client, run_dir, files, args.model or DEFAULT_MODEL, mode_name, archive=False)

    if args.submit_only and not args.resume:
        print(f"submitted; collect later with --resume {run_dir}")
        return
    wait_for_batches(client, batches)
    process(run_dir, config, manifest, download_results(client, batches, run_dir))


if __name__ == "__main__":
    main()
