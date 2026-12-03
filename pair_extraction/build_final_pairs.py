"""
Builds one JSON file per MinerU Markdown file with its comment/reply pairs as exact pieces of the Markdown text.

Reads the pairs of an extraction run (default: the newest run folder ending in _all; the pair ranges are block indices into
extract_pairs.split_blocks) and keeps only the usable ones: pairs whose comment and reply both have a citation. For every Markdown file
it writes comment_reply_tagging/comment-reply-pairs/<file>.json (the input of the tagging script), an array of {"comment": ..., "reply": ...} in document order (an empty array if the file has no
usable pair). Rules:
  - The comment and the reply are the Markdown text from the start of their first cited block to the end of their last cited block, so
    each is a contiguous piece of the file (line breaks as read in text mode, i.e. \\n) and is checked to occur in it.
  - Embedded base64 images are not in the output: a block containing an image is dropped from a comment or reply, and if that leaves
    separate runs of text, only the longest run is kept (so the text stays contiguous and findable).
  - Pairs are not interleaved: a pair covers the blocks from its first cited block to its last (comment and reply), and no two kept
    pairs overlap, except that several comments answered by one and the same reply are kept together, each with that reply (one
    object per comment, same fields; the comments must lie outside the reply, a pair whose comment and reply are the same block
    stands alone). Such a group is treated as one unit spanning from its first comment to the reply. Of two
    overlapping units the one that ends first is kept (the shorter span on ties). Comment and reply may be the same block.
final_pairs_report.csv has one row per file with the counts, and final_pairs_excluded.csv (both in pair_extraction/) lists every usable pair left out and why.

Run: python pair_extraction/build_final_pairs.py [RUN_DIR]
"""

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
import extract_pairs as ep  # noqa: E402

OUT_DIR = HERE.parent / "comment_reply_tagging" / "comment-reply-pairs"
REPORT_CSV = HERE / "final_pairs_report.csv"
EXCLUDED_CSV = HERE / "final_pairs_excluded.csv"
IMAGE_MARK = "[image]"


def latest_all_run():
    """Return the newest run folder whose name ends in _all."""
    runs = sorted(ep.RUNS_DIR.glob("*_all"), key=lambda p: p.stat().st_mtime)
    if not runs:
        sys.exit(f"no *_all run folder in {ep.RUNS_DIR}")
    return runs[-1]


def block_positions(text, blocks):
    """Return the (start, end) character span of every block in the text, found in order (None for a block that cannot be located)."""
    positions, cursor = [], 0
    for block in blocks:
        start = text.find(block, cursor)
        if start == -1:
            positions.append(None)
        else:
            positions.append((start, start + len(block)))
            cursor = start + len(block)
    return positions


def longest_clean_run(blocks, first, last):
    """Return (first, last) of the longest run of consecutive blocks in [first, last) without an image, or None if every block has one."""
    best, run_start = None, None
    for i in range(first, last + 1):
        clean = i < last and IMAGE_MARK not in blocks[i]
        if clean and run_start is None:
            run_start = i
        if not clean and run_start is not None:
            length = sum(len(b) for b in blocks[run_start:i])
            if best is None or length > best[0]:
                best = (length, run_start, i - 1)
            run_start = None
    return (best[1], best[2]) if best else None


def piece(text, blocks, positions, first, last):
    """Return the text of blocks first..last-1 without images (its longest image-free run), or (None, reason) if there is none."""
    run = longest_clean_run(blocks, first, last)
    if run is None:
        return None, "only images"
    if positions[run[0]] is None or positions[run[1]] is None:
        return None, "block not located in the Markdown"
    return text[positions[run[0]][0]:positions[run[1]][1]].strip(), ""


def span(p):
    """Return the (first, last + 1) block of a pair, covering its comment and its reply."""
    return min(p["comment_start"], p["reply_start"]), max(p["comment_end"], p["reply_end"])


def select_disjoint(pairs):
    """Return (kept, dropped, duplicates): pairs sharing one reply form a unit (kept together, each comment once), and no two kept units overlap in blocks; the unit that ends first wins, the shorter span on ties."""
    groups = {}
    for p in sorted(pairs, key=lambda p: p["comment_start"]):
        apart = p["comment_end"] <= p["reply_start"] or p["comment_start"] >= p["reply_end"]
        groups.setdefault((p["reply_start"], p["reply_end"]) if apart else (p["comment_start"], p["comment_end"], "same blocks"), []).append(p)
    units, duplicates = [], []
    for members in groups.values():
        unit = []
        for p in members:
            if unit and p["comment_start"] < unit[-1]["comment_end"]:
                duplicates.append(p)
            else:
                unit.append(p)
        units.append((min(span(p)[0] for p in unit), max(span(p)[1] for p in unit), unit))
    kept, dropped, last_end = [], [], -1
    for start, end, unit in sorted(units, key=lambda u: (u[1], -u[0])):
        if start >= last_end:
            kept.append((start, unit))
            last_end = end
        else:
            dropped += unit
    return [p for _, unit in sorted(kept, key=lambda k: k[0]) for p in unit], dropped, duplicates


def build_file(stem, run_dir):
    """Return (objects, excluded rows, counts) for one Markdown file from its run pairs."""
    pairs_file = run_dir / "pairs" / f"{stem}.jsonl"
    pairs = [json.loads(line) for line in open(pairs_file, encoding="utf-8")] if pairs_file.exists() else []
    usable = [p for p in pairs if p["comment_start"] is not None and p["reply_start"] is not None]
    original = (ep.MARKDOWN_DIR / f"{stem}.md").read_text(encoding="utf-8")
    text = ep.strip_images(original)
    blocks = ep.split_blocks(text)
    positions = block_positions(text, blocks)
    kept, dropped, duplicates = select_disjoint(usable)
    excluded = [(p, "overlaps another pair (interleaved)") for p in dropped] + [(p, "same reply, overlapping comment") for p in duplicates]
    objects = []
    for p in kept:
        comment, why1 = piece(text, blocks, positions, p["comment_start"], p["comment_end"])
        reply, why2 = piece(text, blocks, positions, p["reply_start"], p["reply_end"])
        if comment and reply and comment in original and reply in original:
            objects.append({"comment": comment, "reply": reply})
        else:
            excluded.append((p, why1 or why2 or "text not found in the Markdown"))
    return objects, excluded, {"usable_pairs": len(usable), "written": len(objects), "interleaved": len(dropped),
                               "duplicate_comment": len(duplicates), "other_excluded": len(excluded) - len(dropped) - len(duplicates)}


def main():
    run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else latest_all_run()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report, excluded_rows = [], []
    for path in sorted(ep.MARKDOWN_DIR.glob("*.md")):
        objects, excluded, counts = build_file(path.stem, run_dir)
        (OUT_DIR / f"{path.stem}.json").write_text(json.dumps(objects, ensure_ascii=False, indent=1), encoding="utf-8")
        report.append({"file": path.stem, **counts})
        excluded_rows += [{"file": path.stem, "reason": why, "comment_blocks": f"{p['comment_start']}-{p['comment_end']}",
                           "reply_blocks": f"{p['reply_start']}-{p['reply_end']}", "comment_label": p["comment_label"]} for p, why in excluded]
    ep.write_csv(REPORT_CSV, report)
    ep.write_csv(EXCLUDED_CSV, excluded_rows)
    print(f"run {run_dir.name}: {len(report)} files, {sum(r['usable_pairs'] for r in report)} usable pairs, "
          f"{sum(r['written'] for r in report)} written, {len(excluded_rows)} excluded")


if __name__ == "__main__":
    main()
