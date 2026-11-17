"""
Converts the author-response PDFs of every file in cleaned_inputs/cleaned_inputs.csv to Markdown with MinerU.

Each PDF is downloaded from the URL in doi_mapping/link_cache.json (the next few downloads run while the current file is
parsed). MinerU's parser reads from a path, so the PDF is written to a temporary folder only while it is parsed and deleted
straight after. The parse result is saved as Markdown and as MinerU's "middle JSON" (page, position and type of every block).

With no arguments it converts every listed file; file names given on the command line (egusphere-2023-84-AR1, or the full
egusphere-2023-84-AR1_file.txt) convert only those files, even if their Markdown exists (useful for trying a few files).
Resume (no arguments): files whose Markdown already exists are skipped.

TIER is MinerU's quality setting (flash < basic < standard < advanced); "advanced" runs the strongest (xhigh) effort. OCR_MODE "auto" keeps the PDF's own text where it is usable and OCRs the rest.

Writes to mineru_conversion/: markdown/<name>.md, middle_json/<name>.json, conversion_log.csv (one row per file), conversion.log

Run: python mineru_conversion/convert_pdfs.py [file name ...]
"""

import csv
import json
import logging
import re
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mineru.parser import parse
from tqdm import tqdm

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "doi_mapping"))
import check_links  # noqa: E402

FILE_LIST = ROOT / "cleaned_inputs" / "cleaned_inputs.csv"
LINK_CACHE = ROOT / "doi_mapping" / "link_cache.json"
MARKDOWN_DIR = HERE / "markdown"
JSON_DIR = HERE / "middle_json"
LOG_CSV = HERE / "conversion_log.csv"
LOG_FILE = HERE / "conversion.log"
LOG_FIELDS = ["file", "status", "pages", "seconds", "markdown_chars", "error"]

TIER = "advanced"
OCR_MODE = "auto"
DOWNLOAD_WORKERS = 3
PREFETCH_FILES = 6
MAX_PDF_BYTES = 150_000_000

logger = logging.getLogger(__name__)


class TqdmHandler(logging.StreamHandler):
    """Logging handler that prints through tqdm so log lines do not break the progress bar."""

    def emit(self, record):
        """Print one formatted log record above the progress bar."""
        tqdm.write(self.format(record))


def listed_files():
    """Return the sorted file names in cleaned_inputs.csv, ignoring blank rows."""
    with open(FILE_LIST, encoding="utf-8-sig", newline="") as f:
        return sorted({row["filename"].strip() for row in csv.DictReader(f) if row["filename"].strip()})


def output_stem(filename):
    """Return the output name for a response file, such as egusphere-2022-79-AR1."""
    return filename.removesuffix("_file.txt")


def resolve_requested(args, files):
    """Return the listed file names matching the command-line names (with or without _file.txt, .txt or .pdf); unknown names are reported and dropped."""
    listed, requested = set(files), []
    for arg in args:
        name = re.sub(r"(_file)?\.(txt|pdf|md)$", "", Path(arg).name) + "_file.txt"
        if name in listed:
            requested.append(name)
        else:
            logger.warning(f"'{arg}' is not in cleaned_inputs.csv, skipping it")
    return requested


def download(filename, info):
    """Download one PDF into memory, checking its size against the link cache; return (filename, bytes or None, error)."""
    if info["size"] > MAX_PDF_BYTES:
        return filename, None, f"PDF larger than {MAX_PDF_BYTES} bytes"
    status, _, body, error = check_links.request(info["url"])
    if status != 200:
        return filename, None, error or f"HTTP {status}"
    if len(body) != info["size"]:
        return filename, None, f"size mismatch: got {len(body)}, expected {info['size']}"
    return filename, body, ""


def log_row(filename, status, pages="", seconds="", chars="", error=""):
    """Return one conversion-log row."""
    return {"file": filename, "status": status, "pages": pages, "seconds": seconds, "markdown_chars": chars, "error": error}


def convert(filename, data):
    """Parse one PDF with MinerU (from a temporary file), save its Markdown and middle JSON, and return its log row."""
    stem = output_stem(filename)
    started = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            pdf = Path(tmp) / f"{stem}.pdf"
            pdf.write_bytes(data)
            result = parse(pdf, tier=TIER, ocr_mode=OCR_MODE, page_range="all")
        markdown = result.markdown()
        (MARKDOWN_DIR / f"{stem}.md").write_text(markdown, encoding="utf-8")
        (JSON_DIR / f"{stem}.json").write_text(result.to_json(), encoding="utf-8")
        return log_row(filename, "ok", len(result.pages), round(time.perf_counter() - started, 1), len(markdown))
    except Exception as e:
        return log_row(filename, "error", seconds=round(time.perf_counter() - started, 1), error=f"{type(e).__name__}: {e}")


def append_log(rows):
    """Append rows to the conversion log CSV, writing the header first if the file is new."""
    new = not LOG_CSV.exists()
    with open(LOG_CSV, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            writer.writeheader()
        writer.writerows(rows)


def main():
    MARKDOWN_DIR.mkdir(exist_ok=True)
    JSON_DIR.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        handlers=[logging.FileHandler(LOG_FILE, encoding="utf-8"), TqdmHandler()])

    cache = json.loads(LINK_CACHE.read_text(encoding="utf-8"))
    files = listed_files()
    named = len(sys.argv) > 1
    selected = resolve_requested(sys.argv[1:], files) if named else files
    missing = [n for n in selected if cache.get(n, {}).get("status") != 200]
    append_log([log_row(n, "no_pdf", error="no downloadable PDF in link cache") for n in missing])
    todo = [n for n in selected if n not in set(missing) and (named or not (MARKDOWN_DIR / f"{output_stem(n)}.md").exists())]
    logger.info(f"{len(selected)} files selected, {len(missing)} without a PDF, {len(todo)} to convert")

    pages_done, failures = 0, 0
    with ThreadPoolExecutor(DOWNLOAD_WORKERS) as pool, tqdm(total=len(todo), unit="file", dynamic_ncols=True) as bar:
        pending = [pool.submit(download, n, cache[n]) for n in todo[:PREFETCH_FILES]]
        for k, name in enumerate(todo):
            bar.set_description(name.removesuffix("_file.txt"))
            _, data, error = pending.pop(0).result()
            if k + PREFETCH_FILES < len(todo):
                pending.append(pool.submit(download, todo[k + PREFETCH_FILES], cache[todo[k + PREFETCH_FILES]]))
            row = convert(name, data) if data is not None else log_row(name, "download_failed", error=error)
            append_log([row])
            pages_done += row["pages"] or 0
            failures += row["status"] != "ok"
            logger.info(f"{k + 1}/{len(todo)} {name}: {row['status']} {row['seconds']} s {row['error']}")
            bar.set_postfix(pages=pages_done, failed=failures)
            bar.update()
    logger.info("Finished. Re-run to retry files that failed (their Markdown does not exist).")


if __name__ == "__main__":
    main()
