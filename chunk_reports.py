"""Stage 1, steps 1.4b + 1.5: tidy page furniture, then chunk the cleaned RAIB reports.

Run from the root of the raib-rag-assistant repo:
    python chunk_reports.py                                     # all reports -> chunks.jsonl
    python chunk_reports.py 07-2023_haddiscoe 02-2022_carmont   # a trial on some reports -> chunks_trial.jsonl

Reads:   data/clean/<report>.md      (body text from step 1.4)
         data/metadata.jsonl         (report number, title, date, group ...)
Writes:  data/chunks/chunks.jsonl    (one JSON record per chunk)

Design (agreed in session):
  - Page header/footer blocks ("Report 07/2023 Haddiscoe / July 2023 / 7") are removed;
    the page number is kept as metadata, not as text.
  - Figure OCR text (<!-- Start of picture text --> ...) is removed; figure captions stay.
  - Section path built from a heading STACK: "Analysis > Identification of causal factors".
  - Numbered RAIB paragraphs are never split; a chunk never crosses a section boundary.
  - Consecutive paragraphs are grouped up to MAX_TOKENS, counted with the embedding
    model's own tokenizer so no chunk exceeds its 512-token input limit.
  - Each chunk starts with a contextual header: report, date, section path, paragraphs.
"""
import json
import re
import sys
from pathlib import Path

CLEAN_DIR = Path("data/clean")
CHUNK_DIR = Path("data/chunks")
META_FILE = Path("data/metadata.jsonl")
EMBED_MODEL = "BAAI/bge-small-en-v1.5"   # the embedding model the chunks must fit
EMBED_LIMIT = 512  # that model reads at most 512 tokens; anything beyond is silently cut off
MAX_TOKENS = 380   # target body size when grouping paragraphs (header adds ~30-60 tokens)
HARD_MAX = 440     # a single paragraph above this is split, so body + header stays under EMBED_LIMIT
SEP = " › "        # section path separator

MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
RE_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
RE_REPORT_LINE = re.compile(r"^Report \d{2}/\d{4}\b")
RE_MONTH_LINE = re.compile(rf"^(v\d+\s+)?({MONTHS}) \d{{4}}$")   # optional version prefix, e.g. "v2 February 2024"
RE_NUMBER_LINE = re.compile(r"^\d{1,3}$")
RE_PICTURE = re.compile(r"<!-- Start of picture text -->.*?<!-- End of picture text -->", re.S)
RE_MARKER = re.compile(r"^<!-- page-end (\d+) -->$")
RE_STRAY = re.compile(rf"^(This page is intentionally left blank|Report \d{{2}}/\d{{4}}|\d{{1,3}} ({MONTHS}) \d{{4}})$", re.I)
# Lettered / roman sub-items inside a paragraph: "- a)", "a.", "   - ii." ...
RE_SUBITEM = re.compile(r"^\s*(?:[-*]\s+)?\(?(?:[a-z]|[ivx]{1,4})[.)]\s")
# A numbered paragraph: optional bullet, optional bold, 1-3 digit number, then text.
RE_PARA = re.compile(r"^(?:[-*]\s+)?(\*\*)?(\d{1,3})(?:\*\*)?\s+\S")


# Count tokens with the embedding model's OWN tokenizer, so every chunk truly fits its limit.
# Falls back to a rough estimate (1 token ~ 4 characters) if the tokenizer can't be loaded.
try:
    from transformers import AutoTokenizer
    _TOK = AutoTokenizer.from_pretrained(EMBED_MODEL)
    _TOK.model_max_length = 1_000_000          # we only count tokens here; silence length warnings
    TOKEN_COUNTER = f"{EMBED_MODEL} tokenizer"

    def ntok(text):
        return len(_TOK.encode(text, add_special_tokens=True))
except Exception:
    TOKEN_COUNTER = "estimate (characters / 4)"

    def ntok(text):
        return len(text) // 4


def plain(text):
    """Heading text without markdown/HTML formatting."""
    return re.sub(r"<[^>]+>|\*\*|(?<!\w)_|_(?!\w)", "", text).strip()


def tidy(text):
    """Light clean-up of chunk body text."""
    text = re.sub(r"<sup>.*?</sup>", "", text)          # footnote markers
    text = text.replace("**", "").replace("<br>", " ")
    text = re.sub(r"\n{3,}", "\n\n", text)               # consistent blank lines
    return text.strip()


# ---------- Step 1.4b: page furniture ----------

def strip_page_furniture(md):
    """Replace each 'Report NN/YYYY Place' + month-year + page-number block with a page marker."""
    lines = md.splitlines()
    filled = [i for i, line in enumerate(lines) if line.strip()]
    drop, markers = set(), {}
    for k, i in enumerate(filled):
        if not RE_REPORT_LINE.match(lines[i].strip()):
            continue
        # Month and page number may both follow the report line, or sit one either side of it.
        for window in (filled[k + 1:k + 3], filled[max(k - 1, 0):k] + filled[k + 1:k + 2]):
            following = [lines[j].strip() for j in window]
            if len(following) < 2:
                continue
            kinds = {"month" if RE_MONTH_LINE.match(x) else "num" if RE_NUMBER_LINE.match(x) else "other"
                     for x in following}
            if kinds == {"month", "num"}:
                page = next(x for x in following if RE_NUMBER_LINE.match(x))
                drop.update([i] + window)
                markers[i] = f"<!-- page-end {page} -->"
                break
    kept = [markers.get(i, line) for i, line in enumerate(lines) if i not in drop or i in markers]
    kept = [line for line in kept if not RE_STRAY.match(line.strip())]   # odd layouts, blank pages
    return "\n".join(kept)


# ---------- Step 1.5: units -> chunks ----------

def parse_units(md, title_core):
    """Split a report into units: one numbered paragraph, or one unnumbered prose paragraph.
    Each unit carries its section path (from the heading stack) and its pages."""
    lines = md.splitlines()

    # The footer block comes at the END of a page, so a line's page = the next marker below it.
    page_of, nxt = [None] * len(lines), None
    for i in range(len(lines) - 1, -1, -1):
        m = RE_MARKER.match(lines[i].strip())
        if m:
            nxt = int(m.group(1))
        page_of[i] = nxt

    units, stack = [], []
    state = {"cur": None, "last_para": 0, "last_rec": 0, "skipping": False}

    def flush():
        cur = state["cur"]
        if cur and "".join(cur["lines"]).strip():
            units.append(cur)
        state["cur"] = None

    def new_unit(para=None, key=False, rec=None):
        flush()
        state["cur"] = {"path": SEP.join(t for _, t in stack) or "(front matter)",
                        "para": para, "key": key, "rec": rec, "lines": [], "pages": set()}

    def in_recommendations():
        return any(t.lower().startswith("recommendations") for _, t in stack)

    def is_next_para(n):
        # Paragraph numbers only ever go up, in small steps. This rejects recommendation
        # numbers ("1", "2" ...) and stray numbers that are not paragraph starts.
        return state["last_para"] < n <= state["last_para"] + 3

    for i, raw in enumerate(lines):
        line, s = raw.rstrip(), raw.strip()
        if RE_MARKER.match(s):
            continue

        h = RE_HEADING.match(s)
        if h:
            level, text = len(h.group(1)), plain(h.group(2))
            m = RE_PARA.match(text)
            if m and not state["skipping"] and is_next_para(int(m.group(2))):
                # A numbered paragraph styled as a heading = one of RAIB's key findings.
                state["last_para"] = int(m.group(2))
                new_unit(state["last_para"], key=True)
                state["cur"]["lines"].append(text)
                if page_of[i]:
                    state["cur"]["pages"].add(page_of[i])
                continue
            flush()
            state["skipping"] = text.lower() == "rail accident report"   # title-page block
            if state["skipping"] or (title_core and text.lower().startswith(title_core)):
                continue                                                  # report title: not a section
            while stack and stack[-1][0] >= level:                        # close same-or-deeper levels
                stack.pop()
            stack.append((level, text))
            continue

        if state["skipping"]:
            continue
        if not s:
            if state["cur"] and state["cur"]["para"] is None and state["cur"]["rec"] is None:
                flush()      # unnumbered prose: each paragraph is its own unit
            continue

        m = RE_PARA.match(s)
        if m and is_next_para(int(m.group(2))):
            state["last_para"] = int(m.group(2))
            new_unit(state["last_para"], key=bool(m.group(1)))
        elif m and in_recommendations() and int(m.group(2)) == state["last_rec"] + 1:
            # In the Recommendations section, "1", "2" ... number RAIB's recommendations.
            state["last_rec"] = int(m.group(2))
            new_unit(rec=state["last_rec"])
        elif state["cur"] is None:
            new_unit()
        state["cur"]["lines"].append(line)
        if page_of[i]:
            state["cur"]["pages"].add(page_of[i])

    flush()
    return units, state["last_para"]


def _pack(blocks, first, cont, joiner):
    """Greedy packing of blocks into parts of up to MAX_TOKENS.
    `first` starts part 1, `cont` starts every later part (the repeated lead-in)."""
    parts, cur, base = [], first, first
    for b in blocks:
        if cur != base and ntok(cur) + ntok(b) > MAX_TOKENS:
            parts.append(cur)
            cur = base = cont
        cur = f"{cur}{joiner}{b}".strip() if cur else b
    parts.append(cur)
    return parts


def _by_sentences(text, cont="(continued)"):
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z‘“(>-])", text)
    return _pack(sentences, "", cont, " ")


def _split_text(body):
    """Split over-long prose into parts of up to MAX_TOKENS.
    Prefer the paragraph's own sub-items (a, b, c ...), repeating the lead-in sentence on each
    later part so it still makes sense alone. Otherwise split at sentence boundaries."""
    if ntok(body) <= HARD_MAX:
        return [body]
    lines = body.splitlines()
    starts = [i for i, line in enumerate(lines) if RE_SUBITEM.match(line)]
    lead = "\n".join(lines[:starts[0]]).strip() if starts else ""
    if len(starts) >= 2 and ntok(lead) <= MAX_TOKENS // 2:
        blocks = ["\n".join(lines[a:b]).strip() for a, b in zip(starts, starts[1:] + [len(lines)])]
        parts = _pack(blocks, lead, f"{lead} (continued)", "\n")
    else:
        parts = _by_sentences(body)
    # A single sub-item can itself be too long: split that part again by sentences.
    out = []
    for p in parts:
        out += _by_sentences(p) if ntok(p) > HARD_MAX else [p]
    return out


RE_TABLE_SEP = re.compile(r"^\|?(\s*:?-{3,}:?\s*\|)+\s*:?-{0,}:?\s*$")


def _split_table(run):
    """Split a markdown table by rows, repeating the column header on every part,
    so each part is still a readable table on its own."""
    text = "\n".join(run)
    if ntok(text) <= MAX_TOKENS:
        return [text]
    header = run[:2] if len(run) > 1 and RE_TABLE_SEP.match(run[1].strip()) else run[:1]
    head = "\n".join(header)
    return _pack(run[len(header):], head, head, "\n")


def split_long(body):
    """Split one over-long unit into parts of up to MAX_TOKENS.
    Tables are split by rows (header repeated); prose by sub-items, then sentences."""
    if ntok(body) <= HARD_MAX:
        return [body]
    runs, cur, cur_is_table = [], [], None
    for line in body.splitlines():                     # separate table runs from text runs
        is_table = line.lstrip().startswith("|")
        if cur and is_table != cur_is_table:
            runs.append((cur_is_table, cur))
            cur = []
        cur.append(line)
        cur_is_table = is_table
    if cur:
        runs.append((cur_is_table, cur))
    if not any(is_table for is_table, _ in runs):
        return _split_text(body)
    pieces = []
    for is_table, run in runs:
        text = "\n".join(run).strip()
        if not text:
            continue
        if is_table:
            pieces += _split_table(run)
        else:
            pieces += _split_text(text) if ntok(text) > HARD_MAX else [text]
    return _pack(pieces, "", "", "\n")                   # re-join small neighbours


def build_chunks(units, meta, report_no):
    """Group consecutive units in the same section up to MAX_TOKENS, then add headers and metadata."""
    groups, cur = [], None
    for u in units:
        for body in split_long(tidy("\n".join(u["lines"]))):   # long paragraphs -> parts
            if not body:
                continue
            t = ntok(body)
            if cur and (u["path"] != cur["path"] or cur["tokens"] + t > MAX_TOKENS):
                groups.append(cur)
                cur = None
            if cur is None:
                cur = {"path": u["path"], "bodies": [], "paras": [], "recs": [], "pages": set(),
                       "key": False, "tokens": 0}
            cur["bodies"].append(body)
            cur["tokens"] += t
            if u["para"]:
                cur["paras"].append(u["para"])
            if u["rec"]:
                cur["recs"].append(u["rec"])
            cur["pages"] |= u["pages"]
            cur["key"] = cur["key"] or u["key"]
    if cur:
        groups.append(cur)

    records = []
    for n, g in enumerate(groups, 1):
        paras = sorted(set(g["paras"]))          # a split paragraph appears once
        para_txt = (f"paragraphs {paras[0]}–{paras[-1]}" if len(paras) > 1
                    else f"paragraph {paras[0]}" if paras else "")
        recs = sorted(set(g["recs"]))
        if recs:
            rec_txt = (f"recommendations {recs[0]}–{recs[-1]}" if len(recs) > 1
                       else f"recommendation {recs[0]}")
            para_txt = f"{para_txt} · {rec_txt}" if para_txt else rec_txt
        when = f" (occurred {meta['date_of_occurrence']})" if meta.get("date_of_occurrence") else ""
        header = f"{meta['title']}{when}\nSection: {g['path']}" + (f" · {para_txt}" if para_txt else "")
        body = "\n\n".join(g["bodies"])
        records.append({
            "chunk_id": f"{report_no}-{n:03d}",
            "report_no": report_no,
            "title": meta["title"],
            "group": meta.get("group"),
            "date_of_occurrence": meta.get("date_of_occurrence"),
            "railway_type": meta.get("railway_type"),
            "source_page": meta.get("source_page"),
            "section_path": g["path"],
            "top_section": g["path"].split(SEP)[0],
            "is_conclusions": "conclusion" in g["path"].lower(),
            "key_finding": g["key"],
            "para_start": paras[0] if paras else None,
            "para_end": paras[-1] if paras else None,
            "recommendations": recs,
            "pages": sorted(g["pages"]),
            "n_tokens": ntok(header + body),
            "text": f"{header}\n\n{body}",   # what gets embedded and shown to Claude
            "body": body,                      # the report text alone
        })
    return records


def main(only=None):
    meta = {Path(r["file"]).stem: r for r in map(json.loads, META_FILE.read_text().splitlines())}
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)

    all_records = []
    print(f"Token counts: {TOKEN_COUNTER}\n")
    print(f"{'report':45s} {'paras':>5s} {'chunks':>6s} {'avg_tok':>7s} {'max_tok':>7s} "
          f"{'oversize':>8s} {'leftover':>8s}")
    for f in sorted(CLEAN_DIR.glob("*.md")):
        if f.stem not in meta:
            continue                                   # skips anything that is not a report body
        if only and f.stem not in only:
            continue                                   # trial run: only the reports named
        m = meta[f.stem]
        md = RE_PICTURE.sub("", f.read_text())
        md = strip_page_furniture(md)
        title_core = m["title"].split(":", 1)[-1].strip().lower()
        units, last_para = parse_units(md, title_core)
        recs = build_chunks(units, m, f.stem)

        sizes = [r["n_tokens"] for r in recs]
        oversize = sum(s > EMBED_LIMIT for s in sizes)     # would be truncated when embedded
        leftover = sum(1 for r in recs for line in r["body"].splitlines()
                       if RE_REPORT_LINE.match(line.strip()))
        print(f"{f.stem:45s} {last_para:5d} {len(recs):6d} {sum(sizes) // max(len(recs), 1):7d} "
              f"{max(sizes, default=0):7d} {oversize:8d} {leftover:8d}")
        all_records += recs

    out = CHUNK_DIR / ("chunks_trial.jsonl" if only else "chunks.jsonl")
    with out.open("w") as fh:
        for r in all_records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n{len(all_records)} chunks, ~{sum(r['n_tokens'] for r in all_records):,} tokens -> {out}")


if __name__ == "__main__":
    main(set(sys.argv[1:]) or None)
