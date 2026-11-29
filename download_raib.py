"""Download a small RAIB report corpus using the public GOV.UK Search and Content APIs.

Run from the root of the raib-rag-assistant repo:
    python download_raib.py

Creates:
    data/pdfs/<report-no>_<place>.pdf   one main report PDF per entry
    data/metadata.jsonl                 one JSON record per report (for chunk metadata later)
"""
import json
import re
import time
from pathlib import Path

import requests

BASE = "https://www.gov.uk"
HEADERS = {"User-Agent": "raib-rag-assistant (personal learning project)"}
OUT = Path("data/pdfs")
META = Path("data/metadata.jsonl")

# (search query, text the report title must contain, group)
CORPUS = [
    ("Carmont",                            "Carmont",            "weather"),
    ("Corby washed out cutting",           "Corby",              "weather"),
    ("Haddiscoe",                          "Haddiscoe",          "weather"),
    ("Grange-over-Sands",                  "Grange-over-Sands",  "weather"),
    ("Loch Eilt",                          "Loch Eilt",          "weather"),
    ("Watford landslip derailment",        "Watford",            "weather"),
    ("Baildon",                            "Baildon",            "weather"),
    ("Lamington viaduct",                  "Lamington",          "weather"),
    ("Embankment failure Knockmore",       "Embankment failure near Knockmore", "weather"),
    ("Knockmore Junction collision",       "Knockmore Junction", "distractor"),
    ("Class investigation into landslips", "landslips",          "weather"),
    ("Audenshaw",                          "Audenshaw",          "distractor"),
    ("London Gateway",                     "London Gateway",     "distractor"),
    ("Kirkby buffer stop",                 "Kirkby",             "distractor"),
    ("Sileby Junction",                    "Sileby",             "distractor"),
    ("Ramsden Bellhouse",                  "Ramsden Bellhouse",  "distractor"),
    ("Strood on-track machines",           "Strood",             "distractor"),
    ("Lady Howard",                        "Lady Howard",        "distractor"),
    ("Port Glasgow",                       "Port Glasgow",       "distractor"),
]

# Attachments that are not the main report
SKIP_WORDS = ("synopsis", "high resolution", "recommendation response", "summary")


def find_report(query, must_contain):
    """Return the first full investigation report whose title contains must_contain."""
    r = requests.get(
        f"{BASE}/api/search.json",
        params={"q": query, "filter_format": "raib_report", "count": 20, "fields": "title,link"},
        headers=HEADERS, timeout=30,
    )
    r.raise_for_status()
    for res in r.json()["results"]:
        title = res["title"]
        # Full reports are titled "Report NN/YYYY: ..."; this skips interim reports and updates
        if title.startswith("Report ") and must_contain.lower() in title.lower():
            return res
    return None


def main_pdf(link):
    """Fetch the report's content record and pick its main PDF attachment."""
    r = requests.get(f"{BASE}/api/content{link}", headers=HEADERS, timeout=30)
    r.raise_for_status()
    record = r.json()
    pdfs = [
        a for a in record.get("details", {}).get("attachments", [])
        if a.get("content_type") == "application/pdf"
        and not any(w in a.get("title", "").lower() for w in SKIP_WORDS)
    ]
    return record, (pdfs[0] if pdfs else None)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records, problems = [], []

    for query, must_contain, group in CORPUS:
        hit = find_report(query, must_contain)
        if not hit:
            problems.append(f"No full report found for '{query}'")
            continue

        record, pdf = main_pdf(hit["link"])
        if not pdf:
            problems.append(f"No main PDF for '{hit['title']}'")
            continue

        m = re.search(r"Report (\d{2})/(\d{4})", hit["title"])
        report_no = f"{m.group(1)}-{m.group(2)}" if m else "unknown"
        slug = re.sub(r"[^a-z0-9]+", "-", must_contain.lower()).strip("-")
        path = OUT / f"{report_no}_{slug}.pdf"

        if not path.exists():
            pdf_bytes = requests.get(pdf["url"], headers=HEADERS, timeout=120)
            pdf_bytes.raise_for_status()
            path.write_bytes(pdf_bytes.content)

        meta = record.get("details", {}).get("metadata", {})
        records.append({
            "report_no": report_no,
            "title": hit["title"],
            "group": group,
            "date_of_occurrence": meta.get("date_of_occurrence"),
            "railway_type": meta.get("railway_type"),
            "report_type": meta.get("report_type"),
            "source_page": BASE + hit["link"],
            "pdf_url": pdf["url"],
            "file": str(path),
        })
        print(f"OK  [{group:10s}] {hit['title']}  ->  {path.name}")
        time.sleep(0.5)  # be polite to GOV.UK

    with META.open("w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    print(f"\n{len(records)} reports saved, metadata in {META}")
    for p in problems:
        print("CHECK:", p)


if __name__ == "__main__":
    main()
