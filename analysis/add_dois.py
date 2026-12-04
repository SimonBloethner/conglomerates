#!/usr/bin/env python3
"""Add DOIs to a BibTeX file from Crossref.

    python analysis/add_dois.py latex/jee-submission/references.bib --mailto you@example.org
    python analysis/add_dois.py latex/jee-submission/references.bib --mailto you@example.org --apply

Without --apply the script only prints what it would do, as a table: key, year, matched DOI,
the Crossref title and a similarity score. With --apply it writes a `doi = {...}` field into every
entry it matched with high confidence and leaves the others untouched. Entries that already have a
doi are skipped. Books, chapters, working papers and theses often have no DOI; those are listed as
unmatched and are left alone. The review of the list is yours: Crossref returns the best lexical
match, and for short or generic titles it can be a different paper, so read the table before --apply.

Matching rule (all three must hold, or the entry is reported, not written):
  * title similarity >= 0.90 after normalisation (lower case, LaTeX braces and accents removed,
    punctuation stripped), computed with difflib;
  * publication year within one year of the .bib year (Crossref sometimes dates by issue or online);
  * the first author's family name in the .bib appears among the Crossref authors.

Standard library only; one request per entry with a polite pause, so ~80 entries take about a minute.
"""
import argparse
import difflib
import json
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request

API = "https://api.crossref.org/works"


def parse_bib(text):
    """Split into entries; return list of (key, type, body_text, span) in file order."""
    entries = []
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text):
        start = m.start()
        depth, i = 0, m.end() - 1  # position of the '{' after @type
        i = text.index("{", m.start())
        depth = 0
        j = i
        while j < len(text):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        entries.append((m.group(2), m.group(1).lower(), text[start:j + 1], (start, j + 1)))
    return entries


def field(body, name):
    m = re.search(r"\b" + name + r"\s*=\s*(\{(?:[^{}]|\{[^{}]*\})*\}|\"[^\"]*\"|\d+)", body, re.I | re.S)
    if not m:
        return None
    v = m.group(1)
    if v[0] in "{\"":
        v = v[1:-1]
    return v.strip()


def delatex(s):
    s = re.sub(r"\\['\"`^~=.uvHtcdb]\s*\{?(\w)\}?", r"\1", s)   # accents
    s = re.sub(r"\\[a-zA-Z]+\s*", "", s)                         # commands
    s = s.replace("{", "").replace("}", "").replace("--", "-").replace("~", " ")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s


def norm_title(s):
    s = delatex(s or "").lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def first_surname(author_field):
    if not author_field:
        return ""
    first = re.split(r"\s+and\s+", author_field, flags=re.I)[0]
    first = delatex(first)
    if "," in first:
        return first.split(",")[0].strip().lower()
    return first.split()[-1].strip().lower()


def crossref(title, author, year, mailto, rows=4):
    q = {"query.bibliographic": f"{title} {author or ''} {year or ''}".strip(), "rows": rows}
    if mailto:
        q["mailto"] = mailto
    url = API + "?" + urllib.parse.urlencode(q)
    req = urllib.request.Request(url, headers={"User-Agent": f"add_dois.py (mailto:{mailto or 'none'})"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)["message"]["items"]


def item_year(it):
    for k in ("published-print", "published-online", "issued", "created"):
        parts = it.get(k, {}).get("date-parts", [[None]])
        if parts and parts[0] and parts[0][0]:
            return int(parts[0][0])
    return None


def best_match(entry_title, surname, year, items):
    nt = norm_title(entry_title)
    best = None
    for it in items:
        ct = norm_title(" ".join(it.get("title", [])))
        if not ct:
            continue
        sim = difflib.SequenceMatcher(None, nt, ct).ratio()
        cy = item_year(it)
        yr_ok = year is None or cy is None or abs(cy - year) <= 1
        fams = [delatex(a.get("family", "")).lower() for a in it.get("author", [])]
        au_ok = (not surname) or any(surname in f or f in surname for f in fams if f)
        cand = (sim, yr_ok and au_ok, it.get("DOI"), " ".join(it.get("title", [])), cy)
        if best is None or cand[0] > best[0]:
            best = cand
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bib")
    ap.add_argument("--mailto", default="", help="your e-mail; Crossref's polite pool is faster and more reliable")
    ap.add_argument("--apply", action="store_true", help="write matched DOIs into the file")
    ap.add_argument("--threshold", type=float, default=0.90)
    ap.add_argument("--sleep", type=float, default=0.6)
    a = ap.parse_args()

    text = open(a.bib, encoding="utf-8").read()
    entries = parse_bib(text)
    print(f"{len(entries)} entries in {a.bib}\n")
    print(f"{'key':34} {'year':>4}  {'sim':>4}  {'status':10} doi / crossref title")
    print("-" * 120)
    inserts = []
    n_have = n_match = n_low = n_none = 0
    for key, typ, body, (s, e) in entries:
        if field(body, "doi"):
            n_have += 1
            print(f"{key:34} {field(body,'year') or '':>4}  {'':>4}  {'has doi':10} {field(body,'doi')}")
            continue
        title = field(body, "title")
        year = field(body, "year")
        year = int(re.sub(r"\D", "", year)) if year and re.search(r"\d{4}", year) else None
        surname = first_surname(field(body, "author") or field(body, "editor"))
        try:
            items = crossref(delatex(title or ""), surname, year, a.mailto)
        except Exception as ex:  # network, 429, …
            print(f"{key:34} {year or '':>4}  {'':>4}  {'ERROR':10} {ex}")
            time.sleep(a.sleep * 4)
            continue
        time.sleep(a.sleep)
        best = best_match(title, surname, year, items)
        if best is None:
            n_none += 1
            print(f"{key:34} {year or '':>4}  {'':>4}  {'no result':10}")
            continue
        sim, ok, doi, ctitle, cy = best
        if sim >= a.threshold and ok and doi:
            n_match += 1
            status = "MATCH"
            inserts.append((s, e, body, doi))
        else:
            n_low += 1
            status = "unmatched"
        print(f"{key:34} {year or '':>4}  {sim:4.2f}  {status:10} {doi or ''}  |  {ctitle[:60]} ({cy})")

    print("-" * 120)
    print(f"already had a doi: {n_have}   matched: {n_match}   unmatched (check by hand): {n_low}   no result: {n_none}")

    if a.apply and inserts:
        # insert "  doi = {...}," after the opening line of each matched entry, back to front
        out = text
        for s, e, body, doi in sorted(inserts, key=lambda t: -t[0]):
            head_end = out.index(",", s) + 1          # after "@type{key,"
            out = out[:head_end] + f"\n  doi       = {{{doi}}}," + out[head_end:]
        open(a.bib, "w", encoding="utf-8").write(out)
        print(f"\nwrote {len(inserts)} doi fields to {a.bib}")
    elif inserts:
        print("\n(dry run; rerun with --apply to write the MATCH rows)")


if __name__ == "__main__":
    sys.exit(main())
