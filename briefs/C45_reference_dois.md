# C45 — DOIs for the reference list

Springer asks for DOIs in the reference list where available. `latex/jee-submission/references.bib` (79 entries, all cited) has none. `sn-chicago.bst` prints a `doi` field automatically as `https://doi.org/…`, so the whole task is filling the field.

## Steps

1. Dry run from the repository root (needs internet; Crossref's polite pool wants an e-mail):

       python analysis/add_dois.py latex/jee-submission/references.bib --mailto <your e-mail>

   It prints one line per entry: `MATCH` with the DOI and the Crossref title, `unmatched` with the best candidate and its similarity, or `no result`. Nothing is written.

2. Read the table. The matcher requires title similarity ≥ 0.90, year within ±1 and the first author's surname among the Crossref authors, but Crossref ranks lexically, so check every `MATCH` whose Crossref title or year differs from the .bib, and every entry whose title is short or generic (e.g. `coase1937nature`, `gibrat1931`, `simon1955behavioral`). Resolve any doubtful DOI in a browser before accepting it.

3. For `unmatched` rows with a plausible candidate (similarity 0.75–0.90, often a subtitle or an accent difference), look the paper up on doi.org or the publisher's page and add the DOI by hand. Books, book chapters, working papers, theses and the two Peters blog/preprint items may have none; leave those without.

4. Apply:

       python analysis/add_dois.py latex/jee-submission/references.bib --mailto <your e-mail> --apply

   then add the hand-found DOIs, and run the dry run once more: it should show every remaining entry as `has doi` or as one of the deliberate exceptions.

5. Rebuild (copy `latex/jee-submission` to a scratch directory; `pdflatex; bibtex; pdflatex; pdflatex` on `collaboration-jee`) and check the reference list: every DOI renders as a link, no entry wraps badly, no `\doi` undefined. Spot-check five links in a browser.

6. Commit `references.bib` only (the script is already committed), with a message listing how many DOIs were added by the script, how many by hand, and which entries have none and why. Push to `referee-fixes`.

## Do not

- Change any other field, key, or the entry order.
- Accept a `MATCH` that points at a review, reprint, comment, or a different edition than the one cited.
- Edit the main `latex/references.bib`; only the JEE copy is in scope.
