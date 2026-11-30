"""Clause-aware (structure-based) chunking — the core of this project.

Contracts are already split into clauses by the lawyers who wrote them:

    ARTICLE VI  MISCELLANEOUS
    6.8   Notices. All notices under this Agreement ...
    6.9   Governing Law. This Agreement is to be construed ...

So instead of cutting every N tokens, we:
  1. DETECT heading lines (ARTICLE / Section / 6.9 / 1  TERM / ALL-CAPS titles)
  2. SPLIT the text at those headings -> one segment per clause
  3. BUILD a heading path for each segment, e.g. "Article VI Miscellaneous > 6.9 Governing Law"
  4. MERGE tiny segments (a heading alone, a table-of-contents line) into the next one
  5. SPLIT oversized clauses (> max tokens) recursively, keeping the same heading path
  6. FALL BACK to recursive splitting for documents without detectable structure

This is the "AST-based" idea from code chunking, applied to legal documents:
the heading hierarchy is the document's syntax tree.
"""

import re
from collections import Counter
from dataclasses import dataclass

from legal_contract_clause_search.chunking.base import Chunker, Span, split_recursive

_ARTICLE = re.compile(r"^[ \t]*(?:ARTICLE|Article)[ \t]+([IVXLC]+|\d+)\b[ \t.:\-]*(.*)$")
_SECTION = re.compile(r"^[ \t]*(?:SECTION|Section)[ \t]+(\d+(?:\.\d+)*)\.?[ \t]*(.*)$")
# "6.9  Governing Law. ..." / "1    TERM" / "12.2(a) ..." — at most 2 digits per level,
# followed by a capital letter / quote / bracket, so "2010 revenue" or "30 days" don't match.
_NUMBERED = re.compile(r"^[ \t]*(\d{1,2}(?:\.\d{1,2}){0,3})[.)]?[ \t]+(?=[A-Z\"(])(.*)$")
# A short line in ALL CAPS on its own, e.g. "GOVERNING LAW" or "RECITALS".
_CAPS = re.compile(r"^[ \t]*([A-Z][A-Z0-9&,'\-/() ]{3,70})[ \t]*$")

_MIN_HEADINGS = 3     # fewer than this -> treat the document as unstructured

# ALL-CAPS lines that are cover-page / signature / redaction boilerplate, not section titles.
_CAPS_BOILERPLATE = ("CONFIDENTIAL", "EXECUTION COPY", "EXECUTION VERSION", "IN WITNESS WHEREOF",
                     "MULTIPLIED BY", "BETWEEN", "BY AND BETWEEN", "AND", "SIGNATURE PAGE")
_CAPS_REPEAT = 3      # the same ALL-CAPS line 3+ times in one contract = running page header/footer
# Words allowed in lower case inside a heading title ("Limitation of Liability", "Term and termination").
_TITLE_SMALL = {"a", "an", "and", "or", "of", "the", "to", "for", "in", "on", "by", "with", "as", "at",
                "from", "under", "upon", "its", "their", "this", "non"}


@dataclass
class _Heading:
    pos: int          # char position where the heading line starts
    level: int        # 0 = article, 1 = top section, 2 = sub-section ...
    label: str


def _short_title(rest: str) -> str:
    """'Governing Law. This Agreement is ...' -> 'Governing Law' (max 60 chars)."""
    title = re.split(r"\.(?:\s|$)", rest.strip(), maxsplit=1)[0]
    title = re.sub(r"\s+", " ", title).strip(" .:-")
    return title[:60]


def _looks_like_title(title: str) -> bool:
    """'Governing Law' / 'Right of Option' -> True;  'Except as otherwise set forth in this' -> False.

    A title has at most one lower-case content word; a sentence has many.
    """
    words = re.findall(r"[A-Za-z][A-Za-z'\-]*", title)
    lower = [w for w in words if w[0].islower() and w.lower() not in _TITLE_SMALL]
    return len(lower) <= 1


def _ends_mid_sentence(line: str) -> bool:
    """True if the line breaks off mid-sentence, so the NEXT line is its continuation, e.g.
    '... the Licensee shall be bound as to the' + '3 Months after notice the term ends'."""
    line = line.rstrip()
    return bool(line) and (line[-1].isalpha() or line.endswith(","))


def _is_boilerplate_caps(text: str) -> bool:
    t = re.sub(r"\s+", " ", text).strip(" .:")
    return any(t == b or t.startswith(b + " ") for b in _CAPS_BOILERPLATE)


def find_headings(text: str) -> list[_Heading]:
    """Heading lines, with three guards against lines that only LOOK like headings (review issue #4):

    1. A numbered line right after a line that stops mid-sentence is a wrapped sentence, not a heading.
    2. A numbered clause without a real title ('3.1 Except as otherwise ...') still starts a new
       clause, but is labelled by its number only ('3.1'), not by the first words of the sentence.
    3. ALL-CAPS boilerplate ('CONFIDENTIAL', 'EXECUTION VERSION', 'IN WITNESS WHEREOF') and running
       page headers (the same caps line 3+ times) are not headings.
    """
    lines = text.splitlines(keepends=True)
    caps_counts = Counter(re.sub(r"\s+", " ", ln).strip() for ln in lines if _CAPS.match(ln.rstrip("\r\n")))
    headings = []
    pos = 0
    prev_line, prev_was_heading = "", False
    for line in lines:
        stripped = line.rstrip("\r\n")
        found: _Heading | None = None
        if m := _ARTICLE.match(stripped):
            label = f"Article {m.group(1)} {_short_title(m.group(2))}".strip()
            found = _Heading(pos, 0, label)
        elif m := _SECTION.match(stripped):
            num = m.group(1)
            found = _Heading(pos, num.count(".") + 1, f"Section {num} {_short_title(m.group(2))}".strip())
        elif m := _NUMBERED.match(stripped):
            if not (_ends_mid_sentence(prev_line) and not prev_was_heading):          # guard 1
                num, title = m.group(1), _short_title(m.group(2))
                label = f"{num} {title}" if _looks_like_title(title) else num        # guard 2
                found = _Heading(pos, num.count(".") + 1, label)
        elif (m := _CAPS.match(stripped)) and sum(c.isalpha() for c in m.group(1)) >= 4:
            caps = re.sub(r"\s+", " ", m.group(1)).strip()
            if not _is_boilerplate_caps(caps) and caps_counts[re.sub(r"\s+", " ", stripped).strip()] < _CAPS_REPEAT:
                found = _Heading(pos, 1, caps[:60])                                  # guard 3
        if found:
            headings.append(found)
        # a blank line resets it; a heading-ONLY line ("11.0  Termination") may end without punctuation,
        # but a heading followed by body text on the same line can still wrap mid-sentence
        prev_line, prev_was_heading = stripped, found is not None and len(stripped.strip()) <= 60
        pos += len(line)
    return headings


class ClauseChunker(Chunker):
    name = "clause"

    def split(self, text: str) -> list[Span]:
        headings = find_headings(text)
        if len(headings) < _MIN_HEADINGS:
            return [Span(a, b) for a, b in split_recursive(text, 0, len(text), self.max_tokens, self.counter)]

        # --- 2 + 3: one segment per heading, with a heading path ------------------
        segments: list[Span] = []
        if headings[0].pos > 0:
            segments.append(Span(0, headings[0].pos, "Preamble"))
        stack: list[_Heading] = []
        for i, h in enumerate(headings):
            while stack and stack[-1].level >= h.level:
                stack.pop()
            stack.append(h)
            end = headings[i + 1].pos if i + 1 < len(headings) else len(text)
            segments.append(Span(h.pos, end, " > ".join(s.label for s in stack)))

        # --- 4: merge heading-only fragments forward --------------------------------
        # Only fragments with (almost) no body are merged: "7. NEW PRODUCTS." or a
        # table-of-contents line. A short but COMPLETE clause such as
        # "6.9 Governing Law. This Agreement is construed under Illinois law." (~30 tokens)
        # must stay on its own — merging it into section 7 would mislabel it.
        min_tokens = self.settings.chunk_min_tokens
        sizes = self.counter.count_batch([text[s.start:s.end] for s in segments])
        merged: list[tuple[Span, int]] = []
        for seg, n in zip(segments, sizes):
            if merged:
                prev, prev_n = merged[-1]
                if prev_n < min_tokens and prev_n + n <= self.max_tokens:
                    # the body's path already contains the parent heading,
                    # e.g. "7 NEW PRODUCTS > 7.1 Right of Option"
                    merged[-1] = (Span(prev.start, seg.end, seg.section_path), prev_n + n)
                    continue
            merged.append((seg, n))
        # a fragment at the very end joins the previous chunk
        if len(merged) > 1 and merged[-1][1] < min_tokens:
            last, last_n = merged.pop()
            prev, prev_n = merged[-1]
            if prev_n + last_n <= self.max_tokens:
                merged[-1] = (Span(prev.start, last.end, prev.section_path), prev_n + last_n)
            else:
                merged.append((last, last_n))

        # --- 5: split oversized clauses, keeping their heading path -----------------
        spans: list[Span] = []
        for seg, n in merged:
            if n <= self.max_tokens:
                spans.append(seg)
            else:
                for a, b in split_recursive(text, seg.start, seg.end, self.max_tokens, self.counter):
                    spans.append(Span(a, b, seg.section_path))
        return spans
