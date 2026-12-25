"""In-text citations, reference lists and BibTeX in the supported styles."""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from services.academic import family_name
from services.manuscript import CITATION, cited_numbers

STYLES = ("APA", "IEEE", "Harvard", "Springer")
NUMBERED = {"IEEE", "Springer"}


def _split(author: str) -> tuple[str, str]:
    family, _, given = author.partition(",")
    return family.strip(), given.strip()


def _initials(given: str, separator: str, dot: str = ".") -> str:
    parts = ["-".join(p[0].upper() + dot for p in word.split("-") if p) for word in given.replace(".", ". ").split()]
    return separator.join(parts)


class Citations:
    """Formats the citations of one manuscript. Numbering follows order of first appearance."""

    def __init__(self, style: str, text: str, papers: dict[int, Any]) -> None:
        if style not in STYLES:
            raise ValueError(f"Citation style must be one of {', '.join(STYLES)}.")
        self.style, self.papers = style, papers
        self.order = [n for n in cited_numbers(text) if n in papers]
        self.position = {n: i for i, n in enumerate(self.order, 1)}
        self.suffix: dict[int, str] = {}
        groups: dict[tuple, list[int]] = defaultdict(list)
        for n in self.order:
            groups[(self._names(papers[n]), papers[n].year)].append(n)
        for members in groups.values():
            if len(members) > 1:
                for i, n in enumerate(sorted(members, key=lambda k: papers[k].title.lower())):
                    self.suffix[n] = chr(97 + i) if i < 26 else f"-{i}"

    def _names(self, paper: Any) -> str:
        names = [family_name(a) for a in paper.authors]
        if not names:
            return '"' + " ".join(paper.title.split()[:4]) + '"'
        if len(names) == 1:
            return names[0]
        if len(names) == 2:
            return f"{names[0]} {'&' if self.style == 'APA' else 'and'} {names[1]}"
        return f"{names[0]} et al."

    def _year(self, number: int) -> str:
        return f"{self.papers[number].year or 'n.d.'}{self.suffix.get(number, '')}"

    def in_text(self, text: str) -> str:
        def replace(match: re.Match) -> str:
            found = [int(n) for n in re.findall(r"\d+", match.group(1))]
            known = [n for n in found if n in self.position]
            if len(known) != len(found):
                return "[UNRESOLVED CITATION]"
            if self.style in NUMBERED:
                values = sorted({self.position[n] for n in known})
                return ", ".join(f"[{v}]" for v in values) if self.style == "IEEE" else f"[{', '.join(map(str, values))}]"
            join = ", " if self.style == "APA" else " "
            parts = [f"{self._names(self.papers[n])}{join}{self._year(n)}" for n in dict.fromkeys(known)]
            return f"({'; '.join(sorted(parts))})"

        return CITATION.sub(replace, text)

    def reference_list(self) -> list[str]:
        """Markdown entries. Unknown details are left out, never guessed."""
        if self.style in NUMBERED:
            return [f"[{i}] {self._entry(n)}" if self.style == "IEEE" else f"{i}. {self._entry(n)}"
                    for i, n in enumerate(self.order, 1)]
        return [self._entry(n) for n in sorted(self.order, key=lambda n: (
            [a.lower() for a in self.papers[n].authors] or [self.papers[n].title.lower()], self.papers[n].year or 0,
            self.suffix.get(n, "")))]

    def _entry(self, number: int) -> str:
        p = self.papers[number]
        people = [_split(a) for a in p.authors]
        year, title = self._year(number), p.title.rstrip(".")
        journal = f"*{p.journal}*" if p.journal else (p.publisher or "")
        link = f"https://doi.org/{p.doi}" if p.doi else p.url
        pages = p.pages.replace("-", "–")
        if self.style == "APA":
            names = [f"{f}, {_initials(g, ' ')}" if g else f for f, g in people]
            if len(names) > 20:
                authors = ", ".join(names[:19]) + ", … " + names[-1]
            else:
                authors = names[0] if len(names) == 1 else ", ".join(names[:-1]) + ", & " + names[-1] if names else ""
            volume = f"*{p.volume}*" + (f"({p.issue})" if p.issue else "") if p.volume else ""
            tail = ", ".join(x for x in (journal, volume, pages) if x)
            head = f"{authors} ({year}). {title}." if authors else f"{title}. ({year})."
            return " ".join(x for x in (head, f"{tail}." if tail else "", link) if x)
        if self.style == "Harvard":
            names = [f"{f}, {_initials(g, '')}" if g else f for f, g in people]
            authors = " and ".join(([", ".join(names[:-1])] if len(names) > 1 else []) + names[-1:]) if len(names) <= 3 \
                else f"{names[0]} et al."
            volume = p.volume + (f"({p.issue})" if p.issue else "") if p.volume else ""
            tail = ", ".join(x for x in (journal, volume, f"pp. {pages}" if pages else "") if x)
            return f"{authors} ({year}) '{title}'" + (f", {tail}" if tail else "") + "." + (f" Available at: {link}." if link else "")
        if self.style == "IEEE":
            names = [f"{_initials(g, ' ')} {f}".strip() for f, g in people]
            authors = f"{names[0]} et al." if len(names) > 6 else \
                names[0] if len(names) == 1 else f"{names[0]} and {names[1]}" if len(names) == 2 else \
                ", ".join(names[:-1]) + f", and {names[-1]}" if names else ""
            parts = [journal, f"vol. {p.volume}" if p.volume else "", f"no. {p.issue}" if p.issue else "",
                     f"pp. {pages}" if pages else "", str(p.year or "n.d."), f"doi: {p.doi}" if p.doi else ""]
            text = f"{authors}, " if authors else ""
            text += f"\"{title},\" " + ", ".join(x for x in parts if x) + "."
            return text + (f" [Online]. Available: {p.url}" if not p.doi and p.url else "")
        names = [f"{f} {_initials(g, '', '')}".strip() for f, g in people]
        authors = ", ".join(names) if len(names) <= 6 else ", ".join(names[:3]) + " et al."
        volume = p.volume + (f"({p.issue})" if p.issue else "") + (f":{pages}" if pages and p.volume else "")
        tail = " ".join(x for x in (p.journal or p.publisher, volume) if x)
        return " ".join(x for x in (authors, f"({p.year or 'n.d.'})", f"{title}.", f"{tail}." if tail else "", link) if x)

    def bibtex(self) -> str:
        entries, used = [], set()
        for number in self.order:
            p = self.papers[number]
            base = re.sub(r"[^A-Za-z0-9]", "", family_name(p.authors[0]) if p.authors else "anon") or "ref"
            key = f"{base}{p.year or ''}"
            while key in used:
                key += "x"
            used.add(key)
            kind = "inproceedings" if "proceedings" in p.pub_type else "misc" if "preprint" in p.pub_type or not p.journal else "article"
            fields = {"title": "{" + _tex(p.title) + "}", "author": _tex(" and ".join(p.authors)), "year": str(p.year or ""),
                      ("booktitle" if kind == "inproceedings" else "howpublished" if kind == "misc" else "journal"): _tex(p.journal),
                      "volume": p.volume, "number": p.issue, "pages": p.pages.replace("-", "--"),
                      "publisher": _tex(p.publisher), "doi": p.doi or "", "url": p.url}
            body = ",\n".join(f"  {k} = {{{v}}}" for k, v in fields.items() if v)
            entries.append(f"@{kind}{{{key},\n{body}\n}}")
        return "\n\n".join(entries) + "\n"


def _tex(value: str) -> str:
    return re.sub(r"(?<!\\)([&%#_])", r"\\\1", value)
