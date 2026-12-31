"""ÉTAPE 2 - PARSING & PREPROCESSING : extraire le texte et le nettoyer.

Fonctions principales :
- parse_document()   : extraction du texte (PyMuPDF pour les PDF, lecture directe pour .rst/.md/.txt)
- clean_pdf_text()   : nettoyage du texte issu d'un PDF
- clean_rst()        : suppression du balisage reStructuredText (rôles, directives, titres)
- clean_markdown()   : suppression du front matter Hugo, des shortcodes et des liens Markdown
"""
from __future__ import annotations

import re
import unicodedata

import pymupdf

from .models import PageText, ParsedDocument, SourceDocument


# --------------------------------------------------------------------------- #
# Nettoyages communs
# --------------------------------------------------------------------------- #
def _normalize_whitespace(text: str) -> str:
    text = text.replace("\t", "    ")
    text = re.sub(r"[ ]+\n", "\n", text)          # espaces en fin de ligne
    text = re.sub(r"\n{3,}", "\n\n", text)        # max. une ligne vide
    return text.strip()


# --------------------------------------------------------------------------- #
# PDF
# --------------------------------------------------------------------------- #
def clean_pdf_text(text: str) -> str:
    """Nettoie le texte d'une page de PDF.

    Problèmes constatés sur le PDF Pro Git :
    - espaces insécables / fines (U+00A0, U+2009) autour des tirets cadratins ;
    - glyphes d'icônes de la zone « usage privé » d'Unicode (ex. U+F05A) ;
    - numéro de page isolé en dernière ligne de chaque page.
    """
    text = unicodedata.normalize("NFKC", text)             # U+00A0 / U+2009 -> espace, ligatures
    text = re.sub(r"[\ue000-\uf8ff]", "", text)            # icônes (usage privé)
    lines = text.split("\n")
    while lines and not lines[-1].strip():
        lines.pop()
    if lines and re.fullmatch(r"\d{1,3}", lines[-1].strip()):   # numéro de page
        lines.pop()
    return _normalize_whitespace("\n".join(lines))


# --------------------------------------------------------------------------- #
# reStructuredText (documentation Python)
# --------------------------------------------------------------------------- #
_RST_ROLE = re.compile(r":[a-zA-Z0-9_+-]+:`([^`]+)`")
_RST_UNDERLINE = re.compile(r"^([=\-~^\"*#+])\1{2,}\s*$")
_RST_SKIP_DIRECTIVE = re.compile(r"^\s*\.\. (_[^:]+:|index::|sectionauthor::|module::|highlight::)")


def clean_rst(text: str) -> str:
    out: list[str] = []
    for line in text.split("\n"):
        if _RST_SKIP_DIRECTIVE.match(line) or _RST_UNDERLINE.match(line):
            continue
        if re.match(r"^\s*\.\. (code-block|note|rubric|testcode|doctest)::", line):
            directive = re.match(r"^\s*\.\. ([a-z-]+)::\s*(.*)$", line)
            label = directive.group(2).strip()
            if directive.group(1) in ("note", "rubric") and label:
                out.append(label)          # le texte de la note / du titre est conservé
            elif directive.group(1) == "note":
                out.append("Note :")
            continue
        out.append(line)
    text = "\n".join(out)

    def _role(m: re.Match) -> str:
        target = m.group(1)
        link = re.match(r"(.+?)\s*<[^>]+>$", target)       # :ref:`texte <label>` -> texte
        if link:
            target = link.group(1)
        return target.lstrip("~!")

    text = _RST_ROLE.sub(_role, text)
    text = re.sub(r"``([^`]+)``", r"`\1`", text)           # ``code`` -> `code`
    text = re.sub(r"::\s*$", ":", text, flags=re.MULTILINE)  # "exemple::" -> "exemple:"
    text = re.sub(r"^\s*:\s*$", "", text, flags=re.MULTILINE)
    return _normalize_whitespace(text)


# --------------------------------------------------------------------------- #
# Markdown Hugo (documentation Kubernetes)
# --------------------------------------------------------------------------- #
def clean_markdown(text: str) -> str:
    text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.DOTALL)          # front matter YAML
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)                 # commentaires HTML
    # {{< glossary_tooltip text="containers" ... >}} -> containers
    text = re.sub(r"\{\{<\s*glossary_tooltip[^>]*?text=\"([^\"]+)\"[^>]*>\}\}", r"\1", text)
    text = re.sub(r"\{\{[<%].*?[>%]\}\}", "", text, flags=re.DOTALL)       # autres shortcodes Hugo
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)                         # images
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)                     # [texte](url) -> texte
    text = re.sub(r"\{#[^}]+\}", "", text)                                   # ancres {#id}
    text = re.sub(r"^\s*\{\{.*$", "", text, flags=re.MULTILINE)
    return _normalize_whitespace(text)


# --------------------------------------------------------------------------- #
# Point d'entrée de l'étape 2
# --------------------------------------------------------------------------- #
def parse_document(source: SourceDocument) -> ParsedDocument:
    """Extrait puis nettoie le texte d'un document. Retourne une liste de pages."""
    pages: list[PageText] = []
    raw_chars = 0

    if source.fmt == "pdf":
        with pymupdf.open(source.path) as pdf:
            for index, page in enumerate(pdf, start=1):
                raw = page.get_text("text")
                raw_chars += len(raw)
                cleaned = clean_pdf_text(raw)
                if cleaned:
                    pages.append(PageText(page=index, text=cleaned))
    else:
        raw = source.path.read_text(encoding="utf-8", errors="ignore")
        raw_chars = len(raw)
        cleaner = {"rst": clean_rst, "md": clean_markdown}.get(source.fmt, _normalize_whitespace)
        pages.append(PageText(page=None, text=cleaner(raw)))

    clean_chars = sum(len(p.text) for p in pages)
    return ParsedDocument(source=source, pages=pages, raw_chars=raw_chars, clean_chars=clean_chars)


def parse_documents(sources: list[SourceDocument]) -> list[ParsedDocument]:
    return [parse_document(s) for s in sources]
