"""
scripts/build_explainer.py

Builds docs/hybrid-rag-explained.pdf: a from-scratch explanation of how the
project works, with block diagrams, flow charts, the logic of every stage and
the real evaluation numbers from EVALUATION.md.

    python scripts/build_explainer.py

Needs reportlab and matplotlib. Screenshots are read from docs/img/*.png
(rendered from assets/*.svg); missing images are skipped.
"""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "hybrid-rag-explained.pdf"
IMG = ROOT / "docs" / "img"

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import mm  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,  # noqa: E402
                                Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents  # noqa: E402

# --------------------------------------------------------------------------- fonts
FONT, BOLD, ITAL, MONO, MONOB = "Helvetica", "Helvetica-Bold", "Helvetica-Oblique", "Courier", "Courier-Bold"


def _register_fonts() -> None:
    global FONT, BOLD, ITAL, MONO, MONOB
    cands = [Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts", Path("/usr/share/fonts/truetype/dejavu")]
    pairs = [("segoeui.ttf", "segoeuib.ttf", "segoeuii.ttf", "consola.ttf", "consolab.ttf"),
             ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans-Oblique.ttf", "DejaVuSansMono.ttf",
              "DejaVuSansMono-Bold.ttf")]
    for d in cands:
        for p in pairs:
            if all((d / f).exists() for f in p):
                for name, f in zip(("Body", "BodyB", "BodyI", "Mono", "MonoB"), p):
                    pdfmetrics.registerFont(TTFont(name, str(d / f)))
                pdfmetrics.registerFontFamily("Body", normal="Body", bold="BodyB", italic="BodyI", boldItalic="BodyB")
                pdfmetrics.registerFontFamily("Mono", normal="Mono", bold="MonoB", italic="Mono", boldItalic="MonoB")
                FONT, BOLD, ITAL, MONO, MONOB = "Body", "BodyB", "BodyI", "Mono", "MonoB"
                return


_register_fonts()

# --------------------------------------------------------------------------- palette
INK = colors.HexColor("#1d1d1b")
MUTED = colors.HexColor("#5b5a56")
ACCENT = colors.HexColor("#0f766e")
BLUE, BLUE_BG = colors.HexColor("#2a78d6"), colors.HexColor("#eaf2fc")
ORANGE, ORANGE_BG = colors.HexColor("#eb6834"), colors.HexColor("#fdefe8")
AQUA, AQUA_BG = colors.HexColor("#1baf7a"), colors.HexColor("#e6f6ef")
GREY, GREY_BG = colors.HexColor("#8a8984"), colors.HexColor("#f3f3f1")
RED, RED_BG = colors.HexColor("#c93b3a"), colors.HexColor("#fbeaea")
VIOLET, VIOLET_BG = colors.HexColor("#6250d6"), colors.HexColor("#efedfb")
KIND = {"ui": (BLUE, BLUE_BG), "store": (ORANGE, ORANGE_BG), "model": (AQUA, AQUA_BG),
        "core": (VIOLET, VIOLET_BG), "plain": (GREY, GREY_BG), "bad": (RED, RED_BG)}

PAGE_W, PAGE_H = A4
MARGIN = 18 * mm
CW = PAGE_W - 2 * MARGIN  # content width

# --------------------------------------------------------------------------- styles
ss = {
    "title": ParagraphStyle("title", fontName=BOLD, fontSize=30, leading=36, textColor=INK),
    "subtitle": ParagraphStyle("subtitle", fontName=FONT, fontSize=14, leading=20, textColor=MUTED),
    "h1": ParagraphStyle("h1", fontName=BOLD, fontSize=19, leading=24, textColor=ACCENT, spaceBefore=4,
                         spaceAfter=8),
    "h2": ParagraphStyle("h2", fontName=BOLD, fontSize=13.5, leading=18, textColor=INK, spaceBefore=10,
                         spaceAfter=4, keepWithNext=1),
    "h3": ParagraphStyle("h3", fontName=BOLD, fontSize=11, leading=15, textColor=ACCENT, spaceBefore=6,
                         spaceAfter=2, keepWithNext=1),
    "body": ParagraphStyle("body", fontName=FONT, fontSize=9.6, leading=14, textColor=INK, spaceAfter=5),
    "bullet": ParagraphStyle("bullet", fontName=FONT, fontSize=9.6, leading=13.6, textColor=INK, leftIndent=14,
                             bulletIndent=4, spaceAfter=2.5),
    "code": ParagraphStyle("code", fontName=MONO, fontSize=8.3, leading=11.2, textColor=INK,
                           backColor=colors.HexColor("#f5f5f3"), borderColor=colors.HexColor("#e2e1dd"),
                           borderWidth=0.6, borderPadding=6, leftIndent=6, rightIndent=6, spaceBefore=4,
                           spaceAfter=9),
    "caption": ParagraphStyle("caption", fontName=ITAL, fontSize=8.4, leading=11, textColor=MUTED,
                              alignment=TA_CENTER, spaceBefore=3, spaceAfter=10),
    "cell": ParagraphStyle("cell", fontName=FONT, fontSize=8.4, leading=11, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName=BOLD, fontSize=8.4, leading=11, textColor=INK),
    "note": ParagraphStyle("note", fontName=FONT, fontSize=9.2, leading=13.2, textColor=INK,
                           backColor=colors.HexColor("#eef7f5"), borderColor=ACCENT, borderWidth=0.8,
                           borderPadding=7, leftIndent=7, rightIndent=7, spaceBefore=5, spaceAfter=11),
    "toc1": ParagraphStyle("toc1", fontName=BOLD, fontSize=10.5, leading=17, textColor=INK),
    "toc2": ParagraphStyle("toc2", fontName=FONT, fontSize=9.2, leading=13, textColor=MUTED, leftIndent=14),
}

# --------------------------------------------------------------------------- text helpers
story: list = []


def P(text: str, style: str = "body"):
    story.append(Paragraph(text, ss[style]))


def H1(text: str):
    story.append(PageBreak())
    p = Paragraph(text, ss["h1"])
    p._toc = (0, text)
    story.append(p)


def H2(text: str):
    p = Paragraph(text, ss["h2"])
    p._toc = (1, text)
    story.append(p)


def H3(text: str):
    story.append(Paragraph(text, ss["h3"]))


def B(*items: str):
    for it in items:
        story.append(Paragraph(it, ss["bullet"], bulletText="•"))
    story.append(Spacer(1, 3))


def CODE(text: str):
    esc = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    esc = esc.replace(" ", "&nbsp;").replace("\n", "<br/>")
    story.append(Paragraph(esc, ss["code"]))


def NOTE(text: str):
    story.append(Paragraph(text, ss["note"]))


def CAP(text: str):
    story.append(Paragraph(text, ss["caption"]))


def C(s: str) -> str:
    """Inline code."""
    return f'<font name="{MONO}" color="#7a2e0e">{s}</font>'


def TABLE(rows, widths=None, header=True, zebra=True, font=8.4):
    cs = ParagraphStyle("c", parent=ss["cell"], fontSize=font, leading=font * 1.32)
    cb = ParagraphStyle("cb", parent=ss["cellb"], fontSize=font, leading=font * 1.32, textColor=colors.white)
    data = []
    for r, row in enumerate(rows):
        data.append([Paragraph(str(c), cb if (header and r == 0) else cs) for c in row])
    if widths is None:
        widths = [CW / len(rows[0])] * len(rows[0])
    else:
        tot = sum(widths)
        widths = [w * CW / tot for w in widths]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#dddcd8")),
             ("TOPPADDING", (0, 0), (-1, -1), 3.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
             ("LEFTPADDING", (0, 0), (-1, -1), 4.5), ("RIGHTPADDING", (0, 0), (-1, -1), 4.5)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), ACCENT))
    if zebra:
        for r in range(1 if header else 0, len(rows)):
            if r % 2 == 0:
                style.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#f7f7f5")))
    t.setStyle(TableStyle(style))
    story.append(t)
    story.append(Spacer(1, 8))


# --------------------------------------------------------------------------- diagram helpers
class Dia:
    """Tiny box-and-arrow canvas on top of reportlab.graphics (vector output)."""

    def __init__(self, w: float, h: float):
        self.d = Drawing(w, h)
        self.w, self.h = w, h

    def box(self, x, y, w, h, text, kind="plain", size=8.2, bold_first=True, r=5, dashed=False):
        stroke, fill = KIND[kind]
        rect = Rect(x, y, w, h, rx=r, ry=r, fillColor=fill, strokeColor=stroke, strokeWidth=1.1)
        if dashed:
            rect.strokeDashArray = [3, 2]
        self.d.add(rect)
        lines = text.split("\n")
        lead = size * 1.28
        top = y + h / 2 + (len(lines) - 1) * lead / 2 - size * 0.34
        for i, ln in enumerate(lines):
            f = BOLD if (i == 0 and bold_first) else FONT
            sz = size if i == 0 else size * 0.9
            col = INK if i == 0 else MUTED
            self.d.add(String(x + w / 2, top - i * lead, ln, fontName=f, fontSize=sz, fillColor=col,
                              textAnchor="middle"))
        return (x, y, w, h)

    def diamond(self, cx, cy, w, h, text, size=7.6):
        self.d.add(Polygon([cx, cy + h / 2, cx + w / 2, cy, cx, cy - h / 2, cx - w / 2, cy],
                           fillColor=colors.HexColor("#fff8e6"), strokeColor=colors.HexColor("#c98500"),
                           strokeWidth=1.1))
        lines = text.split("\n")
        lead = size * 1.25
        top = cy + (len(lines) - 1) * lead / 2 - size * 0.34
        for i, ln in enumerate(lines):
            self.d.add(String(cx, top - i * lead, ln, fontName=BOLD if i == 0 else FONT, fontSize=size,
                              fillColor=INK, textAnchor="middle"))

    def text(self, x, y, s, size=7.4, color=MUTED, anchor="middle", bold=False, mono=False):
        f = MONO if mono else (BOLD if bold else FONT)
        self.d.add(String(x, y, s, fontName=f, fontSize=size, fillColor=color, textAnchor=anchor))

    def arrow(self, x1, y1, x2, y2, label=None, color=GREY, width=1.1, head=5, dashed=False, lx=0, ly=0,
              lanchor="middle"):
        ln = Line(x1, y1, x2, y2, strokeColor=color, strokeWidth=width)
        if dashed:
            ln.strokeDashArray = [3, 2]
        self.d.add(ln)
        import math

        ang = math.atan2(y2 - y1, x2 - x1)
        a1, a2 = ang + math.radians(152), ang - math.radians(152)
        self.d.add(Polygon([x2, y2, x2 + head * math.cos(a1), y2 + head * math.sin(a1),
                            x2 + head * math.cos(a2), y2 + head * math.sin(a2)],
                           fillColor=color, strokeColor=color, strokeWidth=0.5))
        if label:
            self.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, size=6.8, anchor=lanchor)

    def poly(self, pts, color=GREY, dashed=False, head=True, label=None, lx=0, ly=0, lanchor="middle"):
        """Polyline through pts [(x,y),...] with an arrow head on the last segment."""
        for (a, b), (c, d) in zip(pts[:-2], pts[1:-1]):
            ln = Line(a, b, c, d, strokeColor=color, strokeWidth=1.1)
            if dashed:
                ln.strokeDashArray = [3, 2]
            self.d.add(ln)
        (a, b), (c, d) = pts[-2], pts[-1]
        if head:
            self.arrow(a, b, c, d, color=color, dashed=dashed)
        if label:
            self.text(pts[0][0] + lx, pts[0][1] + ly, label, size=6.8, anchor=lanchor)

    def add(self, caption: str | None = None):
        story.append(Spacer(1, 4))
        story.append(self.d)
        if caption:
            CAP(caption)


def figure_png(fig, width_frac=1.0, caption=None):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    from reportlab.lib.utils import ImageReader

    iw, ih = ImageReader(buf).getSize()
    buf.seek(0)
    w = CW * width_frac
    story.append(Image(buf, width=w, height=w * ih / iw))
    if caption:
        CAP(caption)


def screenshot(name: str, caption: str, width_frac=0.92):
    p = IMG / f"{name}.png"
    if not p.exists():
        return
    from reportlab.lib.utils import ImageReader

    iw, ih = ImageReader(str(p)).getSize()
    w = CW * width_frac
    story.append(KeepTogether([Image(str(p), width=w, height=w * ih / iw), Paragraph(caption, ss["caption"])]))


# =========================================================================== CONTENT
# ----------------------------------------------------------------- cover
story.append(Spacer(1, 70))
story.append(Paragraph("Hybrid RAG", ss["title"]))
story.append(Spacer(1, 6))
story.append(Paragraph("A terminal research assistant that answers questions from your own documents, "
                       "with citations. Explained from scratch.", ss["subtitle"]))
story.append(Spacer(1, 26))

cov = Dia(CW, 150)
cov.box(0, 85, 105, 46, "Your documents\nPDF · DOCX · TXT · MD\nCSV · XLSX", "store")
cov.box(140, 85, 105, 46, "Hybrid index\nmeaning + keywords", "core")
cov.box(280, 85, 100, 46, "Best passages\nranked, de-duplicated", "core")
cov.box(410, 85, CW - 410, 46, "Cited answer\nevery claim → [n]", "ui")
cov.arrow(105, 108, 140, 108)
cov.arrow(245, 108, 280, 108)
cov.arrow(380, 108, 410, 108)
cov.box(280, 10, 100, 40, "Language model\nGroq / OpenRouter / …", "model")
cov.arrow(330, 85, 330, 50, color=AQUA)
cov.arrow(380, 30, 445, 85, color=AQUA)
cov.box(0, 10, 245, 40, "Your question in the terminal\n\"What is the difference between TCP and UDP?\"", "ui")
cov.poly([(245, 30), (262, 30), (262, 75), (300, 85)], color=BLUE)
cov.add()
story.append(Spacer(1, 18))
P("This document explains, from first principles, what the project does, how every part works and why it is "
  "built that way. It starts with the ideas (what retrieval-augmented generation is, why \"hybrid\"), then "
  "walks through the code path of indexing a document and answering a question, stage by stage, with the "
  "exact formulas, thresholds and defaults the code uses. It ends with the terminal UI, the evaluation "
  "results, configuration and tests.")
P(f"Everything described here matches the code in the repository ({C('core/')}, {C('ui/')}, "
  f"{C('storage/')}, {C('main.py')}). Every number comes from the evaluation files in "
  f"{C('evaluation/results/')}; nothing is estimated or invented.")
story.append(Spacer(1, 16))
TABLE([["How to read this", ""],
       ["New to RAG?", "Read chapters 1 and 2, then the worked example in chapter 5."],
       ["Want the architecture?", "Chapter 3 (block diagram) and chapter 9 (storage)."],
       ["Want the algorithms?", "Chapters 4 to 7: indexing, retrieval, ranking, generation."],
       ["Want to run it?", "Chapter 12 (setup) and chapter 13 (configuration)."]],
      widths=[1.3, 3.7])

# ----------------------------------------------------------------- contents
story.append(PageBreak())
story.append(Paragraph("Contents", ss["h1"]))
toc = TableOfContents()
toc.levelStyles = [ss["toc1"], ss["toc2"]]
story.append(toc)

# ----------------------------------------------------------------- 1. the problem
H1("1. The problem, from scratch")
H2("1.1 What a language model can and cannot do")
P("A large language model (LLM) such as GPT or Llama is a program that continues text. Given a question it "
  "writes a plausible answer, based on patterns it saw while it was trained. That makes it fluent, but it "
  "has three limits that matter for studying or research:")
B("<b>It has never seen your documents.</b> Your lecture notes, a project report or a company PDF were not "
  "in its training data, so it cannot answer questions about them.",
  "<b>It can make things up.</b> When it does not know, it often still produces a confident answer "
  "(\"hallucination\").",
  "<b>It cannot show its sources.</b> You cannot check where a claim came from.")
H2("1.2 The idea of retrieval-augmented generation (RAG)")
P("RAG fixes all three by splitting the job in two. First a <b>search engine</b> finds the few passages of "
  "your documents that are most relevant to the question. Then the LLM is given <i>only those passages</i> "
  "and told to answer from them, citing each one. The model's job changes from \"remember the answer\" to "
  "\"read these 5 paragraphs and summarise what they say\", which it is very good at.")
d = Dia(CW, 120)
d.box(0, 62, 92, 44, "Question", "ui")
d.box(122, 62, 110, 44, "1. Retrieve\nsearch your documents", "core")
d.box(262, 62, 110, 44, "2. Augment\nput passages in prompt", "core")
d.box(402, 62, CW - 402, 44, "3. Generate\nLLM answers + cites", "model")
d.arrow(92, 84, 122, 84)
d.arrow(232, 84, 262, 84)
d.arrow(372, 84, 402, 84)
d.box(122, 4, 110, 38, "Index of your documents", "store")
d.arrow(177, 42, 177, 62, color=ORANGE)
d.box(402, 4, CW - 402, 38, "Cited answer\nwith [1] [2] markers", "ui")
d.arrow(402 + (CW - 402) / 2, 62, 402 + (CW - 402) / 2, 42, color=AQUA)
d.add("Figure 1. Retrieval-augmented generation in three steps.")
P("The quality of the whole system depends mostly on step 1: if the right passage is not retrieved, the "
  "model cannot cite it. That is why most of this project is about search and ranking.")

H2("1.3 Two ways to search: by meaning and by keywords")
P("There are two classic ways to find relevant text, and each fails where the other succeeds.")
TABLE([["", "Dense (semantic) search", "Sparse (keyword) search, BM25"],
       ["How it works", "A neural model turns every passage and the question into a vector (a list of 384 "
        "numbers) that captures meaning. Passages whose vectors point in a similar direction are similar.",
        "Counts which question words appear in each passage, weighting rare words more (BM25 formula)."],
       ["Good at", "Paraphrases and synonyms: \"how do computers find each other\" finds a passage about "
        "\"addressing and routing\".",
        "Exact terms, acronyms, codes, names: \"UDP\", \"802.11\", \"ICU\", \"OSI layer 4\"."],
       ["Bad at", "Rare exact terms and acronyms the model never learned well.",
        "Different wording: \"car\" will not match \"automobile\"."],
       ["In this project", "sentence-transformers all-MiniLM-L6-v2, stored in a FAISS index",
        "rank-bm25 Okapi BM25 over a custom tokenizer"]],
      widths=[1.0, 2.3, 2.3])
P("<b>Hybrid search</b> runs both and merges the two ranked lists, so a passage that either method finds "
  "can reach the top, and a passage both methods agree on ranks highest. The evaluation (chapter 11) shows "
  "the effect on this project's test set: recall at 5 is 0.854 for dense only, 0.896 for BM25 only and "
  "0.958 for the hybrid.")

H2("1.4 What this project adds on top of basic RAG")
B("<b>Incremental indexing</b>: only new or changed files are processed; vectors are cached by content hash.",
  "<b>Query understanding</b>: follow-up questions (\"what about its disadvantages?\") are rewritten into "
  "standalone ones, comparisons are split into sub-queries, acronyms are expanded using the documents.",
  "<b>Reranking</b>: a second, more accurate model (a cross-encoder) re-scores the best candidates.",
  "<b>Evidence gates</b>: weak results trigger one corrective search; clearly unrelated results produce "
  "\"not found\" without calling the LLM at all.",
  "<b>Verified citations</b>: every [n] in the answer is checked against the passages actually sent.",
  "<b>Provider fallback</b>: if one LLM provider fails, the next is tried, and the answer says so.",
  "<b>Conversation memory</b> in SQLite, scoped to each conversation.",
  "<b>A full terminal UI</b> (Textual) that shows each real stage as it runs.")

# ----------------------------------------------------------------- 2. vocabulary
H1("2. Key ideas you need")
H2("2.1 Chunks")
P("Documents are too long to give to a model whole, and a search hit on a 60-page PDF is useless. So every "
  "document is split into <b>chunks</b> of about 1000 characters (roughly 150 to 250 words), and chunks "
  "are what the system searches, ranks and cites. Neighbouring chunks overlap by 150 characters, so a "
  "sentence that falls on a boundary is still complete in one of them.")
d = Dia(CW, 74)
d.box(0, 44, CW, 22, "Page text: ................................................................................................", "plain", size=7, bold_first=False)
xs = [0, 120, 240, 360]
for i, x in enumerate(xs):
    w = min(150, CW - x)
    d.box(x, 6 + (i % 2) * 14, w, 18, f"chunk {i}  ({'1000' if w == 150 else '…'} chars)", "core", size=7)
d.text(135, 0, "150-char overlap", size=6.6)
d.add("Figure 2. Recursive splitting into 1000-character chunks with 150 characters of overlap.")
_PARA = C("\\n\\n")
P(f"The splitter is recursive: it tries to cut at a paragraph break ({_PARA}), then a line break, then "
  "a sentence end, then a space, and only cuts mid-word as a last resort. Each chunk keeps its page number, "
  "which is what lets the answer say \"page 12\".")
H2("2.2 Embeddings and cosine similarity")
P("An <b>embedding</b> is a vector produced by a neural network such that texts with similar meaning get "
  "vectors pointing in similar directions. This project uses all-MiniLM-L6-v2, which outputs 384 numbers "
  "per text. Every vector is normalised to length 1, so the dot product of two vectors equals their "
  "<b>cosine similarity</b>: 1 means same direction, 0 unrelated.")
CODE("cos(q, c) = (q · c) / (|q| |c|)  =  q · c        (both vectors have length 1)")
H2("2.3 BM25")
P("BM25 scores a chunk for a query by summing, over each query word, how rare that word is in the whole "
  "collection (IDF) times how often it appears in the chunk, with diminishing returns and a correction "
  "for long chunks:")
CODE("BM25(q, c) = Σ  IDF(t) · f(t,c)·(k1+1) / ( f(t,c) + k1·(1 − b + b·|c|/avgdl) )\n"
     "            t∈q\n"
     "f(t,c) = count of word t in chunk c,  |c| = chunk length,  avgdl = average length\n"
     "k1 = 1.5, b = 0.75 (rank-bm25 defaults)")
P(f"The tokenizer ({C('core/textutil.py')}) lowercases, keeps technical tokens whole ({C('ipv4')}, "
  f"{C('802.11')}, {C('c++')}, {C('tcp/ip')} splits to two) and drops stop words such as \"the\", \"what\", "
  "\"explain\", so question words like \"explain\" do not dominate the score.")
H2("2.4 Bi-encoder vs cross-encoder")
P("The embedding model is a <b>bi-encoder</b>: it encodes the question and each chunk separately, which is "
  "fast because chunk vectors are computed once at indexing time. A <b>cross-encoder</b> reads the question "
  "and a chunk <i>together</i> and outputs one relevance score. It is much more accurate but too slow to run "
  "over every chunk, so it only re-scores the top 10 candidates (\"reranking\"). This project uses "
  "cross-encoder/ms-marco-MiniLM-L-6-v2. Its scores are unbounded logits: roughly, positive means relevant, "
  "below about -9 means unrelated.")
H2("2.5 Tokens")
P("LLMs read <b>tokens</b> (word pieces, about 4 characters of English each). Prompts have size limits and "
  "providers bill or rate-limit by tokens, so the code counts tokens with tiktoken (cl100k encoding) and packs "
  "context into fixed budgets: 3000 tokens of document context, 1200 tokens of recent conversation.")

# ----------------------------------------------------------------- 3. architecture
H1("3. Architecture: the big picture")
P(f"The project has one central service, {C('RAGEngine')} in {C('core/rag_engine.py')}. It owns all the "
  "logic. The terminal UI, the one-shot command line and the local JSON API are thin front ends that call it. "
  "The engine never prints or draws anything; it reports progress through events, which is what lets the "
  "same engine power a full-screen UI, a plain CLI and an HTTP API.")
d = Dia(CW, 330)
# front ends
fw = (CW - 3 * 10) / 4
labels = [("Textual TUI\nui/app.py + ui/commands.py", "ui"), ("One-shot CLI\nmain.py -q / --check", "ui"),
          ("Local JSON API\ncore/api.py (--serve)", "ui"), ("Classic shell (v1)\nui/tui.py --classic", "plain")]
for i, (t, k) in enumerate(labels):
    d.box(i * (fw + 10), 282, fw, 40, t, k, dashed=(k == "plain"))
d.text(CW / 2, 270, "all front ends call the same engine", size=6.8)
for i in range(3):
    d.arrow(i * (fw + 10) + fw / 2, 282, i * (fw + 10) + fw / 2, 238, color=BLUE)
d.box(0, 196, 3 * fw + 20, 42, "RAGEngine  (core/rag_engine.py)\nstate machine · settings · conversations · "
      "emits stage/token/done events", "core", size=8.8)
d.box(3 * (fw + 10), 196, fw, 42, "Legacy pipeline\ncore/engine.py + pipeline/", "plain", dashed=True)
d.arrow(3 * (fw + 10) + fw / 2, 282, 3 * (fw + 10) + fw / 2, 238, color=GREY, dashed=True)
# components
comps = [("HybridIndex\ncore/index.py", "core"), ("QueryAnalyzer\ncore/query.py", "core"),
         ("Retriever\ncore/retrieval.py", "core"), ("Answer builder\ncore/answer.py", "core"),
         ("LLMClient\ncore/providers.py", "model"), ("Memory\ncore/memory.py", "core")]
cw_ = (CW - 5 * 8) / 6
for i, (t, k) in enumerate(comps):
    x = i * (cw_ + 8)
    d.box(x, 118, cw_, 44, t, k, size=7.6)
    d.arrow(min(x + cw_ / 2, 3 * fw + 10), 196, x + cw_ / 2, 162, color=VIOLET)
# models + storage
d.box(0, 52, cw_ * 2 + 8, 40, "Local models (offline)\nMiniLM embedder · MiniLM cross-encoder", "model", size=7.6)
d.arrow(cw_ / 2, 118, cw_ / 2, 92, color=AQUA)
d.arrow(2 * (cw_ + 8) + cw_ / 2, 118, cw_ + 30, 92, color=AQUA)
d.box(4 * (cw_ + 8), 52, cw_, 40, "LLM APIs\nGroq · OpenRouter\nCerebras · Gemini", "model", size=7.4)
d.arrow(4 * (cw_ + 8) + cw_ / 2, 118, 4 * (cw_ + 8) + cw_ / 2, 92, color=AQUA)
d.box(0, 0, CW * 0.52, 36, "SQLite  storage/hybrid_rag.db  (WAL)\ndocuments · chunks · embeddings · "
      "conversations · messages · memory · state", "store", size=7.6)
d.box(CW * 0.55, 0, CW * 0.21, 36, "FAISS files\nfaiss_index/v2/", "store", size=7.6)
d.box(CW * 0.79, 0, CW * 0.21, 36, "Data folder\n./data (your files)", "store", size=7.6)
d.arrow(cw_ * 0.25, 118, cw_ * 0.25, 36, color=ORANGE)
d.arrow(cw_ * 0.85, 118, CW * 0.62, 36, color=ORANGE)
d.arrow(5 * (cw_ + 8) + cw_ / 2, 118, CW * 0.45, 36, color=ORANGE)
d.add("Figure 3. Block diagram. Blue: user-facing front ends. Violet: engine logic. Green: models. "
      "Orange: persistent storage. Dashed: the original v1 shell, kept separate.")
H2("3.1 What each module does")
TABLE([["Module", "Responsibility"],
       [C("main.py"), "Entry point. Parses flags and starts the TUI, a one-shot query, a status check, a "
        "rebuild, the API server or the classic shell."],
       [C("core/config.py"), "Reads .env into a validated Settings object (types, ranges, provider names). "
        "A bad value stops startup with a clear message (exit code 3)."],
       [C("core/index.py"), "Loads files, cleans and chunks text, embeds with a cache, keeps FAISS and BM25 "
        "in sync with SQLite, runs dense and sparse search, integrity check."],
       [C("core/query.py"), "Query planner: follow-up detection and rewrite, comparison decomposition, "
        "acronym expansion, corrective rewrite."],
       [C("core/retrieval.py"), "Fusion (RRF / weighted), near-duplicate removal, cross-encoder rerank and "
        "blend, per-source diversity, context packing."],
       [C("core/answer.py"), "System prompt, numbered sources, citation parsing and repair, not-found "
        "detection, citation-support score."],
       [C("core/providers.py"), "OpenAI-compatible client for 4 providers, per-role models, retries with "
        "backoff, explicit fallback, streaming, token accounting."],
       [C("core/memory.py"), "Conversation store and the five memory layers; rolling summaries."],
       [C("core/rag_engine.py"), "Orchestrates everything as a state machine; crash recovery; settings."],
       [C("storage/db.py"), "SQLite schema, WAL mode, atomic transactions, key/value app state."],
       [C("core/api.py"), "Local HTTP JSON API (GET /health, POST /query) on 127.0.0.1."],
       [C("ui/app.py"), "Textual TUI: chat log, thinking panel, prompt, keys, themes, workers."],
       [C("ui/commands.py"), "Slash commands, each returning renderables (unit-testable without a terminal)."],
       [C("evaluation/"), "Gold dataset, metrics and the benchmark runner."],
       [C("ui/tui.py, core/engine.py, pipeline/"), "The original v1 shell and LangGraph pipeline, kept "
        "unchanged behind --classic with its own index."]],
      widths=[1.4, 4.2])
H2("3.2 Folder layout")
CODE("hybrid-rag/\n"
     "├── main.py                 entry point (TUI / -q / --check / --rebuild / --serve / --classic)\n"
     "├── core/                   engine: config, index, query, retrieval, answer, providers, memory, api\n"
     "├── storage/db.py           SQLite layer\n"
     "├── ui/                     app.py (TUI), commands.py (slash commands), tui.py (classic shell)\n"
     "├── pipeline/               v1 LangChain / LangGraph pipeline (classic shell only)\n"
     "├── evaluation/             gold_dataset.json, metrics.py, run_eval.py, results/\n"
     "├── tests/                  pytest suite with deterministic fakes\n"
     "├── scripts/                screenshots.py, build_explainer.py (this PDF)\n"
     "├── assets/                 README screenshots (SVG)\n"
     "├── docs/                   commands.md, this PDF, img/\n"
     "├── data/                   your documents (not committed)\n"
     "├── storage/                hybrid_rag.db, exports, trash (created at runtime)\n"
     "└── faiss_index/v2/         index.faiss + manifest.json (derived, rebuildable)")

# ----------------------------------------------------------------- 4. indexing
H1("4. Indexing: turning files into a searchable index")
P(f"Indexing runs at startup (unless {C('--no-sync')}) and on {C('/documents sync')}. It is "
  f"<b>incremental</b>: {C('HybridIndex.sync()')} compares the data folder with the {C('documents')} table "
  "and only does work for what changed.")
d = Dia(CW, 420)
X = 150
d.box(X, 388, 190, 28, "Scan data folder (recursive)\n.pdf .txt .md .docx .csv .xlsx", "store", size=7.6)
d.arrow(X + 95, 388, X + 95, 372)
d.box(X, 346, 190, 26, "Files gone from disk?\n→ delete their chunks + rows", "bad", size=7.4)
d.arrow(X + 95, 346, X + 95, 332)
d.diamond(X + 95, 314, 190, 34, "Same size and mtime\nas last time?")
d.arrow(X + 190, 314, X + 245, 314, label="yes")
d.box(X + 245, 300, 100, 28, "unchanged\nskip (no read)", "plain", size=7.4)
d.arrow(X + 95, 297, X + 95, 282, label="no", lx=8)
d.box(X, 256, 190, 26, "SHA-256 fingerprint of the file", "core", size=7.6)
d.arrow(X + 95, 256, X + 95, 242)
d.diamond(X + 95, 224, 190, 34, "Hash equals stored hash?\n(file only touched)")
d.arrow(X + 190, 224, X + 245, 224, label="yes")
d.box(X + 245, 210, 100, 28, "unchanged\nupdate mtime", "plain", size=7.4)
d.arrow(X + 95, 207, X + 95, 192, label="no", lx=8)
d.diamond(X + 95, 174, 190, 34, "Same hash as another\nindexed file?")
d.arrow(X + 190, 174, X + 245, 174, label="yes")
d.box(X + 245, 160, 100, 28, "duplicate\nrecorded, skipped", "plain", size=7.4)
d.arrow(X + 95, 157, X + 95, 142, label="no", lx=8)
d.box(X, 112, 190, 30, "Load pages → clean text → chunk\n(PyMuPDF / docx / csv / openpyxl)", "core", size=7.6)
d.arrow(X + 190, 127, X + 245, 127, label="error")
d.box(X + 245, 113, 100, 28, "failed\nerror saved, others go on", "bad", size=7.4)
d.arrow(X + 95, 112, X + 95, 98)
d.box(X, 68, 190, 30, "Embed only chunk texts not in the cache\n(key = sha256(text) + model)", "model", size=7.6)
d.arrow(X + 95, 68, X + 95, 54)
d.box(X, 26, 190, 28, "One transaction: replace the document's\nchunks in SQLite", "store", size=7.6)
d.arrow(X + 95, 26, X + 95, 12)
d.box(X - 40, -16 + 16, 270, 12, "", "plain")
d.text(X + 95, 3, "After the loop: rebuild FAISS (from cached vectors) + BM25 in memory", size=7, color=INK)
d.box(0, 300, 120, 70, "Re-chunk everything if\nchunk size, overlap or\ntext-pipeline version\nchanged (stored\nsignature differs)",
      "plain", size=7, bold_first=False)
d.add("Figure 4. The incremental sync decision flow, per file.")
H2("4.1 Loading")
TABLE([["Type", "Loader", "What a \"page\" is"],
       ["PDF", "PyMuPDF (fitz), falls back to pypdf if missing", "Each PDF page, numbered from 1"],
       ["TXT / MD", "read as UTF-8 (bad bytes replaced)", "Whole file, no page number"],
       ["DOCX", "python-docx: paragraphs, then each table row as \"a | b | c\"", "Whole file"],
       ["CSV", "csv module; each row becomes \"header: value; header: value\"", "Whole file"],
       ["XLSX", "openpyxl read-only; rows as above, prefixed \"Sheet: name\"", "Each sheet"]],
      widths=[0.8, 3.2, 1.8])
P("Turning spreadsheet rows into \"header: value\" lines matters: after chunking, a row is still readable on "
  "its own (\"Name: Alice; Dept: ICU; Beds: 12\"), so both BM25 and the embedder can match it.")
H2("4.2 Cleaning")
P(f"{C('clean_text()')} applies Unicode NFKC normalisation (folds PDF ligatures such as \"ﬁ\" into \"fi\" and "
  "full-width characters into normal ones), removes soft hyphens and re-joins words broken across lines "
  "(\"interdisci-\" + newline + \"plinary\"). Without this, BM25 would never match \"definition\" against a "
  "PDF that stores it as \"de\" + ligature + \"nition\".")
H2("4.3 Chunk identity and the embedding cache")
B(f"A document id is the first 16 hex characters of sha256(absolute path). A chunk id is "
  f"{C('&lt;doc_id&gt;:&lt;ordinal&gt;')}, for example {C('3f9a…:00012')}. Ids are stable, which is what makes "
  "citations and evaluation labels reliable.",
  f"Each chunk also stores {C('text_hash')} = sha256(text). The {C('embeddings')} table is keyed by "
  "(text_hash, model). When a file is edited, only chunks whose text actually changed need a new vector; "
  "the rest are read from the cache. Renaming or moving a file costs zero embedding work.",
  "Chunks shorter than 20 characters are dropped (page numbers, stray headers).")
H2("4.4 Building FAISS and BM25")
P(f"SQLite is the single source of truth. FAISS and BM25 are <b>derived</b> structures rebuilt from it by "
  f"{C('HybridIndex.load()')}:")
B(f"<b>FAISS</b>: an {C('IndexFlatIP')} (exact inner-product search) over the normalised vectors, so the "
  "score is cosine similarity. It is written atomically: to temp files first, then renamed, with a "
  f"{C('manifest.json')} written last that stores a fingerprint of the chunk id list and the model name.",
  "On startup, if the manifest fingerprint matches the chunks in SQLite and the vector count matches, the "
  "saved index is loaded as is. If not (for example after a crash mid-indexing), FAISS is rebuilt from cached "
  "vectors, without re-embedding.",
  "<b>BM25</b> (Okapi) is rebuilt in memory from the tokenized chunks. For a few hundred chunks this takes "
  "milliseconds.")
NOTE("<b>Why exact search?</b> IndexFlatIP compares the query with every vector. With hundreds or a few "
     "thousand chunks that takes single-digit milliseconds (7 ms p50 in the benchmark) and is never wrong. "
     "Approximate indexes (IVF, HNSW) only pay off at hundreds of thousands of vectors.")
H2("4.5 Progress and crash safety")
P(f"Sync emits real progress events ({C('fingerprint')}, {C('load')}, {C('embed')}) with the file name and "
  f"\"n of total\". The TUI shows these as a spinner with the real file count. Before indexing the engine sets "
  f"{C('indexing_in_progress')} in app_state; if the app dies mid-way, the next start reports it and the "
  "manifest check repairs FAISS. Indexing can be cancelled between files.")

# ----------------------------------------------------------------- 5. answering
H1("5. Answering a question: the state machine")
P(f"{C('RAGEngine.ask()')} runs one question through a fixed sequence of stages. Each stage emits a "
  f"{C('stage')} event at the moment it really starts, with a real timestamp, and the time spent in each "
  "stage is recorded. The TUI's thinking panel only draws these events, so nothing on screen is simulated.")
d = Dia(CW, 470)
cx, bw = 175, 200
ys = [430, 380, 330, 280, 230, 180, 120, 60]
names = [("1  UNDERSTANDING QUERY", "load recent turns · build memory context"),
         ("2  REWRITING QUERY  (only if needed)", "follow-up → standalone question (LLM)"),
         ("plan", "sub-queries · acronym expansion"),
         ("3  SEARCHING KNOWLEDGE BASE", "dense + BM25, 20 candidates per query"),
         ("4  HYBRID RETRIEVAL", "fuse (RRF) · merge variants · de-duplicate"),
         ("5  RERANKING CONTEXT", "cross-encoder scores top 10 · blend ranks"),
         ("6  ANALYZING EVIDENCE", "check top score · pack context into 3000 tokens"),
         ("7  GENERATING RESPONSE", "stream tokens · parse + verify citations")]
kinds = ["core", "model", "core", "core", "core", "model", "core", "model"]
for (t, s), y, k in zip(names, ys, kinds):
    d.box(cx - bw / 2, y - 18, bw, 36, f"{t}\n{s}", k, size=7.8)
for a, b in zip(ys[:-1], ys[1:]):
    d.arrow(cx, a - 18, cx, b + 18)
d.box(cx - bw / 2, 0, bw, 30, "DONE\nanswer + sources + timings saved", "ui", size=7.8)
d.arrow(cx, 42, cx, 30)
# side branches
rx = cx + bw / 2
d.box(rx + 40, 316, 140, 30, "No documents indexed\n→ helpful message, stop", "bad", size=7.2)
d.arrow(rx, 330, rx + 40, 331, color=RED)
d.box(rx + 40, 168, 140, 40, "top score < -2.0 (weak)\n→ LLM writes 1 corrective query\n→ search again, keep better",
      "plain", size=7.0)
d.poly([(rx, 186), (rx + 40, 188)], color=GREY)
d.poly([(rx + 110, 208), (rx + 110, 240), (rx, 236)], color=GREY, dashed=True)
d.box(rx + 40, 108, 140, 30, "top score < -9.0 (unrelated)\n→ \"not found\", no LLM call", "bad", size=7.0)
d.arrow(rx, 125, rx + 40, 123, color=RED)
d.box(rx + 40, 52, 140, 34, "every provider failed\n→ extractive answer:\nbest passages, labelled", "bad", size=7.0)
d.arrow(rx, 63, rx + 40, 68, color=RED)
lx = cx - bw / 2
d.box(0, 210, 70, 70, "Esc at any\ntime: cancel\nchecked between\nstages and in\nthe token\nstream", "plain",
      size=6.8, bold_first=False)
d.add("Figure 5. One question, stage by stage. Red boxes are early exits; the dashed loop is the corrective "
      "search.")
P("Only one question runs at a time (a non-blocking lock; a second call gets \"Another question is still "
  f"being answered\"). Before starting, the question is saved as {C('inflight_query')}; if the process dies "
  "mid-answer, the next start tells you which question was lost.")

H2("5.1 Worked example: \"What is the difference between TCP and UDP?\"")
P("These are the real numbers from the screenshot run (3 sample PDFs, 115 chunks, top-k 4, Groq "
  "openai/gpt-oss-20b). That run used the earlier defaults (rerank pool 20, medium reasoning); the current "
  "defaults score 10 candidates and spend about half the output tokens, so both rerank and generation are "
  "shorter now (chapter 12):")
TABLE([["Stage", "What happened", "Time"],
       ["Understanding", "New conversation, no history; no follow-up detected", "2 ms"],
       ["Rewriting", "Skipped (not a follow-up)", "-"],
       ["Planning", "Comparison detected → queries: the full question, \"TCP\", \"UDP\"; acronym map adds "
        "\"TCP (Transmission Control Protocol)…\" when the corpus defines it", "-"],
       ["Searching", "Dense + BM25 for every query variant, 20 hits each", "106 ms"],
       ["Hybrid retrieval", "RRF per query, then RRF across variants: 36 unique candidates", "11 ms"],
       ["Reranking", "Cross-encoder scored 20; blended with hybrid rank", "≈0.6 s"],
       ["Analyzing", "Top score well above -2.0, so no corrective pass; 4 chunks kept from 1 source", "-"],
       ["Generating", "Streamed answer with [1] citations; 914 tokens total; citation support 60%",
        "4.2 s total"]],
      widths=[1.1, 4.0, 0.8])
screenshot("thinking", "Figure 6. The thinking panel mid-question: done stages with measured times, the "
           "skipped rewrite, the running stage, and live retrieval stats.", 0.82)

# ----------------------------------------------------------------- 6. query understanding
H1("6. Query understanding")
P(f"Before searching, {C('QueryAnalyzer.plan()')} turns the user's message into a <b>search plan</b>: a "
  "standalone question plus a list of query variants. Cheap heuristics decide what is needed, so most "
  "questions cost no extra LLM call.")
H2("6.1 Is this a follow-up?")
P(f"{C('needs_followup_resolution()')} returns true only if the conversation already has messages and any "
  "of these hold:")
B("the message starts with a follow-up phrase: \"and\", \"also\", \"what about\", \"how about\", \"why\", "
  "\"tell me more\", \"elaborate\", \"give an example\", …",
  "it contains a pronoun that points backwards: it, its, they, them, this, that, these, those, former, latter, …",
  "it has 2 or fewer content words after removing stop words (\"advantages?\", \"and the cons?\").")
P("If so, the REWRITING QUERY stage runs: the last 4 turns (400 characters each) and the message go to the "
  "LLM with a prompt asking for one standalone search question, without answering it. The rewrite role uses "
  "a small token limit (120) and low reasoning effort. If the LLM is unavailable, a heuristic appends up to "
  "6 key terms from the previous user question instead.")
CODE("History:  user: What is TCP?\n"
     "          assistant: TCP is a connection-oriented transport protocol … [1]\n"
     "Message:  what about its disadvantages?\n"
     "Rewrite:  What are the disadvantages of TCP (Transmission Control Protocol)?")
H2("6.2 Decomposition")
P(f"{C('decompose_heuristic()')} splits comparisons using regular expressions: \"difference between A and B\", "
  "\"compare A with B\", \"A vs B\" become sub-queries A and B. Several questions in one message "
  "(\"What is X? How does Y work?\") are split at the question marks, up to 4. Sub-queries are searched "
  "alongside the full question, so each side of a comparison gets its own evidence.")
H2("6.3 Acronym expansion mined from your documents")
P(f"After every sync, {C('build_acronym_map()')} scans all chunks for the patterns \"Long Form (ABBR)\" and "
  "\"ABBR (Long Form)\", checks that the initials actually spell the acronym, and keeps the most frequent "
  "long form. At query time, an acronym in the question that the corpus defines adds an extra variant:")
CODE("Question:  How does UDP handle errors?\n"
     "Variant:   How does UDP (User Datagram Protocol) handle errors?")
P("This helps both searches: BM25 can now match passages that only use the long form, and the embedding of "
  "the expanded question is closer to them. Nothing is hard-coded; a medical PDF yields ICU, OPD, and so on.")
H2("6.4 The plan")
TABLE([["Field", "Meaning"],
       ["standalone", "The question to rerank against and to show the LLM as \"Interpreted as\""],
       ["search_queries", "Unique list: standalone + sub-queries + expanded variant"],
       ["rewritten / decomposed / expansions", "Shown in the thinking panel so you can see what happened"]],
      widths=[1.8, 3.8])

# ----------------------------------------------------------------- 7. retrieval
H1("7. Retrieval and ranking, step by step")
P(f"{C('Retriever.retrieve()')} takes the query variants and returns the final top-k chunks, recording "
  "counts and timings for every step.")
d = Dia(CW, 300)
steps = [("Query variants", "1 to 6 per question", "ui"),
         ("Dense search ×N  +  BM25 search ×N", "fetch_k = 20 hits each", "core"),
         ("Fuse per variant", "RRF (default) or weighted min-max", "core"),
         ("Merge variants", "RRF over the fused lists", "core"),
         ("Remove near-duplicates", "5-word shingles, Jaccard ≥ 0.85", "core"),
         ("Rerank pool", "cross-encoder on top 10, blend w = 0.5", "model"),
         ("Diversify", "≤ 3 chunks per document, back-fill", "core"),
         ("top_k", "5 by default", "ui")]
widths = [CW, CW * 0.9, CW * 0.8, CW * 0.7, CW * 0.6, CW * 0.5, CW * 0.4, CW * 0.3]
for i, ((t, s, k), w) in enumerate(zip(steps, widths)):
    y = 300 - 36 * (i + 1) + 2
    d.box((CW - w) / 2, y, w, 30, f"{t}\n{s}", k, size=7.8)
d.add("Figure 7. The retrieval funnel: many candidates in, a few well-ranked, diverse chunks out.")
H2("7.1 Candidate pools")
P("For every query variant the index returns the best 20 chunks by cosine similarity (FAISS) and the best 20 "
  "by BM25 (only chunks with a positive BM25 score, i.e. sharing at least one meaningful word). Optional "
  "metadata filters (source name, file type, page range) restrict both searches.")
H2("7.2 Reciprocal rank fusion (RRF)")
P("Dense and BM25 scores live on different scales (cosine 0 to 1, BM25 0 to 20+), so adding them directly "
  "would be meaningless. RRF ignores the raw scores and uses only <b>ranks</b>:")
CODE("RRF(c) = Σ  w_i / (k + rank_i(c))        k = 60, w_dense = 0.6, w_bm25 = 0.4\n"
     "         i∈{dense, bm25}\n"
     "a chunk missing from a list gets nothing from that list")
P("Worked example with the default weights:")
TABLE([["Chunk", "Dense rank", "BM25 rank", "Calculation", "RRF score", "Final"],
       ["A", "1", "3", "0.6/61 + 0.4/63", "0.016185", "1st"],
       ["B", "4", "1", "0.6/64 + 0.4/61", "0.015932", "2nd"],
       ["C", "2", "-", "0.6/62", "0.009677", "3rd"]],
      widths=[0.6, 0.8, 0.8, 1.6, 1.0, 0.6])
P("A chunk that both methods like (A, B) beats one that only one method ranks highly (C), even if C is #2 in "
  "dense search. The constant k = 60 flattens the curve so rank 1 is not overwhelmingly more valuable than "
  f"rank 5. The alternative {C('fusion = weighted')} min-max normalises each score list to 0..1 and takes "
  "0.6·dense + 0.4·bm25; it scored slightly lower in the benchmark (R@5 0.938 vs 0.958).")
H2("7.3 Merging the query variants")
P("Each variant produces its own fused list. These lists are merged with RRF again (equal weights), so a "
  "chunk that ranks well for several variants (the full question and the \"TCP\" sub-query, say) rises to the "
  "top. This multi-query step is where follow-up and comparison questions gain the most: recall at 5 for "
  "follow-ups goes from 0.67 (hybrid alone) to 1.00 with the planner.")
H2("7.4 Near-duplicate removal")
P("PDF exports often repeat the same paragraph (slide decks, headers, appendix copies). Each candidate is "
  "turned into a set of hashed 5-word shingles; a candidate whose Jaccard similarity "
  "(|A∩B| / |A∪B|) with an already kept chunk is 0.85 or more is dropped. This keeps the 5 context slots for "
  "different information.")
H2("7.5 Cross-encoder reranking and the blend")
P("The top 10 candidates (rerank_pool) are scored by the cross-encoder against the standalone question. "
  "Scores are cached per (query, chunk) in a 4096-entry LRU, so a corrective search or a repeated question "
  "only sends new pairs to the model. "
  "Instead of sorting purely by that score, the code <b>blends</b> the cross-encoder rank with the hybrid rank:")
CODE("key(c) = w / (k + rerank_rank(c))  +  (1 − w) / (k + hybrid_rank(c))      w = rerank_weight = 0.5")
TABLE([["Chunk", "Hybrid rank", "Rerank rank", "Key (w = 0.5, k = 60)", "Order"],
       ["X", "2", "1", "0.5/61 + 0.5/62 = 0.016262", "1st"],
       ["Y", "1", "4", "0.5/64 + 0.5/61 = 0.016009", "2nd"]],
      widths=[0.6, 0.9, 0.9, 2.4, 0.6])
P("Why blend? On this corpus the evaluation found that sorting purely by the cross-encoder (w = 1.0) "
  "<i>lowered</i> MRR from 0.972 to 0.910: the small cross-encoder sometimes overrides strong lexical and "
  "semantic agreement. The 0.5 blend recovers MRR to 0.972. The cross-encoder stays on because its absolute "
  "scores drive the evidence gates in chapter 8, which the ranking metrics do not measure.")
H2("7.6 Diversity cap")
P(f"{C('diversify()')} walks the ranked list and keeps at most 3 chunks per document "
  "(max_chunks_per_source), so one long PDF cannot fill every slot when the question spans several documents. "
  "If fewer than top_k remain, it back-fills from the skipped ones, so you never get fewer chunks than asked "
  "for just because of the cap.")
H2("7.7 Retrieval statistics")
P("Every call records: number of queries, dense hits, BM25 hits, their overlap, candidates, near-duplicates "
  "removed, how many were reranked, returned count, distinct sources, and the milliseconds for search, "
  "fusion and reranking. The TUI shows these live (\"36 candidates · 10 reranked · 4 kept from 1 "
  "source\") and they are saved with every answer.")

# ----------------------------------------------------------------- 8. evidence + generation
H1("8. Evidence gates, the prompt and citations")
H2("8.1 Evidence gates")
P("After retrieval, the best cross-encoder score tells the engine how good the evidence is. Thresholds were "
  "set from the measured score distribution of the evaluation questions (chapter 11):")
d = Dia(CW, 100)
x0, x1 = 20, CW - 20
lo, hi = -12.0, 4.0


def sx(v):
    return x0 + (v - lo) / (hi - lo) * (x1 - x0)


d.d.add(Rect(sx(-12), 40, sx(-9) - sx(-12), 18, fillColor=RED_BG, strokeColor=None))
d.d.add(Rect(sx(-9), 40, sx(-2) - sx(-9), 18, fillColor=colors.HexColor("#fff8e6"), strokeColor=None))
d.d.add(Rect(sx(-2), 40, sx(4) - sx(-2), 18, fillColor=AQUA_BG, strokeColor=None))
d.d.add(Line(x0, 40, x1, 40, strokeColor=INK, strokeWidth=0.8))
for v in range(-12, 5, 2):
    d.d.add(Line(sx(v), 37, sx(v), 40, strokeColor=INK, strokeWidth=0.6))
    d.text(sx(v), 27, str(v), size=6.6)
for v, lab, top in [(-9, "NO_ANSWER_SCORE −9.0", 66), (-6, "CONTEXT_MIN_SCORE −6.0", 82), (-2, "WEAK_EVIDENCE_SCORE −2.0", 66)]:
    d.d.add(Line(sx(v), 40, sx(v), top, strokeColor=INK, strokeWidth=1.2))
    d.text(sx(v), top + 4, lab, size=6.6, color=INK, bold=True)
d.text(sx(-10.5), 46, "not found, no LLM", size=6.8, color=RED)
d.text(sx(-4), 46, "corrective search first", size=6.8, color=INK)
d.text(sx(-7.5), 46, "answer, weak", size=6.8, color=INK)
d.text(sx(1), 46, "answer directly", size=6.8, color=ACCENT)
d.text(CW / 2, 10, "top cross-encoder score of the retrieved chunks", size=7)
d.add("Figure 8. What the top rerank score decides.")
B("<b>Weak (below -2.0)</b>: the LLM writes one alternative search query with different keywords "
  "(synonyms, expanded acronyms, textbook terms). Retrieval runs again with it added; the engine keeps "
  "whichever result has the higher top score. This happens at most once.",
  "<b>Unrelated (below -9.0)</b>: the answer is \"I couldn't find this in the indexed documents\", without any "
  "LLM call. In the evaluation, 3 of 4 no-answer questions were stopped here; the fourth reached the model, "
  "which correctly said NOT_FOUND.",
  "<b>Context packing</b>: chunks are added in rank order while the total stays within 3000 tokens (12 tokens "
  "of header per chunk). Chunks scoring below max(-6.0, top − 10) are dropped as low relevance. The best "
  "chunk is always kept, so the context is never empty.")
H2("8.2 The prompt")
P(f"{C('build_messages()')} builds two messages. The system message holds the rules; the user message holds "
  "three clearly labelled sections:")
d = Dia(CW, 190)
d.box(0, 120, CW * 0.36, 64, "System message\n7 rules: cite every claim [n] · use only\nsources · NOT_FOUND if "
      "absent · say what\nis partial · note disagreements · context\nis not a source · concise Markdown", "core",
      size=7.4)
ux = CW * 0.40
d.box(ux, 150, CW - ux, 34, "## Conversation context (not a source, do not cite)\nsummary · relevant earlier "
      "messages · recent turns · notes", "plain", size=7.4)
d.box(ux, 66, CW - ux, 78, "## Sources\n[1] (AI-Intro.pdf, page 3)\n<chunk text, max 700 tokens>\n[2] "
      "(Computer Networking Notes….pdf, page 12)\n<chunk text>   …", "store", size=7.4)
d.box(ux, 22, CW - ux, 38, "## Question\nWhat about its disadvantages?\n(Interpreted as: What are the "
      "disadvantages of TCP?)", "ui", size=7.4)
d.text(ux + (CW - ux) / 2, 6, "user message", size=7, bold=True, color=INK)
d.text(CW * 0.18, 106, "system message", size=7, bold=True, color=INK)
d.add("Figure 9. Prompt layout. Only the numbered sources may be cited.")
H2("8.3 Generation")
P("The generation role streams tokens from the provider; each token is forwarded to the UI as a "
  f"{C('token')} event. gpt-oss models spend output tokens on hidden reasoning, so the client sets "
  "reasoning effort low for answers by default (REASONING_EFFORT can raise it to medium or high; helper "
  "roles always use low) and raises max_tokens to compensate. Low effort halved completion tokens in the "
  "evaluation (279 to 138) with the same correctness. At startup the client is also pre-warmed (one cheap "
  "models call) so the first question does not pay for connection setup. "
  "Temperature is 0.2 to keep answers close to the sources.")
H2("8.4 Citation parsing and verification")
P(f"After streaming, {C('parse_answer()')} post-processes the text:")
B("Alternative citation styles some models emit (【1】, 【1†L3-L5】, ［1］) are normalised to [1].",
  "A first line of NOT_FOUND marks a not-found answer; the explanation after it is kept.",
  "Every [n], [n, m] or [n; m] is parsed. Numbers outside 1..number-of-sources are <b>removed from the text</b> "
  "and recorded as invalid, so you never see a citation that points at nothing.",
  "Each valid number maps to exactly one chunk (document, page, full text), in order of first use. These are "
  "the \"Sources\" shown under the answer.",
  "<b>Citation repair</b> (deterministic, no extra LLM call): a line holding only citations is joined to "
  "the line above (inside the last cell for a table row); a claim citing several sources drops any source "
  "sharing under 20% of its content words and under half the best cited one; an uncited claim of four or "
  "more content words gets the one source holding at least 40% of them. Headers, code and table header rows "
  "are left alone. The counts are saved as auto_cited and pruned_citations.",
  "Claims (sentences, bullets and table rows) longer than 40 characters with no citation are counted "
  "(uncited_sentences).")
H2("8.5 Citation support (faithfulness proxy)")
P("For each sentence that has citations, the code measures the share of the sentence's content words that "
  "appear in the cited chunk (best of its citations), and averages over sentences. 60% in the example means "
  "cited sentences reuse, on average, 60% of their key words from their sources. It is cheap and "
  "deterministic; it under-rates correct paraphrases, so it is a signal, not a verdict.")
H2("8.6 What is saved")
P(f"The answer text and a JSON {C('meta')} go into the messages table: mode (llm, not_found, extractive), "
  "citations, all context chunks with their dense rank, BM25 rank, fused and rerank scores, the plan, "
  "retrieval stats, memory stats, per-stage milliseconds, provider, model, fallback info, latency, time to "
  "first token, token counts (marked when estimated) and every provider attempt.")

# ----------------------------------------------------------------- 9. providers
H1("9. LLM providers: retries and fallback")
P(f"{C('LLMClient')} talks to four providers through the official openai SDK, each pointed at that "
  "provider's OpenAI-compatible URL. API keys are only read from the environment (.env), never stored in code "
  "or logs.")
TABLE([["Provider", "Endpoint", "Default model"],
       ["Groq", "api.groq.com/openai/v1", "openai/gpt-oss-20b"],
       ["OpenRouter", "openrouter.ai/api/v1", "nvidia/nemotron-3.5-super-vl:free"],
       ["Cerebras", "api.cerebras.ai/v1", "gpt-oss-120b"],
       ["Gemini", "generativelanguage.googleapis.com/v1beta/openai/", "none: set GEMINI_MODEL"]],
      widths=[1.0, 2.8, 2.2])
H2("9.1 Roles")
P("Each call has a role with its own output limit, and each role can use its own model (MODEL_GENERATION, "
  "MODEL_REWRITE, … as \"model\" or \"provider:model\"):")
TABLE([["Role", "Used for", "max_tokens"],
       ["generation", "the answer", "1200"], ["rewrite", "follow-up and corrective rewrites", "120"],
       ["decomposition", "reserved for model-based splitting", "200"], ["grading", "reserved", "10"],
       ["summarization", "rolling conversation summary", "400"]], widths=[1.3, 3.2, 1.0])
H2("9.2 The fallback chain")
d = Dia(CW, 210)
d.box(0, 160, 120, 40, "complete(role)\nchain = providers with\na key, primary first", "core", size=7.4)
d.arrow(120, 180, 150, 180)
d.box(150, 160, 120, 40, "Try provider P\n(attempt 1..4)", "model", size=7.6)
d.arrow(270, 180, 300, 180, label="ok")
d.box(300, 160, CW - 300, 40, "Return text + provider + model\n+ fallback_used + reason + tokens", "ui", size=7.4)
d.arrow(210, 160, 210, 136)
d.diamond(210, 118, 150, 36, "Error type?")
d.arrow(285, 118, 320, 118)
d.text(302, 86, "429 · timeout · 5xx", size=6.6)
d.box(320, 98, CW - 320, 40, "Wait: Retry-After, else\n1s·2^n + jitter (max 20 s)\nthen retry same provider",
      "plain", size=7.2)
d.poly([(320 + (CW - 320) / 2, 138), (320 + (CW - 320) / 2, 150), (250, 150), (250, 160)], color=GREY)
d.arrow(135, 118, 100, 118)
d.text(115, 124, "auth / 400 / 404", size=6.6)
d.text(115, 108, "or retries used up", size=6.6)
d.box(0, 60, 100, 40, "Next provider\n(emit fallback event)", "plain", size=7.2)
d.poly([(50, 100), (50, 140), (150, 170)], color=GREY, dashed=True)
d.arrow(50, 60, 50, 36)
d.box(0, 0, CW, 36, "All providers failed → LLMError\nengine answers in extractive mode: the 3 best passages, clearly labelled", "bad", size=7.4)
d.add("Figure 10. Retry and fallback logic for one LLM call.")
B("<b>Retried on the same provider</b>: rate limit (429), timeout, connection error, server error (5xx). Up to "
  "LLM_MAX_RETRIES = 3 retries, waiting the server's Retry-After if given, else 1 s × 2^attempt + up to 0.5 s "
  "random jitter, capped at 20 s. The wait is cancellable every 0.25 s.",
  "<b>Not retried, go to the next provider</b>: authentication failed, permission denied, model not found, "
  "bad request.",
  "<b>Fallback is never silent</b>: the answer footer names the provider and model that wrote the text and why "
  "the first one failed. LLM_ALLOW_FALLBACK = false disables it.",
  f"<b>Half-finished streams</b>: if a stream breaks after some tokens, a {C('reset')} event is emitted before "
  "the next attempt, and the UI clears the partial text, so two providers' text is never mixed.",
  "/model in the TUI picks the provider (and optionally model) for answers; the choice is saved.")

# ----------------------------------------------------------------- 10. memory + storage
H1("10. Memory and storage")
H2("10.1 Memory layers")
P("Conversation memory helps the model understand what you mean (\"it\", \"the second one\"). It is "
  "<b>never</b> evidence: only document chunks can be cited. Every query is scoped to one conversation id, so "
  "nothing leaks between conversations.")
d = Dia(CW, 170)
layers = [("Short-term", "newest turns first,\nup to 1200 tokens", "core"),
          ("Session summary", "LLM summary of\nolder turns", "model"),
          ("Relevant history", "older messages with\n≥ 34% word overlap", "core"),
          ("Long-term notes", "/memory add\nglobal or --here", "ui"),
          ("Cited documents", "last 5 docs this\nconversation cited", "store")]
lw = (CW - 4 * 8) / 5
for i, (t, s, k) in enumerate(layers):
    d.box(i * (lw + 8), 100, lw, 56, f"{t}\n{s}", k, size=7.6)
    d.arrow(i * (lw + 8) + lw / 2, 100, CW / 2, 66, color=GREY)
d.box(CW * 0.2, 30, CW * 0.6, 36, "Memory context text\n(prompt section \"not a source, do not cite\")",
      "plain", size=7.8)
d.text(CW / 2, 10, "also: the last 6 messages feed the follow-up detector and rewrite", size=7)
d.add("Figure 11. The five memory layers and how they reach the prompt.")
P("<b>Summarization.</b> After an answer, the engine checks whether at least max(2, 12 − 4) = 8 messages "
  "older than the 4 most recent are not yet covered by a summary. If so, a background step asks the LLM "
  "(summarization role) to fold them, plus the previous summary, into a new rolling summary. Each summary "
  "records which message id it covers, so nothing is summarised twice.")
H2("10.2 SQLite: one file, the source of truth")
P(f"Everything persistent lives in {C('storage/hybrid_rag.db')} in WAL mode (readers never block the writer). "
  f"All writes go through {C('Database.transaction()')}, so each group of statements commits fully or not at "
  "all. Foreign keys cascade: deleting a conversation deletes its messages, summaries and notes.")
d = Dia(CW, 220)
tw = (CW - 3 * 30) / 4
tabs = [("conversations", "id · title\ncreated_at · updated_at"),
        ("messages", "conversation_id · role\ncontent · tokens · meta(JSON)"),
        ("summaries", "conversation_id\nupto_message_id · content"),
        ("memories", "scope · conversation_id\ncontent · source"),
        ("documents", "id · path · filename · type\nsha256 · pages · chunk_count\nstatus · error"),
        ("chunks", "id (doc:ordinal) · page\ntext · text_hash · tokens"),
        ("embeddings", "text_hash + model (key)\ndim · vector(BLOB)"),
        ("app_state", "key → JSON value\ntheme · history · settings\ninflight_query · …")]
pos = {}
for i, (t, s) in enumerate(tabs):
    r, c = divmod(i, 4)
    x, y = c * (tw + 30), 130 - r * 110
    d.box(x, y, tw, 62, f"{t}\n{s}", "store", size=7.6)
    pos[t] = (x, y)
d.arrow(pos["messages"][0], 161, pos["conversations"][0] + tw, 161, label="N:1", ly=4)
d.arrow(pos["summaries"][0], 161, pos["messages"][0] + tw, 161, label="per conv", ly=4)
d.arrow(pos["memories"][0], 161, pos["summaries"][0] + tw, 161, label="per conv", ly=4)
d.arrow(pos["chunks"][0], 51, pos["documents"][0] + tw, 51, label="N:1", ly=4)
d.arrow(pos["embeddings"][0], 51, pos["chunks"][0] + tw, 51, label="text_hash", ly=4)
d.text(CW / 2, 5, "FAISS (faiss_index/v2/index.faiss + manifest.json) is rebuilt from chunks + embeddings", size=7)
d.add("Figure 12. Database tables. Top row: conversations and memory. Bottom row: the document index.")
TABLE([["app_state key", "Purpose"],
       ["current_conversation", "Conversation reopened on next start"],
       ["theme", "dark, teal or light"], ["input history", "Up/Down recall in the prompt"],
       ["settings_overrides", "Values changed with /settings, re-applied on start"],
       ["preferred_provider, generation_model", "Choice made with /model"],
       ["inflight_query", "Question being answered; reported if the app died"],
       ["indexing_in_progress", "Set during sync; reported if interrupted"],
       ["index_text_signature", "Chunk size, overlap and pipeline version; a change forces re-chunking"]],
      widths=[2.0, 3.6])
P(f"Logs are JSON lines in {C('logs/')} (one object per event: index sync summaries, every LLM call with "
  "provider, latency and tokens, retries, answers). Keys and prompts are not logged.")

# ----------------------------------------------------------------- 11. TUI
H1("11. The terminal UI")
P(f"{C('python main.py')} opens a full-screen Textual app. It draws immediately, then loads the models in the "
  "background; questions are accepted as soon as that finishes.")
d = Dia(CW, 250)
d.box(0, 226, CW, 20, "Header: ● hybrid-rag · conversation title · provider · model · documents · chunks",
      "ui", size=7.6, bold_first=False)
d.box(0, 98, CW, 124, "", "plain")
d.text(10, 206, "Chat log (scrollable)", size=8, anchor="start", bold=True, color=INK)
d.box(14, 176, CW * 0.6, 22, "you: What is the difference between TCP and UDP?", "ui", size=7.2, bold_first=False)
d.box(14, 112, CW - 28, 58, "Assistant answer (streams in, Markdown)\nTCP is connection-oriented … [1]\n"
      "provider · model · 4.2s · 914 tokens · support 60% · 4/36 chunks\n▶ Sources · 1 cited of 2  (click to "
      "expand)", "core", size=7.2)
d.box(CW - 140, 100, 126, 12, "↓ new output below", "plain", size=6.4, bold_first=False)
d.box(0, 44, CW, 50, "Thinking panel (only while working)\n⠙ Reranking…  RERANKING CONTEXT  0.7s   + sweep bar\n"
      "✓ stage 2 ms · – skipped · ● running · pending        36 candidates · 10 reranked · 4 kept", "model",
      size=7.2)
d.box(0, 20, CW, 20, "Prompt (multi-line, history, / suggestions)", "ui", size=7.6, bold_first=False)
d.box(0, 0, CW, 16, "Status bar: ● READY · top-5 · rrf · rerank 0.5 · last 4.2s · key hints", "plain", size=7.2,
      bold_first=False)
d.add("Figure 13. Screen layout.")
H2("11.1 Threading: why the UI never freezes")
d = Dia(CW, 150)
d.box(0, 50, 140, 60, "UI thread (Textual)\nevent loop · drawing\n· keys · timers", "ui", size=7.8)
d.box(CW - 170, 90, 170, 50, "Worker thread \"ask\"\nengine.ask(question,\non_event, cancel)", "core", size=7.6)
d.box(CW - 170, 10, 170, 50, "Worker thread \"engine\"\nstart · sync · warm-up", "core", size=7.6)
d.arrow(140, 100, CW - 170, 115, label="run_worker(thread=True)", ly=8)
d.arrow(CW - 170, 105, 140, 90, label="call_from_thread(event)", ly=-10, color=VIOLET)
d.arrow(CW - 170, 35, 140, 60, label="progress / ready", ly=-8, color=VIOLET)
d.arrow(140, 70, CW - 170, 45, label="cancel Event (Esc)", ly=6, dashed=True, color=RED)
d.add("Figure 14. Heavy work runs in threads; results come back to the UI thread as events.")
P("Engine events and what the UI does with them:")
TABLE([["Event", "UI reaction"],
       ["stage", "Timeline marks the previous stage done with its real duration; spinner verb changes"],
       ["plan", "Shows rewritten question, sub-queries, acronym expansions"],
       ["retrieval / context", "Live stats line; sources prepared for the answer"],
       ["token", "Text buffered and flushed to the answer every frame (not per token)"],
       ["reset", "Partial text cleared before the fallback provider streams"],
       ["retry / fallback", "Notice with provider, attempt, delay and reason"],
       ["done", "Final Markdown, footer, sources; panel fades out"],
       ["cancelled", "Waiting line hidden, \"cancelled\" note"]], widths=[1.3, 4.3])
H2("11.2 Loaders and performance")
P("Animated lines (spinner, sweep bar, elapsed time) repaint only themselves, about 12 times a second, "
  "without re-laying-out the screen; the timeline and stats are only redrawn when their text actually changes. "
  "Measured with a 40-message chat on screen: the UI event loop completed 92 turns in 3 s idle, 102 while "
  "answering and 111 while indexing, so the loaders cost nothing noticeable. While indexing the panel shows "
  "only the spinner dots and the real \"n/total files\" count.")
H2("11.3 Interaction")
B("<b>Scrolling</b>: mouse wheel, PgUp/PgDn, Ctrl+Home / Ctrl+End. When you scroll up while an answer streams, "
  "the view stays put and a \"new output below\" bar appears; click it or press Ctrl+End to follow again.",
  "<b>Long chats</b> load 40 messages at a time; \"load earlier\" at the top fetches the next page.",
  "<b>Click a source</b> to expand its full text; <b>click your own message</b> to put it back in the prompt "
  "to edit and resend.",
  "<b>Command suggestions</b> appear as you type /; Up/Down or a click selects, Tab completes.",
  "<b>Ctrl+C twice</b> (within 2 s) quits; the first press also cancels a running answer. Ctrl+Q quits at once.",
  "<b>Ctrl+Y</b> or /copy copies the last answer; Ctrl+S toggles its sources; F2 cycles themes.")
TABLE([["Key", "Action", "Key", "Action"],
       ["Enter", "Send", "Shift+Enter / Ctrl+J", "New line"],
       ["Up / Down", "Input history", "Tab", "Complete command"],
       ["Esc", "Cancel answer", "Ctrl+S", "Show / hide sources"],
       ["PgUp / PgDn", "Scroll", "Ctrl+Home / End", "Top / latest"],
       ["Ctrl+Y", "Copy last answer", "F2", "Theme dark → teal → light"],
       ["Ctrl+L", "Clear screen", "Ctrl+C ×2 / Ctrl+Q", "Quit"]], widths=[1.1, 1.6, 1.5, 1.6])
H2("11.4 Slash commands")
TABLE([["Command", "What it does"],
       ["/help", "Commands and keys"],
       ["/new [title] · /sessions · /switch · /rename · /delete", "Manage conversations"],
       ["/history [n]", "Last n messages"],
       ["/documents [sync | check | failed | remove <file>]", "List, re-scan, integrity check, failures, remove "
        "(file moved to storage/trash/)"],
       ["/sources [n]", "Sources of the last answer, or the full text of source n"],
       ["/memory [add [--here] | delete | clear | export]", "View and manage memory"],
       ["/model [provider [model]]", "Providers, keys present, models per role; switch provider"],
       ["/settings [key value | reset]", "top_k, fetch_k, fusion, weights, rerank, rerank_pool, rerank_weight, "
        "max_chunks_per_source, dedup_threshold; saved"],
       ["/theme [dark | teal | light]", "Switch or cycle theme"],
       ["/copy", "Copy the last answer"],
       ["/clear [history]", "Clear screen, or delete this conversation's messages"],
       ["/export [md | json] [path]", "Export the conversation"],
       ["/quit", "Exit"]], widths=[2.4, 3.2])
screenshot("answer", "Figure 15. A finished answer with its footer (provider, model, time, tokens, citation "
           "support, chunks) and collapsible sources.", 0.82)
screenshot("sources", "Figure 16. Sources expanded: document, page, score and the passage text.", 0.82)
screenshot("answer-teal", "Figure 17. The teal theme (F2 or /theme teal).", 0.82)
screenshot("documents-light", "Figure 18. /documents in the light theme.", 0.82)

H2("11.5 Other ways to run it")
TABLE([["Command", "What it does"],
       [C("python main.py"), "The TUI (syncs ./data first)"],
       [C("python main.py --no-sync"), "The TUI without scanning the data folder"],
       [C("python main.py -q \"question\""), "One answer with sources printed; exit code 0 = model answer, "
        "2 = extractive only, 3 = config error"],
       [C("python main.py --check"), "Sync, then index, integrity and provider status"],
       [C("python main.py --rebuild"), "Re-chunk and re-index everything"],
       [C("python main.py --serve"), "Local JSON API on 127.0.0.1:8000: GET /health, POST /query "
        "{\"question\": …}; one question at a time, bodies over 64 KB rejected"],
       [C("python main.py --classic"), "The original v1 Rich shell with its own LangGraph pipeline and index"]],
      widths=[2.0, 3.6])

# ----------------------------------------------------------------- 12. evaluation
H1("12. Evaluation: does it actually work?")
P(f"All numbers come from {C('evaluation/run_eval.py')} on the three sample PDFs (AI-Intro.pdf, Computer "
  "Networking Notes for Tech Placements, Columbia Asia Hospital Project; 115 chunks). Raw per-question "
  f"results are in {C('evaluation/results/')}.")
H2("12.1 The test set")
TABLE([["Type", "Count", "What it tests"],
       ["simple", "10", "One fact from one passage"], ["multi_step", "5", "Two or more facts"],
       ["multi_doc", "3", "Facts from more than one document"], ["ambiguous", "3", "Vague wording or acronym only"],
       ["follow_up", "3", "Only makes sense with the previous turn"],
       ["no_answer", "4", "Not in the documents; correct answer is \"not found\""]], widths=[1.2, 0.7, 3.7])
P("Labels are evidence phrases (source + a phrase the passage must contain), written by reading the indexed "
  "text, so they stay valid if chunking changes.")
H2("12.2 Metrics")
B("<b>R@5</b> (recall at 5): share of a question's evidence found in the top 5. <b>R@1</b>: in the top 1.",
  "<b>P@5</b>: share of the 5 returned chunks that are relevant (low by nature: most questions have 1 to 2 "
  "relevant chunks).",
  "<b>MRR</b>: 1 / rank of the first relevant chunk, averaged. <b>NDCG@5</b>: rank-weighted relevance.",
  "<b>Correctness</b>: share of expected answer keywords present. <b>Citation correctness</b>: share of cited "
  "chunks that are relevant. <b>Not-found accuracy</b>: no-answer questions answered \"not found\".")
H2("12.3 Retrieval results")
TABLE([["Configuration", "P@5", "R@5", "R@1", "MRR", "NDCG@5", "p50"],
       ["Original v1 pipeline", "0.208", "0.750", "0.458", "0.622", "0.644", "8.2 ms"],
       ["Dense only", "0.225", "0.854", "0.708", "0.833", "0.826", "9.4 ms"],
       ["BM25 only", "0.275", "0.896", "0.792", "0.896", "0.876", "0.2 ms"],
       ["Hybrid RRF", "0.275", "0.958", "0.771", "0.896", "0.901", "14.7 ms"],
       ["Hybrid weighted", "0.250", "0.938", "0.771", "0.896", "0.891", "14.5 ms"],
       ["Hybrid RRF + rerank (pure)", "0.242", "0.854", "0.688", "0.812", "0.821", "277.1 ms"],
       ["Full, no rerank", "0.283", "1.000", "0.854", "0.972", "0.970", "22.3 ms"],
       ["Full + rerank w=1.0", "0.275", "0.979", "0.771", "0.910", "0.925", "336.0 ms"],
       ["Full + rerank w=0.5, pool 20 (old default)", "0.275", "0.979", "0.854", "0.972", "0.960", "551.1 ms"],
       ["<b>Full + rerank w=0.5, pool 10 (default)</b>", "0.283", "1.000", "0.854", "0.972", "0.966", "314.6 ms"]],
      widths=[2.4, 0.6, 0.6, 0.6, 0.6, 0.75, 0.85], font=8)

cfg = ["Original v1", "Dense only", "BM25 only", "Hybrid RRF", "Full, no rerank", "Full + rerank 0.5\n(default, pool 10)"]
r5 = [0.750, 0.854, 0.896, 0.958, 1.000, 1.000]
mrr = [0.622, 0.833, 0.896, 0.896, 0.972, 0.972]
plt.rcParams.update({"font.family": "Segoe UI" if FONT == "Body" else "DejaVu Sans", "font.size": 9})
fig, ax = plt.subplots(figsize=(7.2, 3.2))
import numpy as np  # noqa: E402

y = np.arange(len(cfg))[::-1]
h = 0.36
b1 = ax.barh(y + h / 2 + 0.01, r5, h - 0.02, color="#2a78d6", label="Recall@5")
b2 = ax.barh(y - h / 2 - 0.01, mrr, h - 0.02, color="#eb6834", label="MRR")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_width() + 0.008, b.get_y() + b.get_height() / 2, f"{b.get_width():.3f}", va="center",
                fontsize=7.5, color="#1d1d1b")
ax.set_yticks(y, cfg)
ax.set_xlim(0, 1.1)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.spines["left"].set_color("#8a8984")
ax.spines["bottom"].set_color("#8a8984")
ax.grid(axis="x", color="#e6e5e1", linewidth=0.6)
ax.set_axisbelow(True)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=8)
ax.set_title("Retrieval quality on the 24 answerable questions", fontsize=10, loc="left", color="#1d1d1b")
figure_png(fig, 0.95, "Figure 19. Recall@5 and MRR by configuration (higher is better).")

types = ["simple", "multi_step", "multi_doc", "ambiguous", "follow_up"]
vals = {"Original v1": [0.70, 1.00, 0.83, 0.83, 0.33], "Hybrid RRF": [1.00, 1.00, 1.00, 1.00, 0.67],
        "Full (default)": [1.00, 1.00, 1.00, 1.00, 1.00]}
fig, ax = plt.subplots(figsize=(7.2, 2.8))
x = np.arange(len(types))
w = 0.26
for i, (name, col) in enumerate(zip(vals, ["#2a78d6", "#eb6834", "#1baf7a"])):
    ax.bar(x + (i - 1) * w, vals[name], w - 0.03, color=col, label=name)
ax.set_xticks(x, types)
ax.set_ylim(0, 1.12)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="y", color="#e6e5e1", linewidth=0.6)
ax.set_axisbelow(True)
ax.legend(ncol=3, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.16))
ax.set_ylabel("Recall@5")
figure_png(fig, 0.95, "Figure 20. Recall@5 by question type. Follow-ups gain the most from the query planner "
           "(0.33 → 1.00).")
P("The pool-20 row is from the earlier results file; the other rows are from the current one. Latency moves "
  "a few ms between runs on the same machine.")
H2("12.4 Answer results (28 questions, Groq openai/gpt-oss-20b)")
TABLE([["Metric", "Current defaults", "Earlier run"],
       ["Errors", "0", "0"],
       ["Correctness", "0.958", "0.958"],
       ["Citation correctness", "<b>0.903</b>", "0.785"],
       ["Faithfulness (citation support)", "<b>0.744</b>", "0.576"],
       ["Context relevance", "0.597", "0.604"],
       ["Not-found accuracy · false not-found", "1.00 (4/4) · 0", "1.00 (4/4) · 0"],
       ["Latency p50 / p95", "<b>1.01 s / 1.56 s</b>", "4.98 s / 11.2 s"],
       ["Avg prompt / completion tokens", "857 / 138", "765 / 270"],
       ["Provider fallbacks", "0", "0"]], widths=[2.6, 1.6, 1.6])
P("Current defaults: reasoning effort low, rerank pool 10, citation repair on, run with an 8 s pause between "
  "questions. The earlier run sent questions back to back and was throttled by Groq's free tier, so most of "
  "its 4.98 s was waiting. The fair comparison is the old settings (medium reasoning, pool 20) rerun with the "
  "same pause: p50 1.37 s, p95 2.05 s, 279 completion tokens, citation correctness 0.847. Against that, the "
  "current defaults are about 26% faster at p50, with half the completion tokens and the same correctness.")
H2("12.5 Honest reading")
B("The upgrade moves R@5 from 0.75 to 1.00 and MRR from 0.62 to 0.97. Most of the gain comes from fixed chunk "
  "ids, the BM25 tokenizer, the candidate pool and the query planner.",
  "On this corpus the cross-encoder barely changes ranking: pure reranking is worse, and the 0.5 blend at "
  "pool 10 matches \"full, no rerank\" except NDCG (0.966 vs 0.970). It costs about 300 ms per question and "
  "stays on because its scores power the weak-evidence and no-answer gates. Turn it off with "
  "/settings rerank false for faster answers.",
  "Citation correctness rose from 0.785 to 0.903 through a stricter prompt plus the repair step; the run "
  "measured them together, so it does not split the gain between them.",
  "24 answerable questions is a small benchmark: one question moves R@5 by about 0.04.",
  "Latency is dominated by the LLM call and the provider's rate limits; planning, retrieval and rerank take "
  "about 0.3 s.")
TABLE([["Startup (Windows, CPU)", "Value"],
       ["Imports", "0.2 s"], ["Start + sync, unchanged index", "0.1 s"],
       ["Model warm-up (embedder + reranker)", "13.8 s, in the background"], ["Cold start to ready", "14.2 s "
        "(v1: about 22 s)"], ["Resident memory after warm-up", "577 MB"]], widths=[3, 2.6])

# ----------------------------------------------------------------- 13. setup + config
H1("13. Setup and configuration")
H2("13.1 Install and run")
CODE("python -m venv .venv\n"
     ".venv\\Scripts\\activate            # Windows   (source .venv/bin/activate on macOS/Linux)\n"
     "pip install -r requirements.txt\n"
     "copy .env.example .env             # then add at least one API key, e.g. GROQ_API_KEY\n"
     "# put PDFs / DOCX / TXT / MD / CSV / XLSX files in ./data\n"
     "python main.py")
P("The first run downloads the two small local models (embedder and cross-encoder) once; afterwards they load "
  "offline. Without any API key the assistant still runs, but answers are extractive passages, clearly labelled.")
H2("13.2 Main settings (.env)")
TABLE([["Variable", "Default", "Meaning"],
       ["GROQ_API_KEY, OPENROUTER_API_KEY, CEREBRAS_API_KEY, GEMINI_API_KEY", "empty", "Provider keys; at least "
        "one for model answers"],
       ["LLM_PROVIDER / LLM_PROVIDER_ORDER", "groq / groq,openrouter,cerebras,gemini", "Primary and fallback order"],
       ["LLM_ALLOW_FALLBACK", "true", "Switch provider on failure (always reported)"],
       ["*_MODEL, MODEL_&lt;ROLE&gt;", "see chapter 9", "Model per provider and per role"],
       ["LLM_TEMPERATURE · LLM_TIMEOUT · LLM_MAX_RETRIES", "0.2 · 60 · 3", ""],
       ["REASONING_EFFORT", "low", "gpt-oss answers: low, medium or high"],
       ["DATA_DIR · STORAGE_DIR · INDEX_DIR · LOG_DIR", "./data · ./storage · ./faiss_index/v2 · ./logs", "Folders"],
       ["EMBEDDING_MODEL · EMBEDDING_DEVICE", "all-MiniLM-L6-v2 · auto", "auto = CUDA if available"],
       ["CHUNK_SIZE · CHUNK_OVERLAP", "1000 · 150", "Characters; changing them re-chunks"],
       ["FUSION_METHOD · RRF_K", "rrf · 60", "rrf or weighted"],
       ["SEMANTIC_WEIGHT · KEYWORD_WEIGHT", "0.6 · 0.4", "Dense vs BM25 weight"],
       ["RETRIEVER_TOP_K · RETRIEVER_FETCH_K", "5 · 20", "Final chunks · candidates per search"],
       ["DEDUP_THRESHOLD · MAX_CHUNKS_PER_SOURCE", "0.85 · 3", ""],
       ["ENABLE_RERANKER · RERANK_POOL · RERANK_WEIGHT", "true · 10 · 0.5", ""],
       ["WEAK_EVIDENCE_SCORE · NO_ANSWER_SCORE · CONTEXT_MIN_SCORE", "-2.0 · -9.0 · -6.0", "Evidence gates"],
       ["CONTEXT_TOKEN_BUDGET", "3000", "Tokens of sources in the prompt"],
       ["SHORT_TERM_TOKEN_BUDGET · SUMMARIZE_AFTER_MESSAGES · HISTORY_RETRIEVAL_K", "1200 · 12 · 3", "Memory"],
       ["TUI_THEME", "dark", "dark, teal or light"]], widths=[2.6, 1.9, 1.6], font=7.8)
P("Retrieval settings can also be changed live with /settings; those overrides are saved in the database and "
  "win over .env until /settings reset.")
NOTE("<b>Security.</b> API keys are only read from the environment or .env (which is git-ignored). They are "
     "never written to the database, logs, exports or the screen. The API server binds to 127.0.0.1 by default.")

# ----------------------------------------------------------------- 14. tests
H1("14. Tests and quality")
P(f"{C('pytest')} runs 149 tests. The new engine is tested with deterministic fakes ({C('tests/fakes.py')}: a "
  "hash-based embedder and a scripted LLM), so the suite needs no network, no API key and no model download "
  "for those tests.")
TABLE([["Test file", "Covers"],
       ["test_core_index.py", "Loaders, cleaning, chunking, incremental sync, duplicates, failures, cache, "
        "FAISS manifest repair, integrity"],
       ["test_core_retrieval.py", "RRF and weighted fusion, dedup, rerank blend, diversity, context packing"],
       ["test_core_query_answer.py", "Follow-up detection, decomposition, acronym mining, citation parsing and "
        "repair, not-found"],
       ["test_core_providers.py", "Retry classification, backoff, Retry-After, fallback, stream reset, cancel"],
       ["test_core_memory.py", "Conversation scoping, memory layers, summaries, export, JSON migration"],
       ["test_core_engine.py", "The state machine end to end: gates, corrective loop, extractive mode, recovery"],
       ["test_ui_app.py", "Textual app via run_test(): send, cancel, scrolling and jump bar, suggestions, source "
        "expand, /copy, click-to-edit, load earlier, Ctrl+C twice"],
       ["test_ui_commands.py", "Every slash command"],
       ["test_eval_metrics.py", "Metric formulas"],
       ["others", "The original v1 pipeline tests, kept"]], widths=[1.8, 3.8])

# ----------------------------------------------------------------- glossary
H1("15. Glossary")
TABLE([["Term", "Meaning"],
       ["BM25", "Keyword relevance formula: rare words that appear often in a short chunk score high"],
       ["Bi-encoder", "Model that embeds query and passage separately (fast, used for dense search)"],
       ["Chunk", "A ~1000-character piece of a document; the unit that is searched and cited"],
       ["Citation support", "Share of a cited sentence's words found in its source; a faithfulness proxy"],
       ["Cosine similarity", "Angle-based similarity of two vectors; 1 = same direction"],
       ["Cross-encoder", "Model that reads query and passage together and scores relevance (accurate, slow)"],
       ["Embedding", "A vector (384 numbers here) representing the meaning of a text"],
       ["Extractive mode", "Fallback answer made of quoted passages when no LLM is available"],
       ["FAISS", "Facebook AI Similarity Search; the vector index library"],
       ["Fallback", "Using the next LLM provider when one fails; always reported"],
       ["Hallucination", "A confident model statement not supported by any source"],
       ["Jaccard similarity", "|A ∩ B| / |A ∪ B| of two sets; used for near-duplicate detection"],
       ["MRR", "Mean reciprocal rank: 1 / position of the first relevant result, averaged"],
       ["RAG", "Retrieval-augmented generation: search first, then let the LLM answer from the results"],
       ["Recall@k", "Share of the needed evidence that appears in the top k results"],
       ["Reranking", "Re-scoring a small candidate set with a more accurate model"],
       ["RRF", "Reciprocal rank fusion: combine ranked lists by summing w / (k + rank)"],
       ["Shingle", "A run of n consecutive words (5 here)"],
       ["Token", "The unit LLMs read; about 4 characters of English"],
       ["WAL", "SQLite write-ahead logging: readers do not block the writer"]], widths=[1.4, 4.2])


# =========================================================================== BUILD
class Doc(SimpleDocTemplate):
    def afterFlowable(self, flowable):
        toc_entry = getattr(flowable, "_toc", None)
        if toc_entry:
            level, text = toc_entry
            key = f"h{id(flowable)}"
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(text, key, level=level, closed=level > 0)
            self.notify("TOCEntry", (level, text, self.page, key))


def _decorate(canvas, doc):
    canvas.saveState()
    if doc.page > 1:
        canvas.setFont(FONT, 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(MARGIN, 11 * mm, "Hybrid RAG · how it works")
        canvas.drawRightString(PAGE_W - MARGIN, 11 * mm, str(doc.page))
        canvas.setStrokeColor(colors.HexColor("#e2e1dd"))
        canvas.setLineWidth(0.5)
        canvas.line(MARGIN, 14 * mm, PAGE_W - MARGIN, 14 * mm)
    else:
        canvas.setFillColor(ACCENT)
        canvas.rect(0, PAGE_H - 10 * mm, PAGE_W, 10 * mm, stroke=0, fill=1)
    canvas.restoreState()


def build() -> Path:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = Doc(str(OUT), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=16 * mm,
              bottomMargin=20 * mm, title="Hybrid RAG: how it works", author="hybrid-rag",
              subject="Architecture and logic of the Hybrid RAG terminal research assistant")
    doc.multiBuild(story, onFirstPage=_decorate, onLaterPages=_decorate)
    return OUT


if __name__ == "__main__":
    print("wrote", build())
    sys.exit(0)
