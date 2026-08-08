# The report

Draft of the PS2 thesis report. One markdown file per chapter, written to be pasted
into Word and edited there. Structure follows `report_help/PS2 Thesis Report Format.docx`
exactly, so nothing has to be re-ordered later.

```
report/
  thesis_draft.docx      THE DELIVERABLE — rebuild with `node build_docx.js`
  build_docx.js          formatting engine + front matter + chapters 1, 5, references
  update_fields.py       populates Contents / List of Figures / List of Tables. Run
                         after every build. System python3, needs `uno`.
  ch2_content.js         chapter 2
  ch3_content.js         chapter 3
  ch4_content.js         chapter 4
  appendix_content.js    appendices A, B, C  — no markdown drafting copy, see below
  00_front_matter.md     cover, certificate, declaration, abstract, lists
  01_introduction.md     Chapter 1   — written
  02_literature_review.md Chapter 2   — written
  03_methodology.md      Chapter 3   — written
  04_results.md          Chapter 4   — written
  05_conclusion.md       Chapter 5   — written
  references.md          IEEE-style numbered list, shared across chapters
  figures/
    figstyle.py          shared matplotlib style — import this, never restyle inline
    make_figures.ipynb   every figure in the report, one cell per figure
    out/                 generated PNG + PDF, git-ignored
```

**Two surfaces, and they are not generated from one another.** The markdown files are the
drafting copy; `build_docx.js` and the `ch2`/`ch3`/`ch4_content.js` modules hold the prose
that actually ships.
There is no markdown-to-docx step, so **an edit made in one has to be made in the other.**
This is deliberate — a converter would have to handle the callouts, the struck-through
retractions and the mixed emphasis, and would break on the first edge case — but it is the
one thing about this layout that will bite if forgotten.

**`appendix_content.js` is the exception: it has no markdown copy.** The appendices
transcribe files in the repository rather than argue anything, so a second surface would
only be a second thing to keep in sync. Its header records the command that generated the
reserved-identifier listing in Appendix B.

## Admin fields

The five facts a human has to supply — student ID, supervisor name and designation,
university, campus, submission date — live in **one `ADMIN` object at the top of
`build_docx.js`**. They used to be spread across seven literals in the front matter.
Anything left in `[brackets]` is listed by name at the end of the build:

```
⚠  6 admin field(s) still unfilled — edit ADMIN at the top of this file:
     studentId    [Student ID]
     ...
```

so an unfilled field does not depend on anyone paging through the front matter to spot it.

## Conventions

- **`> **[TO FILL]**` blocks** mark places a human has to write or paste something
  (signatures, dates, a screenshot, a decision that is not ours to make). They are
  meant to be searched for and removed.
- **Every number in the prose traces to a file in this repo.** Where a number is
  contested, retracted or model-specific, the text says so inline rather than in a
  footnote. Numbers that are still open carry a `[TO FILL]`.
- **Figures are regenerated, never screenshotted.** The website's charts are SVG in
  React; the report's are matplotlib from the same underlying numbers, so they print
  properly and the source of each is a cell in the notebook.
- **Two AP conventions are in play** (Ultralytics-val vs COCO 101-point). Any number
  quoted in the report is the COCO one, from `yolo_experiments/ap_compare.py`. See
  `RESULTS.md` § "The board".

## Building the figures

```bash
~/miniconda3/envs/ai_env/bin/python -m jupyter nbconvert \
    --to notebook --execute --inplace report/figures/make_figures.ipynb
```

or just open the notebook in the `ai_env` kernel and run all. Outputs land in
`report/figures/out/` as both PNG (300 dpi, for Word) and PDF (for anything vector).

## Building the Word document

`thesis_draft.docx` is the deliverable. The markdown chapters are the drafting surface;
`build_docx.js` is what turns them into the submitted artifact.

```bash
cd report && npm install && node build_docx.js && python3 update_fields.py
```

**Both commands, every time.** `build_docx.js` writes the document; `update_fields.py`
fills in the Contents, List of Figures and List of Tables. Those three are Word *fields*,
which carry their instruction and not their result, so a freshly built file has three empty
headings until something computes them. `update_fields.py` drives a headless LibreOffice
over UNO to do that, then saves. They stay live fields, so Word still refreshes them on
open — the script only makes the file on disk correct for anyone who never opens Word, and
for the PDF preview below.

⚠ It uses the **system** `python3`, not the `ai_env` conda python: `uno` ships with the
distribution's LibreOffice packages and is not in the conda environment.

Formatting is matched to the supervisor's template (`report_help/Report.pdf`), which is
LaTeX `report` class. Measured off that PDF and reproduced exactly:

| | |
|---|---|
| page | A4, 210 × 297 mm |
| text block | 154 mm wide → 28 mm side margins, 25 mm top and bottom |
| footer | page number centred, 14 mm from the foot |
| front matter | lower-case roman, arabic restarting at Chapter 1 |
| body | 12 pt serif, justified, first-line indent, no blank line between paragraphs |
| chapters | "Chapter N" above the title, on a fresh page |
| figures | full text width, caption below, justified with a symmetric indent |

Computer Modern is a TeX font and is not on a normal Word install, so the body face is
**Times New Roman** — the conventional substitute with the same serif texture, available
everywhere. Change `BODY_FONT` at the top of the script if the department specifies
otherwise.

**Two deliberate choices, so they don't read as oversights:**

1. **Section numbers are literal text, not Word auto-numbering.** Auto-numbering fields
   break when a document moves between Word, LibreOffice and Google Docs, and this one
   will. The cost is that inserting a section means renumbering by hand.
2. **The three lists are real Word fields, not hand-typed.** A hand-typed contents page is
   stale the first time anything moves. They are populated by `update_fields.py` after
   each build, and Word refreshes them again on open.

   ⚠ **The List of Figures and List of Tables collect by paragraph STYLE**
   (`FigureCaption`, `TableCaption`, applied by the `FIGURE()` and `TABLE()` helpers). The
   style's `id` and `name` must be **identical**: a paragraph references a style by its
   `id`, but the `\t` switch inside the field matches by `name`. With `id: "FigureCaption"`
   and `name: "Figure Caption"` the captions render perfectly and the List of Figures
   silently collects nothing. The caption styles deliberately set no formatting of their
   own — the paragraphs format themselves directly, and direct formatting wins — and no
   `outlineLevel`, which would drag every caption into the Contents.

**Three traps in this script that already cost a rebuild each** — don't reintroduce them:

- `ImageRun.transformation` is in **pixels at 96 dpi**, not points. Sizing a figure in
  points renders it at ~70% width with no warning.
- Every numbered list sharing a `numbering.reference` shares **one counter**. Without a
  distinct `instance`, the second list in the document continues the first — Section 1.5
  rendered as "15, 16, 17".
- **Never justify the reference list.** A bare URL cannot break, so justification opens a
  river across the line.
- **`keepNext` on table captions and figure images**, or they strand at a page foot with
  their content overleaf.
- **`MONO` lines must stay under ~72 characters.** At 9.5 pt Consolas inside the indented
  block, anything longer wraps and a two-column listing stops lining up.

`TABLE` derives each column's alignment from its content — right for numeric columns so
decimal points line up, left for prose. An earlier version right-aligned every column but
the first, which made the dataset survey unreadable.

### Checking the output

```bash
soffice --headless --convert-to pdf thesis_draft.docx --outdir /tmp/preview
pdftoppm -jpeg -r 80 /tmp/preview/thesis_draft.pdf /tmp/preview/page
```

Then look at the pages. Type-checking a build script catches nothing about layout.
