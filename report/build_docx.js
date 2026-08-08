/**
 * Builds report/thesis_draft.docx.
 *
 *   cd report && npm install && node build_docx.js
 *
 * ── Why this exists ───────────────────────────────────────────────────────────
 * The markdown chapters are the drafting surface; this is the deliverable.
 * Formatting is matched to the supervisor's template (report_help/Report.pdf),
 * which is LaTeX `report` class, A4, 12pt. Measured off that PDF:
 *
 *   page          A4, 210 x 297 mm
 *   text block    154.5 mm wide  -> 28 mm side margins
 *   top margin    25 mm (mid-chapter), 52 mm on a chapter opening page
 *   footer        page number centred, 14 mm from the foot
 *   front matter  lower-case roman, restarting arabic at the first chapter
 *   headings      numbered, bold, Title Case, no commentary
 *   paragraphs    justified, first-line indent, NO blank line between them
 *
 * Computer Modern is a TeX font and is not on a normal Word install, so the
 * body face is Times New Roman — the conventional substitute, same serif
 * texture, available everywhere. Change BODY_FONT below if the department
 * specifies otherwise.
 *
 * ── Two things that are deliberate ───────────────────────────────────────────
 * 1. Section numbers ("1.2.1") are literal text, not Word auto-numbering.
 *    Auto-numbering fields break when a document is passed between Word,
 *    LibreOffice and Google Docs, and this document will be. The cost is that
 *    inserting a section means renumbering by hand.
 * 2. The table of contents is a real Word field, so it is EMPTY until updated.
 *    Open in Word, right-click it, "Update Field" -> "Update entire table".
 *    A hand-typed contents page would be stale the first time anything moves.
 */

// ═════════════════════════════════════════════════════════════════════════════
// ADMIN FIELDS — the only things in this file a human still has to supply.
// ═════════════════════════════════════════════════════════════════════════════
// Hoisted here on 2026-08-08 because these five facts were previously spread
// across seven places in the front matter, and filling them in meant finding
// every one. Edit them here and rebuild; nothing below repeats a literal.
// Any value left in [brackets] is reported by name at the end of the build, so
// an unfilled field cannot be missed by forgetting to page through the document.

const ADMIN = {
  studentId:  "[Student ID]",
  supervisor: "[Supervisor Name]",
  designation:"[Designation]",
  university: "[University Name]",
  campus:     "[Campus Location]",
  submitDate: "[Date]",          // the date signed on the declaration
  degree:     "Bachelor of Technology",
  repoUrl:    "https://github.com/IshuIsAwake/tb_detection_research",
};

const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType,
  PageBreak, PageNumber, Footer, NumberFormat, TableOfContents, ImageRun,
  LevelFormat, convertMillimetersToTwip, TabStopType, TabStopPosition,
  Table, TableRow, TableCell, WidthType, StyleLevel,
} = require("docx");

// ── Constants ────────────────────────────────────────────────────────────────

const BODY_FONT = "Times New Roman";
const MONO_FONT = "Consolas";
const SZ = 24;            // half-points: 24 = 12pt
const MM = convertMillimetersToTwip;
const INDENT = 360;       // 0.25in first-line indent, matching LaTeX \parindent at 12pt
const FIG_DIR = path.join(__dirname, "figures", "out");

// ── Inline markup ────────────────────────────────────────────────────────────
// Lets the content below be written as readable text instead of run arrays.
//   **bold**  *italic*  `mono`
// Splitting on a single regex keeps the delimiters balanced by construction.

function runs(text, extra = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)/g;
  let last = 0, m;
  const push = (t, opts) => {
    if (t) out.push(new TextRun({ text: t, font: BODY_FONT, size: SZ, ...extra, ...opts }));
  };
  while ((m = re.exec(text)) !== null) {
    push(text.slice(last, m.index));
    const tok = m[0];
    if (tok.startsWith("**")) push(tok.slice(2, -2), { bold: true });
    else if (tok.startsWith("`")) push(tok.slice(1, -1), { font: MONO_FONT, size: SZ - 2 });
    else push(tok.slice(1, -1), { italics: true });
    last = m.index + tok.length;
  }
  push(text.slice(last));
  return out;
}

// ── Block helpers ────────────────────────────────────────────────────────────

/** Body paragraph. `lead: true` = first paragraph after a heading, so no indent. */
const P = (text, { lead = false } = {}) =>
  new Paragraph({
    children: runs(text),
    alignment: AlignmentType.JUSTIFIED,
    indent: lead ? undefined : { firstLine: INDENT },
    spacing: { line: 276, after: 0 },   // 1.15 line, no inter-paragraph gap (LaTeX look)
  });

const SPACER = () => new Paragraph({ text: "", spacing: { after: 120 } });

/** Chapter opener: "Chapter N" above the title, on a fresh page. */
const CHAPTER = (n, title) => [
  new Paragraph({
    children: [new PageBreak()],
  }),
  new Paragraph({
    children: [new TextRun({ text: `Chapter ${n}`, font: BODY_FONT, size: 34, bold: true })],
    spacing: { before: MM(20), after: 200 },
  }),
  new Paragraph({
    text: title,
    heading: HeadingLevel.HEADING_1,
    spacing: { after: 480 },
  }),
];

/** Unnumbered front-matter heading that still reaches the table of contents. */
const FRONT_HEADING = (title, { breakBefore = true } = {}) => {
  const out = [];
  if (breakBefore) out.push(new Paragraph({ children: [new PageBreak()] }));
  out.push(new Paragraph({ text: title, heading: HeadingLevel.HEADING_1, spacing: { before: MM(15), after: 360 } }));
  return out;
};

const H2 = (text) => new Paragraph({
  text, heading: HeadingLevel.HEADING_2, spacing: { before: 360, after: 180 },
});

const H3 = (text) => new Paragraph({
  text, heading: HeadingLevel.HEADING_3, spacing: { before: 280, after: 140 },
});

const BULLET = (text) => new Paragraph({
  children: runs(text),
  numbering: { reference: "bullets", level: 0 },
  alignment: AlignmentType.JUSTIFIED,
  spacing: { line: 276, after: 60 },
});

/**
 * Numbered list item.
 *
 * ⚠ `instance` is NOT optional in practice. Every list sharing a numbering
 * reference shares one counter, so without a distinct instance the second list
 * in the document starts where the first stopped — Section 1.5 rendered as
 * "15, 16, 17" before this was added. Give each independent list its own number.
 */
const NUMBERED = (text, instance = 0) => new Paragraph({
  children: runs(text),
  numbering: { reference: "ordered", level: 0, instance },
  alignment: AlignmentType.JUSTIFIED,
  spacing: { line: 276, after: 60 },
});

/** Placeholder the author has to resolve. Visually loud so it cannot ship by accident. */
const TOFILL = (text) => new Paragraph({
  children: [new TextRun({ text: `[TO FILL]  ${text}`, font: BODY_FONT, size: SZ - 2, italics: true, color: "B03A2E" })],
  spacing: { before: 160, after: 160 },
  indent: { left: 360 },
  border: { left: { style: "single", size: 12, color: "B03A2E", space: 8 } },
});

/**
 * Booktabs-style table: rule above the header, rule below it, rule at the foot,
 * and no vertical lines anywhere. Matches the template, and vertical rules in a
 * numeric table are noise that competes with the numbers.
 *
 * `caption` renders ABOVE the table, which is the convention for tables and the
 * opposite of the convention for figures.
 * `props` is an array of relative column widths; it is normalised to the 154 mm
 * text block. Cell widths and column widths must BOTH be set, in DXA — percentage
 * widths render wrong outside Word.
 */
function TABLE(number, caption, headers, rows, props) {
  const TOTAL = 8731;                    // 154 mm in DXA
  const w = props || headers.map(() => 1);
  const sum = w.reduce((a, b) => a + b, 0);
  const cols = w.map((x) => Math.round((x / sum) * TOTAL));
  cols[cols.length - 1] += TOTAL - cols.reduce((a, b) => a + b, 0);  // absorb rounding

  // Column alignment is derived, not declared: right-align a column when most of
  // its body cells read as numbers, so decimal points line up; left-align text.
  // Right-aligning a prose column (as an earlier version did to every column but
  // the first) makes a table of descriptions unreadable.
  const numeric = headers.map((_, i) => {
    if (i === 0) return false;
    const vals = rows.map((r) => String(r[i]).replace(/\*/g, "").trim());
    const hits = vals.filter((v) => /^[−+-]?[\d.,]+[%×]?$/.test(v) || /^\d/.test(v) || v === "—");
    return hits.length > vals.length / 2;
  });

  const rule = (sz) => ({ style: "single", size: sz, color: "000000" });
  const none = { style: "none", size: 0, color: "FFFFFF" };
  const cell = (text, i, { head = false, last = false } = {}) => new TableCell({
    width: { size: cols[i], type: WidthType.DXA },
    margins: { top: 60, bottom: 60, left: 90, right: 90 },
    borders: {
      top: head ? rule(12) : none,
      bottom: head ? rule(6) : (last ? rule(12) : none),
      left: none, right: none,
    },
    children: [new Paragraph({
      alignment: numeric[i] ? AlignmentType.RIGHT : AlignmentType.LEFT,
      spacing: { line: 240, after: 0 },
      children: runs(String(text), { size: SZ - 3, ...(head ? { bold: true } : {}) }),
    })],
  });

  return [
    new Paragraph({
      style: "TableCaption",   // collected by the List of Tables; no visual effect
      spacing: { before: 240, after: 100 },
      alignment: AlignmentType.JUSTIFIED,
      keepNext: true,   // else the caption strands at a page foot with the table overleaf
      children: [
        new TextRun({ text: `Table ${number}: `, font: BODY_FONT, size: SZ - 2, bold: true }),
        ...runs(caption, { size: SZ - 2 }),
      ],
    }),
    new Table({
      columnWidths: cols,
      width: { size: TOTAL, type: WidthType.DXA },
      rows: [
        new TableRow({
          tableHeader: true, cantSplit: true,
          children: headers.map((h, i) => cell(h, i, { head: true })),
        }),
        ...rows.map((r, ri) => new TableRow({
          cantSplit: true,
          children: r.map((c, i) => cell(c, i, { last: ri === rows.length - 1 })),
        })),
      ],
    }),
    new Paragraph({ text: "", spacing: { after: 200 } }),
  ];
}

/**
 * Fixed-width block for directory listings and short config excerpts.
 * One Paragraph per line — docx has no multi-line run, and a "\n" inside a
 * TextRun is silently dropped rather than rendered.
 */
const MONO = (lines) => lines.map((ln, i) => new Paragraph({
  children: [new TextRun({ text: ln, font: MONO_FONT, size: SZ - 5 })],
  spacing: { line: 240, before: i === 0 ? 160 : 0, after: i === lines.length - 1 ? 200 : 0 },
  indent: { left: 360 },
}));

/** Reads a PNG's IHDR so figures keep their aspect ratio at the text width. */
function pngSize(file) {
  const b = fs.readFileSync(file);
  return { width: b.readUInt32BE(16), height: b.readUInt32BE(20) };
}

/** Figure with the caption BELOW, as the template has it. */
function FIGURE(name, number, caption) {
  const file = path.join(FIG_DIR, `${name}.png`);
  if (!fs.existsSync(file)) {
    return [TOFILL(`Figure ${number} missing — run report/figures/make_figures.ipynb to generate ${name}.png`)];
  }
  const { width, height } = pngSize(file);
  // ImageRun.transformation is in PIXELS AT 96 DPI, not points. The 154 mm text
  // block is 6.06 in, so full width is 6.06 * 96 = 582 px. Sizing this in points
  // silently renders every figure at ~70% width.
  const targetW = 582;
  const targetH = Math.round((height / width) * targetW);
  return [
    SPACER(),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      children: [new ImageRun({
        type: "png",
        data: fs.readFileSync(file),
        transformation: { width: targetW, height: targetH },
      })],
      spacing: { after: 120 },
      keepNext: true,   // the caption sits below, and must not land on the next page
    }),
    new Paragraph({
      // Justified with a symmetric indent, which is what LaTeX's caption package
      // does once a caption wraps. Centring a wrapped caption strands the last
      // fragment on its own line.
      style: "FigureCaption",   // collected by the List of Figures; no visual effect
      alignment: AlignmentType.JUSTIFIED,
      indent: { left: 340, right: 340 },
      spacing: { after: 240 },
      children: [
        new TextRun({ text: `Figure ${number}: `, font: BODY_FONT, size: SZ - 2, bold: true }),
        ...runs(caption, { size: SZ - 2 }),
      ],
    }),
  ];
}

// ═════════════════════════════════════════════════════════════════════════════
// TITLE PAGE
// ═════════════════════════════════════════════════════════════════════════════

const centered = (text, { size = SZ, bold = false, before = 0, after = 0, italics = false } = {}) =>
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before, after },
    children: [new TextRun({ text, font: BODY_FONT, size, bold, italics })],
  });

const titlePage = [
  // Each line is a complete phrase, so the title never breaks mid-clause. At 18pt
  // the longest line here measures ~130 mm inside a 154 mm block.
  centered("Tuberculosis Lesion Detection on Chest X-rays:", { size: 36, bold: true, before: MM(35) }),
  centered("An Equal-Footing Benchmark of CNN Detectors,", { size: 36, bold: true }),
  centered("and an Audit of the Benchmark's Image-Level Labels", { size: 36, bold: true, after: MM(18) }),
  centered("Practice School II / Thesis Report", { size: 28, after: MM(25) }),
  centered("Submitted by:", { size: 26, after: 120 }),
  centered("Ishan Batra", { size: 28, bold: true }),
  centered(`ID: ${ADMIN.studentId}`, { size: 26, after: MM(20) }),
  centered("Under the Supervision of:", { size: 26, after: 120 }),
  centered(ADMIN.supervisor, { size: 28, bold: true }),
  centered(ADMIN.designation, { size: 26, after: MM(25) }),
  centered("Department of Computer Science & Engineering", { size: 26 }),
  centered(ADMIN.university, { size: 26 }),
  centered("August 2026", { size: 26 }),
];

// ═════════════════════════════════════════════════════════════════════════════
// FRONT MATTER
// ═════════════════════════════════════════════════════════════════════════════

const TITLE_QUOTED =
  "“Tuberculosis Lesion Detection on Chest X-rays: An Equal-Footing Benchmark of " +
  "CNN Detectors and an Audit of the Benchmark's Image-Level Labels”";

const frontMatter = [
  ...FRONT_HEADING("Certificate from Supervisor", { breakBefore: false }),
  P(`This is to certify that the thesis titled ${TITLE_QUOTED} submitted by Ishan Batra (ID: ${ADMIN.studentId}) in partial fulfillment of the requirements for the award of the degree of ${ADMIN.degree}, is an authentic record of research and development work carried out by him under my supervision and guidance.`, { lead: true }),
  SPACER(),
  P("The results presented in this report have been verified and have not been submitted in part or full to any other University or Institution for the award of any degree or diploma.", { lead: true }),
  SPACER(), SPACER(), SPACER(),
  new Paragraph({
    tabStops: [{ type: TabStopType.RIGHT, position: TabStopPosition.MAX }],
    children: [new TextRun({ text: `${ADMIN.supervisor}\t[Head of Department]`, font: BODY_FONT, size: SZ })],
  }),
  new Paragraph({
    tabStops: [{ type: TabStopType.RIGHT, position: TabStopPosition.MAX }],
    children: [new TextRun({ text: `${ADMIN.designation}\tDepartment of CSE`, font: BODY_FONT, size: SZ })],
  }),
  new Paragraph({
    tabStops: [{ type: TabStopType.RIGHT, position: TabStopPosition.MAX }],
    children: [new TextRun({ text: `Department of CSE\t${ADMIN.university}`, font: BODY_FONT, size: SZ })],
  }),

  ...FRONT_HEADING("Student Declaration"),
  P(`I hereby declare that the work presented in this thesis titled ${TITLE_QUOTED} is an authentic record of my own research work performed under the supervision of ${ADMIN.supervisor}.`, { lead: true }),
  SPACER(),
  P("I have strictly adhered to standard academic integrity principles and have properly cited all literature, libraries, frameworks, and datasets used in this work. All datasets employed in this study (TBX11K, NIH ChestX-ray14, VinDr-CXR, Shenzhen and Montgomery) are publicly available and are cited in the References. Pretrained weights used for initialisation are attributed in Chapter 3. This report has not been submitted to any other university or institute for any degree, diploma, or academic recognition.", { lead: true }),
  SPACER(), SPACER(), SPACER(),
  new Paragraph({
    tabStops: [{ type: TabStopType.RIGHT, position: TabStopPosition.MAX }],
    children: [new TextRun({ text: `Date: ${ADMIN.submitDate}\tIshan Batra`, font: BODY_FONT, size: SZ })],
  }),
  new Paragraph({
    tabStops: [{ type: TabStopType.RIGHT, position: TabStopPosition.MAX }],
    children: [new TextRun({ text: `Place: ${ADMIN.campus}\tID: ${ADMIN.studentId}`, font: BODY_FONT, size: SZ })],
  }),

  ...FRONT_HEADING("Acknowledgement"),
  P(`I thank my supervisor, ${ADMIN.supervisor}, for the guidance that shaped this work, and in particular for letting a negative result stay a negative result. The most useful finding here is that a model I had built and measured was reading the wrong thing, and reporting that honestly was easier with a supervisor who treated it as a result rather than a failure.`, { lead: true }),
  P("I thank the Department of Computer Science & Engineering for the computational resources this work depended on. A study of this shape is mostly waiting for runs to finish, and the access made the difference between measuring something and guessing at it."),
  P("The datasets used here exist because other people did the slow work of collecting and annotating them, and released them for anyone to use. TBX11K, NIH ChestX-ray14, VinDr-CXR, and the Shenzhen and Montgomery sets are cited in the References, but a citation understates the debt: none of this would have been possible without them."),
  P("Finally, I thank my family and my friends, who put up with a great deal of talk about chest X-rays and bounding boxes over the past few months, and were patient about it."),

  ...FRONT_HEADING("Abstract"),
  P("Tuberculosis remains the world's deadliest single infectious disease, with 10.7 million new cases and 1.23 million deaths recorded in 2024. Chest radiography is the practical screening instrument in high-burden settings, and computer-aided detection is attractive there because the disease burden falls precisely where trained thoracic radiologists are least available. This work studies tuberculosis lesion **detection** — predicting a bounding box around the diseased tissue — rather than image-level classification, using the TBX11K benchmark.", { lead: true }),
  P("The first contribution is a common measurement harness. Three convolutional detector families (YOLOv8, RetinaNet and Faster R-CNN) were trained and scored on one frozen data split, one metric and one scoring implementation, so that a comparison between architectures is not confounded by differences in evaluation. The harness's own variability was measured from replicate runs at a standard deviation of approximately 0.010 mAP50, which fixed a significance threshold of ±0.025 against which every subsequent claim is judged. Against that threshold, four pretraining chains, six backbone freeze depths and three augmentation policies — ten configurations in total — fall within a single band of width 0.026. Initialisation, freeze depth and augmentation do not move this task at the available data scale; the limiting factor is the 559 annotated training images."),
  P("The second contribution is an audit of the benchmark itself. A logistic regression fitted to eight scalar features extracted from the black background outside the patient, containing no anatomical information, separates the TBX11K tuberculosis folder from its sick-but-not-tuberculosis folder at an AUROC of 0.815. The image-level label in TBX11K is therefore confounded with the acquisition folder from which an image originates. A classifier achieving an AUROC of 1.000 in-domain falls to 52.3% accuracy against a 51.1% majority baseline on external Shenzhen radiographs, which is chance performance. The detector, evaluated on the same images, attains an AUROC of 0.955 and places its highest-confidence box on the lung side named by the reporting radiologist in 90 to 94 per cent of cases. The mechanism is structural: the detector is trained on positive images exclusively, so it never observed a negative image carrying a label and the shortcut was never available to its training objective."),
  P("Two under-used techniques were implemented and measured: self-supervised BYOL pretraining on 112,120 unlabelled chest radiographs, and a differentiable photometric preprocessing front-end trained end-to-end on the detection loss. Both are reported as measured null results, together with the mechanism responsible for each."),
  SPACER(),
  new Paragraph({
    alignment: AlignmentType.JUSTIFIED,
    children: [
      new TextRun({ text: "Keywords: ", font: BODY_FONT, size: SZ, bold: true }),
      new TextRun({ text: "tuberculosis, chest radiography, object detection, RetinaNet, self-supervised learning, dataset shortcut, external validation, TBX11K", font: BODY_FONT, size: SZ }),
    ],
  }),

  // The three lists are real Word fields, populated by `node update_fields.js`
  // after the build. They carry w:dirty, so Word also refreshes them on open and
  // after any edit that changes pagination — there is nothing to do by hand.
  //   Contents      \o "1-3"          — the numbered headings
  //   List of Figures  \t "FigureCaption,1"  — paragraphs in the caption styles set
  //   List of Tables   \t "TableCaption,1"   — on the FIGURE() and TABLE() helpers
  // ⚠ `hyperlink`, singular. `hyperlinks` is silently ignored and drops the \h switch.
  ...FRONT_HEADING("Contents"),
  new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-3" }),

  ...FRONT_HEADING("List of Figures"),
  new TableOfContents("List of Figures", {
    hyperlink: true,
    stylesWithLevels: [new StyleLevel("FigureCaption", 1)],
  }),

  ...FRONT_HEADING("List of Tables"),
  new TableOfContents("List of Tables", {
    hyperlink: true,
    stylesWithLevels: [new StyleLevel("TableCaption", 1)],
  }),

  ...FRONT_HEADING("List of Abbreviations"),
  ...[
    ["AP", "Average Precision"],
    ["AUROC", "Area Under the Receiver Operating Characteristic Curve"],
    ["BYOL", "Bootstrap Your Own Latent (a self-supervised learning method)"],
    ["CAD", "Computer-Aided Detection / Diagnosis"],
    ["CLAHE", "Contrast-Limited Adaptive Histogram Equalisation"],
    ["CNN", "Convolutional Neural Network"],
    ["COCO", "Common Objects in Context (dataset and its average-precision convention)"],
    ["CXR", "Chest X-ray (chest radiograph)"],
    ["DETR", "Detection Transformer"],
    ["FPN", "Feature Pyramid Network"],
    ["HIV", "Human Immunodeficiency Virus"],
    ["IoU", "Intersection over Union"],
    ["LMIC", "Low- and Middle-Income Country"],
    ["mAP50", "Mean Average Precision at an IoU threshold of 0.5"],
    ["MDR-TB", "Multidrug-Resistant Tuberculosis"],
    ["NIH", "National Institutes of Health (here, the ChestX-ray14 dataset)"],
    ["NMS", "Non-Maximum Suppression"],
    ["RPN", "Region Proposal Network"],
    ["SSD", "Single Shot MultiBox Detector"],
    ["SSL", "Self-Supervised Learning"],
    ["SSM", "State Space Model"],
    ["TB", "Tuberculosis"],
    ["TPP", "Target Product Profile (World Health Organization)"],
    ["ViT", "Vision Transformer"],
    ["WHO", "World Health Organization"],
    ["YOLO", "You Only Look Once"],
  ].map(([abbr, full]) => new Paragraph({
    tabStops: [{ type: TabStopType.LEFT, position: 1700 }],
    spacing: { after: 40 },
    children: [
      new TextRun({ text: abbr, font: BODY_FONT, size: SZ, bold: true }),
      new TextRun({ text: `\t${full}`, font: BODY_FONT, size: SZ }),
    ],
  })),
];

// ═════════════════════════════════════════════════════════════════════════════
// CHAPTER 1 — INTRODUCTION
// ═════════════════════════════════════════════════════════════════════════════

const chapter1 = [
  ...CHAPTER(1, "Introduction"),

  H2("1.1  Background and Motivation"),

  H3("1.1.1  Tuberculosis: The Disease and Its Two Forms"),
  P("Tuberculosis is an infectious disease caused by the bacterium *Mycobacterium tuberculosis*. It principally attacks the lungs, and it is transmitted through the air: when a person with active pulmonary tuberculosis coughs or sneezes, they release bacteria that others subsequently inhale. Inhaling a small number of bacteria is sufficient to establish infection [1].", { lead: true }),
  P("The infection presents in two markedly different forms, and the distinction between them underlies everything that follows. In **latent tuberculosis**, the bacteria are present but the immune system contains them. The individual has no symptoms, does not feel unwell, and cannot transmit the infection. Approximately one quarter of the world's population is estimated to carry the bacteria in this state [1]. In **active tuberculosis**, the bacteria multiply and the individual becomes ill, presenting with chronic cough, frequently accompanied by blood, together with chest pain, weight loss, night sweats and fever. A person with active pulmonary tuberculosis is highly contagious [1]."),
  P("An individual with latent tuberculosis has a 5 to 10 per cent probability of progressing to active disease at some point during their lifetime [2]. That small proportion, applied to a very large population, constitutes the entire public-health problem, and it is the reason that population screening exists at all."),
  P("Figure 1.1 illustrates this filter. Approximately two billion latent infections give rise to 10.7 million active cases annually, which in turn give rise to 1.23 million deaths. The three stages differ by orders of magnitude, and the figure is therefore drawn on a logarithmic scale: on a linear axis the final stage would represent 0.06 per cent of the first and would be visually indistinguishable from zero, conveying the incorrect impression that little occurs at that transition."),
  ...FIGURE("fig_1_1_cascade", "1.1", "The tuberculosis cascade, 2024. Bars are logarithmically scaled and the conversion rate between successive stages is annotated. Data from the WHO Tuberculosis fact sheet, 2024 reporting year [2]; latent-infection prevalence from the WHO Tuberculosis health topic [1]."),

  H3("1.1.2  Global Burden and Geographic Distribution"),
  P("The World Health Organization's 2024 reporting year, published in the Global Tuberculosis Report 2025, records 10.7 million new active cases (5.8 million men, 3.7 million women and 1.2 million children) and 1.23 million deaths, of which 150,000 occurred among people living with HIV [2]. Tuberculosis is the world's leading cause of death from a single infectious agent and ranks among the ten leading causes of death overall. An estimated 83 million lives have been saved through global control efforts since the year 2000. The disease is both preventable and curable, which is what makes an annual mortality of 1.23 million a problem of delivery rather than a purely biological one.", { lead: true }),
  P("The burden is not evenly distributed. Three WHO regions account for 86 per cent of new cases: South-East Asia (34 per cent), the Western Pacific (27 per cent) and Africa (25 per cent) [2]. Figure 1.2 presents this distribution. Eight countries carry approximately two thirds of the global total, with India alone accounting for one quarter, as shown in Figure 1.3. Around 87 per cent of new cases occur within thirty high-burden countries, and more than 80 per cent of cases and deaths fall on low- and middle-income countries [2]."),
  ...FIGURE("fig_1_2_regions", "1.2", "New tuberculosis cases by WHO region, 2024. The three highest-burden regions together account for 86 per cent of all new cases. The residual category is inferred as the balance to 100 per cent. Data from [2]."),
  ...FIGURE("fig_1_3_countries", "1.3", "The eight countries accounting for approximately two thirds of global tuberculosis cases, 2024. The five highest-burden countries alone account for 55 per cent. Data from [2] and [5]."),
  P("This distribution is the single most consequential fact for the development of tuberculosis screening systems based on artificial intelligence. The disease concentrates precisely where trained thoracic radiologists are least available. A model capable of running offline on a portable radiography unit in a district clinic may therefore deliver greater practical benefit than a marginal improvement in accuracy achieved in a teaching hospital.", { lead: true }),
  P("Three further properties render the disease more difficult than any single figure conveys."),
  BULLET("**Drug resistance.** Multidrug-resistant tuberculosis constitutes a persistent public-health emergency. Where a patient does not complete an antibiotic course lasting several months, surviving bacteria mutate and acquire resistance to the standard drugs. The replacement regimens are expensive, toxic and slow to act, and only approximately two in five people with drug-resistant tuberculosis accessed treatment in 2024 [2]."),
  BULLET("**Interaction with HIV.** Tuberculosis is the leading cause of death among people living with HIV, who are approximately twelve times more likely to develop active disease because their immune systems cannot maintain the infection in a latent state [3]."),
  BULLET("**Association with poverty.** Tuberculosis predominantly affects adults during their most economically productive years. Approximately half of those treated face catastrophic costs, defined as the loss of more than 20 per cent of household income to medical expenditure and forgone wages [2]. The largest single attributable driver of new cases worldwide is undernutrition, accounting for 0.97 million cases in 2024, ahead of diabetes (0.93 million), alcohol use disorders (0.74 million), smoking (0.70 million) and HIV (0.57 million) [2], as shown in Figure 1.4. Tuberculosis is a disease of poverty that happens to have a bacterial cause."),
  ...FIGURE("fig_1_4_risk_factors", "1.4", "New tuberculosis cases attributable to risk factors, 2024. These attributions overlap and do not sum to the 10.7 million total. Data from [2]."),

  H3("1.1.3  Chest Radiography as a Triage Modality"),
  P("The confirmatory diagnostic tests for tuberculosis perform well individually. Sputum culture remains the reference standard, with sensitivity approaching 100 per cent, but requires several weeks to cultivate the bacteria. Molecular assays such as Xpert MTB/RIF return a result within two hours and additionally report rifampicin resistance, but require cartridges, an instrument and a sputum sample that the patient is able to produce. Sputum smear microscopy is inexpensive but insensitive, requiring a high bacterial load to yield a positive result.", { lead: true }),
  P("None of these is suitable as a first-line filter applied across a population. A screening queue consists predominantly of healthy individuals, and the confirmatory tests are variously too slow, too costly or too demanding of the patient to be administered to all of them."),
  P("Chest radiography occupies this gap. It is rapid, inexpensive, widely available, requires nothing of the patient beyond remaining still, and is highly sensitive to tuberculosis, since the disease damages lung tissue and that damage is radiographically visible. Its recognised limitation is specificity: tuberculous scarring resembles numerous other conditions, and a healed lesion resembles an active one. That limitation is considerably less consequential when the radiograph is used to determine which patients receive the expensive confirmatory test rather than to establish the diagnosis itself."),
  P("This role is formalised in the World Health Organization's Target Product Profile, which specifies that a tuberculosis triage test must achieve at least 90 per cent sensitivity and 70 per cent specificity [4]. Sensitivity is the binding constraint: a missed active case leaves the patient untreated and infectious, whereas a false alarm costs one confirmatory test."),

  H3("1.1.4  Computer-Aided Detection of Tuberculosis"),
  P("Interpreting a chest radiograph for tuberculosis is genuinely difficult, and the benchmark employed in this work quantifies that difficulty. On TBX11K, experienced radiologists achieved 68.7 per cent accuracy against the microbiologically confirmed reference standard [5]. This constitutes the human baseline against which the field operates.", { lead: true }),
  P("Computer-aided detection for tuberculosis is approximately seventy years old. The field began in the 1960s with the objective of complete automation, retreated following that objective's failure, re-emerged as rule-based rib subtraction, then as classical machine learning employing hand-designed features — the period during which CAD4TB, still the most widely deployed tuberculosis screening system in the world, originated — and shifted again toward learned features after 2014. Chapter 2 presents this history in full, because two of its lessons bear directly on the results reported here: algorithms are downstream of data, and the field has twice mistaken an artefact of a benchmark for genuine progress."),
  P("The most recent change concerns annotation rather than architecture. Until 2020, public tuberculosis datasets carried a single label for each image, indicating the presence or absence of disease. The TBX11K dataset [5] published 11,200 chest radiographs in which the tuberculosis-positive images carry bounding boxes delineating individual lesions, separated into active and obsolete (healed) categories. This is what renders tuberculosis *detection*, as distinct from tuberculosis classification, a task that can be trained and evaluated at all."),

  H3("1.1.5  Motivation for the Present Study"),
  P("This project was conducted over approximately three months using a laptop equipped with an NVIDIA RTX 3050 (6 GB) and freely available Kaggle GPU sessions. It began from a straightforward question: in tuberculosis lesion detection, which interventions genuinely improve performance?", { lead: true }),
  P("That question proved more difficult to answer than anticipated, for reasons largely unrelated to modelling. Published tuberculosis detection results are difficult to compare with one another and, as Section 1.2 sets out, several of the most frequently cited figures in the field are measured on data or under conventions that do not transfer. Obtaining a reliable answer required constructing the measurement apparatus before conducting any of the substantive experiments, and a substantial proportion of this report's contribution consists of that apparatus and what it subsequently revealed."),

  H2("1.2  Problem Statement"),

  H3("1.2.1  Limitations of the Current Evidence Base"),
  P("Tuberculosis detection on chest radiographs is an active field with a substantial published literature, and it is difficult to determine from that literature which technique is responsible for which improvement. Four factors contribute to this difficulty.", { lead: true }),
  P("**Published results are not measured on a common footing.** Studies employ different datasets, different training and test partitions, different image resolutions and different average-precision conventions. The discrepancy arising from the average-precision convention alone is substantial and, as measured in Section 4.2, is *model-specific*: converting the results obtained in this work from the Ultralytics convention to the COCO 101-point convention employed in the literature displaces one model by 0.0003 and another by 0.065. No constant correction exists. Two figures drawn from two studies are therefore not comparable unless both were produced by the same scoring implementation, which is seldom the case."),
  P("**A substantial proportion of the strongest results are obtained on closed data.** Several high-performing commercial tuberculosis screening systems report performance on private cohorts that cannot be independently re-evaluated. Certain public datasets carry documented problems of their own: NIH ChestX-ray14, the largest public chest radiograph corpus and the source employed for self-supervised pretraining in this work, carries labels extracted from radiology reports by natural-language processing rather than read from the images, and exhibits documented patient-level overlap between partitions. A result obtained on such a corpus is not invalid, but neither is it directly usable as evidence concerning lesion-level detection."),
  P("**Architectures are rarely compared with all other factors held constant.** The field has progressed from convolutional detectors to Vision Transformer backbones and, more recently, to state-space (Mamba) backbones. Published comparisons typically vary the backbone, the pretraining regime, the augmentation policy and the training schedule simultaneously. For detection at the data scale available in this work, comprising a few hundred annotated images, the reported evidence suggests that convolutional detectors remain competitive with transformer and state-space alternatives; this is difficult to confirm from the literature, however, because the comparison is almost never conducted with the remainder of the pipeline held fixed."),
  P("**Certain techniques that are standard in adjacent fields are seldom applied here.** Self-supervised pretraining on unlabelled chest radiographs is well established for classification and for general abnormality localisation, but the transfer stage onto tuberculosis lesion detection specifically remains largely unexamined. Learnable differentiable image preprocessing, in which the enhancement parameters are optimised by gradient descent jointly with the detector rather than fixed in advance, appears not to have been applied to tuberculosis radiographs at all; the closest published work fixes an adaptive preprocessing pipeline in advance rather than learning it, as discussed in Section 2.3."),
  P("Taken together, the problem addressed by this work may be stated as follows: to establish the performance genuinely attainable by a fairly measured convolutional detector on tuberculosis lesion detection, by evaluating several detector families on one dataset, one partition, one metric and one scoring implementation; and subsequently to determine whether two under-used techniques, namely in-domain self-supervised pretraining and a learnable photometric front-end, improve that performance by a margin exceeding the measurement's own variability."),

  H3("1.2.2  Reformulation of the Problem"),
  P("Two measurements obtained during the course of the work altered the nature of the problem.", { lead: true }),
  P("The first concerned the noise floor. Repeating an identical configuration produced mAP50 differences of 0.0000, 0.0082 and 0.0255 across three replicate pairs. This establishes a significance threshold of ±0.025 and, in doing so, retired several differences that had previously been recorded as findings. It further implied that the majority of the recipe-level interventions under test could not be measured reliably from a single training run."),
  P("The second was more consequential. The image-level classifier stage of the pipeline attained an AUROC of 1.000 on the held-out test set, representing perfect discrimination on a task where radiologists achieve 68.7 per cent. Rather than record this result, it was audited. A logistic regression fitted to eight scalar features extracted from the black background *outside the patient* separates the TBX11K tuberculosis images from its sick-but-not-tuberculosis images at an AUROC of 0.815. In TBX11K the image-level label corresponds exactly to the folder in which an image resides, and those folders differ in acquisition and normalisation characteristics; consequently any image-level result obtained on that benchmark is confounded with provenance. The same model checkpoint achieves 52.3 per cent accuracy against a 51.1 per cent majority baseline on external Shenzhen radiographs, which represents chance performance."),
  P("A third question therefore joined the first two, and it is the question upon which this report now rests: does the confound extend to the detector, and if it does not, what accounts for its absence?"),
  P("The answer is that the confound does not extend to the detector, and that the reason is structural rather than incidental. The detector is trained exclusively on tuberculosis-positive images, and therefore never observed a negative image carrying a label; no cross-folder contrast existed within its training objective for gradient descent to exploit. On the same external images where the classifier performs at chance, the detector attains an AUROC of 0.955 and places its highest-confidence bounding box on the lung side named by the reporting radiologist in 90 to 94 per cent of cases."),

  H2("1.3  Objectives of the Thesis"),
  P("The objectives are enumerated below so that Chapter 5 may report against each in turn. Each is stated in verifiable terms and identifies the section in which it is addressed.", { lead: true }),
  NUMBERED("**Construction of a frozen measurement harness.** A single data partition, created once and never regenerated, a single evaluation metric, and one scoring implementation employed by every model, such that a difference between two rows of a results table represents a difference between two models. (Sections 3.2 and 3.6.)"),
  NUMBERED("**Characterisation of the harness's intrinsic variability prior to interpreting any result obtained from it.** Measurement of the run-to-run variability of an unchanged configuration, and derivation from it of a significance threshold against which all subsequent claims are assessed. (Sections 3.7 and 4.3.)"),
  NUMBERED("**Equal-footing benchmarking of convolutional detector families.** Training and evaluation of YOLOv8, RetinaNet and Faster R-CNN under identical data, partition, resolution, metric and evaluation code, with results reported in the units employed by the literature. (Section 4.4.)"),
  NUMBERED("**Ablation of the standard recipe axes to determine which are consequential at this data scale.** Pretraining chain, backbone freeze depth and augmentation policy, each varied with all other factors held constant. (Section 4.5.)"),
  NUMBERED("**Implementation and rigorous measurement of two under-used techniques.** In-domain self-supervised pretraining (BYOL applied to 112,120 unlabelled NIH chest radiographs, optionally followed by a supervised VinDr-CXR detection stage), and a differentiable photometric preprocessing front-end trained end-to-end on the detection loss. The measured effect is to be reported against the threshold established under Objective 2 irrespective of its sign. (Sections 4.6 and 4.7.)"),
  NUMBERED("**Evaluation beyond a single held-out partition.** Rotating-fold cross-validation across every annotated positive image, a confidence-independent recall ceiling, and evaluation on external chest radiograph sources on which the model was never trained. (Sections 4.8 to 4.11.)"),
  NUMBERED("**Audit of the benchmark's own labels prior to reporting results derived from them.** Explicit determination of whether an image-level result on TBX11K can be produced without recourse to anatomical information, and verification of whether the learned representation survives a change of data source. (Section 4.10.)"),
  NUMBERED("**Identification of the configuration suitable for deployment, together with the requirements for deploying it.** Selection against the criterion relevant to a triage instrument, namely specificity at a fixed sensitivity, rather than against detection average precision alone, and documentation of the work remaining before clinical use. (Sections 4.12 and 5.4.)"),
  P("Deployment itself constitutes future work and is identified as such in Section 1.4.", { lead: true }),

  H2("1.4  Scope of the Work"),
  P("This section is deliberately restrictive. The majority of the limitations recorded below arise from constraints on computational budget or data availability rather than from design preference, and stating this is more informative than presenting them as design decisions.", { lead: true }),

  H3("1.4.1  Inclusions"),
  BULLET("**Pulmonary tuberculosis on frontal chest radiographs**, at a resolution of 512 × 512 pixels, which is the resolution at which TBX11K is distributed."),
  BULLET("**Detection**, defined as predicting a bounding box around each lesion, as the principal task. Image-level classification is examined, but as a component of the pipeline and subsequently as the subject of the label audit, rather than as a metric to be optimised."),
  BULLET("**Convolutional detector families**: YOLOv8 (one-stage, anchor-free), RetinaNet with a ResNet-50 Feature Pyramid Network backbone (one-stage, anchor-based, focal loss) and Faster R-CNN (two-stage)."),
  BULLET("**Transfer and pretraining regimes**: COCO-pretrained detection weights, BYOL self-supervised pretraining on NIH ChestX-ray14, and a supervised VinDr-CXR abnormality-detection stage, evaluated in all four combinations."),
  BULLET("**Evaluation**: a sealed 361-image test partition, five-fold rotating cross-validation across all 799 annotated positive images, and three external sources (Shenzhen, Montgomery, and the DA/DB collections) on which no training was performed."),

  H3("1.4.2  Distribution of Effort"),
  P("The majority of the work concerns the detector. This allocation was determined early in the project on the following reasoning: image-level tuberculosis classification on this benchmark appeared close to solved, the classifier having attained an AUROC of 1.000, and no improvement is available on a perfect score. Detection was demonstrably unsolved, and the available computation was therefore directed there.", { lead: true }),
  P("That reasoning proved correct for the wrong reason. Chapter 4 demonstrates that the classifier's perfect score reflected the acquisition folder from which each image originated rather than the disease within it, and Chapter 5 returns to the implications. The practical consequence for this report is that approximately forty trained runs support the detector arm against a small number supporting the classifier arm. This imbalance is visible in the relative length of the corresponding results sections and is stated here so that it is not construed as an omission."),

  H3("1.4.3  Exclusions"),
  BULLET("**Prospective or clinical validation.** Every result reported here is retrospective and obtained on public datasets. No component of this work has been applied to a patient, and no claim regarding clinical utility is advanced."),
  BULLET("**Deployment.** Section 5.4 describes the requirements. No inference service, device integration or regulatory work was undertaken."),
  BULLET("**Discrimination of tuberculosis from other pathology on external data.** The external evaluation reported in Section 4.11 distinguishes tuberculosis from *normal* chest radiographs, which is the less demanding contrast. Distinguishing tuberculosis from other pulmonary pathology on an external source is the clinically demanding problem and is **not evaluated here**, because no freely available dataset supports it: no public source carries both tuberculosis cases and sick-but-not-tuberculosis cases originating from a common acquisition pipeline. This was verified against the dataset survey presented in Section 3.4 and constitutes a genuine limitation on the generality of the principal result."),
  BULLET("**Transformer and state-space backbones.** Vision Transformer, Swin, DETR and Mamba backbones were surveyed, as reported in Section 2.1, but not trained. In the case of Mamba the obstacle is concrete: no chest-radiograph-pretrained Mamba weights are publicly available, and training such a model from scratch on 799 annotated images does not represent a defensible use of the available computation."),
  BULLET("**Segmentation, three-dimensional imaging, computed tomography, and prediction of drug resistance.**"),
  BULLET("**Latent tuberculosis.** Latent infection is by definition not radiographically visible, and therefore lies outside the capability of any imaging model."),

  H3("1.4.4  Computational Constraints"),
  P("All local training was conducted on a laptop equipped with an NVIDIA RTX 3050 providing 6 GB of video memory. Remote training employed free Kaggle sessions (two NVIDIA T4 accelerators, a twelve-hour limit, and no persistent storage). A T4 was measured at approximately 7 per cent faster than the local RTX 3050 on this workload, so Kaggle provided parallelism rather than throughput, supporting up to four concurrent sessions across two accounts.", { lead: true }),
  P("This constraint was material and shaped the results in three specific respects."),
  NUMBERED("**Resolution was capped at 512 × 512 pixels.** Self-supervised pretraining of a ResNet-50 at 512 pixels was estimated to require approximately 31 hours for 30 epochs and was not affordable; the self-supervised stage therefore operated at a lower resolution than the detector it supplies. Section 5.4 identifies this as the most probable explanation for that arm's underperformance.", 1),
  NUMBERED("**Random seeds were scarce.** A single detector run requires approximately one hour locally. With a measured standard deviation of approximately 0.010 and a significance threshold of ±0.025, confirming an effect requires three or more seeds, at a cost of three or more hours per configuration. The majority of exploratory configurations reported here are therefore single-seed, and this is stated at every table rather than concealed behind a reported maximum.", 1),
  NUMBERED("**Certain experiments were not conducted.** These are enumerated in Section 5.4 rather than omitted.", 1),

  H3("1.4.5  Benchmark Availability"),
  P("The official TBX11K evaluation server (CodaLab competition 7916) was retired at the end of 2025 and has no mirror. No mechanism currently exists for obtaining a score on the official withheld test partition. Every result reported in this work is therefore measured on a test partition extracted from the public training and validation portion and sealed prior to any training. Section 4.4 states precisely what this does and does not permit when comparing against published TBX11K results, and this report advances no claim of exceeding any published leaderboard entry.", { lead: true }),

  H2("1.5  Research Contributions"),
  P("Six contributions are presented, in the order in which the report addresses them. Three are negative or diagnostic results. This is stated at the outset because it reflects the honest character of the work: this report contains more measurements that closed a question than measurements that improved a figure.", { lead: true }),
  NUMBERED("**A reproducible equal-footing harness, together with the noise floor at which it operates.** A frozen stratified partition, constructed once and carrying a documented failure mode that renders regeneration unsafe; a single COCO-convention scoring path employed by every architecture; and a measured run-to-run standard deviation of approximately 0.010 mAP50 derived from three replicate pairs. The resulting significance threshold of ±0.025 is applied to every claim in the report, including claims previously advanced within this project. Several previously recorded findings are retracted in Chapter 4 against this threshold, and are struck through rather than deleted.", 2),
  NUMBERED("**A two-stage tuberculosis pipeline, together with the measurement that reshaped it.** An image-level classifier followed by a single-class lesion detector. The third stage originally planned, a per-lesion active-versus-obsolete classifier, was eliminated on the basis of a co-occurrence measurement demonstrating that only 30 of 799 annotated images contain both lesion types, such that inheriting a single image-level label onto every box incurs no cost on the active-tuberculosis metric. It was subsequently reinstated in part as a crop-level rescorer, which raises obsolete-class average precision from 0.000 to 0.363 against an oracle ceiling of 0.704.", 2),
  NUMBERED("**A negative result concerning the standard recipe axes at this data scale.** Four pretraining chains, three freeze depths and three augmentation policies, comprising ten configurations with all other factors matched, produce a mean active mAP50 of 0.7561 with a standard deviation of 0.0096 and a range of [0.7466, 0.7726] — a single band narrower than the significance threshold. Initialisation, freeze depth and augmentation do not move this task. Five-fold rotating cross-validation across all 799 positive images independently confirms this and, in doing so, retires a difference of +0.058 that the single sealed partition had reported as a genuine effect.", 2),
  NUMBERED("**Two under-used techniques, implemented and reported as measured null results, each with an accompanying mechanism.** Self-supervised BYOL pretraining on 112,120 unlabelled chest radiographs confers no benefit at any deployable configuration, but yields a clear diagnostic result when the backbone is frozen, exceeding a matched COCO-initialised control by 0.0975 mAP50, approximately four times the significance threshold. The representation is genuine and is overwritten during fine-tuning. A differentiable photometric front-end, trained end-to-end on the detection loss, converged to within one per cent of the identity transform at a stationary point and altered lesion coverage by a single box out of 179. Both null results are explained rather than merely reported.", 2),
  NUMBERED("**An audit establishing that the TBX11K image-level labels are confounded with provenance.** Eight scalar features extracted from the black background outside the patient yield an AUROC of 0.815 for tuberculosis against sick-but-not-tuberculosis. Lung masking does not remove the effect, which persists at 0.856 within the thorax, and no preprocessing evaluated does so either: contrast-limited adaptive histogram equalisation renders the histogram cue *worse*, from 0.899 to 0.946, and the strongest mitigation stack still leaves 0.794. The same checkpoint attaining an AUROC of 1.000 in-domain falls to 52.3 per cent against a 51.1 per cent baseline on external Shenzhen images. ⚠ **The scope of this claim is narrow and Section 2.2.1 sets out why.** That image-level models collapse on external sources is **already published** — the benchmark's own authors measured it, reporting baseline specificities of 0.0 to 3.4 per cent on Montgomery and Shenzhen. What is contributed here is the **cause**: that the discrimination is available from anatomy-free background statistics, so the label is confounded with the acquisition folder. To the author's knowledge that diagnosis has not previously been published.", 2),
  NUMBERED("**The principal result: the detector transfers where the classifier does not, for a structural reason.** On the same 472 external images drawn from three unseen sources, the image-level classifier performs at chance while the detector employed as a gate attains a pooled AUROC of 0.948 to 0.952 across three checkpoints, and its highest-confidence box falls on the lung named by the reporting radiologist in 90 to 94 per cent of cases against a 68.6 per cent majority baseline (p ≤ 2.3 × 10⁻⁷). The mechanism is that the detector trains on positive images exclusively and therefore never had access to the shortcut. This constitutes a claim regarding which *task formulation* exposes a dataset confound, and it is testable: the positives-only training regime is the independent variable, and the property is not general to detectors.", 2),
  P("One supporting result merits separate identification, because it determined how the remaining computation was allocated: **the residual average-precision gap reflects ranking rather than detection.** At a budget of five boxes per image, with confidence disregarded entirely, the detector already covers 90 to 95 per cent of ground-truth lesions while its headline mAP50 stands at approximately 0.85. The lesions are being found and subsequently buried beneath other predictions.", { lead: true }),

  H2("1.6  Organization of the Thesis"),
  P("**Chapter 2, Literature Review,** examines seventy years of tuberculosis computer-aided detection, from the automation attempts of the 1960s through rule-based rib subtraction and classical machine learning to the shift toward learned features after 2014; subsequently the modern detector architectures, comprising the R-CNN lineage, the one-stage lineage, and the transformer and state-space lineages that followed; and finally self-supervised pretraining on chest radiographs. It concludes with a comparative table of the works most closely related to this one and a statement of the research gaps this report addresses.", { lead: true }),
  P("**Chapter 3, Proposed Methodology,** describes the two-stage pipeline and its justification, the datasets employed and the rationale for each, the partition protocol and the invariants protecting it, the detector architectures and their loss functions, the self-supervised and learnable-preprocessing components specific to this work, the experimental design including the ablation protocol and the significance threshold, and the tools and hardware employed."),
  P("**Chapter 4, Results and Discussion,** proceeds experiment by experiment. Each is presented in a common structure: the expectation held prior to the experiment, the configuration employed, the measurement obtained, and the conclusion drawn, including where applicable the findings retracted. The chapter addresses the architecture benchmark, the recipe ablations, cross-validation, the recall ceiling, the label audit, the external evaluation and the crop rescorer, and concludes with a comparison against published TBX11K results and a statement of the study's limitations."),
  P("**Chapter 5, Conclusion and Future Work,** reports against each objective enumerated in Section 1.3, states the major contributions and the requirements for deployment, and enumerates the experiments that were designed but not conducted."),
  P("**References** follow IEEE style. **Appendices** contain the dataset description, the exact composition of the frozen partition, key source-code excerpts, and the repository link."),
];

// ═════════════════════════════════════════════════════════════════════════════
// CHAPTERS 2-5 — section skeletons, matching the supervisor's template headings
// ═════════════════════════════════════════════════════════════════════════════

const appendixBody = require("./appendix_content.js")({
  H2, H3, P, BULLET, TABLE, MONO, SPACER,
});

const chapter2 = require("./ch2_content.js")({
  CHAPTER, H2, H3, P, BULLET, NUMBERED, TOFILL, FIGURE, TABLE, SPACER, runs,
});

const chapter3 = require("./ch3_content.js")({
  CHAPTER, H2, H3, P, BULLET, NUMBERED, TOFILL, FIGURE, TABLE, MONO, SPACER, runs,
});

const chapter4 = require("./ch4_content.js")({
  CHAPTER, H2, H3, P, BULLET, NUMBERED, TOFILL, FIGURE, TABLE, SPACER, runs,
});

// ⚠ Numbered-list instances: Chapter 1 uses 0–2, Chapter 3 uses 20, Chapter 2 uses
// 30–31. This chapter uses 40. Sharing an instance would continue the earlier counter.
const chapter5 = [
  ...CHAPTER(5, "Conclusion and Future Work"),

  P("This chapter introduces no figure and no measurement that has not already appeared in Chapter 4. Where a figure is quoted here it is to close a claim rather than to present new evidence.", { lead: true }),

  // ── 5.1 ────────────────────────────────────────────────────────────────────
  H2("5.1  Summary of the Work"),
  P("This project began from a narrow question: in tuberculosis lesion detection, which of the standard interventions genuinely improves performance? The plan was to place several convolutional detector families on an equal footing and then to test two techniques that are under-used on this task — in-domain self-supervised pretraining, and a photometric preprocessing front-end whose parameters are learned rather than fixed in advance — against that baseline.", { lead: true }),
  P("The first component that had to be constructed was the measurement rather than the model. Published tuberculosis detection results are not obtained on a common footing: they differ in dataset, partition, resolution and average-precision convention, and Section 4.2.2 demonstrates that the convention alone displaces one model by 0.0003 and another by 0.065, so that no constant correction is available. A frozen partition, one metric and one scoring implementation therefore had to exist before any comparison could carry meaning. That apparatus constitutes Chapter 3 and absorbed a substantial share of the project. The first quantity it produced was its own noise floor: three replicate pairs of an unchanged configuration differed by 0.0000, 0.0082 and 0.0255, establishing a standard deviation of approximately 0.010 and a significance threshold of ±0.025. Several differences that had already been recorded as findings did not survive that threshold."),
  P("With the threshold established, the ablations returned null results. Ten configurations spanning four pretraining chains, three freeze depths and three augmentation policies gave a mean of 0.7561 with a standard deviation of 0.0096, a single band narrower than the threshold itself. Five-fold rotating cross-validation across all 799 annotated positives confirmed this independently and, in doing so, retired an initialisation effect of 0.058 that the single sealed partition had reported as genuine. Both of the under-used techniques also returned null results, each accompanied by a mechanism rather than an absence of explanation. The remaining hypothesis is the one on which the earlier YOLO arm also terminated: 559 training images is the binding constraint, and this is a problem of data rather than of recipe."),
  P("The measurement that altered the nature of the project came from the other pipeline stage. The image-level classifier attained an AUROC of 1.000 on the sealed test set, representing perfect discrimination on a task where radiologists achieve 68.7 per cent. Rather than record that result, it was audited. A logistic regression fitted to eight scalar features extracted from the black background *outside the patient* separates the TBX11K tuberculosis folder from its sick-but-not-tuberculosis folder at an AUROC of 0.815; no preprocessing evaluated removes the cue, and lung masking barely weakens it. In TBX11K the image-level label corresponds to the acquisition folder. The same checkpoint achieves 52.3 per cent accuracy against a 51.1 per cent majority baseline on external Shenzhen radiographs, which is chance performance."),
  P("The detector did not follow it down. Evaluated on the same external images, the detector employed as a gate attains an AUROC of 0.9553 on Shenzhen and places its highest-confidence box on the lung named by the reporting radiologist in 90 to 94 per cent of cases, against a 68.6 per cent majority baseline. The reason is structural: the detector is trained on positive images exclusively, so it never observed a negative image *carrying a label*, and no cross-folder contrast existed within its training objective for gradient descent to exploit. That is the result upon which this report rests, and obtaining it turned the project from a question about which technique performs best into a question about which task formulation is insulated from the benchmark's own defect."),
  P("The honest shape of the work is therefore that it contains more measurements which closed a question than measurements which improved a figure, and that its one positive result emerged from auditing rather than from modelling."),

  // ── 5.2 ────────────────────────────────────────────────────────────────────
  H2("5.2  Major Contributions"),
  P("Reported against the six contributions stated in Section 1.5, with the limit of each claim given alongside it.", { lead: true }),
  P("**Contribution 1 — The harness and its noise floor.** A stratified partition constructed once and frozen, carrying a documented failure mode that renders regeneration unsafe (Section 4.16); one COCO-convention scoring path employed by every architecture; and a measured run-to-run standard deviation of approximately 0.010 mAP50. The resulting significance threshold of ±0.025 is applied to every claim in this report, including several advanced earlier within this project, which are struck through in Chapter 4 rather than removed. **The limit:** the standard deviation is estimated from three replicate pairs on a single arm, which is a small sample, and the torchvision training path does not seed, so those pairs are genuine replicates rather than seed variants. The threshold should be read as the correct order of magnitude rather than as a precise quantity."),
  P("**Contribution 2 — The two-stage pipeline and the measurement that reshaped it.** An image-level classifier followed by a single-class lesion detector. The third stage originally planned, a per-lesion active-versus-obsolete classifier, was eliminated on a co-occurrence count establishing that only 30 of 799 annotated images carry both lesion types, and was subsequently reinstated in part as a crop-level rescorer once Section 4.9 had shown the residual error to be one of ranking. That rescorer raises obsolete average precision from 0.000 to 0.363 and raises active average precision at the same time, so it is not a trade-off. **The limit:** the oracle ceiling for the same fusion stands at 0.704, so approximately half the available headroom remains unrecovered; the crop classifier overfits 167 unique obsolete crops; and the fusion temperature is only weakly determined by validation, as Section 4.13 records."),
  P("**Contribution 3 — A negative result concerning the standard recipe axes.** Initialisation, backbone freeze depth and augmentation policy, each varied with all other factors held constant, produce ten configurations lying within a single band narrower than the significance threshold. Cross-validation across all 799 positives concurs, and the confidence-independent recall ceiling concurs from a third direction that calibration cannot move at all. **The limit:** this is a statement concerning *this data scale and this architecture family*, and not a claim that initialisation is never consequential. Section 4.6 demonstrates the opposite at rung 0, and the VinDr training trajectories show that initialisation ceases to matter precisely once sufficient supervised in-domain data exists to overwrite it."),
  P("**Contribution 4 — Two under-used techniques, implemented and reported as measured null results, each with an accompanying mechanism.** Self-supervised BYOL pretraining on 112,120 unlabelled chest radiographs confers no benefit at any configuration one would deploy, but exceeds a matched COCO-initialised control by 0.0975 mAP50 when the trunk is frozen, approximately four times the threshold. The representation is genuine and is overwritten during fine-tuning, so the correct characterisation is an incomplete transfer rather than a poor representation. The learnable photometric front-end converged to a gamma of 0.9986, a contrast of 1.0069 and an unsharp-mask strength of −0.0073, within approximately one per cent of the identity transform, at a stationary point, and altered lesion coverage by one box in 179. **The limits:** the rung-0 diagnostic is a single configuration and is explicitly not a recommendation to freeze; the self-supervised stage operated at a lower resolution than the detector it supplies, which Section 5.4 identifies as a plausible reason for that arm's underperformance; and the front-end result rests on one treatment-and-control pair whose realised training trajectories differed in considerably more than the flag under test."),
  P("**Contribution 5 — An audit establishing that the benchmark's image-level labels are confounded with provenance.** Eight anatomy-free background features yield an AUROC of 0.815 for tuberculosis against sick-but-not-tuberculosis. Contrast-limited adaptive histogram equalisation renders the histogram cue *worse*, the strongest mitigation stack still leaves 0.794, and the classifier collapses to chance on external sources. ⚠ **The limit, and it is a genuine narrowing:** that image-level tuberculosis models collapse on external sources is **already published** — the benchmark's own authors report specificities of 0.0 to 3.4 per cent on Montgomery and Shenzhen, as Section 2.2.1 sets out. What is contributed here is the **cause**: the discrimination is obtainable from features containing no anatomical information, so the label is confounded with the acquisition folder rather than merely failing to generalise. Note further that SymFormer's own classification head holds 74 to 78 per cent specificity externally, so the confound is not insurmountable and this report does not claim that it is."),
  P("**Contribution 6 — The detector transfers where the classifier does not, for a structural reason.** On 472 external images drawn from three unseen sources the classifier performs at chance, while the detector employed as a gate holds a pooled AUROC between 0.948 and 0.952 across three checkpoints and places its highest-confidence box on the lung named by the reporting radiologist in 90 to 94 per cent of cases, at p ≤ 2.3 × 10⁻⁷ against the 68.6 per cent majority rate. **The limits, all three stated in Section 4.11.3:** the contrast is tuberculosis against **normal** only, which is the less demanding one, and tuberculosis against other pathology is untested because no freely available dataset supports it; the external images are TBX11K's own 512 × 512 bundle, so this evaluates transfer to a new population and scanner rather than to a new preprocessing; and the laterality test confirms the correct lung half rather than precise localisation, which makes that figure a floor. The claim concerns which *task formulation* exposes a dataset confound, and it is not a claim that detectors are inherently more robust."),
  P("One supporting result merits separate identification, because it determined where the remaining computation was directed: **the residual average-precision gap reflects ranking rather than detection.** At a budget of five boxes per image, with confidence disregarded entirely, the detector already covers 90 to 95 per cent of ground-truth lesions while its headline mAP50 stands at approximately 0.85. The lesions are being found and subsequently buried."),

  // ── 5.3 ────────────────────────────────────────────────────────────────────
  H2("5.3  Conclusions"),
  P("This section reports against each objective enumerated in Section 1.3 in turn, with an explicit verdict.", { lead: true }),
  P("**Objective 1 — Construction of a frozen measurement harness. Met.** One partition, constructed once and never regenerated, one metric, and one scoring implementation employed by every architecture. The freeze is enforced rather than merely intended: the stored partition file is the authority and a missing file halts the run, because Section 4.16 demonstrates that a rebuild deals a different sealed test set."),
  P("**Objective 2 — Characterisation of the harness's intrinsic variability. Met.** A standard deviation of approximately 0.010 from three replicate pairs, a significance threshold of ±0.025, and independent corroboration from the earlier k-fold study in which the variance attributable to the partition was no larger than that attributable to the seed. The threshold was applied retrospectively as well as prospectively, which is why this report retracts several of its own earlier findings."),
  P("**Objective 3 — Equal-footing benchmarking of convolutional detector families. Met, subject to one limit that cannot be closed from here.** YOLOv8, RetinaNet and Faster R-CNN were trained on the same partition at the same resolution and rescored through the same implementation, and RetinaNet leads the board. The limit is that the official TBX11K evaluation server was retired at the end of 2025, so no figure in this report is measured on the withheld official test set. What is meaningful is the **ordering**, which reproduces the published one; the absolute figures are comparable to the literature only by definition of the metric, and this report claims no result over SymFormer or any other published entry."),
  P("**Objective 4 — Ablation of the recipe axes at this data scale. Met, and the answer is negative.** All three axes are closed by measurement. This is reported as a finding rather than as a failure, because establishing that the recipe is not the operative lever is what redirected the remaining computation toward evaluation and auditing, and it is the conclusion the ablation was designed to be capable of reaching."),
  P("**Objective 5 — Implementation and honest measurement of two under-used techniques. Met as an implementation and not met as an improvement.** The distinction is worth stating plainly. Both techniques were built, exercised and measured against a threshold fixed in advance, and both returned null results on the product metric. Neither is offered as a contribution to accuracy. What each contributes is a mechanism: BYOL is a genuine representation transferred incompletely, and the learnable front-end is a stationary point at the identity, which is a statement about the detection objective rather than about the front-end. An implemented method accompanied by an explained null result is the honest deliverable here, and no reading of this report should take either technique as a recommendation."),
  P("**Objective 6 — Evaluation beyond a single held-out partition. Met.** Five-fold rotating cross-validation across all 799 positives, such that every annotated positive is tested exactly once; a confidence-independent recall ceiling that no shift in calibration can move; and 472 external images from three sources on which no training was performed. The cross-validation justified its cost immediately by retiring the 0.058 effect, and the recall ceiling resolved a five-of-five sign agreement that would otherwise have entered this report as a false positive."),
  P("**Objective 7 — Audit of the benchmark's own labels. Met, and it changed the report.** The audit was explicit, employing features chosen to be incapable of representing a lesion, and it returned an affirmative answer. Its consequence is recorded honestly in both directions: the detector's average precision is unaffected, because it is scored on positive images only, whereas the screening and false-alarm rows *are* exposed, and Section 4.12 states this at the table rather than in a footnote."),
  P("**Objective 8 — Identification of the configuration suitable for deployment, together with the requirements for deploying it. Partly met.** The first half is met: the corrected COCO-initialised RetinaNet was selected on specificity at a fixed sensitivity rather than on average precision, and it is also the simplest configuration on the board, employing COCO initialisation, the default freeze depth, geometric augmentation and corrected batch normalisation, and none of the additions this project constructed. The second half is not met and was never attempted. Deployment remains future work, exactly as Section 1.4.3 states, and Section 5.4.3 enumerates what it would involve."),
  P("Three conclusions merit statement in their own right."),
  NUMBERED("**At this data scale, the recipe is not the operative lever.** Ten configurations spanning initialisation, freeze depth and augmentation lie within a single band narrower than the measurement's own noise, confirmed by rotating cross-validation and, from a third and calibration-independent direction, by the recall ceiling. Additional annotated lesion data is the remaining direction, and small-lesion recall, flat at approximately 0.29 across every configuration evaluated, is where the shortfall concentrates.", 40),
  NUMBERED("**Average precision is a weak proxy for deployability.** A batch-normalisation defect that moved average precision by less than the noise threshold moved screening specificity by 8.3 points and reduced false alarms on sick-but-not-tuberculosis patients by a factor of 2.9. Across the two-class board the screening ordering is close to the inverse of the detection ordering, and the weakest detector measured was the strongest screener. A project optimising average precision alone can improve its headline figure while degrading the property that determines whether the system is usable.", 40),
  NUMBERED("**A benchmark's labels must be audited before results obtained on them carry meaning.** The perfect image-level score on TBX11K reflected the directory from which an image originated. Nothing in the training log flagged it, no preprocessing evaluated removes it, and the audit that identified it cost a single CPU-only afternoon. The detector escaped the same confound because of how its training objective is constructed rather than because it is a detector, which is a property that can be reasoned about in advance and suggests a general practice: where a dataset's positive and negative images originate from different sources, a formulation that never contrasts them is structurally protected.", 40),
  P("⚠ **What this report does not conclude.** None of the above constitutes a claim of clinical readiness. Every figure reported here is retrospective and measured on public datasets; nothing has been applied to a patient; the external evaluation covers tuberculosis against normal only, which is the less demanding contrast; and the clinically difficult contrast, tuberculosis against other pathology on an unseen source, is untested and could not be tested with freely available data. The detector clears the World Health Organization triage threshold on TBX11K's own sealed negatives with a margin of more than twenty percentage points, and that is a statement about this benchmark rather than about a clinic.", { lead: true }),

  // ── 5.4 ────────────────────────────────────────────────────────────────────
  H2("5.4  Future Scope"),
  P("The remaining work is presented in three tiers rather than as a single list, because the tiers differ by roughly two orders of magnitude in cost and presenting them together would be misleading.", { lead: true }),

  H3("5.4.1  Inexpensive and Unspent"),
  BULLET("**Seed the torchvision training path.** No result on that arm is exactly reproducible, and Section 4.16 shows that this is why the intermittent divergence could never be reproduced on demand nor a fix confirmed from a single run. This is the least expensive reliability improvement remaining and should be completed before any further run on that arm."),
  BULLET("**Score the final-epoch weights alongside the selected ones.** This is CPU-only and uses checkpoints that already exist. Checkpoint selection operates on a 119-image validation set, which is small enough that hard selection may be contributing noise rather than removing it."),
  BULLET("**Apply multiple seeds to the eight single-class configurations.** Section 4.17 records that the leading configuration was selected *by* the figure that makes it leading, from among eight single-seed cells spanning 0.796 to 0.871. Three seeds per cell would convert an argument-maximum into a measurement."),
  BULLET("**Test-time augmentation.** This requires inference only, with no retraining, and it was never measured on the final detector."),
  BULLET("**Score the crop rescorer against the Montgomery clinical readings**, which state whether disease is active or healed and would therefore constitute an external, within-source active-versus-obsolete test set — the one image-level contrast that provenance cannot carry. Three caveats apply: the number of usable cases is very small, the readings reflect treatment history rather than image evidence alone, and Section 3.4 records only the image-level class for that source, so every case would require manual verification beforehand."),

  H3("5.4.2  The Direction the Evidence Supports"),
  BULLET("**Additional annotated lesion data.** Every recipe axis is closed by measurement and 559 training images is the binding constraint. This is the finding of the work, so it is the first item. It is also the most expensive of the four, because lesion boxes require a radiologist."),
  BULLET("**A rescoring stage in preference to a stronger detector.** At five boxes per image the detector already covers 90 to 95 per cent of lesions while its headline mAP50 stands at approximately 0.85, so the residual gap is one of ranking. Section 4.13 demonstrates such a stage working on the obsolete class, and the same argument applies to the single-class board."),
  BULLET("**Small-lesion recall specifically.** It is flat at approximately 0.29 across every configuration evaluated, which makes it the clearest single statement of where the remaining error resides. Higher input resolution is the obvious untried remedy, and it is precisely what the 6 GB memory budget prevented."),
  BULLET("**A dataset supporting tuberculosis against other pathology on an external source.** This is the largest gap in the principal result. No freely available source carries both tuberculosis and sick-but-not-tuberculosis images from a single acquisition pipeline; PadChest or the NIAID TB Portals collection under a data use agreement would close it, and obtaining that agreement constitutes the entire cost."),

  H3("5.4.3  Larger Undertakings, with Their Costs Stated"),
  BULLET("**Transformer and state-space backbones**, once chest-radiograph-pretrained weights exist for them. The obstacle recorded in Section 1.4.3 is concrete rather than a matter of preference: training such a backbone from scratch on 799 annotated images is not a defensible use of computation, and the pretrained weights that would render it defensible are not publicly available."),
  BULLET("**Self-supervised pretraining at the detector's resolution.** Pretraining a ResNet-50 at 512 pixels was estimated to require approximately 31 hours for 30 epochs and was not affordable here, so the self-supervised stage operated below the resolution of the detector it supplies. That mismatch is a plausible explanation for the arm's underperformance and is directly testable."),
  BULLET("**Repetition of the label audit on other benchmarks.** The audit is inexpensive, generic and CPU-only, comprising background statistics regressed against the image-level label, and there is no reason to suppose that TBX11K is the only public medical benchmark whose folders differ in acquisition."),
  BULLET("**Deployment.** An inference service, an offline package for a portable radiography unit in a district clinic, and prospective evaluation against a confirmatory test. **None of this was attempted and none of it is claimed.** The distance between a sealed retrospective test set and a clinic is not one this report is in a position to estimate."),

  P("What this project leaves behind is smaller than what it set out to build and more useful than it anticipated: a frozen partition and a single scoring path that render the next comparison on this benchmark meaningful, a noise floor that indicates which differences are worth reporting, and an inexpensive audit that indicates which of this benchmark's labels can be relied upon.", { lead: true }),

];

// ═════════════════════════════════════════════════════════════════════════════
// REFERENCES AND APPENDICES
// ═════════════════════════════════════════════════════════════════════════════

const REF = (text) => new Paragraph({
  children: runs(text),
  numbering: { reference: "refs", level: 0 },
  alignment: AlignmentType.LEFT,   // never justify: a bare URL cannot break, opening a river
  spacing: { line: 276, after: 120 },
});

const references = [
  new Paragraph({ children: [new PageBreak()] }),
  new Paragraph({ text: "References", heading: HeadingLevel.HEADING_1, spacing: { before: MM(15), after: 360 } }),
  REF("World Health Organization, “Tuberculosis,” *WHO Health Topics*. [Online]. Available: https://www.who.int/health-topics/tuberculosis. [Accessed: Aug. 2026]."),
  REF("World Health Organization, “Tuberculosis,” *WHO Fact Sheets*, 2024 reporting year, published in the *Global Tuberculosis Report 2025*. [Online]. Available: https://www.who.int/news-room/fact-sheets/detail/tuberculosis. [Accessed: Aug. 2026]."),
  REF("Centers for Disease Control and Prevention, “Combating Global Tuberculosis.” [Online]. Available: https://www.cdc.gov/global-hiv-tb/php/our-approach/combatingglobaltb.html. [Accessed: Aug. 2026]."),
  REF("World Health Organization, *High priority target product profiles for new tuberculosis diagnostics: report of a consensus meeting, 28–29 April 2014, Geneva, Switzerland*. Geneva, Switzerland: WHO, 2014, document WHO/HTM/TB/2014.18. — the triage-test profile, whose minimal requirement is 90 per cent sensitivity at 70 per cent specificity."),
  REF("Y. Liu, Y.-H. Wu, Y. Ban, H. Wang, and M.-M. Cheng, “Rethinking Computer-Aided Tuberculosis Diagnosis,” in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2020, pp. 2646–2655. — the TBX11K dataset."),
  REF("Y. Liu, Y.-H. Wu, S.-C. Zhang, L. Liu, M. Wu, and M.-M. Cheng, “Revisiting Computer-Aided Tuberculosis Diagnosis,” *IEEE Trans. Pattern Analysis and Machine Intelligence*, vol. 46, no. 4, pp. 2316–2332, 2024. — introduces SymFormer. **Every SymFormer figure in this report comes from this paper, not from [5].**"),
  REF("S. Jaeger, S. Candemir, S. Antani, Y.-X. J. Wáng, P.-X. Lu, and G. Thoma, “Two public chest X-ray datasets for computer-aided screening of pulmonary diseases,” *Quantitative Imaging in Medicine and Surgery*, vol. 4, no. 6, pp. 475–477, 2014. — the Shenzhen and Montgomery sets."),
  REF("X. Wang, Y. Peng, L. Lu, Z. Lu, M. Bagheri, and R. M. Summers, “ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases,” in *Proc. CVPR*, 2017, pp. 2097–2106."),
  REF("H. Q. Nguyen *et al.*, “VinDr-CXR: An open dataset of chest X-rays with radiologist's annotations,” *Scientific Data*, vol. 9, no. 429, 2022."),
  REF("T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, “Focal Loss for Dense Object Detection,” in *Proc. IEEE Int. Conf. Computer Vision (ICCV)*, 2017, pp. 2980–2988. — RetinaNet."),
  REF("T.-Y. Lin, P. Dollár, R. Girshick, K. He, B. Hariharan, and S. Belongie, “Feature Pyramid Networks for Object Detection,” in *Proc. CVPR*, 2017, pp. 2117–2125."),
  REF("S. Ren, K. He, R. Girshick, and J. Sun, “Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks,” in *Advances in Neural Information Processing Systems*, 2015."),
  REF("K. He, X. Zhang, S. Ren, and J. Sun, “Deep Residual Learning for Image Recognition,” in *Proc. CVPR*, 2016, pp. 770–778."),
  REF("Ultralytics, “YOLOv8.” [Online]. Available: https://github.com/ultralytics/ultralytics. ⚠ **YOLOv8 has no peer-reviewed publication**; cite this for the implementation and the YOLO v1–v4 papers for the methodology."),
  REF("J.-B. Grill *et al.*, “Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning,” in *Advances in Neural Information Processing Systems*, 2020. — BYOL."),
  REF("H. Sowrirajan, J. Yang, A. Y. Ng, and P. Rajpurkar, “MoCo-CXR: MoCo Pretraining Improves Representation and Transferability of Chest X-ray Models,” in *Proc. Medical Imaging with Deep Learning (MIDL)*, 2021."),
  REF("H. Sheng, L. Ma, J.-F. Samson, and D. Liu, “BarlowTwins-CXR: enhancing chest X-ray abnormality localization in heterogeneous data with cross-domain self-supervised learning,” *BMC Medical Informatics and Decision Making*, vol. 24, art. no. 126, 2024. — **the closest related work; see Section 2.2.2.**"),
  REF("P. Lakhani and B. Sundaram, “Deep Learning at Chest Radiography: Automated Classification of Pulmonary Tuberculosis by Using Convolutional Neural Networks,” *Radiology*, vol. 284, no. 2, pp. 574–582, 2017."),
  REF("E. Riba, D. Mishkin, D. Ponsa, E. Rublee, and G. Bradski, “Kornia: an Open Source Differentiable Computer Vision Library for PyTorch,” in *Proc. IEEE Winter Conf. Applications of Computer Vision (WACV)*, 2020, pp. 3674–3683."),
  REF("A. Paszke *et al.*, “PyTorch: An Imperative Style, High-Performance Deep Learning Library,” in *Advances in Neural Information Processing Systems*, 2019."),

  // ── Cited in Chapter 2, in the order the chapter introduces them ────────────
  REF("K. Murphy, S. S. Habib, S. M. A. Zaidi, S. Khowaja, A. Khan, J. Melendez, E. T. Scholten, F. Amad, S. Schalekamp, M. Verhagen, R. H. H. M. Philipsen, A. Meijers, and B. van Ginneken, “Computer aided detection of tuberculosis on chest radiographs: An evaluation of the CAD4TB v6 system,” *Scientific Reports*, vol. 10, art. no. 5492, 2020."),
  REF("C. Pan, G. Zhao, J. Fang, B. Qi, J. Liu, C. Fang, D. Zhang, J. Li, and Y. Yu, “Computer-aided Tuberculosis Diagnosis with Attribute Reasoning Assistance,” in *Proc. Medical Image Computing and Computer Assisted Intervention (MICCAI)*, 2022. — the TBX-Att attribute dataset."),
  REF("S. Kozlovski, V. Dicente Cid, V. Kovalev, and H. Müller, “Overview of ImageCLEFtuberculosis 2022 — CT-based Caverns Detection and Report,” in *CLEF 2022 Working Notes*, CEUR Workshop Proceedings, vol. 3180, 2022."),
  REF("R. Girshick, J. Donahue, T. Darrell, and J. Malik, “Rich Feature Hierarchies for Accurate Object Detection and Semantic Segmentation,” in *Proc. CVPR*, 2014, pp. 580–587. — R-CNN."),
  REF("R. Girshick, “Fast R-CNN,” in *Proc. IEEE Int. Conf. Computer Vision (ICCV)*, 2015, pp. 1440–1448."),
  REF("J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, “You Only Look Once: Unified, Real-Time Object Detection,” in *Proc. CVPR*, 2016, pp. 779–788."),
  REF("W. Liu, D. Anguelov, D. Erhan, C. Szegedy, S. Reed, C.-Y. Fu, and A. C. Berg, “SSD: Single Shot MultiBox Detector,” in *Proc. European Conf. Computer Vision (ECCV)*, 2016, pp. 21–37."),
  REF("W. Yang, S. Gao, H. Zhang, H. Yu, M. Xu, P. Chong, W. Zhang, H. Wang, W. Zhang, and A. Qian, “PtbNet: Based on Local Few-Shot Classes and Small Objects to Accurately Detect PTB,” *IEEE Trans. Medical Imaging*, vol. 43, no. 12, pp. 4331–4343, 2024."),
  REF("D. Capellán-Martín, J. J. Gómez-Valverde, D. Bermejo-Peláez, and M. J. Ledesma-Carbayo, “A Lightweight, Rapid and Efficient Deep Convolutional Network for Chest X-Ray Tuberculosis Detection,” in *Proc. IEEE Int. Symp. Biomedical Imaging (ISBI)*, 2023. — LightTBNet."),
  REF("A. Dosovitskiy *et al.*, “An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale,” in *Proc. Int. Conf. Learning Representations (ICLR)*, 2021. — the Vision Transformer."),
  REF("Z. Liu, Y. Lin, Y. Cao, H. Hu, Y. Wei, Z. Zhang, S. Lin, and B. Guo, “Swin Transformer: Hierarchical Vision Transformer using Shifted Windows,” in *Proc. ICCV*, 2021, pp. 10012–10022."),
  REF("N. Carion, F. Massa, G. Synnaeve, N. Usunier, A. Kirillov, and S. Zagoruyko, “End-to-End Object Detection with Transformers,” in *Proc. ECCV*, 2020, pp. 213–229. — DETR."),
  REF("X. Zhu, W. Su, L. Lu, B. Li, X. Wang, and J. Dai, “Deformable DETR: Deformable Transformers for End-to-End Object Detection,” in *Proc. ICLR*, 2021."),
  REF("A. Gu, K. Goel, and C. Ré, “Efficiently Modeling Long Sequences with Structured State Spaces,” in *Proc. ICLR*, 2022. — S4."),
  REF("A. Gu and T. Dao, “Mamba: Linear-Time Sequence Modeling with Selective State Spaces,” arXiv:2312.00752, 2023."),
  REF("L. Zhu, B. Liao, Q. Zhang, X. Wang, W. Liu, and X. Wang, “Vision Mamba: Efficient Visual Representation Learning with Bidirectional State Space Model,” in *Proc. Int. Conf. Machine Learning (ICML)*, 2024."),
  REF("Y. Liu, Y. Tian, Y. Zhao, H. Yu, L. Xie, Y. Wang, Q. Ye, and Y. Liu, “VMamba: Visual State Space Model,” in *Advances in Neural Information Processing Systems*, 2024."),
  REF("J. Huang, G. Jiao, S. Wu, Y. Yang, S. Luo, and Y. Wu, “TB-YOLO-Mamba: a lightweight deep learning framework based on state space models for Mycobacterium tuberculosis detection,” *Physica Scripta*, vol. 100, no. 10, art. no. 105029, 2025. — a state-space detector for bacilli in sputum smear images, not radiographs."),
  REF("T. Chen, S. Kornblith, M. Norouzi, and G. Hinton, “A Simple Framework for Contrastive Learning of Visual Representations,” in *Proc. ICML*, 2020. — SimCLR."),
  REF("K. He, H. Fan, Y. Wu, S. Xie, and R. Girshick, “Momentum Contrast for Unsupervised Visual Representation Learning,” in *Proc. CVPR*, 2020, pp. 9729–9738. — MoCo."),
  REF("J. Zbontar, L. Jing, I. Misra, Y. LeCun, and S. Deny, “Barlow Twins: Self-Supervised Learning via Redundancy Reduction,” in *Proc. ICML*, 2021."),
  REF("D. Musinguzi, A. Katumba, and S. Murindanyi, “PaliGemma-CXR: a multi-task multimodal model for tuberculosis chest X-ray interpretation,” *BMC Artificial Intelligence*, vol. 1, art. no. 7, 2025. Also available as arXiv:2503.00171."),
  REF("W. Chokchaithanakul, P. Punyabukkana, and E. Chuangsuwanich, “Adaptive Image Preprocessing and Augmentation for Tuberculosis Screening on Out-of-Domain Chest X-Ray Dataset,” *IEEE Access*, vol. 10, pp. 132144–132152, 2022. — **the nearest prior art to the learnable front-end in Section 3.5.2.**"),
  REF("E. D. Cubuk, B. Zoph, D. Mané, V. Vasudevan, and Q. V. Le, “AutoAugment: Learning Augmentation Strategies from Data,” in *Proc. CVPR*, 2019, pp. 113–123."),
  REF("Y. Li, G. Hu, Y. Wang, T. Hospedales, N. M. Robertson, and Y. Yang, “DADA: Differentiable Automatic Data Augmentation,” in *Proc. ECCV*, 2020."),
  REF("R. Hataya, J. Zdenek, K. Yoshizoe, and H. Nakayama, “Faster AutoAugment: Learning Augmentation Strategies Using Backpropagation,” in *Proc. ECCV*, 2020."),
];

const appendices = [
  new Paragraph({ children: [new PageBreak()] }),
  new Paragraph({ text: "Appendices", heading: HeadingLevel.HEADING_1, spacing: { before: MM(15), after: 360 } }),
  ...appendixBody,
  H2("Appendix D: Repository"),
  // ⚠ The URL goes on its own MONO line, not inline. A bare URL cannot break,
  // so inside a justified paragraph it opens a river across the preceding line
  // — the same reason the reference list is never justified.
  P("All code, the frozen partition file, the per-run metrics and the scripts that produced every figure and table in this report are available at:", { lead: true }),
  ...MONO([ADMIN.repoUrl]),
  P("The repository is organised so that a result can be traced back to the run that produced it. Shared logic lives in a single package that the experiment scripts import rather than copy, each experiment script is one ablation, and each run writes its own directory of metrics. The partition file is written once and never regenerated, so a figure quoted in this report and a figure regenerated from the repository are scored on the same images."),
];

// ═════════════════════════════════════════════════════════════════════════════
// DOCUMENT
// ═════════════════════════════════════════════════════════════════════════════

const pageMargins = {
  top: MM(25), bottom: MM(25), left: MM(28), right: MM(28), footer: MM(14),
};

const footer = (format) => ({
  default: new Footer({
    children: [new Paragraph({
      alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], font: BODY_FONT, size: SZ })],
    })],
  }),
});

const doc = new Document({
  creator: "Ishan Batra",
  title: "Tuberculosis Lesion Detection on Chest X-rays",
  description: "Practice School II / Thesis Report",
  styles: {
    default: {
      document: { run: { font: BODY_FONT, size: SZ } },
    },
    paragraphStyles: [
      {
        id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: BODY_FONT, size: 48, bold: true },
        paragraph: { spacing: { before: 240, after: 360 }, outlineLevel: 0 },
      },
      {
        id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: BODY_FONT, size: 32, bold: true },
        paragraph: { spacing: { before: 360, after: 180 }, outlineLevel: 1 },
      },
      {
        id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: BODY_FONT, size: 26, bold: true },
        paragraph: { spacing: { before: 280, after: 140 }, outlineLevel: 2 },
      },
      // Captions carry a style ONLY so the List of Figures and List of Tables can
      // collect them (a \t field selects by style name). They deliberately set no
      // run or paragraph properties: the caption paragraphs apply their own
      // formatting directly, and direct formatting wins, so appearance is unchanged.
      // No outlineLevel — that would pull every caption into the Contents.
      // ⚠ id and name must be IDENTICAL. A paragraph references a style by its
      // styleId, but the \t switch in the field matches by style NAME. With
      // name: "Figure Caption" and id: "FigureCaption" the captions render fine
      // and the List of Figures silently collects nothing.
      { id: "FigureCaption", name: "FigureCaption", basedOn: "Normal", next: "Normal" },
      { id: "TableCaption", name: "TableCaption", basedOn: "Normal", next: "Normal" },
    ],
  },
  numbering: {
    config: [
      {
        reference: "bullets",
        levels: [{
          level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 720, hanging: 360 } } },
        }],
      },
      {
        reference: "ordered",
        levels: [{
          level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 720, hanging: 360 } } },
        }],
      },
      {
        reference: "refs",
        levels: [{
          level: 0, format: LevelFormat.DECIMAL, text: "[%1]", alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 720, hanging: 560 } } },
        }],
      },
    ],
  },
  sections: [
    // 1. Title page — unnumbered.
    {
      properties: { page: { margin: pageMargins } },
      children: titlePage,
    },
    // 2. Front matter — lower-case roman, restarting at i.
    {
      properties: {
        page: { margin: pageMargins, pageNumbers: { start: 1, formatType: NumberFormat.LOWER_ROMAN } },
      },
      footers: footer(),
      children: frontMatter,
    },
    // 3. Body — arabic, restarting at 1.
    {
      properties: {
        page: { margin: pageMargins, pageNumbers: { start: 1, formatType: NumberFormat.DECIMAL } },
      },
      footers: footer(),
      children: [
        ...chapter1.slice(1),   // drop the leading page break: the section already breaks
        ...chapter2, ...chapter3, ...chapter4, ...chapter5,
        ...references, ...appendices,
      ],
    },
  ],
});

const out = path.join(__dirname, "thesis_draft.docx");
Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(out, buf);
  console.log(`wrote ${out}  (${(buf.length / 1024).toFixed(0)} KB)`);

  // An unfilled admin field is a bracketed placeholder printed on the cover,
  // the certificate and the declaration. Name them here rather than relying on
  // anyone paging through the front matter to spot one.
  const unfilled = Object.entries(ADMIN).filter(([, v]) => /^\[.*\]$/.test(v));
  if (unfilled.length) {
    console.log(`\n⚠  ${unfilled.length} admin field(s) still unfilled — edit ADMIN at the top of this file:`);
    for (const [k, v] of unfilled) console.log(`     ${k.padEnd(12)} ${v}`);
  } else {
    console.log("✓  all admin fields filled");
  }
});
