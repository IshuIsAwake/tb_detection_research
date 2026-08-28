import React from "react";
import { DiagramFrame, Block, Arrow, ArrowDefs, useReducedMotion } from "./primitives";

type Part = "input" | "conv1" | "bn1" | "relu1" | "conv2" | "bn2" | "skip" | "add" | "relu2" | null;

const EXPLAIN: Record<Exclude<Part, null>, { title: string; body: string }> = {
  input: {
    title: "x — the block's input",
    body:
      "A feature map from whatever came before. Two things now happen to it in parallel: it goes into the convolutions, AND it is kept aside untouched. Everything interesting about this block follows from the fact that it is used twice.",
  },
  conv1: {
    title: "conv 3×3 — the first transform",
    body:
      "A bank of learned 3×3 kernels, stride 1, padded so the spatial size is preserved. Preserving it is what makes the addition at the end legal: F(x) and x have to be the same shape to be summed.",
  },
  bn1: {
    title: "Batch normalisation",
    body:
      "Rescales each channel to roughly zero mean and unit variance across the batch. Without it the per-layer gradient factor drifts far from 1 and the decay in the previous figure gets worse. BatchNorm and the skip connection are complementary fixes to the same problem, which is why ResNet ships both.",
  },
  relu1: {
    title: "ReLU — the only non-linearity inside the branch",
    body:
      "max(0, ·), applied elementwise. Note there is exactly one ReLU between the two convolutions and one after the addition. Stacking convolutions with nothing in between would collapse them into a single linear operator, so the block would gain no expressive power from being two layers deep.",
  },
  conv2: {
    title: "conv 3×3 — the second transform",
    body:
      "The same again. Two 3×3 layers see a 5×5 region of the input between them, so the block widens the receptive field while keeping the parameter count lower than one 5×5 layer would.",
  },
  bn2: {
    title: "Batch normalisation — and no ReLU yet",
    body:
      "The branch deliberately ends WITHOUT an activation. If it ended in a ReLU, F(x) could only ever be non-negative and the block could not subtract from x. Ending on BatchNorm lets F(x) take either sign, so the block can push the representation in any direction.",
  },
  skip: {
    title: "The identity path — the whole idea",
    body:
      "x is carried around the convolutions and added back untouched. On the backward pass this is a clean road: the gradient reaches the block's input without being multiplied through anything, so it cannot decay here. This single wire is what made 50-, 101- and 152-layer networks trainable.",
  },
  add: {
    title: "The addition — where both paths meet",
    body:
      "Elementwise sum, not concatenation: no parameters, no extra width, essentially free. On the backward pass the addition COPIES the incoming gradient to both of its inputs — so the branch gets a gradient and the skip gets an identical, undiminished one. That copying is the mechanism, stated exactly.",
  },
  relu2: {
    title: "ReLU — after the merge, not before",
    body:
      "The final activation sits outside the addition so it cannot interfere with the identity path's gradient. Output is H(x) = ReLU(F(x) + x). Because the layers only have to learn the residual F(x), a block with nothing useful to add can drive F(x) to zero and pass x straight through — which is why extra depth can no longer make training error worse.",
  },
};

const BRANCH: Part[] = ["conv1", "bn1", "relu1", "conv2", "bn2"];

/**
 * The residual block, drawn stage by stage rather than as two "conv" boxes.
 *
 * The earlier version showed the skip and little else, which left the reader
 * unable to answer the questions the block actually raises: why BatchNorm, why
 * only one ReLU inside, why the branch does not end in an activation, and why
 * the merge is an addition. Each of those is now its own hoverable stage.
 *
 * The direction toggle is doing real work: "the gradient flows straight
 * through" is a claim about the BACKWARD pass, and a diagram that only ever
 * draws arrows left-to-right cannot make it.
 */
export function ResNetDiagram() {
  const [part, setPart] = React.useState<Part>(null);
  const [back, setBack] = React.useState(false);
  const reduce = useReducedMotion();

  const on = (p: Part) => ({ onMouseEnter: () => setPart(p), onMouseLeave: () => setPart(null) });
  const dim = (p: Part) => part !== null && part !== p;

  const skipActive = part === "skip" || part === "add" || back;
  const branchDim = (p: Part) => part !== null && part !== p && !(back && BRANCH.includes(part));

  // Branch geometry: five stages on one row.
  const Y = 104;
  const STAGES: { id: Exclude<Part, null>; x: number; w: number; label: string; sub?: string }[] = [
    { id: "conv1", x: 96, w: 86, label: "conv 3×3", sub: "stride 1, pad 1" },
    { id: "bn1", x: 190, w: 62, label: "BatchNorm" },
    { id: "relu1", x: 260, w: 56, label: "ReLU" },
    { id: "conv2", x: 324, w: 86, label: "conv 3×3", sub: "stride 1, pad 1" },
    { id: "bn2", x: 418, w: 62, label: "BatchNorm" },
  ];

  const ADD_X = 524;
  const SKIP_Y = 44;

  return (
    <DiagramFrame
      hint="Hover any stage. Switch to the backward pass to see why the skip connection matters."
      explain={part ? EXPLAIN[part] : null}
    >
      {/* Direction toggle */}
      <div role="tablist" aria-label="Pass direction" style={{ display: "flex", gap: "0.4rem", marginBottom: "0.8rem" }}>
        {(
          [
            [false, "Forward pass"],
            [true, "Backward pass"],
          ] as [boolean, string][]
        ).map(([v, label]) => (
          <button
            key={label}
            role="tab"
            aria-selected={back === v}
            onClick={() => setBack(v)}
            style={{
              all: "unset",
              cursor: "pointer",
              padding: "0.35rem 0.75rem",
              borderRadius: "var(--r-pill)",
              fontFamily: "var(--font-sans)",
              fontSize: "var(--text-xs)",
              fontWeight: "var(--w-semibold)",
              color: back === v ? "var(--primary)" : "var(--ink-3)",
              background: back === v ? "var(--primary-tint)" : "transparent",
              border: `1px solid ${back === v ? "var(--primary-tint-2)" : "var(--line)"}`,
              transition: "background var(--dur-fast) var(--ease), color var(--dur-fast) var(--ease)",
            }}
          >
            {label}
          </button>
        ))}
      </div>

      <svg viewBox="0 0 724 208" style={{ width: "100%", minWidth: "600px", display: "block" }}>
        <ArrowDefs />

        {/* ── input ─────────────────────────────────────────────────── */}
        <g {...on("input")} style={{ cursor: "pointer", opacity: dim("input") ? 0.35 : 1 }}>
          <circle cx={40} cy={Y} r={5} fill={part === "input" ? "var(--primary)" : "var(--ink-3)"} />
          <text x={40} y={Y - 14} textAnchor="middle" style={{ font: "italic 600 14px var(--font-serif)", fill: "var(--ink)" }}>
            x
          </text>
          <text x={40} y={Y + 24} textAnchor="middle" style={{ font: "500 8px var(--font-mono)", fill: "var(--ink-4)" }}>
            H×W×C
          </text>
        </g>
        <Arrow x1={48} y1={Y} x2={90} y2={Y} active={back} />

        {/* the fork dot — where x is duplicated */}
        <circle cx={62} cy={Y} r={3} fill="var(--ink-3)" />

        {/* ── residual branch ───────────────────────────────────────── */}
        {/* dashed hull labelling the branch as a unit */}
        <rect
          x={88}
          y={Y - 32}
          width={400}
          height={64}
          rx={7}
          fill="none"
          stroke="var(--line-2)"
          strokeWidth={1}
          strokeDasharray="3 3"
          opacity={0.7}
        />
        <text x={288} y={Y + 46} textAnchor="middle" style={{ font: "italic 600 13px var(--font-serif)", fill: "var(--ink-3)" }}>
          F(x)
        </text>
        <text x={288} y={Y + 60} textAnchor="middle" style={{ font: "500 8px var(--font-mono)", fill: "var(--ink-4)" }}>
          the residual branch — gradient IS multiplied through here
        </text>

        {STAGES.map((s, i) => (
          <g key={s.id}>
            <Block
              x={s.x}
              y={Y - 22}
              w={s.w}
              h={44}
              label={s.label}
              sub={s.sub}
              active={part === s.id}
              dim={branchDim(s.id)}
              {...on(s.id)}
            />
            {i < STAGES.length - 1 && (
              <Arrow
                x1={s.x + s.w}
                y1={Y}
                x2={STAGES[i + 1].x - 4}
                y2={Y}
                dim={part !== null && !BRANCH.includes(part)}
              />
            )}
          </g>
        ))}
        <Arrow x1={480} y1={Y} x2={ADD_X - 16} y2={Y} dim={part !== null && !BRANCH.includes(part) && part !== "add"} />

        {/* ── skip / identity path ──────────────────────────────────── */}
        <g {...on("skip")} style={{ cursor: "pointer" }}>
          {/* Fat invisible hit area — a 1.5px wire is an unhittable target.
              pointerEvents="stroke" is required: SVG's default visiblePainted
              hit-testing can skip a zero-alpha stroke entirely. */}
          <path d={`M62 ${Y} L62 ${SKIP_Y} L${ADD_X} ${SKIP_Y} L${ADD_X} ${Y - 16}`} stroke="transparent" strokeWidth={22} fill="none" pointerEvents="stroke" />
          <path
            d={`M62 ${Y} L62 ${SKIP_Y} L${ADD_X} ${SKIP_Y} L${ADD_X} ${Y - 16}`}
            stroke={skipActive ? "var(--primary)" : "var(--line-3)"}
            strokeWidth={skipActive ? 2.5 : 1.5}
            fill="none"
            markerEnd={`url(#${skipActive ? "arrow-active" : "arrow"})`}
            opacity={part !== null && part !== "skip" && part !== "add" && !back ? 0.3 : 1}
            style={{ transition: "stroke var(--dur-fast) var(--ease), stroke-width var(--dur-fast) var(--ease)" }}
          />
          <text
            x={293}
            y={SKIP_Y - 10}
            textAnchor="middle"
            style={{
              font: "600 10px var(--font-mono)",
              fill: skipActive ? "var(--primary)" : "var(--ink-3)",
            }}
          >
            identity — x carried around untouched, no parameters
          </text>

          {/* The gradient bead. On the backward pass it runs right-to-left along
              the skip, which is the claim the whole figure exists to make. */}
          {back && !reduce && (
            <circle r={4.5} fill="var(--primary)">
              <animateMotion
                dur="1.7s"
                repeatCount="indefinite"
                path={`M${ADD_X} ${Y - 16} L${ADD_X} ${SKIP_Y} L62 ${SKIP_Y} L62 ${Y}`}
              />
            </circle>
          )}
          {back && (
            <text x={293} y={SKIP_Y + 16} textAnchor="middle" style={{ font: "600 9px var(--font-mono)", fill: "var(--primary)" }}>
              ← gradient arrives unmultiplied
            </text>
          )}
        </g>

        {/* ── the addition ──────────────────────────────────────────── */}
        <g {...on("add")} style={{ cursor: "pointer" }}>
          <circle
            cx={ADD_X}
            cy={Y}
            r={14}
            fill="var(--surface)"
            stroke={part === "add" ? "var(--primary)" : "var(--line-2)"}
            strokeWidth={part === "add" ? 2 : 1}
          />
          <path d={`M${ADD_X - 6} ${Y} h12 M${ADD_X} ${Y - 6} v12`} stroke="var(--ink)" strokeWidth={1.7} strokeLinecap="round" />
          {back && (
            <text x={ADD_X} y={Y + 34} textAnchor="middle" style={{ font: "600 8px var(--font-mono)", fill: "var(--primary)" }}>
              copies gradient
            </text>
          )}
        </g>
        <Arrow x1={ADD_X + 16} y1={Y} x2={ADD_X + 44} y2={Y} active={part === "add" || part === "relu2"} />

        {/* ── output ────────────────────────────────────────────────── */}
        <Block x={ADD_X + 48} y={Y - 22} w={70} h={44} label="ReLU" active={part === "relu2"} dim={dim("relu2")} {...on("relu2")} />
        <Arrow x1={ADD_X + 122} y1={Y} x2={ADD_X + 146} y2={Y} />
        <text x={ADD_X + 172} y={Y + 5} textAnchor="middle" style={{ font: "italic 600 14px var(--font-serif)", fill: "var(--ink)" }}>
          H(x)
        </text>

        {/* ── the equation ──────────────────────────────────────────── */}
        <text
          x={350}
          y={192}
          textAnchor="middle"
          style={{
            font: "italic 600 15px var(--font-serif)",
            fill: part === "add" || part === "relu2" ? "var(--primary)" : "var(--ink-2)",
            transition: "fill var(--dur-fast) var(--ease)",
          }}
        >
          H(x) = ReLU( F(x) + x )
        </text>
      </svg>
    </DiagramFrame>
  );
}
