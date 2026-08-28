import React from "react";
import { DiagramFrame, ArrowDefs } from "./primitives";

type Part = "in" | "split" | "conv" | "ssm" | "gate" | "mul" | "out" | "state" | null;

const EXPLAIN: Record<Exclude<Part, null>, { title: string; body: string }> = {
  in: {
    title: "Input sequence",
    body:
      "For an image, the patch grid read out in scan order. Vision Mamba scans it in several directions and sums the results, because a single raster scan would make the pixel above a token far away in the sequence even though it is adjacent in the picture.",
  },
  split: {
    title: "Two projections, two paths",
    body:
      "The input is expanded by one linear layer into two separate streams, usually at twice the model width. One stream becomes the signal that flows through the state; the other becomes a gate that decides how much of the result survives. Everything below is those two paths, rejoining at the end.",
  },
  conv: {
    title: "Depthwise 1-D convolution",
    body:
      "A short causal convolution over the sequence, one filter per channel. It gives each token a little local context before the recurrence sees it — the same job a CNN's early layers do, kept because pure recurrence is weak at very short-range structure.",
  },
  ssm: {
    title: "Selective scan — the state space model itself",
    body:
      "The core recurrence: h(t) = A·h(t−1) + B·x(t), y(t) = C·h(t). The hidden state h is a fixed-size memory that every token updates in turn, so a token at the end can still be influenced by one at the start — but the cost grows linearly with sequence length, not quadratically as attention does.",
  },
  state: {
    title: "B, C and Δ are functions of the input",
    body:
      "This is the 'selective' in selective state space model, and the entire contribution of the Mamba paper. In a classical SSM these matrices are fixed, so the model compresses every input identically. Here they are computed FROM the current token, so the model decides per-token what to write into memory, what to read out, and how fast to forget. That is what lets it hold a lesion in state while discarding healthy tissue and scanner artefacts.",
  },
  gate: {
    title: "The gate branch",
    body:
      "The second stream passes through SiLU and becomes a multiplicative mask. It never touches the state — its only job is to modulate the scan's output, which lets the block suppress whole channels for inputs where they are irrelevant.",
  },
  mul: {
    title: "Gated multiplication",
    body:
      "The scan output is multiplied elementwise by the gate. Structurally this is the same idea as an LSTM's gates, but computed in one shot over the whole sequence rather than step by step, which is what keeps it fast on a GPU.",
  },
  out: {
    title: "Project back and add",
    body:
      "A final linear layer returns the stream to the model width, and a residual connection adds the block's input back on — the same wire as the ResNet section. Output shape equals input shape, so the block stacks.",
  },
};

const W = 720;
const H = 300;

export function MambaDiagram() {
  const [part, setPart] = React.useState<Part>(null);
  const on = (p: Part) => ({ onMouseEnter: () => setPart(p), onMouseLeave: () => setPart(null) });
  const fade = (p: Part) => (part !== null && part !== p ? 0.32 : 1);

  // Two lanes: the scan path on top, the gate path below.
  const SCAN_Y = 96;
  const GATE_Y = 190;

  const box = (
    x: number,
    y: number,
    w: number,
    h: number,
    label: string,
    sub: string | undefined,
    id: Exclude<Part, null>,
    tint?: boolean,
  ) => {
    const active = part === id;
    return (
      <g {...on(id)} tabIndex={0} style={{ cursor: "pointer", opacity: fade(id), transition: "opacity var(--dur-fast) var(--ease)", outline: "none" }}>
        <rect
          x={x}
          y={y}
          width={w}
          height={h}
          rx={5}
          fill={tint ? "var(--primary-tint)" : "var(--surface)"}
          stroke={active ? "var(--primary)" : tint ? "var(--primary-tint-2)" : "var(--line-2)"}
          strokeWidth={active ? 2 : 1}
        />
        <text x={x + w / 2} y={y + (sub ? h / 2 - 2 : h / 2 + 4)} textAnchor="middle" style={{ font: "600 11px var(--font-sans)", fill: "var(--ink)" }}>
          {label}
        </text>
        {sub && (
          <text x={x + w / 2} y={y + h / 2 + 12} textAnchor="middle" style={{ font: "500 9px var(--font-mono)", fill: "var(--ink-3)" }}>
            {sub}
          </text>
        )}
      </g>
    );
  };

  const wire = (x1: number, y1: number, x2: number, y2: number, active = false) => (
    <line
      x1={x1}
      y1={y1}
      x2={x2}
      y2={y2}
      stroke={active ? "var(--primary)" : "var(--line-3)"}
      strokeWidth={active ? 2 : 1.5}
      markerEnd={`url(#${active ? "arrow-active" : "arrow"})`}
    />
  );

  return (
    <DiagramFrame hint="Hover any stage. The three input-dependent matrices are what make it a Mamba." explain={part ? EXPLAIN[part] : null}>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", minWidth: "620px", display: "block" }}>
        <ArrowDefs />

        {/* ── input ─────────────────────────────────────────────────── */}
        <g {...on("in")} style={{ cursor: "pointer", opacity: fade("in") }}>
          <text x={30} y={SCAN_Y - 22} textAnchor="middle" style={{ font: "600 10px var(--font-mono)", fill: "var(--ink-3)" }}>
            input
          </text>
          {/* a little token strip, so "sequence" is visible rather than asserted */}
          {[0, 1, 2, 3, 4].map((i) => (
            <rect
              key={i}
              x={12}
              y={SCAN_Y - 10 + i * 11}
              width={36}
              height={8}
              rx={2}
              fill="var(--viz-1)"
              opacity={0.25 + i * 0.14}
            />
          ))}
        </g>
        {wire(52, SCAN_Y + 16, 76, SCAN_Y + 16)}

        {/* ── split ─────────────────────────────────────────────────── */}
        {box(80, SCAN_Y - 6, 74, 44, "Linear", "expand ×2", "split")}
        {/* fork to the two lanes */}
        <path
          d={`M154 ${SCAN_Y + 16} L172 ${SCAN_Y + 16} L172 ${SCAN_Y + 6} L192 ${SCAN_Y + 6}`}
          stroke="var(--line-3)"
          strokeWidth={1.5}
          fill="none"
          markerEnd="url(#arrow)"
        />
        <path
          d={`M154 ${SCAN_Y + 16} L172 ${SCAN_Y + 16} L172 ${GATE_Y + 16} L192 ${GATE_Y + 16}`}
          stroke="var(--line-3)"
          strokeWidth={1.5}
          fill="none"
          markerEnd="url(#arrow)"
        />

        {/* ── scan lane ─────────────────────────────────────────────── */}
        {box(196, SCAN_Y - 16, 90, 44, "Conv 1-D", "depthwise", "conv")}
        {wire(286, SCAN_Y + 6, 310, SCAN_Y + 6, part === "ssm")}
        {box(314, SCAN_Y - 16, 132, 44, "Selective scan", "h ← A·h + B·x", "ssm", true)}

        {/* the input-dependent matrices, hung under the scan box */}
        <g {...on("state")} style={{ cursor: "pointer", opacity: fade("state") }}>
          {/* Wider than the scan box above it: the caption is longer than
              "Selective scan" and was spilling past both edges. */}
          <rect
            x={298}
            y={SCAN_Y + 38}
            width={164}
            height={30}
            rx={5}
            fill="var(--surface)"
            stroke={part === "state" ? "var(--primary)" : "var(--line-2)"}
            strokeDasharray="4 3"
            strokeWidth={part === "state" ? 2 : 1}
          />
          <text x={380} y={SCAN_Y + 51} textAnchor="middle" style={{ font: "600 10px var(--font-mono)", fill: part === "state" ? "var(--primary)" : "var(--ink-2)" }}>
            B, C, Δ = f(x)
          </text>
          <text x={380} y={SCAN_Y + 62} textAnchor="middle" style={{ font: "500 8px var(--font-mono)", fill: "var(--ink-4)" }}>
            input-dependent, not fixed
          </text>
          <line x1={380} y1={SCAN_Y + 28} x2={380} y2={SCAN_Y + 36} stroke="var(--line-3)" strokeWidth={1.5} markerEnd="url(#arrow)" />
        </g>

        {/* ── gate lane ─────────────────────────────────────────────── */}
        {box(196, GATE_Y - 6, 118, 44, "SiLU", "gate branch", "gate")}
        <text x={255} y={GATE_Y + 56} textAnchor="middle" style={{ font: "500 8px var(--font-mono)", fill: "var(--ink-4)" }}>
          never touches the state
        </text>

        {/* ── the multiply, where the lanes rejoin ──────────────────── */}
        <g {...on("mul")} style={{ cursor: "pointer", opacity: fade("mul") }}>
          <circle
            cx={492}
            cy={SCAN_Y + 6}
            r={14}
            fill="var(--surface)"
            stroke={part === "mul" ? "var(--primary)" : "var(--line-2)"}
            strokeWidth={part === "mul" ? 2 : 1}
          />
          <path d={`M487 ${SCAN_Y + 1} l10 10 M497 ${SCAN_Y + 1} l-10 10`} stroke="var(--ink)" strokeWidth={1.7} strokeLinecap="round" />
        </g>
        {wire(446, SCAN_Y + 6, 476, SCAN_Y + 6, part === "mul")}
        <path
          d={`M314 ${GATE_Y + 16} L492 ${GATE_Y + 16} L492 ${SCAN_Y + 24}`}
          stroke={part === "mul" || part === "gate" ? "var(--primary)" : "var(--line-3)"}
          strokeWidth={part === "mul" || part === "gate" ? 2 : 1.5}
          fill="none"
          markerEnd={`url(#${part === "mul" || part === "gate" ? "arrow-active" : "arrow"})`}
        />

        {/* ── output ────────────────────────────────────────────────── */}
        {wire(508, SCAN_Y + 6, 528, SCAN_Y + 6)}
        {box(532, SCAN_Y - 16, 76, 44, "Linear", "project back", "out")}
        {wire(608, SCAN_Y + 6, 624, SCAN_Y + 6)}

        {/* residual, added back AFTER the output projection */}
        <g {...on("out")} style={{ cursor: "pointer" }}>
          <path
            d={`M66 ${SCAN_Y + 16} L66 30 L642 30 L642 ${SCAN_Y - 12}`}
            stroke="transparent"
            strokeWidth={18}
            fill="none"
            pointerEvents="stroke"
          />
          <path
            d={`M66 ${SCAN_Y + 16} L66 30 L642 30 L642 ${SCAN_Y - 10}`}
            stroke={part === "out" ? "var(--primary)" : "var(--line-3)"}
            strokeWidth={part === "out" ? 2.2 : 1.4}
            fill="none"
            markerEnd={`url(#${part === "out" ? "arrow-active" : "arrow"})`}
          />
          <text x={354} y={22} textAnchor="middle" style={{ font: "600 9px var(--font-mono)", fill: part === "out" ? "var(--primary)" : "var(--ink-4)" }}>
            residual — same wire as ResNet
          </text>
          <circle
            cx={642}
            cy={SCAN_Y + 6}
            r={13}
            fill="var(--surface)"
            stroke={part === "out" ? "var(--primary)" : "var(--line-2)"}
            strokeWidth={part === "out" ? 2 : 1}
          />
          <path d={`M636 ${SCAN_Y + 6} h12 M642 ${SCAN_Y} v12`} stroke="var(--ink)" strokeWidth={1.6} strokeLinecap="round" />
        </g>
        {wire(656, SCAN_Y + 6, 676, SCAN_Y + 6)}
        <text x={694} y={SCAN_Y + 10} textAnchor="middle" style={{ font: "600 10px var(--font-mono)", fill: "var(--ink-3)" }}>
          out
        </text>

        {/* lane labels */}
        <text x={196} y={SCAN_Y - 24} style={{ font: "600 9px var(--font-mono)", fill: "var(--ink-4)" }}>
          SCAN PATH — CARRIES THE STATE
        </text>
        <text x={196} y={GATE_Y - 14} style={{ font: "600 9px var(--font-mono)", fill: "var(--ink-4)" }}>
          GATE PATH
        </text>

        {/* the cost claim, stated once rather than plotted */}
        <text x={W / 2} y={H - 14} textAnchor="middle" style={{ font: "500 10px var(--font-mono)", fill: "var(--ink-3)" }}>
          cost grows linearly with sequence length — attention grows with its square
        </text>
      </svg>
    </DiagramFrame>
  );
}
