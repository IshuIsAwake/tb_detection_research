import React from "react";
import { DiagramFrame, ArrowDefs } from "./primitives";

type Part = "patch" | "embed" | "pos" | "norm1" | "mha" | "add1" | "norm2" | "ffn" | "add2" | "head" | null;

const EXPLAIN: Record<Exclude<Part, null>, { title: string; body: string }> = {
  patch: {
    title: "Patchify — the image becomes a sequence",
    body:
      "The radiograph is cut into a grid of fixed-size squares, typically 16×16 pixels. A 512×512 image becomes 1,024 patches. From here on the model has no idea it is looking at a picture: it sees an ordered list of vectors, exactly like a sentence.",
  },
  embed: {
    title: "Linear projection — patch to token",
    body:
      "Each flattened patch is multiplied by one shared weight matrix to produce a d-dimensional token. This is the only place raw pixels are touched; every later layer works on these vectors. A convolutional stem can replace this step, which is what most medical-imaging ViTs do, because it reintroduces the locality bias the plain projection throws away.",
  },
  pos: {
    title: "Positional encoding — putting the where back",
    body:
      "Self-attention is permutation-invariant: shuffle the patches and it computes exactly the same thing. So a learned position vector is added to each token. Without it an apical lesion and a basal one are indistinguishable to the model, which for chest imaging is fatal — location is most of the diagnosis.",
  },
  norm1: {
    title: "Layer normalisation",
    body:
      "Normalises each token across its own features, independently of the rest of the batch. Applied BEFORE the sub-layer rather than after — the pre-norm arrangement — because it makes deep stacks trainable without a learning-rate warmup schedule.",
  },
  mha: {
    title: "Multi-head self-attention — the mixing step",
    body:
      "Every token is projected to a query, a key and a value, and each output is a weighted sum of all values, weighted by query-key similarity: softmax(QKᵀ/√d)V. This is the ONLY sub-layer where tokens see each other; everything else in the block processes each token independently. Multiple heads run in parallel so different heads can track different relationships.",
  },
  add1: {
    title: "Residual connection",
    body:
      "The sub-layer's input is added to its output — the same wire as the ResNet section, for the same reason. A 12- or 24-block Transformer would not train without it. Note the model dimension is constant the whole way through the stack, which is what makes these additions legal at every level.",
  },
  norm2: {
    title: "Layer normalisation — again",
    body:
      "Each sub-layer gets its own normalisation. The block is two near-identical halves: normalise, transform, add back. Only the transform in the middle differs.",
  },
  ffn: {
    title: "Feed-forward network — where the parameters actually are",
    body:
      "Two linear layers with a GELU between them, applied to each token separately and identically. The hidden layer is usually 4× the model dimension, which is why this sub-layer holds roughly two-thirds of the block's parameters. Attention decides which tokens to mix; this decides what to do with the result.",
  },
  add2: {
    title: "Residual connection — and repeat",
    body:
      "Second residual, and the block is done. Its output has exactly the same shape as its input, which is the property that lets you stack the block N times — 12 for ViT-Base, 24 for ViT-Large. Depth here means repeated refinement, not changing resolution the way a CNN does.",
  },
  head: {
    title: "Classification head",
    body:
      "The token stack is pooled — either by averaging, or by reading out a dedicated [CLS] token that carried no patch to begin with — and a single linear layer maps it to class scores. Swap this head for a dense one and the same encoder does segmentation instead.",
  },
};

const W = 560;
const BX = 178; // block column left edge
const BW = 204; // block column width

/** Rounded box helper local to this diagram — the stack needs uniform columns. */
function Row({
  y,
  h,
  label,
  sub,
  part,
  id,
  tint,
  on,
  dimmed,
}: {
  y: number;
  h: number;
  label: string;
  sub?: string;
  part: Part;
  id: Exclude<Part, null>;
  tint?: boolean;
  on: (p: Part) => { onMouseEnter: () => void; onMouseLeave: () => void };
  dimmed: boolean;
}) {
  const active = part === id;
  return (
    <g
      {...on(id)}
      onFocus={() => undefined}
      tabIndex={0}
      style={{ cursor: "pointer", opacity: dimmed ? 0.32 : 1, transition: "opacity var(--dur-fast) var(--ease)", outline: "none" }}
    >
      <rect
        x={BX}
        y={y}
        width={BW}
        height={h}
        rx={5}
        fill={tint ? "var(--primary-tint)" : "var(--surface)"}
        stroke={active ? "var(--primary)" : tint ? "var(--primary-tint-2)" : "var(--line-2)"}
        strokeWidth={active ? 2 : 1}
      />
      <text
        x={BX + BW / 2}
        y={y + (sub ? h / 2 - 2 : h / 2 + 4)}
        textAnchor="middle"
        style={{ font: "600 11px var(--font-sans)", fill: "var(--ink)" }}
      >
        {label}
      </text>
      {sub && (
        <text x={BX + BW / 2} y={y + h / 2 + 12} textAnchor="middle" style={{ font: "500 9px var(--font-mono)", fill: "var(--ink-3)" }}>
          {sub}
        </text>
      )}
    </g>
  );
}

/**
 * The Transformer encoder as a whole, not just the attention operation.
 *
 * The attention figure above already covers what attention DOES. What it cannot
 * show is how little of a Transformer is attention: two normalisations, two
 * residual connections and a feed-forward network that holds most of the
 * weights. The residual wires are drawn explicitly because they are the same
 * mechanism as the ResNet section — that connection is the point.
 */
export function TransformerDiagram() {
  const [part, setPart] = React.useState<Part>(null);
  const on = (p: Part) => ({ onMouseEnter: () => setPart(p), onMouseLeave: () => setPart(null) });
  const dim = (p: Part) => part !== null && part !== p;

  // Vertical rhythm of the stack.
  const Y = { patch: 16, embed: 62, pos: 108, norm1: 168, mha: 206, add1: 262, norm2: 300, ffn: 338, add2: 394, head: 452 };
  const H = 32;
  const MHA_H = 44;
  const FFN_H = 44;

  const arrow = (y1: number, y2: number, active = false) => (
    <line
      x1={BX + BW / 2}
      y1={y1}
      x2={BX + BW / 2}
      y2={y2}
      stroke={active ? "var(--primary)" : "var(--line-3)"}
      strokeWidth={active ? 2 : 1.5}
      markerEnd={`url(#${active ? "arrow-active" : "arrow"})`}
    />
  );

  // A residual wire: out to the left, down past the sub-layer, back to the plus.
  const residual = (fromY: number, toY: number, id: Exclude<Part, null>) => {
    const x = BX - 34;
    const active = part === id;
    return (
      <g {...on(id)} style={{ cursor: "pointer" }}>
        <path
          d={`M${BX} ${fromY} L${x} ${fromY} L${x} ${toY} L${BX + BW / 2 - 14} ${toY}`}
          stroke="transparent"
          strokeWidth={18}
          fill="none"
          pointerEvents="stroke"
        />
        <path
          d={`M${BX} ${fromY} L${x} ${fromY} L${x} ${toY} L${BX + BW / 2 - 15} ${toY}`}
          stroke={active ? "var(--primary)" : "var(--line-3)"}
          strokeWidth={active ? 2.2 : 1.4}
          fill="none"
          markerEnd={`url(#${active ? "arrow-active" : "arrow"})`}
          style={{ transition: "stroke var(--dur-fast) var(--ease)" }}
        />
        {/* the plus */}
        <circle
          cx={BX + BW / 2}
          cy={toY}
          r={11}
          fill="var(--surface)"
          stroke={active ? "var(--primary)" : "var(--line-2)"}
          strokeWidth={active ? 2 : 1}
        />
        <path
          d={`M${BX + BW / 2 - 5} ${toY} h10 M${BX + BW / 2} ${toY - 5} v10`}
          stroke="var(--ink)"
          strokeWidth={1.6}
          strokeLinecap="round"
        />
      </g>
    );
  };

  return (
    <DiagramFrame hint="Hover any stage of the stack." explain={part ? EXPLAIN[part] : null}>
      <svg viewBox={`0 0 ${W} 500`} style={{ width: "100%", minWidth: "440px", maxWidth: "560px", display: "block", margin: "0 auto" }}>
        <ArrowDefs />

        {/* ── stem ──────────────────────────────────────────────────── */}
        <Row y={Y.patch} h={H} label="Patchify" sub="512² → 1024 patches of 16×16" part={part} id="patch" on={on} dimmed={dim("patch")} />
        {arrow(Y.patch + H, Y.embed - 4)}
        <Row y={Y.embed} h={H} label="Linear projection" sub="each patch → one d-dim token" part={part} id="embed" on={on} dimmed={dim("embed")} />
        {arrow(Y.embed + H, Y.pos - 4)}
        <Row y={Y.pos} h={H} label="+ positional encoding" sub="restores where each patch was" part={part} id="pos" on={on} dimmed={dim("pos")} />
        {arrow(Y.pos + H, Y.norm1 - 4)}

        {/* ── the repeated block ────────────────────────────────────── */}
        <rect
          x={BX - 46}
          y={Y.norm1 - 16}
          width={BW + 92}
          height={Y.add2 + 22 - Y.norm1 + 16}
          rx={9}
          fill="none"
          stroke="var(--line-2)"
          strokeDasharray="4 4"
        />
        {/* Set vertically along the hull's outer edge: horizontally it collides
            with both the positional-encoding box above and the residual wire. */}
        <text
          x={122}
          y={(Y.norm1 - 16 + Y.add2 + 22) / 2}
          textAnchor="middle"
          transform={`rotate(-90 122 ${(Y.norm1 - 16 + Y.add2 + 22) / 2})`}
          style={{ font: "600 9px var(--font-mono)", fill: "var(--ink-3)" }}
        >
          ENCODER BLOCK — REPEATED ×N
        </text>

        <Row y={Y.norm1} h={H} label="LayerNorm" part={part} id="norm1" on={on} dimmed={dim("norm1")} />
        {arrow(Y.norm1 + H, Y.mha - 4, part === "mha")}
        <Row
          y={Y.mha}
          h={MHA_H}
          label="Multi-head self-attention"
          sub="softmax(QKᵀ/√d)V — tokens mix here"
          part={part}
          id="mha"
          tint
          on={on}
          dimmed={dim("mha")}
        />
        {arrow(Y.mha + MHA_H, Y.add1 - 12, part === "add1")}
        {residual(Y.pos + H / 2 + 6, Y.add1, "add1")}
        {arrow(Y.add1 + 12, Y.norm2 - 4)}

        <Row y={Y.norm2} h={H} label="LayerNorm" part={part} id="norm2" on={on} dimmed={dim("norm2")} />
        {arrow(Y.norm2 + H, Y.ffn - 4, part === "ffn")}
        <Row
          y={Y.ffn}
          h={FFN_H}
          label="Feed-forward network"
          sub="linear → GELU → linear, per token"
          part={part}
          id="ffn"
          tint
          on={on}
          dimmed={dim("ffn")}
        />
        {arrow(Y.ffn + FFN_H, Y.add2 - 12, part === "add2")}
        {residual(Y.add1 + 14, Y.add2, "add2")}

        {/* ── head ──────────────────────────────────────────────────── */}
        {arrow(Y.add2 + 12, Y.head - 4)}
        <Row y={Y.head} h={H} label="Pool + linear head" sub="class scores" part={part} id="head" on={on} dimmed={dim("head")} />

        {/* shape rail down the right */}
        <text x={BX + BW + 12} y={Y.pos + 20} style={{ font: "500 8px var(--font-mono)", fill: "var(--ink-4)" }}>
          N×d
        </text>
        <text x={BX + BW + 12} y={Y.add2 + 4} style={{ font: "500 8px var(--font-mono)", fill: "var(--ink-4)" }}>
          N×d
        </text>
        <text x={BX + BW + 12} y={Y.add2 + 16} style={{ font: "500 8px var(--font-mono)", fill: "var(--ink-4)" }}>
          unchanged
        </text>
      </svg>
    </DiagramFrame>
  );
}
