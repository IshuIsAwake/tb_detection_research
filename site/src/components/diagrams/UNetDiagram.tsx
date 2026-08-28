import React from "react";
import { DiagramFrame, ArrowDefs } from "./primitives";

type Part = "down" | "bottom" | "up" | "skip" | "out" | null;

const EXPLAIN: Record<Exclude<Part, null>, { title: string; body: string }> = {
  down: {
    title: "Contracting path — what is here?",
    body:
      "Two 3×3 convolutions then a 2×2 max-pool, repeated. Every step halves the resolution and doubles the channel count: the network learns what it is looking at and progressively forgets exactly where. This half is the same shape as an ordinary CNN classifier — because it is one.",
  },
  bottom: {
    title: "The bottleneck — maximum context, minimum detail",
    body:
      "The narrowest point, and the widest in channels. The network now has rich semantic understanding of the whole image but has thrown away the fine spatial precision needed to draw a boundary. A classifier would stop here and emit a label. A segmenter cannot: it owes an answer for every single pixel.",
  },
  up: {
    title: "Expanding path — putting the where back",
    body:
      "Each step up-convolves to double the resolution and halve the channels, concatenates the matching encoder map, then runs two more 3×3 convolutions over the combined stack. Resolution climbs back to the input size, one level at a time.",
  },
  skip: {
    title: "Skip connections — the reason it works",
    body:
      "Each decoder level is handed the same-resolution feature map from the way down, concatenated on channel-wise. The fine detail that pooling destroyed is reintroduced straight from the encoder, so the decoder gets deep semantics AND sharp edges. Same trick as ResNet — carry information around the lossy part — used for a different purpose.",
  },
  out: {
    title: "1×1 convolution — one label per pixel",
    body:
      "A single 1×1 convolution maps the final 64-channel stack down to one channel per class. The output is the same height and width as the input image, so every pixel gets its own prediction: lung or not lung.",
  },
};

// One level of the U. y is the top of the block; the U shape comes from y and
// height growing as you descend, mirrored on the right.
// dx is the horizontal inset per level: the encoder steps right as it descends
// and the decoder steps right as it climbs, so the two halves never cross.
const LEVELS = [
  { y: 18, h: 108, ch: "64", res: "512²", dx: 0 },
  { y: 46, h: 80, ch: "128", res: "256²", dx: 60 },
  { y: 74, h: 56, ch: "256", res: "128²", dx: 120 },
  { y: 102, h: 34, ch: "512", res: "64²", dx: 180 },
];

const LEFT_X = 70; // encoder level 0; deepest level sits at LEFT_X + 180 = 250
const RIGHT_X = 600; // decoder level 0; deepest level sits at RIGHT_X - 180 = 420
const BW = 30; // block width

/**
 * U-Net, drawn large enough that the U is the first thing you see.
 *
 * The previous version was 168px tall with 44px-wide blocks, which flattened
 * the U into a shallow dish and left no room to label what changes at each
 * level. Here each level carries its own resolution AND channel count, because
 * the trade between the two is the entire reason the architecture has this
 * shape.
 */
export function UNetDiagram() {
  const [part, setPart] = React.useState<Part>(null);
  const on = (p: Part) => ({ onMouseEnter: () => setPart(p), onMouseLeave: () => setPart(null) });
  const faded = (p: Part) => (part !== null && part !== p ? 0.3 : 1);

  const BOT = { y: 168, h: 26, ch: "1024", res: "32²" };

  return (
    <DiagramFrame
      hint="Hover the encoder, the bottleneck, the skips or the decoder."
      explain={part ? EXPLAIN[part] : null}
    >
      <svg viewBox="0 0 700 268" style={{ width: "100%", minWidth: "620px", display: "block" }}>
        <ArrowDefs />

        {/* ── input image ───────────────────────────────────────────── */}
        <rect x={8} y={30} width={46} height={46} rx={3} fill="#2a2e33" stroke="var(--line-2)" />
        <path d="M20 46 q11 -6 23 0 M19 58 q12 -7 25 0 M31 40 v32" stroke="#6d757d" strokeWidth={1.2} fill="none" strokeLinecap="round" />
        <text x={31} y={90} textAnchor="middle" style={{ font: "500 9px var(--font-mono)", fill: "var(--ink-4)" }}>
          CXR
        </text>

        {/* ── encoder ───────────────────────────────────────────────── */}
        <g {...on("down")} style={{ cursor: "pointer", opacity: faded("down"), transition: "opacity var(--dur-fast) var(--ease)" }}>
          {LEVELS.map((l, i) => (
            <g key={i}>
              <rect
                x={LEFT_X + l.dx}
                y={l.y}
                width={BW}
                height={l.h}
                rx={3}
                fill="var(--surface)"
                stroke={part === "down" ? "var(--primary)" : "var(--line-2)"}
                strokeWidth={part === "down" ? 2 : 1}
              />
              <text
                x={LEFT_X + l.dx + BW / 2}
                y={l.y - 6}
                textAnchor="middle"
                style={{ font: "600 9px var(--font-mono)", fill: "var(--ink-3)" }}
              >
                {l.ch}
              </text>
              <text
                x={LEFT_X + l.dx + BW / 2}
                y={l.y + l.h + 12}
                textAnchor="middle"
                style={{ font: "500 8px var(--font-mono)", fill: "var(--ink-4)" }}
              >
                {l.res}
              </text>
              {/* down-arrow to the next level */}
              {i < LEVELS.length - 1 && (
                <path
                  d={`M${LEFT_X + l.dx + BW} ${l.y + l.h / 2} L${LEFT_X + LEVELS[i + 1].dx - 4} ${LEVELS[i + 1].y + LEVELS[i + 1].h / 2}`}
                  stroke="var(--line-3)"
                  strokeWidth={1.5}
                  fill="none"
                  markerEnd="url(#arrow)"
                />
              )}
            </g>
          ))}
          {/* into the bottleneck */}
          <path
            d={`M${LEFT_X + 180 + BW} ${102 + 17} L${306} ${BOT.y + BOT.h / 2}`}
            stroke="var(--line-3)"
            strokeWidth={1.5}
            fill="none"
            markerEnd="url(#arrow)"
          />
        </g>
        <path d={`M58 53 L${LEFT_X - 4} 60`} stroke="var(--line-3)" strokeWidth={1.5} fill="none" markerEnd="url(#arrow)" />

        {/* ── bottleneck ────────────────────────────────────────────── */}
        <g {...on("bottom")} style={{ cursor: "pointer", opacity: faded("bottom"), transition: "opacity var(--dur-fast) var(--ease)" }}>
          <rect
            x={310}
            y={BOT.y}
            width={80}
            height={BOT.h}
            rx={3}
            fill="var(--primary-tint)"
            stroke={part === "bottom" ? "var(--primary)" : "var(--primary-tint-2)"}
            strokeWidth={part === "bottom" ? 2 : 1}
          />
          <text x={350} y={BOT.y + 17} textAnchor="middle" style={{ font: "600 10px var(--font-sans)", fill: "var(--ink)" }}>
            bottleneck
          </text>
          <text x={350} y={BOT.y - 6} textAnchor="middle" style={{ font: "600 9px var(--font-mono)", fill: "var(--ink-3)" }}>
            {BOT.ch}
          </text>
          <text x={350} y={BOT.y + BOT.h + 13} textAnchor="middle" style={{ font: "500 8px var(--font-mono)", fill: "var(--ink-4)" }}>
            {BOT.res}
          </text>
        </g>

        {/* ── decoder ───────────────────────────────────────────────── */}
        <g {...on("up")} style={{ cursor: "pointer", opacity: faded("up"), transition: "opacity var(--dur-fast) var(--ease)" }}>
          <path
            d={`M390 ${BOT.y + BOT.h / 2} L${RIGHT_X - 180 - 4} ${102 + 17}`}
            stroke="var(--line-3)"
            strokeWidth={1.5}
            fill="none"
            markerEnd="url(#arrow)"
          />
          {LEVELS.map((l, i) => (
            <g key={i}>
              <rect
                x={RIGHT_X - l.dx}
                y={l.y}
                width={BW}
                height={l.h}
                rx={3}
                fill="var(--surface)"
                stroke={part === "up" ? "var(--primary)" : "var(--line-2)"}
                strokeWidth={part === "up" ? 2 : 1}
              />
              <text
                x={RIGHT_X - l.dx + BW / 2}
                y={l.y - 6}
                textAnchor="middle"
                style={{ font: "600 9px var(--font-mono)", fill: "var(--ink-3)" }}
              >
                {l.ch}
              </text>
              <text
                x={RIGHT_X - l.dx + BW / 2}
                y={l.y + l.h + 12}
                textAnchor="middle"
                style={{ font: "500 8px var(--font-mono)", fill: "var(--ink-4)" }}
              >
                {l.res}
              </text>
              {i < LEVELS.length - 1 && (
                <path
                  d={`M${RIGHT_X - LEVELS[i + 1].dx + BW} ${LEVELS[i + 1].y + LEVELS[i + 1].h / 2} L${RIGHT_X - l.dx - 4} ${l.y + l.h / 2}`}
                  stroke="var(--line-3)"
                  strokeWidth={1.5}
                  fill="none"
                  markerEnd="url(#arrow)"
                />
              )}
            </g>
          ))}
        </g>

        {/* ── skip ladder ───────────────────────────────────────────── */}
        <g {...on("skip")} style={{ cursor: "pointer" }}>
          {LEVELS.map((l, i) => {
            const x1 = LEFT_X + l.dx + BW;
            const x2 = RIGHT_X - l.dx;
            const y = l.y + l.h / 2;
            const active = part === "skip";
            return (
              <g key={i}>
                <line x1={x1} y1={y} x2={x2} y2={y} stroke="transparent" strokeWidth={16} pointerEvents="stroke" />
                <line
                  x1={x1 + 3}
                  y1={y}
                  x2={x2 - 4}
                  y2={y}
                  stroke={active ? "var(--primary)" : "var(--line-3)"}
                  strokeWidth={active ? 2 : 1.2}
                  strokeDasharray={active ? "none" : "5 4"}
                  markerEnd={`url(#${active ? "arrow-active" : "arrow"})`}
                  opacity={part !== null && part !== "skip" ? 0.25 : 1}
                  style={{ transition: "stroke var(--dur-fast) var(--ease)" }}
                />
                {/* Labelled once, on the top rung: the ladder acts as a group
                    and four identical captions just add noise. */}
                {i === 0 && (
                  <text
                    x={(x1 + x2) / 2}
                    y={y - 6}
                    textAnchor="middle"
                    style={{
                      font: "500 9px var(--font-mono)",
                      fill: active ? "var(--primary)" : "var(--ink-4)",
                      opacity: part !== null && part !== "skip" ? 0.25 : 1,
                    }}
                  >
                    skip connections — copy &amp; concatenate
                  </text>
                )}
              </g>
            );
          })}
        </g>

        {/* ── output mask ───────────────────────────────────────────── */}
        <g {...on("out")} style={{ cursor: "pointer", opacity: faded("out"), transition: "opacity var(--dur-fast) var(--ease)" }}>
          <path d={`M${RIGHT_X + BW} 60 L634 53`} stroke="var(--line-3)" strokeWidth={1.5} fill="none" markerEnd="url(#arrow)" />
          <rect
            x={638}
            y={30}
            width={46}
            height={46}
            rx={3}
            fill="var(--surface)"
            stroke={part === "out" ? "var(--primary)" : "var(--line-2)"}
            strokeWidth={part === "out" ? 2 : 1}
          />
          {/* two lung-shaped blobs = the predicted mask */}
          <path
            d="M650 42 q-5 12 1 22 q7 3 8 -4 q1 -10 -2 -18 z M672 42 q5 12 -1 22 q-7 3 -8 -4 q-1 -10 2 -18 z"
            fill="var(--primary)"
            opacity={0.55}
          />
          <text x={661} y={90} textAnchor="middle" style={{ font: "500 9px var(--font-mono)", fill: "var(--ink-4)" }}>
            mask
          </text>
          <text x={661} y={102} textAnchor="middle" style={{ font: "500 8px var(--font-mono)", fill: "var(--ink-4)" }}>
            1×1 conv
          </text>
        </g>

        {/* ── axis captions ─────────────────────────────────────────── */}
        <text x={150} y={240} textAnchor="middle" style={{ font: "500 9px var(--font-mono)", fill: "var(--ink-4)" }}>
          resolution ↓ · channels ↑ · semantics ↑
        </text>
        <text x={150} y={253} textAnchor="middle" style={{ font: "500 8px var(--font-mono)", fill: "var(--ink-4)" }}>
          encoder
        </text>
        <text x={520} y={240} textAnchor="middle" style={{ font: "500 9px var(--font-mono)", fill: "var(--ink-4)" }}>
          resolution ↑ · channels ↓ · detail restored
        </text>
        <text x={520} y={253} textAnchor="middle" style={{ font: "500 8px var(--font-mono)", fill: "var(--ink-4)" }}>
          decoder
        </text>
      </svg>
    </DiagramFrame>
  );
}
