import React from "react";
import { DiagramFrame, useReducedMotion } from "./primitives";

// A 7×7 patch of "image". The values are a crude vertical edge: dark on the
// left, bright on the right, which is what makes the edge kernel light up in a
// column down the middle of the output.
const IN_N = 7;
const INPUT: number[][] = [
  [12, 14, 11, 70, 88, 84, 80],
  [10, 13, 15, 74, 90, 86, 82],
  [13, 11, 12, 71, 92, 88, 79],
  [11, 15, 14, 76, 89, 85, 83],
  [14, 12, 13, 72, 91, 87, 81],
  [12, 13, 11, 75, 88, 84, 80],
  [10, 14, 12, 73, 90, 86, 78],
];

type KernelId = "edge" | "blur" | "sharpen";

const KERNELS: Record<KernelId, { label: string; k: number[][]; norm: number; blurb: string }> = {
  edge: {
    label: "Vertical edge",
    k: [
      [1, 0, -1],
      [2, 0, -2],
      [1, 0, -1],
    ],
    norm: 1,
    blurb:
      "Positive weights on the left, negative on the right. Over flat tissue the two sides cancel and the output is ~0; straddling a boundary they do not, and the output spikes. This is the Sobel operator — and it is roughly what the first layer of a trained CNN discovers on its own.",
  },
  blur: {
    label: "Blur",
    k: [
      [1, 1, 1],
      [1, 1, 1],
      [1, 1, 1],
    ],
    norm: 9,
    blurb:
      "All weights equal, divided by nine: every output is just the local average. Edges soften and noise falls. Nothing here can respond to structure — which is the point, it is what a filter looks like when it has learnt nothing useful.",
  },
  sharpen: {
    label: "Sharpen",
    k: [
      [0, -1, 0],
      [-1, 5, -1],
      [0, -1, 0],
    ],
    norm: 1,
    blurb:
      "The centre pixel is amplified and its four neighbours subtracted, so any pixel that already differs from its surroundings is pushed further from them. Local contrast rises — and so does noise, because noise is exactly 'a pixel unlike its neighbours'.",
  },
};

const OUT_N = IN_N - 2; // valid convolution with a 3×3 kernel

function convolve(k: number[][], norm: number, r: number, c: number) {
  let sum = 0;
  const terms: { v: number; w: number }[] = [];
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      const v = INPUT[r + i][c + j];
      const w = k[i][j];
      terms.push({ v, w });
      sum += v * w;
    }
  }
  return { sum: sum / norm, terms };
}

/**
 * The convolution operation itself — the one mechanism the whole page rests on
 * and the one the old CNN figure skipped straight past.
 *
 * The interaction is the teaching: the reader steps the kernel across the input
 * and watches a single output cell get written, with the nine multiply-adds
 * spelled out. Switching kernels shows that the SAME machinery produces edges,
 * blur or sharpening depending only on the nine numbers — which is precisely
 * what "the network learns its filters" means.
 */
export function ConvolutionDiagram() {
  const [kernelId, setKernelId] = React.useState<KernelId>("edge");
  const [pos, setPos] = React.useState(0); // 0 .. OUT_N*OUT_N-1
  const [playing, setPlaying] = React.useState(false);
  const reduce = useReducedMotion();

  const { k, norm, blurb, label } = KERNELS[kernelId];
  const r = Math.floor(pos / OUT_N);
  const c = pos % OUT_N;
  const { sum, terms } = convolve(k, norm, r, c);

  // Autoplay walks the kernel; it stops at the end rather than looping so the
  // reader is left looking at a complete output map, not a restarting one.
  React.useEffect(() => {
    if (!playing || reduce) return;
    const id = setInterval(() => {
      setPos((p) => {
        if (p >= OUT_N * OUT_N - 1) {
          setPlaying(false);
          return p;
        }
        return p + 1;
      });
    }, 420);
    return () => clearInterval(id);
  }, [playing, reduce]);

  // Every output cell up to and including the current one has been computed.
  const outputs = React.useMemo(() => {
    const vals: (number | null)[] = [];
    for (let i = 0; i < OUT_N * OUT_N; i++) {
      vals.push(i <= pos ? convolve(k, norm, Math.floor(i / OUT_N), i % OUT_N).sum : null);
    }
    return vals;
  }, [k, norm, pos]);

  const done = outputs.filter((v) => v !== null) as number[];
  const absMax = Math.max(60, ...done.map((v) => Math.abs(v)));

  const CELL = 26;
  const GAP = 2;
  const grid = (n: number) => n * CELL + (n - 1) * GAP;

  // Input cells are greyscale; output cells are signed, so they use the two
  // ends of the viz palette rather than a lightness ramp.
  const inputFill = (v: number) => `hsl(210 8% ${8 + (v / 100) * 62}%)`;
  const outputFill = (v: number | null) => {
    if (v === null) return "var(--surface)";
    const t = Math.min(1, Math.abs(v) / absMax);
    return v >= 0
      ? `color-mix(in srgb, var(--viz-1) ${(t * 100).toFixed(0)}%, var(--surface))`
      : `color-mix(in srgb, var(--viz-2) ${(t * 100).toFixed(0)}%, var(--surface))`;
  };

  const step = (d: number) => {
    setPlaying(false);
    setPos((p) => Math.min(OUT_N * OUT_N - 1, Math.max(0, p + d)));
  };

  return (
    <DiagramFrame
      hint=""
      explain={{
        title: `${label} kernel at position (${r + 1}, ${c + 1}) → output ${sum.toFixed(1)}`,
        body: blurb,
      }}
    >
      {/* Kernel picker */}
      <div style={{ display: "flex", flexWrap: "wrap", gap: "0.4rem", marginBottom: "var(--sp-4)" }}>
        {(Object.keys(KERNELS) as KernelId[]).map((id) => (
          <button
            key={id}
            onClick={() => {
              setKernelId(id);
              setPos(0);
              setPlaying(false);
            }}
            style={{
              all: "unset",
              cursor: "pointer",
              padding: "0.3rem 0.7rem",
              borderRadius: "var(--r-pill)",
              fontFamily: "var(--font-sans)",
              fontSize: "var(--text-xs)",
              fontWeight: "var(--w-semibold)",
              color: kernelId === id ? "var(--primary)" : "var(--ink-3)",
              background: kernelId === id ? "var(--primary-tint)" : "transparent",
              border: `1px solid ${kernelId === id ? "var(--primary-tint-2)" : "var(--line)"}`,
              transition: "background var(--dur-fast) var(--ease), color var(--dur-fast) var(--ease)",
            }}
          >
            {KERNELS[id].label}
          </button>
        ))}
      </div>

      <div style={{ display: "flex", gap: "var(--sp-5)", flexWrap: "wrap", alignItems: "flex-start" }}>
        {/* ── Input, with the receptive field outlined ─────────────────── */}
        <div>
          <Label>input · 7×7</Label>
          <svg
            width={grid(IN_N)}
            height={grid(IN_N)}
            viewBox={`0 0 ${grid(IN_N)} ${grid(IN_N)}`}
            style={{ display: "block" }}
            role="img"
            aria-label={`Input image patch, kernel currently over rows ${r + 1} to ${r + 3}, columns ${c + 1} to ${c + 3}`}
          >
            {INPUT.map((row, i) =>
              row.map((v, j) => {
                const under = i >= r && i < r + 3 && j >= c && j < c + 3;
                return (
                  <g key={`${i}-${j}`}>
                    <rect
                      x={j * (CELL + GAP)}
                      y={i * (CELL + GAP)}
                      width={CELL}
                      height={CELL}
                      rx={2}
                      fill={inputFill(v)}
                      // Only lightly de-emphasised: fading a greyscale cell
                      // toward the page background inverts the very thing the
                      // greyscale encodes, so the window is marked by its
                      // outline rather than by dimming everything else away.
                      opacity={under ? 1 : 0.82}
                      style={{ transition: "opacity var(--dur-fast) var(--ease)" }}
                    />
                    <text
                      x={j * (CELL + GAP) + CELL / 2}
                      y={i * (CELL + GAP) + CELL / 2 + 3.5}
                      textAnchor="middle"
                      style={{
                        font: "500 9px var(--font-mono)",
                        fill: v > 55 ? "#11151a" : "#c9d1d9",
                        opacity: under ? 1 : 0.75,
                      }}
                    >
                      {v}
                    </text>
                  </g>
                );
              }),
            )}
            {/* The sliding window. Translated rather than repositioned via x/y:
                CSS transitions on SVG geometry attributes are patchily
                supported, transform is not. */}
            <rect
              x={-1.5}
              y={-1.5}
              width={3 * CELL + 2 * GAP + 3}
              height={3 * CELL + 2 * GAP + 3}
              rx={3}
              fill="none"
              stroke="var(--primary)"
              strokeWidth={2.5}
              style={{
                transform: `translate(${c * (CELL + GAP)}px, ${r * (CELL + GAP)}px)`,
                transition: reduce ? "none" : "transform var(--dur) var(--ease)",
              }}
            />
          </svg>
        </div>

        {/* ── Kernel ───────────────────────────────────────────────────── */}
        <div>
          <Label>kernel · 3×3</Label>
          <svg width={grid(3)} height={grid(3)} viewBox={`0 0 ${grid(3)} ${grid(3)}`} style={{ display: "block" }}>
            {k.map((row, i) =>
              row.map((w, j) => (
                <g key={`${i}-${j}`}>
                  <rect
                    x={j * (CELL + GAP)}
                    y={i * (CELL + GAP)}
                    width={CELL}
                    height={CELL}
                    rx={2}
                    fill="var(--primary-tint)"
                    stroke="var(--primary-tint-2)"
                  />
                  <text
                    x={j * (CELL + GAP) + CELL / 2}
                    y={i * (CELL + GAP) + CELL / 2 + 3.5}
                    textAnchor="middle"
                    style={{ font: "600 10px var(--font-mono)", fill: "var(--primary)" }}
                  >
                    {w}
                  </text>
                </g>
              )),
            )}
          </svg>
          {norm !== 1 && (
            <div style={{ font: "500 9px var(--font-mono)", color: "var(--ink-4)", marginTop: "0.35rem" }}>
              ÷ {norm}
            </div>
          )}
        </div>

        {/* ── Output ───────────────────────────────────────────────────── */}
        <div>
          <Label>output · 5×5</Label>
          <svg width={grid(OUT_N)} height={grid(OUT_N)} viewBox={`0 0 ${grid(OUT_N)} ${grid(OUT_N)}`} style={{ display: "block" }}>
            {outputs.map((v, i) => {
              const oi = Math.floor(i / OUT_N);
              const oj = i % OUT_N;
              const current = i === pos;
              return (
                <g key={i}>
                  <rect
                    x={oj * (CELL + GAP)}
                    y={oi * (CELL + GAP)}
                    width={CELL}
                    height={CELL}
                    rx={2}
                    fill={outputFill(v)}
                    stroke={current ? "var(--primary)" : "var(--line-2)"}
                    strokeWidth={current ? 2 : 1}
                    strokeDasharray={v === null ? "2 2" : "none"}
                  />
                  {v !== null && (
                    <text
                      x={oj * (CELL + GAP) + CELL / 2}
                      y={oi * (CELL + GAP) + CELL / 2 + 3.5}
                      textAnchor="middle"
                      style={{ font: "500 9px var(--font-mono)", fill: "var(--ink)" }}
                    >
                      {Math.round(v)}
                    </text>
                  )}
                </g>
              );
            })}
          </svg>
        </div>
      </div>

      {/* ── The nine multiply-adds, written out ───────────────────────── */}
      <div
        style={{
          marginTop: "var(--sp-4)",
          padding: "0.6rem 0.75rem",
          border: "1px solid var(--line)",
          borderRadius: "var(--r-sm)",
          background: "var(--surface)",
          overflowX: "auto",
        }}
      >
        <div style={{ font: "500 9px var(--font-mono)", color: "var(--ink-4)", marginBottom: "0.35rem" }}>
          THIS OUTPUT CELL
        </div>
        <div style={{ font: "500 11px var(--font-mono)", color: "var(--ink-2)", whiteSpace: "nowrap" }}>
          {terms.map((t, i) => (
            <span key={i}>
              {i > 0 && <span style={{ color: "var(--ink-4)" }}> + </span>}
              <span style={{ color: "var(--ink-3)" }}>{t.v}</span>
              <span style={{ color: "var(--ink-4)" }}>×</span>
              <span style={{ color: t.w === 0 ? "var(--ink-4)" : "var(--primary)" }}>{t.w}</span>
            </span>
          ))}
          {norm !== 1 && <span style={{ color: "var(--ink-4)" }}> ÷ {norm}</span>}
          <span style={{ color: "var(--ink-4)" }}> = </span>
          <span style={{ color: "var(--ink)", fontWeight: 600 }}>{sum.toFixed(1)}</span>
        </div>
      </div>

      {/* ── Transport ─────────────────────────────────────────────────── */}
      <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", marginTop: "var(--sp-4)", flexWrap: "wrap" }}>
        <Ctrl onClick={() => step(-1)} disabled={pos === 0} label="Previous position">
          ‹ step
        </Ctrl>
        <Ctrl
          onClick={() => {
            if (pos >= OUT_N * OUT_N - 1) setPos(0);
            setPlaying((p) => !p);
          }}
          primary
          label={playing ? "Pause" : "Slide the kernel across the image"}
        >
          {playing ? "pause" : "▶ slide"}
        </Ctrl>
        <Ctrl onClick={() => step(1)} disabled={pos >= OUT_N * OUT_N - 1} label="Next position">
          step ›
        </Ctrl>
        <input
          type="range"
          min={0}
          max={OUT_N * OUT_N - 1}
          value={pos}
          onChange={(e) => {
            setPlaying(false);
            setPos(Number(e.target.value));
          }}
          aria-label="Kernel position"
          style={{ flex: "1 1 140px", minWidth: "120px", accentColor: "var(--primary)" }}
        />
        <span style={{ font: "500 10px var(--font-mono)", color: "var(--ink-4)", whiteSpace: "nowrap" }}>
          {pos + 1} / {OUT_N * OUT_N}
        </span>
      </div>
    </DiagramFrame>
  );
}

function Label({ children }: { children: string }) {
  return (
    <div
      style={{
        font: "500 9px var(--font-mono)",
        textTransform: "uppercase",
        letterSpacing: "var(--ls-label)",
        color: "var(--ink-4)",
        marginBottom: "0.4rem",
      }}
    >
      {children}
    </div>
  );
}

function Ctrl({
  children,
  onClick,
  disabled,
  primary,
  label,
}: {
  children: React.ReactNode;
  onClick: () => void;
  disabled?: boolean;
  primary?: boolean;
  label: string;
}) {
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      aria-label={label}
      style={{
        all: "unset",
        cursor: disabled ? "default" : "pointer",
        padding: "0.3rem 0.65rem",
        borderRadius: "var(--r-sm)",
        font: "600 11px var(--font-mono)",
        color: disabled ? "var(--ink-4)" : primary ? "var(--primary)" : "var(--ink-2)",
        background: primary && !disabled ? "var(--primary-tint)" : "transparent",
        border: `1px solid ${primary && !disabled ? "var(--primary-tint-2)" : "var(--line)"}`,
        opacity: disabled ? 0.5 : 1,
      }}
    >
      {children}
    </button>
  );
}
