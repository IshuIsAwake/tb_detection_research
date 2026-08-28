import React from "react";
import { DiagramFrame } from "./primitives";

const DEPTH = 12;

/**
 * The vanishing gradient, shown as the compounding it actually is.
 *
 * The prose says "repeated multiplication by small numbers drives them toward
 * zero" — which is a claim about a geometric series, so the reader gets the
 * series and gets to set the ratio. The bars are drawn on a log axis because on
 * a linear one every layer past the fourth is visually zero, which reads as
 * "nothing happens here" rather than "this is the failure".
 */
export function VanishingGradientDiagram() {
  const [factor, setFactor] = React.useState(0.6);
  const [skips, setSkips] = React.useState(false);

  // Gradient magnitude arriving at each layer, counting backward from the loss.
  //
  // Indexed left-to-right as layer 1 … layer DEPTH, i.e. input side on the left
  // and the loss on the right — so the decay reads right-to-left, the same
  // direction the backward pass actually travels. Bar i has passed through
  // (DEPTH-1-i) layers on its way back from the loss.
  //
  // Plain: the local factors simply compound.
  //
  // Residual: the identity path adds a term of 1 to each block's local
  // derivative, so the gradient always has at least one route back that is
  // multiplied by nothing. Drawn as a flat 1.0 — a deliberate simplification;
  // the real series also carries the residual branches' contributions, but the
  // teaching point is that the floor is 1 rather than factor^depth.
  const plain = Array.from({ length: DEPTH }, (_, i) => factor ** (DEPTH - 1 - i));
  const residual = Array.from({ length: DEPTH }, () => 1);
  const series = skips ? residual : plain;

  // What reaches layer 1, the layer furthest from the loss.
  const arriving = series[0];

  const W = 560;
  const H = 210;
  const PAD = { l: 52, r: 14, t: 16, b: 44 };
  const pw = W - PAD.l - PAD.r;
  const ph = H - PAD.t - PAD.b;

  const FLOOR = 1e-6;
  // log10 scale from 1 down to FLOOR. Clamped at BOTH ends: above 1 the series
  // is exploding rather than vanishing, and an unclamped point would be drawn
  // outside the plot area entirely.
  const ly = (v: number) => {
    const t = Math.log10(Math.min(Math.max(v, FLOOR), 1)) / Math.log10(FLOOR); // 0 at v=1, 1 at floor
    return PAD.t + t * ph;
  };
  const bw = pw / DEPTH;
  const cx = (i: number) => PAD.l + bw * (i + 0.5);

  // One nominal series → one colour (--viz-1), per the palette rules. The
  // "this layer has stopped learning" signal is carried by an annotated
  // threshold line, not by recolouring bars into a second slot.
  const DEAD = 1e-3;

  const verdict = skips
    ? "With a skip connection the gradient arrives intact. The identity path contributes a term of 1 to every layer's local derivative, so the product cannot decay to nothing no matter how deep the stack gets — this is the whole reason 152-layer networks train."
    : factor > 1
      ? "Exploding, the opposite failure. Each layer now amplifies rather than shrinks, so the early layers receive a gradient far larger than the loss produced and the weights diverge. The plot clips at 1 — the real values run off the top."
      : arriving >= 0.05
        ? "Healthy. The early layers still receive a usable gradient, so they keep learning. Networks this shallow trained fine long before ResNet."
        : arriving >= DEAD
          ? "Degrading. The first layers are getting a fraction of the signal the last ones get, so they learn far more slowly — the network is effectively shallower than it looks."
          : "Vanished. The layers nearest the input receive essentially nothing and stop updating. Adding depth now makes training error WORSE, which is the paradox He et al. set out to explain.";

  return (
    <DiagramFrame
      hint=""
      explain={{
        title: skips
          ? "With residual connections — the decay is gone"
          : `Gradient reaching layer 1: ${arriving < 1e-4 ? arriving.toExponential(1) : arriving.toFixed(5)}× the signal at the loss`,
        body: verdict,
      }}
    >
      <div style={{ display: "flex", gap: "var(--sp-5)", flexWrap: "wrap", alignItems: "flex-start" }}>
        <svg viewBox={`0 0 ${W} ${H}`} style={{ flex: "1 1 380px", minWidth: "340px", display: "block" }}>
          {/* decade gridlines */}
          {[0, -1, -2, -3, -4, -5, -6].map((d) => (
            <g key={d}>
              <line x1={PAD.l} y1={ly(10 ** d)} x2={W - PAD.r} y2={ly(10 ** d)} stroke="var(--viz-grid)" strokeWidth={1} />
              <text
                x={PAD.l - 7}
                y={ly(10 ** d) + 3}
                textAnchor="end"
                style={{ font: "500 8px var(--font-mono)", fill: "var(--ink-4)" }}
              >
                {d === 0 ? "1" : `1e${d}`}
              </text>
            </g>
          ))}

          {/* A connected line with dots, NOT bars: bars encode magnitude by
              length from a zero baseline, and a log axis has no zero. */}
          <path
            d={series.map((v, i) => `${i === 0 ? "M" : "L"}${cx(i).toFixed(1)} ${ly(v).toFixed(1)}`).join(" ")}
            fill="none"
            stroke="var(--viz-1)"
            strokeWidth={2}
            strokeLinejoin="round"
          />
          {series.map((v, i) => (
            <g key={i}>
              <circle
                cx={cx(i)}
                cy={ly(v)}
                r={3.5}
                fill="var(--viz-1)"
                stroke="var(--surface)"
                strokeWidth={1.5}
                opacity={v < DEAD ? 0.45 : 1}
              />
              <text x={cx(i)} y={H - 26} textAnchor="middle" style={{ font: "500 8px var(--font-mono)", fill: "var(--ink-4)" }}>
                {i + 1}
              </text>
            </g>
          ))}

          {/* "below here the layer has effectively stopped updating" */}
          <line
            x1={PAD.l}
            y1={ly(DEAD)}
            x2={W - PAD.r}
            y2={ly(DEAD)}
            stroke="var(--ink-4)"
            strokeWidth={1}
            strokeDasharray="4 3"
          />
          {/* Bottom-right: the curve enters at the top right and only ever
              descends leftward, so this quadrant is always clear of it. */}
          <text
            x={W - PAD.r - 2}
            y={ly(DEAD) + 11}
            textAnchor="end"
            style={{ font: "500 8px var(--font-mono)", fill: "var(--ink-4)" }}
          >
            below here: effectively not learning
          </text>

          <line x1={PAD.l} y1={PAD.t + ph} x2={W - PAD.r} y2={PAD.t + ph} stroke="var(--viz-axis)" strokeWidth={1} />
          <line x1={PAD.l} y1={PAD.t} x2={PAD.l} y2={PAD.t + ph} stroke="var(--viz-axis)" strokeWidth={1} />

          <text x={PAD.l} y={H - 8} style={{ font: "500 9px var(--font-mono)", fill: "var(--ink-4)" }}>
            ← input side
          </text>
          <text x={W - PAD.r} y={H - 8} textAnchor="end" style={{ font: "500 9px var(--font-mono)", fill: "var(--ink-4)" }}>
            loss side →
          </text>
          <text
            x={13}
            y={PAD.t + ph / 2}
            textAnchor="middle"
            transform={`rotate(-90 13 ${PAD.t + ph / 2})`}
            style={{ font: "500 9px var(--font-mono)", fill: "var(--ink-4)" }}
          >
            gradient magnitude (log)
          </text>
        </svg>

        <div style={{ flex: "1 1 190px", minWidth: "190px" }}>
          <label htmlFor="vg-factor" style={{ font: "600 11px var(--font-mono)", color: "var(--ink-3)", display: "block", marginBottom: "0.5rem" }}>
            PER-LAYER FACTOR: <span style={{ color: "var(--primary)" }}>{factor.toFixed(2)}</span>
          </label>
          <input
            id="vg-factor"
            type="range"
            min={0.2}
            max={1.2}
            step={0.05}
            value={factor}
            onChange={(e) => setFactor(Number(e.target.value))}
            disabled={skips}
            style={{ width: "100%", accentColor: "var(--primary)", opacity: skips ? 0.4 : 1 }}
          />
          <p style={{ font: "400 11px var(--font-sans)", color: "var(--ink-3)", lineHeight: 1.45, margin: "0.5rem 0 0" }}>
            How much the gradient is scaled by each layer it passes through on the backward pass. Below 1 it shrinks;
            above 1 it explodes. Nothing holds it at exactly 1 on its own.
          </p>

          <button
            onClick={() => setSkips((s) => !s)}
            style={{
              all: "unset",
              boxSizing: "border-box",
              cursor: "pointer",
              display: "block",
              width: "100%",
              marginTop: "0.9rem",
              padding: "0.45rem 0.7rem",
              textAlign: "center",
              borderRadius: "var(--r-sm)",
              font: "600 11px var(--font-mono)",
              color: skips ? "var(--primary)" : "var(--ink-2)",
              background: skips ? "var(--primary-tint)" : "transparent",
              border: `1px solid ${skips ? "var(--primary-tint-2)" : "var(--line)"}`,
              transition: "background var(--dur-fast) var(--ease), color var(--dur-fast) var(--ease)",
            }}
            aria-pressed={skips}
          >
            {skips ? "✓ skip connections on" : "add skip connections"}
          </button>
          <p style={{ font: "400 11px var(--font-sans)", color: "var(--ink-3)", lineHeight: 1.45, margin: "0.5rem 0 0" }}>
            The fix from the next figure, previewed: an identity path around each block adds 1 to its local derivative,
            so the backward product stops decaying.
          </p>
        </div>
      </div>
    </DiagramFrame>
  );
}
