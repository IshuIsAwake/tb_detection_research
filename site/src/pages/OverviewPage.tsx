import { useNavigate } from "react-router-dom";
import { Button } from "@/design-system";
import { Icon } from "@/components/Icon";

function Para({
  children,
  lead = false,
  style = {},
}: {
  children: React.ReactNode;
  lead?: boolean;
  style?: React.CSSProperties;
}) {
  return (
    <p
      style={{
        fontFamily: "var(--font-sans)",
        fontSize: lead ? "var(--text-lead)" : "var(--text-body)",
        color: "var(--ink-2)",
        lineHeight: "var(--lh-body)",
        margin: "0 0 var(--sp-4)",
        maxWidth: "68ch",
        ...style,
      }}
    >
      {children}
    </p>
  );
}

function H2({ children }: { children: React.ReactNode }) {
  return (
    <h2
      style={{
        fontFamily: "var(--font-serif)",
        fontSize: "var(--text-h2)",
        fontWeight: "var(--w-semibold)",
        margin: "0 0 var(--sp-4)",
      }}
    >
      {children}
    </h2>
  );
}

/**
 * One of the three parts of the research. The number is the load-bearing bit —
 * these are meant to be read in order, and only the first one is underway.
 */
function Aspect({
  n,
  title,
  current,
  children,
}: {
  n: number;
  title: string;
  current?: boolean;
  children: React.ReactNode;
}) {
  return (
    <li
      style={{
        display: "flex",
        gap: "var(--sp-4)",
        padding: "var(--sp-5)",
        border: `1px solid ${current ? "var(--primary-tint-2)" : "var(--line)"}`,
        background: current ? "var(--primary-tint)" : "var(--surface)",
        borderRadius: "var(--r)",
      }}
    >
      <span
        style={{
          flexShrink: 0,
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          width: "30px",
          height: "30px",
          borderRadius: "var(--r-pill)",
          background: current ? "var(--primary)" : "var(--paper-2)",
          color: current ? "var(--on-primary)" : "var(--ink-3)",
          border: current ? "none" : "1px solid var(--line-2)",
          fontFamily: "var(--font-mono)",
          fontSize: "0.85rem",
          fontWeight: "var(--w-semibold)",
        }}
      >
        {n}
      </span>
      {/* minmax(0) equivalent: without minWidth:0 a long token here widens the row. */}
      <div style={{ minWidth: 0 }}>
        <h3
          style={{
            fontFamily: "var(--font-serif)",
            fontSize: "var(--text-h3)",
            fontWeight: "var(--w-semibold)",
            color: "var(--ink)",
            margin: "0.15rem 0 var(--sp-3)",
          }}
        >
          {title}
          {current && (
            <span
              style={{
                marginLeft: "0.6rem",
                fontFamily: "var(--font-mono)",
                fontSize: "0.62rem",
                textTransform: "uppercase",
                letterSpacing: "var(--ls-label)",
                color: "var(--primary)",
                border: "1px solid var(--primary-tint-2)",
                borderRadius: "var(--r-pill)",
                padding: "0.12rem 0.45rem",
                verticalAlign: "middle",
                whiteSpace: "nowrap",
              }}
            >
              we are here
            </span>
          )}
        </h3>
        {children}
      </div>
    </li>
  );
}

export function OverviewPage() {
  const navigate = useNavigate();

  return (
    <main style={{ maxWidth: "var(--content-max)", margin: "0 auto", padding: "0 var(--gutter) var(--sp-9)" }}>
      <header style={{ padding: "var(--sp-9) 0 var(--sp-5)" }}>
        <h1
          style={{
            fontFamily: "var(--font-serif)",
            fontSize: "clamp(2.4rem, 5vw, 3.4rem)",
            fontWeight: "var(--w-semibold)",
            letterSpacing: "var(--ls-tight)",
            lineHeight: 1.08,
            margin: "0 0 var(--sp-5)",
            maxWidth: "18ch",
          }}
        >
          Detecting tuberculosis in chest X-rays
        </h1>
        <Para lead>
          Tuberculosis (TB) is a lung disease that spreads through the air. Despite being entirely curable, it killed
          1.23 million people in 2024 — the highest of any single infectious disease. Chest X-rays are a fast and
          affordable way to screen large populations, but they require a radiologist to read them. Because the
          countries with the most TB cases have the fewest radiologists, developing an AI to read these scans could be
          fast, cheap and scalable.
        </Para>

        <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap", marginTop: "var(--sp-6)" }}>
          <Button variant="primary" onClick={() => navigate("/about-tb")} iconRight={<Icon name="arrow-right" size="1em" />}>
            Start reading
          </Button>
          <Button variant="secondary" onClick={() => navigate("/results")}>
            Jump to results
          </Button>
        </div>
      </header>

      <section style={{ marginTop: "var(--sp-8)" }}>
        <H2>Research objectives</H2>
        <Para>
          Three parts, meant to be done in that order. The first one is the only one underway.
        </Para>

        <ol style={{ listStyle: "none", margin: "var(--sp-5) 0 0", padding: 0, display: "grid", gap: "var(--sp-3)", maxWidth: "68ch" }}>
          <Aspect n={1} title="Benchmark existing architectures" current>
            <Para style={{ marginBottom: 0 }}>
              Evaluate all published approaches equally on the same data. We are testing YOLO first because it is cheap
              and quick to train, allowing us to test settings fast before moving on to slower models.
            </Para>
          </Aspect>

          <Aspect n={2} title="Build and ship">
            <Para style={{ marginBottom: 0 }}>
              Take the best-performing model from the benchmark, train it fully, and deploy it.
            </Para>
          </Aspect>

          <Aspect n={3} title="Possibly, our own architecture">
            <Para style={{ marginBottom: 0 }}>
              Worth attempting only if it beats the deployed model in accuracy, speed, or size. This part may not
              happen, and the first two are worth doing either way.
            </Para>
          </Aspect>
        </ol>
      </section>

      <section style={{ marginTop: "var(--sp-8)" }}>
        <H2>What this site is</H2>
        <Para>
          The research write-up carried in more detail than a paper. It also helps me keep track of my progress and log
          any results. There are two parts, both in the sidebar.
        </Para>
        <Para>
          <strong style={{ color: "var(--ink)" }}>Content</strong> — the content from which my paper will be written.
        </Para>
        <Para>
          <strong style={{ color: "var(--ink)" }}>Research log</strong> — the working record of all the experiments
          performed.
        </Para>

        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: "0.7rem",
            marginTop: "var(--sp-5)",
            padding: "var(--sp-4) var(--sp-5)",
            border: "1px solid var(--line)",
            background: "var(--paper-2)",
            borderRadius: "var(--r)",
            maxWidth: "68ch",
          }}
        >
          <Icon name="panel-left-open" size="1.05rem" style={{ color: "var(--primary)", flexShrink: 0 }} />
          <span style={{ fontFamily: "var(--font-sans)", fontSize: "var(--text-sm)", color: "var(--ink-2)" }}>
            Use the sidebar to navigate. It lists every page, and the outline under the page you are on is generated
            from that page's own headings.
          </span>
        </div>
      </section>
    </main>
  );
}
