# site/ — handoff

Out of scope for the model work. Deferred past the 2026-08-05 deadline (user call,
2026-07-28). This file exists so the site notes cost zero context until someone opens it.
Durable *rules* (viz palette, HashRouter anchors, DOM-discovered outline, hover handlers)
live in `CLAUDE.md` § "The site" — not here.

## Status

Redesign shipped as `71642c8` and is LIVE. `main` auto-deploys on push, so any edit is an
edit to a public page — commit only after the user has looked.

The editorial pass is ~85% applied and **uncommitted**. The user's own content changes are
in `site/Unsaved Document 1` (their file, don't touch it).

## Locked decisions — do not re-ask

The user chose all four explicitly:

1. Multi-page routes, not one long scroll. Sidebar replaces the top bar.
2. New shell everywhere; rewrite prose in the literature review ONLY. Results/Data keep
   their components and numbers — that's the experiment record, not prose.
3. Citations per-section, deduped, superscripts restart at 1 per page.
4. Interactive-but-lightweight diagrams (hover teaches a mechanism), not static figures
   and not animated walkthroughs.

## Remaining editorial items

- **The Research Log stops at exp8.** No exp9 (cross-domain), exp10 (batch), cp_exp
  (copy-paste, closed negative), RetinaNet/Faster R-CNN, the AP-convention correction, or
  the SSL arm. This is the biggest gap.
- Site still states exp8's "TTA is a wash" flat; exp9 narrowed it to "a tie in-domain, a
  gain cross-domain".
- Site contradicts itself on VinDr: `content.ts:317` says "no clear benefit at single
  seed", which `content.ts:136` (exp6) retracts and calls the champion.
- `OverviewPage` Headline puts `0.745 Active mAP50` beside `68.7% radiologist accuracy` as
  adjacent stat cards — a comparison the site elsewhere says is invalid.
- Factual overclaims: culture "sensitivity near 100%" (`ActiveTBDetectionPage:177`; real
  pulmonary-TB culture sens is ~80–85%); "Chest X-rays are the perfect frontline filter" /
  "Highly accurate AI and CAD" (`HowDetectedPage:229/231`).
- Kill the "it is X, not Y" antithesis tic (33 instances site-wide).

## Verifying — a green build proves nothing

The 2026-07-17 pass shipped a clean `tsc` + `vite build` with **every SVG hover handler
dead** and the citation links unclickable. Only driving a real browser caught it.

- User views it with `cd site && npm run dev` → `http://localhost:5173/tb_detection_research/`
  (the path matters; `base` is set for Pages). Prefer `dev` over `vite preview`.
- Claude needs headless: Chromium at `~/.cache/ms-playwright` (646 MB, not a project dep).
  `npm i -D playwright` in a scratchpad, then `npx playwright install chromium` (NOT
  `--with-deps` — needs sudo, fails).
- Check per page: `scrollWidth - clientWidth === 0`, console clean, and **assert hover by
  reading the explain-panel text** — a screenshot won't reveal a dead handler. Playwright
  hovers the bbox CENTRE, which for an arch-shaped path (the ResNet skip) is empty space;
  hover a real point on the stroke.
- **The dark-mode trap** (cost a fake "verified" once): the site IGNORES
  `prefers-color-scheme` — `lib/useTheme.ts` reads `localStorage["tb-theme"]` (default
  `light`). So `newContext({ colorScheme: "dark" })` silently tests light twice. Seed it:
  `await ctx.addInitScript((t) => localStorage.setItem("tb-theme", t), "dark")` and then
  ASSERT `document.documentElement.dataset.theme === "dark"`. Any "N pages × 2 themes
  verified" claim made via `colorScheme` is void.
- Dev console is never clean: react-router v6 logs two Future Flag Warnings per page in
  dev. Pre-existing, dev-only, absent from the production bundle.
