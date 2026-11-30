# UX/UI Design Standards & Component Contracts (`webapp/`)

These standards govern all frontend work in `webapp/templates/` and `webapp/static/` so the UI remains trustworthy, crisp, and minimal in code size.

## 1. Design Tokens & Visual System

Warm editorial legal SaaS aesthetic (implemented in `webapp/static/lc.css` and `webapp/templates/*.html`):

- **Color Palette:**
  - Canvas `#f6f4ef` (`--bg`) · Card/Panel `#ffffff` (`--surface`) · Subtle Tint `#faf9f6` (`--surface-sub`) · Warm Surface `#f0ede6` (`--surface-warm`)
  - Primary Border `#e6e2da` (`--border`) · Hairline `#efece5` (`--border-sub`)
  - Legal Navy Accent `#183d66` (`LC.ACCENT`, `--accent`) · Accent Soft `#eaf1f7` (`--accent-soft`) · Citation Highlight `#fef3c7` (`--gold-bg`)
  - Text: Primary `#16181d` (`--ink`) · Secondary `#3b4048` (`--ink-2`) · Muted `#6e757e` (`--ink-3`) · Meta `#99a0a8` (`--ink-4`)
  - Semantic Status: OK `#2e7d47` (`--ok`) · Warn `#6b5214` (`--warn-ink`) · Danger `#a63a35` (`--danger`)
- **Typography:**
  - `Noto Serif CJK KR` / `Noto Serif KR` (`--font-serif`) for page titles, statute/case headings, and the full-text reader (`#readerText`).
  - `Pretendard Variable` / `Pretendard` / `Noto Sans CJK KR` / `Noto Sans KR` (`--font-sans`) for UI controls, metadata, and chat prose (`display=optional` on remote webfonts for zero FOIT).
  - `ui-monospace, SFMono-Regular, Menlo, monospace` (`--font-mono`) for relevance scores, counts, execution traces, and shortcuts (`⌘K`).
- **Iconography:** Minimalist linear SVG icons (`stroke-width: 1.8`) via `LC.icon`. Never use emojis in UI chrome.

## 2. Minimal-Code UI Engineering Rules

1. **Shared Shell & Page Modules:** Register every page via `LC.definePage({ id, side, main, rail, acts, afterRender, init })` in `webapp/static/lc-shell.js`. Keep shared helpers/tokens in `lc-shell.js` and `lc-data.js`; keep page state local to `lc-chat.js`, `lc-cases.js`, and `lc-docs.js`.
2. **Single Shared Stylesheet (`lc.css`):** Define design tokens, layout grids, and reusable component classes (`.lc-topbar`, `.lc-brief`, `.lc-src-card`, `.lc-composer`, `.lc-modal`, etc.) in `webapp/static/lc.css` instead of duplicating `<style>` blocks or long inline style attributes.
3. **In-Place DOM Updates During Streaming:** Never call full `LC.render()` (`app.innerHTML = ...`) for streaming token/stage events (`draft`, `thought`). Patch the target DOM node in place (`growDraft`, `updateStage`) so Korean IME composition, cursor focus, scroll position, and text selection are preserved.
4. **Zero Dead UI Policy:** Every visible interactive control or status badge must be genuinely wired end-to-end or removed.

## 3. Legal-Trust UX & Component Contracts

- **Unified 56px Top Bar & 3-Column Workspace:** Single `.lc-topbar` hosting brand crest, segmented `.lc-nav` tabs, `⌘K` search pill, font-scale switcher, and rail toggle; `.lc-grid` houses left sidebar (`252px`), main canvas (`minmax(0, 1fr)`), and right evidence rail (`360px`, closed by default on viewports `<= 860px`).
- **Evidence & Citation Traceability:**
  - Right rail displays an informative readiness state (`.lc-rail-empty`) before any query, and shows **only** numbered sources (`[1]`, `[2]`) cited in the latest answer once answered, grouped by kind (`전체`, `판례`, `법령`, `해석례`, `내 문서`).
  - Inline `[N]` citations in the latest answer link directly to their evidence card (first click) and full-text / own-document reader (`LC.reader` / `LC.openSource`, second click).
- **Editorial Brief Presentation:** Render assistant answers inside `.lc-brief` cards with verification status badge (`.lc-badge-ok`), copy button (`.lc-copy-btn`), accented summary lead (`.lc-lead`), structured section headings & lists, interactive follow-up buttons, and styled `※ 확인 필요` / `※ 기간·날짜·금액` notices.
- **Streaming, Latency & Recovery UX:**
  - Unverified streamed text must show the `작성 중 · 검증 전` badge, strip raw `(S1)`/`[S1]` markers cleanly, cap display at `1,500` chars (`DRAFT_SHOW`), clear on `draft_reset`, and disappear once `final_response` arrives.
  - Display real backend stages (`STAGE_TEXT`) and auto-scroll `#thread` only when the user is already near the bottom.
  - Any transport upgrade (e.g., POST streaming) must support user cancellation and clean timeout/error recovery during 17–35s local turns.
- **Accessibility & Responsiveness:**
  - Preserve `focus-visible` outlines, `role="dialog"` + `Escape` dismissal on `LC.reader`, `Enter` submit / `Shift+Enter` newline in `#userInput`, and global `⌘K` jump to `cases.html`.
  - When refactoring shell scaling, replace non-standard CSS `zoom` with CSS variable font scaling (`rem` / scale variables) and allow graceful narrow-viewport layout (collapsible rail/sidebar) instead of hard `min-width: 1212px` horizontal overflow.
