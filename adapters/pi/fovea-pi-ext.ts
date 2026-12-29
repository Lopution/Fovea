/**
 * Native Pi (1.10+) Extension: oh-my-pi (`omp`) Grade Transparent Fovea Spotlight Shaper
 *
 * Full parity with `can1357/oh-my-pi` safety invariants + Fovea-3B-v0.2 calibrated backend:
 *   1. `before_agent_start`: injects concise `SHAPE_RULE` into system prompt once (cache-stable),
 *      eliminating agent panic/workarounds and teaching exact `read(path, offset, limit)` expansion.
 *   2. `session_compact` / `session_start` / `context`: resets seen/folded/hidden state automatically
 *      when compaction or context truncation shrinks the message window (zero post-compaction black holes).
 *   3. `tool_result` on `edit` / `write`: never shapes, clears `lastCollapsed`, and invalidates stale
 *      `seenFiles` / `foldedSpans` for the modified file.
 *   4. Full `ShapeState` re-ask & fold-recovery exemption (<=12K verbatim, 0 ms GPU):
 *      - Spill page-back (`isPageBack`)
 *      - Folded span overlap (`foldedSpans[absPath]` recovery with `settleFoldRecovery`)
 *      - Hidden lines overlap (`>=20%`, min 3 lines of `hiddenLines`)
 *      - Immediate retry overlap (`>=50%`, min 3 lines of `lastCollapsed`)
 *      - Unified diffs (`isDiff`) <= 12K chars
 *   5. Category-aware routing to `/v1/shape`:
 *      - Whole source files (>200L & >5.5K, incl. `.dart`) -> structural `outline` (`<=9K` exempt from window cut)
 *      - Whole Markdown docs (>100L & >6K, excl. `AGENTS/CLAUDE/GEMINI/SKILL/CONTRIBUTING.md`) -> heading-preserving `docs` fold
 *      - Test/lint runs (`flutter test`, `dart analyze`, `bench_verify.sh`, `pytest`, `cargo test`, `go test`, etc.) ->
 *        `\r` collapse + deterministic CPU `test_run` shaper (0 ms GPU)
 *      - Search (`grep`/`find`/`rg`) >2.6K/45L -> 2.2K; agent programs (`python3`/heredoc) 2x threshold (>7.8K/80L)
 *      - Narrow reads & shell slices (`sed -n`/`nl|sed`/`head`/`tail`/`awk NR`) -> verbatim untouched
 *   6. 100% fail-open: daemon down, timeout, multimodal/binary, or insufficient savings -> untouched.
 */

import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import zlib from "node:zlib";

const SPOTLIGHT_URL =
  (process.env.FOVEA_URL || process.env.SPOTLIGHT_LOCAL_URL || "http://127.0.0.1:8787").replace(/\/+$/, "") + "/v1/shape";
const HTTP_TIMEOUT_MS = 15_000;

const MAX_FILE_BYTES = 8 * 1024 * 1024;
const MAX_READ_GPU_CHARS = 256_000;
const MAX_CMD_GPU_CHARS = 64_000;
const MAX_SEEN_FILES = 64;
const MAX_SEEN_PAIRS = 12_000;
const MAX_HIDDEN_LINES = 4_000;
const MAX_CONV_NAMES = 400;
const MIN_PAIR_DEDUP_RUN = 4;

const EXEMPT_MAX_CHARS = 12_000;
const WITNESS_CHARS = 12;
const AGAIN_CHARS = 24;
const REASK_MIN_LINES = 3;

const SOURCE_WHOLE_MIN_LINES = 200;
const SOURCE_WHOLE_MIN_CHARS = 4_500;
const DOC_WHOLE_MIN_LINES = 80;
const DOC_WHOLE_MIN_CHARS = 6_000;
const OTHER_WHOLE_MIN_LINES = 250;
const OTHER_WHOLE_MIN_CHARS = 8_000;
const WHOLE_ABS_CAP_CHARS = 14_000;

const NARROW_MAX_LINES = 220;
const NARROW_MAX_CHARS = 9_500;
const EXPAND_MAX_LINES = 350;
const EXPAND_MAX_CHARS = 14_000;
const WIDE_MIN_CHARS = 9_500;

const CMD_SEARCH_MIN_CHARS = 2_600;
const CMD_SEARCH_MIN_LINES = 40;
const CMD_PROGRAM_MIN_CHARS = 7_800;
const CMD_PROGRAM_MIN_LINES = 40;
const CMD_OTHER_MIN_CHARS = 3_900;
const CMD_OTHER_MIN_LINES = 40;
const SHELL_SLICE_MAX_LINES = 300;
const SHELL_SLICE_MAX_CHARS = 14_000;

const READ_MIN_SAVED_CHARS = 1_000;
const READ_MIN_SAVED_RATIO = 0.20;
const CMD_MIN_SAVED_CHARS = 400;
const CMD_MIN_SAVED_RATIO = 0.20;

const MAX_THINKING_CHARS = 12_000;
const FOCUSED_THINKING_CHARS = 360;

const SHAPE_RULE_MARKER = "## Tool Output Shaping";
const SHAPE_RULE = `${SHAPE_RULE_MARKER} (Active)
Long tool outputs are automatically shaped to save context:
- Whole source \`read\` (>200 lines & >4.5k chars) -> structural outline keeping class/function signatures plus relevant bodies; folded spans show \`… [lines A-B]\`.
- Long Markdown docs (>80 lines & >6k chars) -> all \`#\` headings kept; less-relevant sections fold to \`… [lines A-B]\`.
- Test/lint runs -> failures, assertions, diffs, and summaries stay intact; passing noise folds to \`… [N lines: A-B]\`.
- \`… [A-B]\` = omitted lines; \`↺ [A-B]\` = lines already shown earlier in this conversation.
- To inspect any folded or omitted span verbatim (up to 12k chars), call \`read\` with \`offset: A, limit: B - A + 1\` (or for \`[cut: /path/to/spill.log]\`, \`read\` that spill file with \`offset\`/\`limit\`). Targeted ranged reads and re-reads of folded spans are ALWAYS returned 100% verbatim.
- Prefer narrow targeted reads (\`grep\` -> ranged \`read\`) and batch parallel reads; do NOT work around shaping with ad-hoc python scripts.`;

const SOURCE_EXT_RE =
  /\.(?:dart|pyi?|js|jsx|ts|tsx|mts|cts|mjs|cjs|rs|go|java|kts?|c|cc|cpp|h|hpp|cu|cuh|m|mm|cs|rb|php|scala|swift|lua|luau|vue|svelte|qml|css|sh|bash|zsh|fish|cmake|zig)$/i;
const DOC_EXT_RE = /\.(?:md|mdx|rst)$/i;
const BARE_DELIM_RE = /^[{}()[\];,.*|:=+\-`"'\\/#\s]*$/;
const SEARCH_CMD_RE = /(?:^|[;&|]\s*)(?:rg|grep|egrep|fgrep|fd|find|git\s+grep|git\s+ls-files)\b/;
const SPOTLIGHT_CMD_RE = /(?:^|[|;&]\s*)(?:[^\s|;&]*\/)?spotlight(?:\s|$)/;
const SPILL_PATH_RE = /(?:\.local\/share\/(?:fovea|local-spotlight)\/spills\/spotlight-[a-zA-Z0-9_-]+\.log|\.system_generated\/steps\/\d+\/output\.txt)/;
const TEST_CMD_RE =
  /(?:^|[;&|\n]\s*)(?:[A-Za-z_]\w*=\S+\s+|systemd-run\s+(?:--\S+(?:=\S+)?|-p\s+\S+|\s)+|(?:bash|sh)\s+(?:-[A-Za-z]+\s+)?|npx\s+|bunx\s+|uv\s+run\s+|poetry\s+run\s+|python3?\s+-m\s+)*(?:(?:\S*\/)?(?:flutter\s+(?:test|analyze)|dart\s+(?:test|analyze)|(?:bench_verify|verify|run_tests)\.sh|pytest|py\.test|vitest|jest|mocha|tox|nox|eslint|ruff|mypy|tsc|biome|playwright\s+test|cargo\s+(?:test|clippy|check)|go\s+test|golangci-lint|(?:npm|pnpm|yarn|bun)\s+(?:run\s+)?(?:test|lint|typecheck)|make\s+(?:test|lint|check)|gradle\w*\s+.*test))\b/i;
const PROGRAM_CMD_RE = /<<-?\s*['"]?\w+|(?:^|[;&|\n]\s*)(?:python3?|node|perl|Rscript|ruby|julia)\b/;
const SHELL_PRELUDE_RE =
  /^(?:(?:[A-Za-z_][A-Za-z0-9_]*=\S+\s+)*(?:cd\s+[^&;|\n]+?\s*(?:&&|;)\s*))*/i;
const SHELL_SLICE_SINGLE_RE =
  /^(?:sed\s+(?:-[a-zA-Z]*n[a-zA-Z]*\s+|--quiet\s+|--silent\s+)|head\s+(?:-n\s*\+?\d+|-\d+)\s+|tail\s+(?:-n\s*\+?\d+|-\d+)\s+|awk\s+(?:-[a-zA-Z]+\s+\S+\s+)*['"][^'"]*\bNR\b)/;
const SHELL_SLICE_PIPE_RE =
  /^(?:nl(?:\s+-[a-zA-Z0-9]+)*|cat(?:\s+-[a-zA-Z]*n[a-zA-Z]*)?|sed\s+(?:-[a-zA-Z]*n[a-zA-Z]*|--quiet|--silent))\s+[^|;&]+\|\s*(?:sed\s+(?:-[a-zA-Z]*n[a-zA-Z]*|--quiet|--silent)|head\s+(?:-n\s*\+?\d+|-\d+)|tail\s+(?:-n\s*\+?\d+|-\d+)|nl(?:\s+-[a-zA-Z0-9]+)*|awk\s+(?:-[a-zA-Z]+\s+\S+\s+)*['"][^'"]*\bNR\b)/;
const SHELL_WHOLE_FILE_RE =
  /^(?:cat(?:\s+-[a-zA-Z]+)*|nl(?:\s+-[a-zA-Z0-9]+)*|bat(?:\s+-[a-zA-Z0-9=-]+)*)\s+[^|;&>]+$/;
const SHELL_TRIVIAL_SEG_RE = /^(?:cd\s+[^|;&>]+|echo(?:\s+[^|;&>]+)?|printf\s+[^|;&>]+)$/;
const CR_IMPORTANT_FRAME_RE =
  /\[E\]|\b(?:FAIL(?:ED|URE)?|ERROR|Exception|AssertionError|panicked|Some tests failed)\b/;

const GENERIC_PATH_TOKENS = new Set([
  "test", "tests", "page", "dart", "core", "spec", "app", "lib", "src", "file",
  "impl", "util", "utils", "main", "index", "mod", "init", "helper", "helpers",
  "feature", "features", "widget", "widgets", "common", "shared", "types", "model",
]);
const STOP_IDENTS = new Set([
  "const", "final", "class", "async", "await", "return", "import", "export", "static",
  "override", "void", "bool", "true", "false", "null", "this", "super", "switch", "while",
  "catch", "throw", "finally", "function", "interface", "typedef", "struct", "trait",
  "public", "private", "protected", "abstract", "extends", "implements", "package", "module",
  "default", "continue", "break", "yield", "typeof", "instanceof", "undefined", "none", "self",
  "find", "check", "read", "inspect", "show", "lines", "line", "file", "files", "code", "output",
]);

const HOME = os.homedir();
const EXEMPT_PREFIXES = [
  path.resolve(HOME, ".gemini"),
  path.resolve(HOME, ".claude"),
  path.resolve(HOME, ".codex"),
  path.resolve(HOME, ".config/agent-rules"),
  path.resolve(HOME, ".local/share/local-spotlight/spills"),
];
const EXEMPT_BASENAMES = new Set([
  "AGENTS.md", "CLAUDE.md", "GEMINI.md", "SKILL.md", "CONTRIBUTING.md",
  "hooks.json", "config.json", "mcp_config.json",
]);
const BINARY_MEDIA_EXTS = new Set([
  ".png", ".jpg", ".jpeg", ".webp", ".gif", ".heic", ".heif", ".ico", ".bmp",
  ".pdf", ".doc", ".docx", ".ppt", ".pptx", ".odt", ".odp",
  ".xls", ".xlsx", ".ods",
  ".mp3", ".wav", ".m4a", ".aac", ".ogg", ".opus", ".flac",
  ".mp4", ".webm", ".mkv", ".mov",
  ".zip", ".tar", ".gz", ".zst", ".7z", ".apk", ".jar", ".ttf", ".otf", ".woff2",
  ".so", ".dll", ".exe", ".bin", ".o", ".a", ".safetensors", ".sqlite", ".db",
]);

function cleanText(s: string, limit: number): string {
  return s
    .replace(/<\/?(?:USER_REQUEST|ADDITIONAL_METADATA|SYSTEM_MESSAGE)>/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, limit);
}

function isUnderExempt(resolved: string): boolean {
  if (EXEMPT_BASENAMES.has(path.basename(resolved))) return true;
  for (const root of EXEMPT_PREFIXES) {
    if (resolved === root || resolved.startsWith(root + path.sep)) return true;
  }
  return false;
}

function normLine(line: string, stripGrep = false): string {
  let s = line.trim();
  if (stripGrep) s = s.replace(/^(?:[\w./-]+:)?\s*\d+:\s*|^[\w./-]*[./][\w./-]+-\d+-\s*/, "");
  s = s.replace(/^(?:[\w./-]+:)?\s*\d+[\t:|]\s?|^[\w./-]*[./][\w./-]+-\d+-\s?/, "");
  return s.replace(/\s+/g, " ").trim();
}

function isSubstantive(normS: string): boolean {
  return normS.length >= 20 && !BARE_DELIM_RE.test(normS);
}

function pairHash(normA: string, normB: string): string {
  return crypto
    .createHash("blake2b512")
    .update(`${normA}\n${normB}`, "utf8")
    .digest("hex")
    .slice(0, 16);
}

function isDiffText(lines: string[]): boolean {
  let hasHunk = false;
  let hasHeader = false;
  for (const l of lines) {
    if (!hasHunk && /^@@ -\d/.test(l)) hasHunk = true;
    if (!hasHeader && /^(?:diff --git |\+\+\+ |--- a\/)/.test(l)) hasHeader = true;
    if (hasHunk && hasHeader) return true;
  }
  return false;
}

function collapseCarriageReturns(text: string): { text: string; collapsedChars: number } {
  if (!text.includes("\r")) return { text, collapsedChars: 0 };
  const rawLines = text.split("\n");
  const out: string[] = [];
  for (const ln of rawLines) {
    if (!ln.includes("\r")) {
      out.push(ln);
      continue;
    }
    const frames = ln
      .split("\r")
      .map((s) => s.replace(/\s+$/, ""))
      .filter((s) => s.length > 0);
    if (!frames.length) {
      out.push("");
      continue;
    }
    const finalFrame = frames[frames.length - 1];
    for (let i = 0; i < frames.length - 1; i++) {
      if (CR_IMPORTANT_FRAME_RE.test(frames[i]) && frames[i] !== finalFrame) {
        out.push(frames[i]);
      }
    }
    out.push(finalFrame);
  }
  const collapsed = out.join("\n");
  return { text: collapsed, collapsedChars: Math.max(0, text.length - collapsed.length) };
}

function clipForGpu(text: string, maxChars: number): [string, boolean] {
  if (text.length <= maxChars) return [text, false];
  const half = Math.floor(maxChars / 2) - 100;
  const omitted = text.length - 2 * half;
  return [
    `${text.slice(0, half)}\n… [middle ${omitted.toLocaleString("en-US")} chars omitted before Spotlight ranking]\n${text.slice(-half)}`,
    true,
  ];
}

interface ShapeResponse {
  shaped_text?: string;
  in_chars?: number;
  out_chars?: number;
  saved_ratio?: number;
  kept_lines?: number;
  total_lines?: number;
  kept_line_numbers?: number[];
  folded_spans?: [number, number][];
  folded_by_path?: Record<string, [number, number][]>;
  hidden_norms?: string[];
  collapsed_norms?: string[];
  steps?: string[];
  spill_path?: string | null;
  latency_ms?: number;
  mode?: string;
}

async function callShape(body: Record<string, unknown>): Promise<ShapeResponse | null> {
  const raw = Buffer.from(JSON.stringify(body), "utf8");
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  let payload: Buffer = raw;
  if (raw.length >= 16_384) {
    payload = zlib.gzipSync(raw, { level: 1 });
    headers["Content-Encoding"] = "gzip";
  }
  try {
    const resp = await fetch(SPOTLIGHT_URL, {
      method: "POST",
      headers,
      body: payload,
      signal: AbortSignal.timeout(HTTP_TIMEOUT_MS),
    });
    if (!resp.ok) return null;
    return (await resp.json()) as ShapeResponse;
  } catch {
    return null;
  }
}

function stripQuoted(s: string): string {
  let out = "";
  let q: string | null = null;
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (q) {
      if (ch === q && (q === "'" || (i > 0 && s[i - 1] !== "\\"))) q = null;
      out += " ";
    } else if (ch === "'" || ch === '"') {
      q = ch;
      out += " ";
    } else {
      out += ch;
    }
  }
  return out;
}

function splitShellSegments(cmd: string): string[] | null {
  if (!cmd || cmd.includes("<<")) return null;
  const segs: string[] = [];
  let buf = "";
  let q: string | null = null;
  for (let i = 0; i < cmd.length; i++) {
    const ch = cmd[i];
    if (q) {
      buf += ch;
      if (ch === q && (q === "'" || (i > 0 && cmd[i - 1] !== "\\"))) q = null;
    } else if (ch === "'" || ch === '"') {
      q = ch;
      buf += ch;
    } else if (ch === ";" || ch === "\n" || (ch === "&" && i + 1 < cmd.length && cmd[i + 1] === "&")) {
      segs.push(buf.trim());
      buf = "";
      if (ch === "&") i++;
    } else {
      buf += ch;
    }
  }
  if (q !== null) return null;
  if (buf.trim()) segs.push(buf.trim());
  return segs;
}

function stripHarmlessRedirects(s: string): string {
  return s.replace(/\s+(?:2>&1|1>&2|<\/dev\/null)\b/g, "").trim();
}

function isNarrowShellSlice(cmd: string): boolean {
  if (!cmd || SEARCH_CMD_RE.test(cmd)) return false;
  const segs = splitShellSegments(cmd);
  if (!segs) return false;
  let sliceCount = 0;
  for (const rawSeg of segs) {
    const seg = stripHarmlessRedirects(rawSeg);
    if (!seg || SHELL_TRIVIAL_SEG_RE.test(seg)) continue;
    const unq = stripQuoted(seg);
    if (unq.includes(">") || /\bsed\s+(?:[^|]*\s)?-[a-zA-Z]*i\b/.test(unq)) return false;
    const pipeCnt = (unq.match(/\|/g) || []).length;
    if (pipeCnt > 1) return false;
    if (pipeCnt === 1) {
      if (!SHELL_SLICE_PIPE_RE.test(seg)) return false;
      sliceCount++;
    } else {
      if (!SHELL_SLICE_SINGLE_RE.test(seg)) return false;
      sliceCount++;
    }
  }
  return sliceCount > 0;
}

function extractWholeShellFileTarget(cmd: string, cwd: string): string | null {
  if (!cmd || SEARCH_CMD_RE.test(cmd)) return null;
  const segs = splitShellSegments(cmd);
  if (!segs) return null;
  let dir = cwd;
  const targets: string[] = [];
  for (const rawSeg of segs) {
    const seg = stripHarmlessRedirects(rawSeg);
    if (!seg) continue;
    const cdM = /^cd\s+([^\s|;&>]+)$/.exec(seg);
    if (cdM) {
      dir = path.resolve(dir, cdM[1].replace(/^['"]|['"]$/g, ""));
      continue;
    }
    if (SHELL_TRIVIAL_SEG_RE.test(seg)) continue;
    const unq = stripQuoted(seg);
    if (unq.includes(">") || unq.includes("|")) return null;
    if (!SHELL_WHOLE_FILE_RE.test(seg)) return null;
    const parts = seg.split(/\s+/).slice(1).filter((p) => p && !p.startsWith("-"));
    for (const p of parts) targets.push(path.resolve(dir, p.replace(/^['"]|['"]$/g, "")));
  }
  return targets.length === 1 ? targets[0] : null;
}

function isWholeShellFileRead(cmd: string): boolean {
  if (!cmd || SEARCH_CMD_RE.test(cmd)) return false;
  const segs = splitShellSegments(cmd);
  if (!segs) return false;
  let fileReads = 0;
  for (const rawSeg of segs) {
    const seg = stripHarmlessRedirects(rawSeg);
    if (!seg || SHELL_TRIVIAL_SEG_RE.test(seg)) continue;
    const unq = stripQuoted(seg);
    if (unq.includes(">") || unq.includes("|")) return false;
    if (!SHELL_WHOLE_FILE_RE.test(seg)) return false;
    fileReads++;
  }
  return fileReads > 0;
}

function isTestRunCommand(cmd: string): boolean {
  if (!cmd || isWholeShellFileRead(cmd) || isNarrowShellSlice(cmd)) return false;
  return TEST_CMD_RE.test(cmd);
}

function isPageBackBash(cmd: string): boolean {
  if (!cmd || !SPILL_PATH_RE.test(cmd)) return false;
  return isNarrowShellSlice(cmd) || isWholeShellFileRead(cmd);
}

function looksAlreadyNumbered(lines: string[]): boolean {
  let checked = 0;
  let numbered = 0;
  for (let i = 0; i < Math.min(lines.length, 30); i++) {
    const l = lines[i];
    if (!l.trim()) continue;
    checked++;
    if (/^\s*\d+[\t|:]/.test(l)) numbered++;
  }
  return checked >= 3 && numbered >= Math.ceil(checked * 0.7);
}

function extractTargetTokens(raw: string): string[] {
  if (!raw) return [];
  const toks: string[] = [];
  const seen = new Set<string>();
  const add = (t: string) => {
    const low = t.toLowerCase();
    if (low.length >= 4 && !GENERIC_PATH_TOKENS.has(low) && !seen.has(low)) {
      seen.add(low);
      toks.push(low);
    }
  };
  for (const m of raw.matchAll(
    /([A-Za-z0-9_.-]+\.(?:dart|py|ts|tsx|js|jsx|go|rs|java|kt|c|cc|cpp|h|hpp|md|mdx|yaml|yml|json|toml|sh))/g,
  )) {
    const fname = m[1];
    const stem = fname.slice(0, fname.lastIndexOf("."));
    add(stem);
    add(stem.replace(/[_.-]+/g, ""));
    for (const part of stem.split(/[_.-]+/)) add(part);
  }
  for (const m of raw.matchAll(/(?:^|[\s"'=/])([A-Za-z0-9_-]+)\//g)) {
    add(m[1]);
  }
  toks.sort((a, b) => b.length - a.length);
  return toks;
}

function compactTaskForQuery(taskText: string, maxChars = 440): string {
  const raw = taskText.trim();
  if (!raw) return "";
  if (raw.length <= maxChars) return cleanText(raw, maxChars);
  const items: string[] = [];
  const nlItems = raw
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => /^\d+[.)、]\s*\S/.test(l));
  if (nlItems.length >= 2) {
    items.push(...nlItems);
  } else {
    const inline = raw
      .split(/(?=(?:^|\s)\d+[.)、]\s)/)
      .map((s) => s.trim())
      .filter((s) => /^\d+[.)、]\s*\S/.test(s));
    if (inline.length >= 2) items.push(...inline);
  }
  if (items.length >= 2) {
    const perItem = Math.max(36, Math.floor((maxChars - items.length * 3) / items.length));
    return items.map((it) => cleanText(it, perItem)).join(" ; ").slice(0, maxChars);
  }
  return cleanText(raw, maxChars);
}

function findMatchWindow(text: string, tokens: string[], windowChars: number): string | null {
  if (!text || !tokens.length) return null;
  const low = text.toLowerCase();
  for (const tok of tokens) {
    const pos = low.lastIndexOf(tok);
    if (pos !== -1) {
      let lo = Math.max(0, pos - Math.floor(windowChars / 2));
      let hi = Math.min(text.length, pos + tok.length + Math.floor(windowChars / 2));
      if (lo > 0) {
        const sp = text.indexOf(" ", lo);
        if (sp !== -1 && sp < pos) lo = sp + 1;
      }
      if (hi < text.length) {
        const sp = text.lastIndexOf(" ", hi);
        if (sp > pos + tok.length) hi = sp;
      }
      return text.slice(lo, hi).trim();
    }
  }
  return null;
}

function buildBashSemanticHint(cmd: string): string {
  const cleaned = cmd.replace(SHELL_PRELUDE_RE, "").trim();
  const files = Array.from(
    cleaned.matchAll(
      /(?:^|[\s"'=])([\w./-]+\.(?:dart|py|ts|tsx|js|jsx|go|rs|java|kt|c|cc|cpp|h|hpp|md|yaml|yml|json|toml|sh))/g,
    ),
    (m) => m[1],
  );
  if ((isNarrowShellSlice(cmd) || isWholeShellFileRead(cmd)) && files.length) {
    return `Inspect ${files.slice(0, 3).join(", ")}`;
  }
  return cleanText(cleaned, 240);
}

function overlapsSet(candidate: Set<string>, previous: Set<string>, share: number): boolean {
  const required = Math.max(REASK_MIN_LINES, Math.ceil(candidate.size * share));
  if (Math.min(candidate.size, previous.size) < required) return false;
  let matches = 0;
  for (const line of candidate) {
    if (previous.has(line) && ++matches >= required) return true;
  }
  return false;
}

function collectNormalizedSet(lines: string[], minChars: number, stripGrep = false): Set<string> {
  const out = new Set<string>();
  for (const ln of lines) {
    const k = normLine(ln, stripGrep);
    if (k.length >= minChars) out.add(k);
  }
  return out;
}

export default function spotlightExtension(pi: any): void {
  let task = "";
  let latestUser = "";
  let lastSaid = "";
  let lastThinking = "";
  let lastBatchTargets: Array<{ id: string; tokens: string[] }> = [];
  let recentCommands: string[] = [];
  let lastContextLen = 0;

  const seenFiles = new Map<string, { sig: string; seen: Set<number> }>();
  const foldedSpans = new Map<string, { sig: string; spans: [number, number][] }>();
  const seenPairsSet = new Set<string>();
  const seenPairsOrder: string[] = [];
  const hiddenLines = new Set<string>();
  const hiddenOrder: string[] = [];
  let lastCollapsed: Set<string> | null = null;
  const convNames = new Set<string>();
  const convNamesOrder: string[] = [];

  function resetSessionState(): void {
    seenFiles.clear();
    foldedSpans.clear();
    seenPairsSet.clear();
    seenPairsOrder.length = 0;
    hiddenLines.clear();
    hiddenOrder.length = 0;
    lastCollapsed = null;
    lastContextLen = 0;
  }

  function addConversationNames(text: string): void {
    if (!text) return;
    for (const m of text.matchAll(/[A-Za-z_$][\w$]*/g)) {
      const id = m[0];
      if (id.length < 4 || STOP_IDENTS.has(id.toLowerCase())) continue;
      if (!convNames.has(id)) {
        convNames.add(id);
        convNamesOrder.push(id);
      }
    }
    while (convNamesOrder.length > MAX_CONV_NAMES) {
      const drop = convNamesOrder.shift();
      if (drop !== undefined) convNames.delete(drop);
    }
  }

  function noteHiddenAndCollapsed(hid: string[] | undefined, col: string[] | undefined): void {
    if (Array.isArray(hid)) {
      for (const k of hid) {
        if (k.length >= AGAIN_CHARS && !hiddenLines.has(k)) {
          hiddenLines.add(k);
          hiddenOrder.push(k);
        }
      }
      while (hiddenOrder.length > MAX_HIDDEN_LINES) {
        const drop = hiddenOrder.shift();
        if (drop !== undefined) hiddenLines.delete(drop);
      }
    }
    if (Array.isArray(col) && col.length > 0) {
      lastCollapsed = new Set(col.filter((k) => k.length >= WITNESS_CHARS));
    } else {
      lastCollapsed = null;
    }
  }

  function clearShownFromHidden(lines: string[], stripGrep = false): void {
    if (!hiddenLines.size) return;
    for (const ln of lines) {
      const k = normLine(ln, stripGrep);
      if (k.length >= AGAIN_CHARS) hiddenLines.delete(k);
    }
  }

  function recordFoldedSpans(filePath: string, sig: string, spans: [number, number][] | undefined): void {
    if (!spans || !spans.length) return;
    const prev = foldedSpans.get(filePath);
    const merged = prev && prev.sig === sig ? [...prev.spans, ...spans] : [...spans];
    foldedSpans.set(filePath, { sig, spans: merged });
    while (foldedSpans.size > MAX_SEEN_FILES) {
      const oldest = foldedSpans.keys().next().value;
      if (oldest !== undefined) foldedSpans.delete(oldest);
      else break;
    }
  }

  function checkAndConsumeFoldRecovery(filePath: string, sig: string, firstLine: number, lastLine: number): boolean {
    const entry = foldedSpans.get(filePath);
    if (!entry) return false;
    if (entry.sig !== sig) {
      foldedSpans.delete(filePath);
      return false;
    }
    let hit = false;
    const remaining: [number, number][] = [];
    for (const [a, b] of entry.spans) {
      if (Math.max(firstLine, a) <= Math.min(lastLine, b)) {
        hit = true;
        if (a < firstLine) remaining.push([a, firstLine - 1]);
        if (b > lastLine) remaining.push([lastLine + 1, b]);
      } else {
        remaining.push([a, b]);
      }
    }
    if (hit) {
      if (remaining.length) foldedSpans.set(filePath, { sig, spans: remaining });
      else foldedSpans.delete(filePath);
    }
    return hit;
  }

  function isReaskByContent(lines: string[], totalChars: number, stripGrep = false): boolean {
    if (totalChars > EXEMPT_MAX_CHARS) return false;
    if (hiddenLines.size >= REASK_MIN_LINES) {
      const cand = collectNormalizedSet(lines, AGAIN_CHARS, stripGrep);
      if (overlapsSet(cand, hiddenLines, 0.20)) return true;
    }
    if (lastCollapsed && lastCollapsed.size >= REASK_MIN_LINES) {
      const cand = collectNormalizedSet(lines, WITNESS_CHARS, stripGrep);
      if (overlapsSet(cand, lastCollapsed, 0.50)) return true;
    }
    return false;
  }

  function getCallContext(opts?: {
    extraHint?: string;
    targetRaw?: string;
    toolCallId?: string;
  }): {
    task: string;
    said: string;
    commands: string[];
    intent: string;
    names: string[];
  } {
    const extraHint = opts?.extraHint || "";
    const targetRaw = opts?.targetRaw || extraHint;
    const toolCallId = opts?.toolCallId || "";
    const targetTokens = extractTargetTokens(targetRaw);

    let focusedThink = "";
    if (lastThinking) {
      const matched = findMatchWindow(lastThinking, targetTokens, FOCUSED_THINKING_CHARS);
      if (matched) {
        focusedThink = matched;
      } else {
        const lowTh = lastThinking.toLowerCase();
        const siblings = lastBatchTargets.filter((s) => s.id !== toolCallId && s.tokens.length > 0);
        const siblingMatched =
          siblings.length > 0 &&
          targetTokens.length > 0 &&
          siblings.some((s) => s.tokens.some((tok) => !targetTokens.includes(tok) && lowTh.includes(tok)));
        if (!siblingMatched) {
          focusedThink = lastThinking.slice(-FOCUSED_THINKING_CHARS).trim();
        }
      }
    }

    const effTask = task || latestUser;
    const taskSnippet =
      (targetTokens.length ? findMatchWindow(effTask, targetTokens, 320) : null) ||
      compactTaskForQuery(effTask, focusedThink ? 280 : 460);

    const effSaid =
      focusedThink && lastSaid && focusedThink !== lastSaid
        ? `${focusedThink} | ${lastSaid}`.slice(0, 600)
        : (focusedThink || lastSaid).slice(0, 600);

    const parts: string[] = [];
    for (const p of [
      extraHint,
      focusedThink,
      latestUser && latestUser !== effTask ? latestUser.slice(0, 200) : "",
      taskSnippet,
    ]) {
      if (p && !parts.includes(p)) parts.push(p);
    }
    const intent = parts.join(" | ").slice(0, 600);
    return {
      task: cleanText(effTask, 1200),
      said: effSaid,
      commands: recentCommands.slice(-3),
      intent,
      names: convNamesOrder.slice(-250),
    };
  }

  function recordSeenState(
    lines: string[],
    keptLineNumbers: number[],
    firstLine: number,
    opts?: { filePath?: string; fileSig?: string; stripGrep?: boolean },
  ): void {
    if (!keptLineNumbers.length) return;
    if (opts?.filePath && opts?.fileSig) {
      const prev = seenFiles.get(opts.filePath);
      const merged = prev && prev.sig === opts.fileSig ? new Set<number>(prev.seen) : new Set<number>();
      for (const ln of keptLineNumbers) merged.add(ln);
      const finalSet =
        merged.size > 4000 ? new Set(Array.from(merged).sort((a, b) => a - b).slice(-4000)) : merged;
      seenFiles.set(opts.filePath, { sig: opts.fileSig, seen: finalSet });
      while (seenFiles.size > MAX_SEEN_FILES) {
        const oldest = seenFiles.keys().next().value;
        if (oldest !== undefined) seenFiles.delete(oldest);
        else break;
      }
    }

    if (lines.length >= 2 && keptLineNumbers.length >= 2) {
      const keptIdx = new Set<number>();
      for (const ln of keptLineNumbers) {
        const rel = ln - firstLine;
        if (rel >= 0 && rel < lines.length) keptIdx.add(rel);
      }
      if (keptIdx.size >= 2) {
        const stripGrep = Boolean(opts?.stripGrep);
        const norms = lines.map((l) => normLine(l, stripGrep));
        for (let i = 0; i < lines.length - 1; i++) {
          if (keptIdx.has(i) && keptIdx.has(i + 1) && (norms[i] || norms[i + 1])) {
            const h = pairHash(norms[i], norms[i + 1]);
            if (!seenPairsSet.has(h)) {
              seenPairsSet.add(h);
              seenPairsOrder.push(h);
            }
          }
        }
        while (seenPairsOrder.length > MAX_SEEN_PAIRS) {
          const drop = seenPairsOrder.shift();
          if (drop !== undefined) seenPairsSet.delete(drop);
        }
      }
    }
  }

  function findSeenLines(
    lines: string[],
    firstLine: number,
    opts?: { filePath?: string; fileSig?: string; stripGrep?: boolean },
  ): number[] {
    if (!lines.length) return [];
    const matched = new Set<number>();
    if (opts?.filePath && opts?.fileSig) {
      const entry = seenFiles.get(opts.filePath);
      if (entry && entry.sig === opts.fileSig) {
        for (const ln of entry.seen) matched.add(ln);
      }
    }
    if (seenPairsSet.size > 0 && lines.length >= MIN_PAIR_DEDUP_RUN) {
      const stripGrep = Boolean(opts?.stripGrep);
      const norms = lines.map((l) => normLine(l, stripGrep));
      const n = lines.length;
      let i = 0;
      while (i < n - 1) {
        if (!(norms[i] || norms[i + 1]) || !seenPairsSet.has(pairHash(norms[i], norms[i + 1]))) {
          i++;
          continue;
        }
        let j = i + 1;
        while (j < n - 1 && (norms[j] || norms[j + 1]) && seenPairsSet.has(pairHash(norms[j], norms[j + 1]))) {
          j++;
        }
        const runLen = j - i + 1;
        if (runLen >= MIN_PAIR_DEDUP_RUN) {
          let substantive = false;
          for (let k = i; k <= j; k++) {
            if (isSubstantive(norms[k])) {
              substantive = true;
              break;
            }
          }
          if (substantive) {
            for (let k = i; k <= j; k++) matched.add(firstLine + k);
          }
        }
        i = j + 1;
      }
    }
    return Array.from(matched).sort((a, b) => a - b);
  }

  // 1. Inject transparent `SHAPE_RULE` once before agent loop starts (cache-stable system prompt!)
  pi.on("before_agent_start", (event: any) => {
    try {
      const cur = typeof event?.systemPrompt === "string" ? event.systemPrompt : "";
      if (!cur || cur.includes(SHAPE_RULE_MARKER)) return;
      return { systemPrompt: `${cur}\n\n${SHAPE_RULE}` };
    } catch {
      return;
    }
  });

  // 2. Sync seen/folded/hidden state with compaction & context window truncation (omp syncSeen parity!)
  pi.on("session_start", () => resetSessionState());
  pi.on("session_compact", () => resetSessionState());
  pi.on("context", (event: any) => {
    try {
      const msgs = event?.messages;
      if (Array.isArray(msgs)) {
        if (msgs.length < lastContextLen) resetSessionState();
        lastContextLen = msgs.length;
      }
    } catch {
      // ignore
    }
  });

  // 3. Track live CallContext + conversation identifiers from conversation messages
  pi.on("message_end", (event: any) => {
    const msg = event?.message;
    if (!msg || typeof msg !== "object") return;
    const role = msg.role;
    const content = msg.content;

    if (role === "user") {
      let text = "";
      if (typeof content === "string") {
        text = content;
      } else if (Array.isArray(content)) {
        text = content
          .filter((b: any) => b && b.type === "text" && typeof b.text === "string")
          .map((b: any) => b.text)
          .join("\n");
      }
      const rawUser = text.replace(/<\/?(?:USER_REQUEST|ADDITIONAL_METADATA|SYSTEM_MESSAGE)>/g, " ").trim();
      const cleaned = cleanText(text, 800);
      if (cleaned) {
        if (!task) task = rawUser.slice(0, 4000);
        latestUser = cleaned;
        addConversationNames(rawUser.slice(0, 4000));
      }
    } else if (role === "assistant" && Array.isArray(content)) {
      const texts: string[] = [];
      const thinks: string[] = [];
      const batchTargets: Array<{ id: string; tokens: string[] }> = [];
      for (const b of content) {
        if (!b || typeof b !== "object") continue;
        if (b.type === "text" && typeof b.text === "string" && b.text.trim()) {
          texts.push(b.text);
        } else if (b.type === "thinking") {
          const th =
            typeof b.thinking === "string"
              ? b.thinking
              : typeof b.text === "string"
                ? b.text
                : "";
          if (th.trim()) thinks.push(th);
        } else if (b.type === "toolCall") {
          const args = b.arguments || {};
          const tcId = String(b.id || "");
          if (b.name === "bash" && typeof args.command === "string") {
            const cmdStr = cleanText(args.command, 240);
            recentCommands.push(cmdStr);
            if (recentCommands.length > 8) recentCommands = recentCommands.slice(-8);
            batchTargets.push({ id: tcId, tokens: extractTargetTokens(args.command) });
            addConversationNames(args.command);
          } else if (b.name === "read" && typeof args.path === "string") {
            batchTargets.push({ id: tcId, tokens: extractTargetTokens(args.path) });
            addConversationNames(args.path);
          } else if ((b.name === "grep" || b.name === "find") && typeof args === "object") {
            const raw = `${args.pattern || ""} ${args.path || ""}`;
            batchTargets.push({ id: tcId, tokens: extractTargetTokens(raw) });
            addConversationNames(raw);
          }
        }
      }
      const joinedText = cleanText(texts.join(" "), 500);
      const joinedThink = cleanText(thinks.join(" "), MAX_THINKING_CHARS);
      lastSaid = joinedText;
      if (joinedThink) {
        lastThinking = joinedThink;
        addConversationNames(joinedThink.slice(-2000));
      } else if (joinedText) {
        lastThinking = "";
      }
      if (joinedText) addConversationNames(joinedText);
      if (batchTargets.length) lastBatchTargets = batchTargets;
    }
  });

  // 4. Transparent in-place shaping on `tool_result` (`read`, `grep`, `find`, `bash`, plus `edit`/`write` state reset)
  pi.on("tool_result", async (event: any, ctx: any) => {
    try {
      // Never shape nested programmatic tool calls (e.g. codemode scripts)
      if (event?.parentToolCallId) return;
      const toolName = String(event?.toolName || "");
      const input = (event?.input && typeof event.input === "object" ? event.input : {}) as Record<string, any>;
      const cwd = String(ctx?.cwd || process.cwd());

      // `edit` / `write`: NEVER shape; break immediate-retry chain & invalidate stale seen/folded spans!
      if (toolName === "edit" || toolName === "write") {
        lastCollapsed = null;
        const rawP = typeof input.path === "string" ? input.path.trim() : "";
        if (rawP) {
          const pClean = rawP.startsWith("@") ? rawP.slice(1) : rawP;
          const resolved = path.resolve(cwd, pClean);
          seenFiles.delete(resolved);
          foldedSpans.delete(resolved);
          addConversationNames(rawP);
        }
        return;
      }

      if (toolName !== "read" && toolName !== "grep" && toolName !== "find" && toolName !== "bash") {
        return;
      }
      const content = event?.content;
      if (!Array.isArray(content) || !content.length) return;
      if (content.some((b: any) => !b || b.type !== "text")) return;

      // ── `read` tool ─────────────────────────────────────────────────────────────────────
      if (toolName === "read") {
        if (event.isError) return;
        const rawPath = typeof input.path === "string" ? input.path.trim() : "";
        if (!rawPath) return;
        const cleanPath = rawPath.startsWith("@") ? rawPath.slice(1) : rawPath;
        const resolved = path.resolve(cwd, cleanPath);

        // Spill page-back & exempt paths -> NEVER shape/omit; only collapse lossless `\r` progress noise on spill files!
        if (SPILL_PATH_RE.test(resolved)) {
          lastCollapsed = null;
          const rawRead = content.map((b: any) => String(b.text || "")).join("\n");
          const cr = collapseCarriageReturns(rawRead);
          if (cr.collapsedChars >= 1500) {
            return { content: [{ type: "text", text: cr.text }] };
          }
          return;
        }
        if (isUnderExempt(resolved)) {
          lastCollapsed = null;
          return;
        }
        if (BINARY_MEDIA_EXTS.has(path.extname(resolved).toLowerCase())) return;

        let st: fs.Stats;
        try {
          st = fs.statSync(resolved);
        } catch {
          return;
        }
        if (!st.isFile() || st.size === 0 || st.size > MAX_FILE_BYTES) return;

        let rawBuf: Buffer;
        try {
          rawBuf = fs.readFileSync(resolved);
        } catch {
          return;
        }
        if (rawBuf.subarray(0, Math.min(4096, rawBuf.length)).includes(0)) return;

        const fullText = rawBuf.toString("utf8");
        const allLines = fullText.split(/\r?\n/);
        if (allLines.length && allLines[allLines.length - 1] === "") allLines.pop();
        const totalFileLines = allLines.length;
        if (totalFileLines === 0) return;

        const offset = typeof input.offset === "number" && Number.isFinite(input.offset) ? Math.floor(input.offset) : null;
        const limit = typeof input.limit === "number" && Number.isFinite(input.limit) ? Math.floor(input.limit) : null;
        const isRanged = offset !== null || limit !== null;
        const firstLine = offset !== null ? Math.max(1, offset) : 1;
        const lastLine =
          limit !== null
            ? Math.min(totalFileLines, firstLine + Math.max(1, limit) - 1)
            : totalFileLines;
        if (firstLine > lastLine) return;

        let sliceLines = allLines.slice(firstLine - 1, lastLine);
        let sliceText = sliceLines.join("\n");
        let nSlice = sliceLines.length;
        let nChars = sliceText.length;
        const sig = `${Math.floor(st.mtimeMs)}:${st.size}`;

        const recordFullVerbatim = () => {
          recordSeenState(
            sliceLines,
            Array.from({ length: nSlice }, (_, idx) => firstLine + idx),
            firstLine,
            { filePath: resolved, fileSig: sig },
          );
          clearShownFromHidden(sliceLines, false);
          lastCollapsed = null;
        };

        // 1. Fold recovery or content re-ask (<= 12K chars) -> 100% verbatim untouched!
        if (nChars <= EXEMPT_MAX_CHARS) {
          const recoveredFold = checkAndConsumeFoldRecovery(resolved, sig, firstLine, lastLine);
          if (recoveredFold || isReaskByContent(sliceLines, nChars, false)) {
            recordFullVerbatim();
            return;
          }
        }

        // 2. Unified diff file read <= 12K -> 100% verbatim untouched!
        if (nChars <= EXEMPT_MAX_CHARS && isDiffText(sliceLines)) {
          recordFullVerbatim();
          return;
        }

        // 3. Explicit targeted ranged read -> verbatim untouched!
        if (isRanged) {
          const isSeenFile = seenFiles.has(resolved);
          const maxLines = isSeenFile ? EXPAND_MAX_LINES : NARROW_MAX_LINES;
          const maxChars = isSeenFile ? EXPAND_MAX_CHARS : NARROW_MAX_CHARS;
          if (nSlice <= maxLines && nChars <= maxChars) {
            recordFullVerbatim();
            return;
          }
        }

        // 4. Category-calibrated triggers (`source_whole` -> outline, `doc_whole` -> markdown fold)
        const isSource = SOURCE_EXT_RE.test(resolved);
        const isDoc = DOC_EXT_RE.test(resolved);
        let shapeKind = "other";
        let budget = 3800;

        if (!isRanged) {
          if (isSource) {
            if ((nSlice <= SOURCE_WHOLE_MIN_LINES || nChars <= SOURCE_WHOLE_MIN_CHARS) && nChars <= WHOLE_ABS_CAP_CHARS) {
              recordFullVerbatim();
              return;
            }
            shapeKind = "source_whole";
            budget = Math.max(3200, Math.min(6000, Math.floor(nChars * 0.35)));
          } else if (isDoc) {
            if ((nSlice <= DOC_WHOLE_MIN_LINES || nChars <= DOC_WHOLE_MIN_CHARS) && nChars <= WHOLE_ABS_CAP_CHARS) {
              recordFullVerbatim();
              return;
            }
            shapeKind = "doc_whole";
            budget = 5000;
          } else {
            if ((nSlice <= OTHER_WHOLE_MIN_LINES || nChars <= OTHER_WHOLE_MIN_CHARS) && nChars <= WHOLE_ABS_CAP_CHARS) {
              recordFullVerbatim();
              return;
            }
            shapeKind = "other";
            budget = Math.max(3000, Math.min(5400, Math.floor(nChars * 0.35)));
          }
        } else {
          if (nSlice <= NARROW_MAX_LINES || nChars <= WIDE_MIN_CHARS) {
            recordFullVerbatim();
            return;
          }
          shapeKind = isSource ? "source_ranged" : "other";
          budget = Math.max(2800, Math.min(4800, Math.floor(nChars * 0.40)));
        }

        let effLastLine = lastLine;
        if (sliceText.length > MAX_READ_GPU_CHARS) {
          sliceLines = sliceLines.slice(0, 2500);
          effLastLine = firstLine + sliceLines.length - 1;
          sliceText = sliceLines.join("\n");
          nSlice = sliceLines.length;
          nChars = sliceText.length;
        }

        const pathParts = rawPath.split("/").filter(Boolean);
        const shortTarget = pathParts.length >= 2 ? pathParts.slice(-2).join("/") : rawPath;
        const callCtx = getCallContext({
          extraHint: `Inspect ${shortTarget}`,
          targetRaw: rawPath,
          toolCallId: String(event.toolCallId || ""),
        });
        const seenPrev =
          shapeKind === "source_whole" || shapeKind === "doc_whole"
            ? []
            : findSeenLines(sliceLines, firstLine, { filePath: resolved, fileSig: sig });

        const res = await callShape({
          text: sliceText,
          task: callCtx.task,
          said: callCtx.said,
          commands: callCtx.commands,
          intent: callCtx.intent,
          conversation_names: callCtx.names,
          source: `read ${rawPath}`,
          shape_kind: shapeKind,
          is_read: true,
          budget_chars: budget,
          thinking: "low",
          save_spill: false,
          number_lines: true,
          first_line: firstLine,
          seen_lines: seenPrev,
          allow_prefix_cache: true,
        });
        if (!res || !res.shaped_text) return;

        const steps = Array.isArray(res.steps) ? res.steps : [];
        if (steps.length === 1 && steps[0] === "none") {
          recordFullVerbatim();
          return;
        }

        const savedRatio = Number(res.saved_ratio || 0);
        const inC = Number(res.in_chars || nChars);
        const outC = Number(res.out_chars || res.shaped_text.length);
        const isOutlineOrDoc = steps.includes("outline") || steps.includes("docs");
        const minRatio = isOutlineOrDoc ? 0.18 : READ_MIN_SAVED_RATIO;
        if (savedRatio < minRatio || inC - outC < READ_MIN_SAVED_CHARS) {
          recordFullVerbatim();
          return;
        }

        const keptNums = Array.isArray(res.kept_line_numbers) ? res.kept_line_numbers.map(Number) : [];
        recordSeenState(sliceLines, keptNums, firstLine, { filePath: resolved, fileSig: sig });
        recordFoldedSpans(resolved, sig, res.folded_spans);
        noteHiddenAndCollapsed(res.hidden_norms, res.collapsed_norms);

        const shapedBody = String(res.shaped_text);
        const stepLabel = steps.includes("outline")
          ? "outline"
          : steps.includes("docs")
            ? "doc-fold"
            : "shaped";
        const dedupNote = shapedBody.includes("↺ [") ? ", `↺ [A-B]` = already shown" : "";
        const header =
          `[Spotlight ${stepLabel} read: ${rawPath} (lines ${firstLine}-${effLastLine}/${totalFileLines}, ` +
          `kept ${res.kept_lines}/${res.total_lines}, -${(savedRatio * 100).toFixed(0)}%, ` +
          `${Number(res.latency_ms || 0).toFixed(0)}ms)]\n` +
          `# \`… [lines A-B]\` / \`… [A-B]\` = folded/omitted${dedupNote}. Call \`read\` with \`offset: A, limit: B-A+1\` for verbatim range.\n`;
        return {
          content: [{ type: "text", text: header + shapedBody }],
          details: { ...(event.details || {}), spotlightShaped: true, spotlightSteps: steps },
        };
      }

      // ── `grep` / `find` / `bash` tools ──────────────────────────────────────────────────
      const isBash = toolName === "bash";
      const cmd = isBash && typeof input.command === "string" ? input.command.trim() : "";
      if (isBash && (!cmd || SPOTLIGHT_CMD_RE.test(cmd))) return;
      const isPageBack = isBash && isPageBackBash(cmd);

      let rawText = content.map((b: any) => String(b.text || "")).join("\n");
      const sc = event?.structuredContent && typeof event.structuredContent === "object" ? event.structuredContent : null;
      const exitCode: number | undefined =
        isBash && typeof sc?.exit_code === "number"
          ? sc.exit_code
          : isBash && event?.isError
            ? 1
            : undefined;
      const fullOutPath =
        typeof event?.details?.fullOutputPath === "string"
          ? event.details.fullOutputPath
          : typeof sc?.full_output_path === "string"
            ? sc.full_output_path
            : "";
      let spillRef: string | null = null;
      if (fullOutPath && fs.existsSync(fullOutPath)) {
        try {
          rawText = fs.readFileSync(fullOutPath, "utf8");
          spillRef = fullOutPath;
        } catch {
          // keep inline text
        }
      } else if (isBash && typeof sc?.output === "string" && sc.output.length > rawText.length) {
        rawText = sc.output;
      }
      if (!rawText) return;

      // Always collapse terminal `\r` progress overwrites first (preserving failure frames)
      const crRes = collapseCarriageReturns(rawText);
      rawText = crRes.text;

      // Spill page-back via bash -> NEVER shape/omit; only return lossless `\r`-collapsed text if >=1500 chars saved!
      if (isPageBack) {
        lastCollapsed = null;
        if (crRes.collapsedChars >= 1500) {
          return { content: [{ type: "text", text: rawText }] };
        }
        return;
      }

      const bodyLines = rawText.split(/\r?\n/);
      const isSearch = !isBash || SEARCH_CMD_RE.test(cmd);
      const isTest = isBash && isTestRunCommand(cmd);
      const isProgram = isBash && !isTest && PROGRAM_CMD_RE.test(cmd);

      const recordCmdVerbatim = () => {
        if (bodyLines.length >= 5 && bodyLines.length <= 400) {
          recordSeenState(
            bodyLines,
            Array.from({ length: bodyLines.length }, (_, idx) => idx + 1),
            1,
            { stripGrep: isSearch },
          );
        }
        clearShownFromHidden(bodyLines, isSearch);
        lastCollapsed = null;
      };

      const returnCollapsedIfWorthwhile = () => {
        if (crRes.collapsedChars >= 1500) {
          return {
            content: [{ type: "text", text: rawText }],
            details: { ...(event.details || {}), spotlightCrCollapsed: crRes.collapsedChars },
          };
        }
        return undefined;
      };

      // 1. Unified diff <= 12K -> 100% verbatim untouched!
      if (rawText.length <= EXEMPT_MAX_CHARS && isDiffText(bodyLines)) {
        recordCmdVerbatim();
        return returnCollapsedIfWorthwhile();
      }

      // 2. Content re-ask (<= 12K) -> 100% verbatim untouched!
      if (!isTest && isReaskByContent(bodyLines, rawText.length, isSearch)) {
        recordCmdVerbatim();
        return returnCollapsedIfWorthwhile();
      }

      // 3. Narrow shell slices (`sed -n`, `nl|sed`, `sed|tail`, `head`, `tail`, `awk NR`) <= 300L/14K -> verbatim!
      if (
        isBash &&
        !isSearch &&
        isNarrowShellSlice(cmd) &&
        bodyLines.length <= SHELL_SLICE_MAX_LINES &&
        rawText.length <= SHELL_SLICE_MAX_CHARS
      ) {
        recordCmdVerbatim();
        return returnCollapsedIfWorthwhile();
      }

      // Helper for short non-read results: still collapse paying already-seen / same-call wrote runs (>=3 lines, 0 ms GPU; omp shape.ts:584)
      const tryShortSeenCollapse = async () => {
        if (isTest || bodyLines.length < 4) return undefined;
        const shortSeen = findSeenLines(bodyLines, 1, { stripGrep: isSearch });
        const hasWrote = isBash && (cmd.includes("<<") || cmd.length >= 200);
        if (shortSeen.length < 3 && !hasWrote) return undefined;
        const sRes = await callShape({
          text: rawText,
          source: isBash ? cmd.slice(0, 200) : toolName,
          shape_kind: "short_seen",
          is_read: false,
          seen_lines: shortSeen,
          wrote_text: hasWrote ? cmd : "",
          save_spill: false,
          number_lines: false,
          first_line: 1,
        });
        if (!sRes || !sRes.shaped_text || !Array.isArray(sRes.steps) || !sRes.steps.includes("seen")) return undefined;
        const inC = Number(sRes.in_chars || rawText.length);
        const outC = Number(sRes.out_chars || sRes.shaped_text.length);
        if (inC - outC < CMD_MIN_SAVED_CHARS) return undefined;
        noteHiddenAndCollapsed(sRes.hidden_norms, sRes.collapsed_norms);
        const exitHdr = exitCode !== undefined ? `[exit code ${exitCode}]\n` : "";
        return {
          content: [{ type: "text", text: `${exitHdr}${sRes.shaped_text}` }],
          details: { ...(event.details || {}), spotlightShaped: true, spotlightSteps: ["seen"] },
        };
      };

      // 4. Whole-file shell reads (`cat`/`nl`/`bat`): align cleanly with `read` outline/doc rules!
      let bashWholeFile: string | null = null;
      let bashWholeSig = "";
      let shapeKind = "other";
      let isReadLike = false;
      let budget = 3_000;

      if (isBash && !isSearch && isWholeShellFileRead(cmd)) {
        bashWholeFile = extractWholeShellFileTarget(cmd, cwd);
        const isSrc = bashWholeFile ? SOURCE_EXT_RE.test(bashWholeFile) : false;
        const isDoc = bashWholeFile ? DOC_EXT_RE.test(bashWholeFile) : false;
        if (bashWholeFile) {
          try {
            const fst = fs.statSync(bashWholeFile);
            bashWholeSig = `${Math.floor(fst.mtimeMs)}:${fst.size}`;
            if (rawText.length <= EXEMPT_MAX_CHARS && checkAndConsumeFoldRecovery(bashWholeFile, bashWholeSig, 1, bodyLines.length)) {
              recordCmdVerbatim();
              return returnCollapsedIfWorthwhile();
            }
          } catch {
            bashWholeFile = null;
          }
        }
        const minL = isSrc ? SOURCE_WHOLE_MIN_LINES : isDoc ? DOC_WHOLE_MIN_LINES : OTHER_WHOLE_MIN_LINES;
        const minC = isSrc ? SOURCE_WHOLE_MIN_CHARS : isDoc ? DOC_WHOLE_MIN_CHARS : OTHER_WHOLE_MIN_CHARS;
        if ((bodyLines.length <= minL || rawText.length <= minC) && rawText.length <= WHOLE_ABS_CAP_CHARS) {
          recordCmdVerbatim();
          return returnCollapsedIfWorthwhile();
        }
        shapeKind = isSrc ? "source_whole" : isDoc ? "doc_whole" : "other";
        // For single-file `cat`/`nl` use direct `is_read`; for multi-file `cat a.dart b.dart` let server `outline_and_fold_bash` handle each file!
        isReadLike = bashWholeFile !== null;
        budget = isDoc ? 5000 : Math.max(3000, Math.min(5600, Math.floor(rawText.length * 0.35)));
      } else if (isTest) {
        if (bodyLines.length < 40 && rawText.length <= 7_800) {
          recordCmdVerbatim();
          return returnCollapsedIfWorthwhile();
        }
        shapeKind = "test_run";
        budget = 6_000;
      } else if (isSearch) {
        if ((rawText.length <= CMD_SEARCH_MIN_CHARS || bodyLines.length <= CMD_SEARCH_MIN_LINES) && rawText.length <= EXEMPT_MAX_CHARS) {
          const shortCut = await tryShortSeenCollapse();
          if (shortCut) return shortCut;
          recordCmdVerbatim();
          return returnCollapsedIfWorthwhile();
        }
        shapeKind = "search";
        budget = 2_000;
      } else if (isProgram) {
        if ((rawText.length <= CMD_PROGRAM_MIN_CHARS || bodyLines.length <= CMD_PROGRAM_MIN_LINES) && rawText.length <= WHOLE_ABS_CAP_CHARS) {
          const shortCut = await tryShortSeenCollapse();
          if (shortCut) return shortCut;
          recordCmdVerbatim();
          return returnCollapsedIfWorthwhile();
        }
        shapeKind = "program";
        budget = 3_000;
      } else {
        if ((rawText.length <= CMD_OTHER_MIN_CHARS || bodyLines.length <= CMD_OTHER_MIN_LINES) && rawText.length <= EXEMPT_MAX_CHARS) {
          const shortCut = await tryShortSeenCollapse();
          if (shortCut) return shortCut;
          recordCmdVerbatim();
          return returnCollapsedIfWorthwhile();
        }
        shapeKind = "other";
        budget = 3_000;
      }

      const [clippedBody, wasClipped] = clipForGpu(rawText, MAX_CMD_GPU_CHARS);
      const clippedLines = clippedBody.split(/\r?\n/);
      const cleanSrc = isBash ? cmd.replace(SHELL_PRELUDE_RE, "").trim() || cmd : `${toolName} ${JSON.stringify(input).slice(0, 180)}`;
      const extraHint = isBash
        ? buildBashSemanticHint(cmd)
        : `${toolName} ${String(input.pattern || "")} ${String(input.path || "")}`.trim();
      const callCtx = getCallContext({
        extraHint,
        targetRaw: isBash ? cmd : `${String(input.path || "")} ${String(input.pattern || "")}`,
        toolCallId: String(event.toolCallId || ""),
      });
      const seenPrev =
        isTest || shapeKind === "source_whole" || shapeKind === "doc_whole"
          ? []
          : findSeenLines(clippedLines, 1, { stripGrep: isSearch });
      const needNumberLines =
        !wasClipped &&
        !isTest &&
        (isReadLike || (toolName === "bash" && !looksAlreadyNumbered(clippedLines)));

      const foldedMapPayload: Record<string, [number, number][]> = {};
      for (const [fp, ent] of foldedSpans.entries()) {
        if (ent.spans.length) foldedMapPayload[fp] = ent.spans;
      }

      const res = await callShape({
        text: clippedBody,
        task: callCtx.task,
        said: callCtx.said,
        commands: callCtx.commands,
        intent: callCtx.intent || extraHint || cleanSrc.slice(0, 240),
        conversation_names: callCtx.names,
        source: cleanSrc.slice(0, 300),
        shape_kind: shapeKind,
        is_read: isReadLike,
        bash_command: isBash ? cmd : "",
        cwd,
        wrote_text: isBash ? cmd : "",
        folded_by_path: foldedMapPayload,
        budget_chars: budget,
        thinking: "low",
        save_spill: spillRef === null,
        number_lines: needNumberLines,
        first_line: 1,
        seen_lines: seenPrev,
        allow_prefix_cache: isReadLike,
      });
      if (!res || !res.shaped_text) return returnCollapsedIfWorthwhile();

      const steps = Array.isArray(res.steps) ? res.steps : [];
      if (steps.length === 1 && steps[0] === "none") {
        recordCmdVerbatim();
        return returnCollapsedIfWorthwhile();
      }

      const savedRatio = Number(res.saved_ratio || 0);
      const inC = Number(res.in_chars || clippedBody.length);
      const outC = Number(res.out_chars || res.shaped_text.length);
      const minC = isReadLike ? READ_MIN_SAVED_CHARS : CMD_MIN_SAVED_CHARS;
      const minR = isReadLike ? READ_MIN_SAVED_RATIO : CMD_MIN_SAVED_RATIO;
      if (savedRatio < minR || inC - outC < minC) {
        recordCmdVerbatim();
        return returnCollapsedIfWorthwhile();
      }

      const keptNums = Array.isArray(res.kept_line_numbers) ? res.kept_line_numbers.map(Number) : [];
      recordSeenState(clippedLines, keptNums, 1, { stripGrep: isSearch });
      if (bashWholeFile && bashWholeSig) {
        recordFoldedSpans(bashWholeFile, bashWholeSig, res.folded_spans);
      }
      if (res.folded_by_path && typeof res.folded_by_path === "object") {
        for (const [fp, spans] of Object.entries(res.folded_by_path)) {
          if (!Array.isArray(spans) || !spans.length) continue;
          try {
            const fst = fs.statSync(fp);
            recordFoldedSpans(fp, `${Math.floor(fst.mtimeMs)}:${fst.size}`, spans);
          } catch {
            // ignore missing path
          }
        }
      }
      noteHiddenAndCollapsed(res.hidden_norms, res.collapsed_norms);

      const finalSpill = spillRef || res.spill_path || null;
      const stepTag = steps.length ? steps.join("+") : "shaped";
      const exitHdr =
        exitCode !== undefined && !isReadLike && !res.shaped_text.startsWith("[exit code")
          ? `[exit code ${exitCode}]\n`
          : "";
      const footer =
        `\n# [Spotlight ${stepTag} ${toolName}: kept ${res.kept_lines}/${bodyLines.length} lines ` +
        `(-${(savedRatio * 100).toFixed(0)}%, ${Number(res.latency_ms || 0).toFixed(0)}ms)` +
        (finalSpill ? ` | full output: ${finalSpill} | read(path, offset, limit) for any omitted range]` : "]");
      return {
        content: [{ type: "text", text: `${exitHdr}${res.shaped_text}${footer}` }],
        details: { ...(event.details || {}), spotlightShaped: true, spotlightSteps: steps, spotlightSpill: finalSpill },
      };
    } catch {
      // 100% fail-open
      return;
    }
  });
}
