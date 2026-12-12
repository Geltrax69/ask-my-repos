"use strict";
/*
 * Ask My Repos — web UI (Crazy Concepts #1)
 *
 * Vanilla JS, no framework, no build step, no CDN: works offline from any
 * static server (e.g. `python3 -m http.server` from the repo root, then
 * open /web/).
 *
 * Data: fetches ../data/index.json (INDEX SCHEMA v1, built by the ingest
 * pipeline). If that 404s, falls back to ./sample-index.json — a small
 * hand-made fixture — and shows a visible "sample index" notice.
 *
 * Retrieval mirrors the Python core exactly:
 *   - Tokenisation: lowercase; split on anything not [a-z0-9_]; snake_case
 *     and camelCase identifiers also emit their sub-tokens alongside the
 *     whole token; tokens shorter than 2 chars and the stopword list below
 *     are dropped.
 *   - BM25 with k1 = 1.5, b = 0.75,
 *       idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))
 *   - TF-IDF cosine with sublinear tf (1 + ln tf) on both sides and
 *     idf(t) = ln((1 + N) / (1 + df)) + 1, document norms computed over
 *     each chunk's full term vector (identical to retrieval.py).
 *   - combined = 0.6 * (bm25 / max bm25 in result set) + 0.4 * cosine.
 *
 * Low confidence: because the BM25 part is normalised by the best hit, the
 * top result always scores >= 0.6, so a threshold on `combined` would be
 * meaningless. Confidence is judged on absolute signals instead — the set
 * is flagged low-confidence when the best cosine < 0.10 OR the top chunk
 * contains fewer than half of the distinct query terms. Closest matches
 * are still shown, labelled weak. (Constants identical to retrieval.py:
 * MIN_COSINE = 0.10, MIN_COVERAGE = 0.5.)
 */

const INDEX_URL = "../data/index.json";
const SAMPLE_URL = "sample-index.json";
const MAX_RESULTS = 10;
const K1 = 1.5;
const B = 0.75;
const W_BM25 = 0.6;
const W_COSINE = 0.4;
const LOW_COSINE = 0.10;      // best TF-IDF cosine below this => weak
const LOW_COVERAGE = 0.5;     // top chunk covering < half the query terms => weak
const TRUNCATE_AT = 700;      // chars of chunk text shown before "show more"

const STOPWORDS = new Set((
  "the,a,an,and,or,of,to,in,is,it,for,on,with,as,by,at,from,this,that,be,are," +
  "was,were,will,would,can,could,should,has,have,had,not,but,if,then,else,when," +
  "where,which,who,what,how,all,any,each,other,some,such,no,nor,only,own,same," +
  "so,than,too,very,just,into,over,after,before,between,through,during,out,up," +
  "down,about,against,below,above,under,again,further,once,here,there,why,am," +
  "do,does,did,doing,i,you,he,she,we,they,me,him,her,us,them,my,your,his,its," +
  "our,their"
).split(","));

const els = {
  form: document.getElementById("search-form"),
  input: document.getElementById("q"),
  button: document.getElementById("search-btn"),
  status: document.getElementById("status"),
  results: document.getElementById("results"),
  sampleNotice: document.getElementById("sample-notice"),
  breakdownToggle: document.getElementById("breakdown-toggle"),
  statRepos: document.getElementById("stat-repos"),
  statFiles: document.getElementById("stat-files"),
  statChunks: document.getElementById("stat-chunks"),
  statGenerated: document.getElementById("stat-generated"),
};

let index = null;        // parsed index.json
let usingSample = false;
let docNorms = [];       // TF-IDF vector norm per chunk, computed at load
let lastResults = [];    // last ranked results, for breakdown re-render

/* ------------------------------------------------------------------ */
/* Tokenisation — must match the Python side exactly.                  */
/* ------------------------------------------------------------------ */

function camelSplit(part) {
  return part
    .replace(/([a-z0-9])([A-Z])/g, "$1 $2")     // lower/digit -> Upper
    .replace(/([A-Z]+)([A-Z][a-z])/g, "$1 $2")  // acronym -> Word
    .split(" ");
}

function tokenize(text) {
  const tokens = [];
  const rawTokens = text.match(/[A-Za-z0-9_]+/g) || [];
  for (const raw of rawTokens) {
    // Whole token plus snake_case / camelCase sub-tokens, deduplicated
    // per occurrence so a plain word is not double-counted.
    const candidates = new Set([raw.toLowerCase()]);
    for (const part of raw.split("_")) {
      if (!part) continue;
      for (const sub of camelSplit(part)) candidates.add(sub.toLowerCase());
    }
    for (const tok of candidates) {
      if (tok.length >= 2 && !STOPWORDS.has(tok)) tokens.push(tok);
    }
  }
  return tokens;
}

/* ------------------------------------------------------------------ */
/* Index loading                                                       */
/* ------------------------------------------------------------------ */

function setStatus(html) {
  els.status.innerHTML = html;
}

function validateIndex(data) {
  if (!data || typeof data !== "object") return false;
  if (data.version !== 1) return false;
  if (!Array.isArray(data.chunks) || typeof data.df !== "object" || data.df === null) return false;
  return true;
}

async function fetchIndex(url, label) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(label + " returned HTTP " + res.status);

  // Stream the body so a ~15 MB real index shows download progress
  // instead of a frozen page.
  let text;
  if (res.body && res.body.getReader) {
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    const parts = [];
    let received = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      received += value.length;
      parts.push(decoder.decode(value, { stream: true }));
      setStatus('<span class="spinner"></span>Loading ' + label + "… " +
                (received / 1048576).toFixed(1) + " MB");
    }
    parts.push(decoder.decode());
    text = parts.join("");
  } else {
    text = await res.text();
  }

  setStatus('<span class="spinner"></span>Parsing ' + label + "…");
  // Yield once so the loading state actually paints before JSON.parse.
  await new Promise((r) => setTimeout(r, 0));
  const data = JSON.parse(text);
  if (!validateIndex(data)) throw new Error(label + " is not a valid index (schema v1)");
  return data;
}

function prepareIndex(data) {
  index = data;
  const n = data.chunks.length;
  // TF-IDF document norms over each chunk's full term vector.
  docNorms = data.chunks.map((chunk) => {
    let sum = 0;
    for (const term in chunk.tf) {
      const df = data.df[term] || 0;
      if (df === 0) continue;
      const w = (1 + Math.log(chunk.tf[term])) * (Math.log((1 + n) / (1 + df)) + 1);
      sum += w * w;
    }
    return Math.sqrt(sum);
  });

  const stats = data.stats || {};
  els.statRepos.textContent = fmtNum(stats.repos);
  els.statFiles.textContent = fmtNum(stats.files);
  els.statChunks.textContent = fmtNum(stats.chunks != null ? stats.chunks : n);
  els.statGenerated.textContent = data.generated ? String(data.generated).slice(0, 10) : "–";
  els.sampleNotice.hidden = !usingSample;
}

function fmtNum(v) {
  return typeof v === "number" ? v.toLocaleString("en-US") : "–";
}

async function loadIndex() {
  els.button.disabled = true;
  setStatus('<span class="spinner"></span>Loading index…');
  try {
    const real = await fetchIndex(INDEX_URL, "index");
    usingSample = false;
    prepareIndex(real);
  } catch (err) {
    try {
      const sample = await fetchIndex(SAMPLE_URL, "sample index");
      usingSample = true;
      prepareIndex(sample);
    } catch (sampleErr) {
      showError(err, sampleErr);
      return;
    }
  }
  els.button.disabled = false;
  const n = index.chunks.length;
  setStatus(fmtNum(n) + " chunks indexed" + (usingSample ? " (sample)" : "") + " — ask away.");

  const q = new URLSearchParams(location.search).get("q");
  if (q) {
    els.input.value = q;
    runSearch(q);
  } else {
    showEmptyState();
  }
}

function showError(err, sampleErr) {
  els.button.disabled = true;
  setStatus("Index failed to load.");
  els.results.innerHTML =
    '<div class="error-state">' +
    "<p><strong>Could not load the search index.</strong></p>" +
    "<p>Tried <code>../data/index.json</code> (" + escapeHtml(err.message) +
    ") and the fallback <code>web/sample-index.json</code> (" +
    escapeHtml(sampleErr.message) + ").</p>" +
    "<p>If you opened this file directly from disk, browsers block the fetch — " +
    "serve the repo root instead: <code>python3 -m http.server</code>, then open " +
    "<code>http://localhost:8000/web/</code>.</p>" +
    "</div>";
}

/* ------------------------------------------------------------------ */
/* Retrieval: BM25 + TF-IDF cosine                                     */
/* ------------------------------------------------------------------ */

function search(query) {
  const queryTokens = tokenize(query);
  const qtf = new Map();
  for (const t of queryTokens) qtf.set(t, (qtf.get(t) || 0) + 1);
  const terms = [...qtf.keys()];
  if (terms.length === 0) return { terms, results: [], lowConfidence: true, reason: "no-terms" };

  const n = index.chunks.length;
  const avgLen = index.avg_len || 1;

  // Per-term weights, computed once.
  const termInfo = terms.map((term) => {
    const df = index.df[term] || 0;
    return {
      term,
      df,
      bm25Idf: df ? Math.log(1 + (n - df + 0.5) / (df + 0.5)) : 0,
      tfidfIdf: df ? Math.log((1 + n) / (1 + df)) + 1 : 0,
      qWeight: 0, // filled below
    };
  });
  let qNormSq = 0;
  for (const info of termInfo) {
    info.qWeight = (1 + Math.log(qtf.get(info.term))) * info.tfidfIdf;
    qNormSq += info.qWeight * info.qWeight;
  }
  const qNorm = Math.sqrt(qNormSq);

  const scored = [];
  for (let i = 0; i < n; i++) {
    const chunk = index.chunks[i];
    let bm25 = 0;
    let dot = 0;
    const matched = [];
    for (const info of termInfo) {
      const tf = chunk.tf[info.term];
      if (!tf) continue;
      matched.push(info.term);
      bm25 += info.bm25Idf *
        (tf * (K1 + 1)) / (tf + K1 * (1 - B + B * (chunk.len / avgLen)));
      dot += info.qWeight * (1 + Math.log(tf)) * info.tfidfIdf;
    }
    if (matched.length === 0) continue;
    const cosine = qNorm > 0 && docNorms[i] > 0 ? dot / (qNorm * docNorms[i]) : 0;
    scored.push({ chunk, bm25, cosine, matched });
  }

  if (scored.length === 0) return { terms, results: [], lowConfidence: true, reason: "no-matches" };

  const maxBm25 = Math.max(...scored.map((s) => s.bm25));
  for (const s of scored) {
    s.normBm25 = maxBm25 > 0 ? s.bm25 / maxBm25 : 0;
    s.combined = W_BM25 * s.normBm25 + W_COSINE * s.cosine;
  }
  scored.sort((a, b) => b.combined - a.combined || b.cosine - a.cosine);
  const results = scored.slice(0, MAX_RESULTS);

  const top = results[0];
  const coverage = top.matched.length / terms.length;
  const lowConfidence = top.cosine < LOW_COSINE || coverage < LOW_COVERAGE;

  return { terms, results, lowConfidence, reason: lowConfidence ? "weak" : null, coverage };
}

/* ------------------------------------------------------------------ */
/* Rendering                                                           */
/* ------------------------------------------------------------------ */

function escapeHtml(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function highlight(escapedText, terms) {
  if (terms.length === 0) return escapedText;
  const pattern = terms
    .slice()
    .sort((a, b) => b.length - a.length)
    .map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"))
    .join("|");
  // Highlight whole words and snake_case sub-tokens, not substrings of
  // longer alphanumeric words (so "app" does not light up "application").
  const re = new RegExp("(?<![A-Za-z0-9])(" + pattern + ")(?![A-Za-z0-9])", "gi");
  return escapedText.replace(re, "<mark>$1</mark>");
}

function citationUrl(chunk) {
  const owner = index.owner || "Geltrax69";
  const branch = (index.branches && index.branches[chunk.repo]) || "main";
  const path = chunk.path.split("/").map(encodeURIComponent).join("/");
  return "https://github.com/" + encodeURIComponent(owner) + "/" +
    encodeURIComponent(chunk.repo) + "/blob/" + encodeURIComponent(branch) +
    "/" + path + "#L" + chunk.start + "-L" + chunk.end;
}

function breakdownHtml(r) {
  const bm25Part = W_BM25 * r.normBm25;
  const cosinePart = W_COSINE * r.cosine;
  return (
    '<div class="breakdown">' +
      '<div class="bar-row">' +
        '<span class="bar-label">BM25 × 0.6</span>' +
        '<span class="bar-track"><span class="bar-fill bm25" style="display:block;width:' +
          (r.normBm25 * 100).toFixed(1) + '%"></span></span>' +
        '<span class="bar-value">raw ' + r.bm25.toFixed(3) +
          " · norm " + r.normBm25.toFixed(3) +
          " · +" + bm25Part.toFixed(3) + "</span>" +
      "</div>" +
      '<div class="bar-row">' +
        '<span class="bar-label">TF-IDF cos × 0.4</span>' +
        '<span class="bar-track"><span class="bar-fill cosine" style="display:block;width:' +
          (Math.min(r.cosine, 1) * 100).toFixed(1) + '%"></span></span>' +
        '<span class="bar-value">cosine ' + r.cosine.toFixed(3) +
          " · +" + cosinePart.toFixed(3) + "</span>" +
      "</div>" +
      '<p class="breakdown-note">combined = 0.6 × ' + r.normBm25.toFixed(3) +
        " + 0.4 × " + r.cosine.toFixed(3) + " = <strong>" + r.combined.toFixed(3) +
        "</strong>. BM25 is normalised by the best BM25 in this result set; " +
        "cosine is absolute (0–1).</p>" +
    "</div>"
  );
}

function resultHtml(r, rank, terms, weak) {
  const c = r.chunk;
  const full = c.text || "";
  const truncated = full.length > TRUNCATE_AT;
  const shown = truncated ? full.slice(0, TRUNCATE_AT).trimEnd() + " …" : full;

  return (
    '<article class="result' + (weak ? " weak" : "") + '">' +
      '<div class="result-head">' +
        '<span class="rank">#' + rank + "</span>" +
        '<span class="repo">' + escapeHtml(c.repo) + "</span>" +
        '<span class="path">' + escapeHtml(c.path) + "</span>" +
        '<span class="lines">L' + c.start + "–L" + c.end + "</span>" +
        (c.lang ? '<span class="lang">' + escapeHtml(c.lang) + "</span>" : "") +
        (weak ? '<span class="weak-badge">weak match</span>' : "") +
        '<span class="combined" title="Combined score: 0.6 × normalised BM25 + 0.4 × TF-IDF cosine">' +
          r.combined.toFixed(3) + "</span>" +
      "</div>" +
      '<pre class="chunk-text" data-full="' + escapeHtml(full) + '">' +
        highlight(escapeHtml(shown), terms) + "</pre>" +
      (truncated
        ? '<button type="button" class="expand-btn">Show full chunk (' +
          full.length.toLocaleString("en-US") + " chars)</button>"
        : "") +
      '<div class="result-foot">' +
        '<a class="citation" href="' + citationUrl(c) + '" target="_blank" rel="noopener">' +
          "View on GitHub: " + escapeHtml(c.repo) + "/" + escapeHtml(c.path) +
          " L" + c.start + "–L" + c.end + " ↗</a>" +
        '<span class="matched">matched: ' +
          r.matched.map((t) => "<code>" + escapeHtml(t) + "</code>").join(" ") +
        "</span>" +
      "</div>" +
      (els.breakdownToggle.checked ? breakdownHtml(r) : "") +
    "</article>"
  );
}

function showEmptyState() {
  els.results.innerHTML =
    '<div class="empty-state">' +
    "<p><strong>Ask something, get source back.</strong></p>" +
    "<p>Results are the highest-ranked chunks of code and documentation, each linked to " +
    "the exact lines on GitHub. Try an example above, or name a repo, a file, a function " +
    "or a concept — identifiers work well because <code>snake_case</code> and " +
    "<code>camelCase</code> are split into searchable parts.</p>" +
    '<p class="hint">Keyboard: Enter to search, <kbd>/</kbd> to jump back to the search box.</p>' +
    "</div>";
}

function render(query, outcome) {
  const { terms, results, lowConfidence, reason } = outcome;
  lastResults = outcome;

  if (reason === "no-terms") {
    setStatus("No searchable terms in that query.");
    els.results.innerHTML =
      '<div class="empty-state"><p><strong>That query has no searchable terms</strong> — ' +
      "it was empty, or only stopwords and single letters. Try naming a repo, file, " +
      "function or concept.</p></div>";
    return;
  }

  if (results.length === 0) {
    setStatus("0 results for “" + query + "”");
    els.results.innerHTML =
      '<div class="low-confidence"><h2>The repos don’t seem to cover that.</h2>' +
      "<p>None of the indexed chunks contain " +
      terms.map((t) => "<code>" + escapeHtml(t) + "</code>").join(", ") +
      ". This is keyword retrieval, so try the words the code itself would use — " +
      "a repo name, a file name, or an identifier.</p></div>";
    return;
  }

  setStatus(results.length + (results.length === 1 ? " result" : " results") +
            " for “" + query + "”" + (usingSample ? " · sample index" : ""));

  let html = "";
  if (lowConfidence) {
    html +=
      '<div class="low-confidence"><h2>Low confidence — the repos don’t seem to cover this well.</h2>' +
      "<p>The closest matches are below, labelled weak. Best TF-IDF cosine " +
      results[0].cosine.toFixed(3) + " (threshold " + LOW_COSINE.toFixed(2) +
      "), top chunk contains " + results[0].matched.length + " of " + terms.length +
      " query terms. Treat these as starting points, not answers — or rephrase with " +
      "the vocabulary the code uses.</p></div>";
  }
  html += results.map((r, i) => resultHtml(r, i + 1, terms, lowConfidence)).join("");
  els.results.innerHTML = html;
}

/* ------------------------------------------------------------------ */
/* Wiring                                                              */
/* ------------------------------------------------------------------ */

function runSearch(query) {
  const q = query.trim();
  if (!index) return;
  if (!q) {
    setStatus(fmtNum(index.chunks.length) + " chunks indexed" +
              (usingSample ? " (sample)" : "") + " — ask away.");
    showEmptyState();
    return;
  }
  const outcome = search(q);
  render(q, outcome);
  const url = new URL(location.href);
  url.searchParams.set("q", q);
  history.replaceState(null, "", url);
}

els.form.addEventListener("submit", (e) => {
  e.preventDefault();
  runSearch(els.input.value);
});

document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    els.input.value = chip.textContent.trim();
    runSearch(els.input.value);
    els.input.focus();
  });
});

els.breakdownToggle.addEventListener("change", () => {
  // Re-render the current result set with/without breakdowns, keeping the query.
  if (lastResults && lastResults.results && lastResults.results.length) {
    render(els.input.value.trim(), lastResults);
  }
});

els.results.addEventListener("click", (e) => {
  const btn = e.target.closest(".expand-btn");
  if (!btn) return;
  const pre = btn.parentElement.querySelector(".chunk-text");
  const terms = lastResults && lastResults.terms ? lastResults.terms : [];
  pre.innerHTML = highlight(escapeHtml(pre.dataset.full), terms);
  btn.remove();
});

document.addEventListener("keydown", (e) => {
  if (e.key === "/" && !e.metaKey && !e.ctrlKey && !e.altKey) {
    const tag = document.activeElement && document.activeElement.tagName;
    if (tag !== "INPUT" && tag !== "TEXTAREA" && tag !== "SELECT") {
      e.preventDefault();
      els.input.focus();
      els.input.select();
    }
  }
});

loadIndex();
