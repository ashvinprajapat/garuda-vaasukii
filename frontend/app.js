/* =====================================================================
   GARUDA — Design Sheet #3 Complete Frontend Controller
   100% real backend integration (/status, /research/stream).
   No fake data, demo website, zero simulated progress.
   ===================================================================== */

const INTRO_KEY = "garuda_intro_v4";
const HISTORY_KEY = "garuda_history_v1";
const SAVED_KEY = "garuda_saved_v1";
const THEME_KEY = "garuda_theme_v1";

// Same-origin on localhost/Render; direct Render URL when deployed on Vercel.
const DEFAULT_RENDER_API = "https://garuda-vaasukii.onrender.com";
const API_BASE = (() => {
  if (window.GARUDA_API_BASE) return String(window.GARUDA_API_BASE).replace(/\/+$/, "");
  const host = window.location.hostname;
  if (host === "localhost" || host === "127.0.0.1" || host.endsWith(".onrender.com")) return "";
  return DEFAULT_RENDER_API;
})();
const apiUrl = (path) => `${API_BASE}${path}`;

// Map backend SSE stages to the 6-step horizontal stepper in Panel 2.
const STAGE_TO_STEP = {
  query_agent: 0,
  planner: 1,
  source_selection: 1,
  search_agent: 2,
  search_openalex: 2,
  search_crossref: 2,
  search_arxiv: 2,
  search_pubmed: 2,
  search_europe_pmc: 2,
  deduplication: 2,
  replanning: 2,
  extraction_agent: 3,
  relevance_agent: 3,
  source_quality_agent: 3,
  evidence_agent: 3,
  counter_evidence: 4,
  evidence_comparison_agent: 4,
  contradiction_agent: 4,
  verification_agent: 4,
  report_agent: 5,
  completed: 6,
};

const state = {
  currentView: "home",
  activeWsTab: "results",
  lastResult: null,
  lastQuery: "",
  timelineEvents: [],
  liveDbStats: {}, // provider -> { status, count }
  abortController: null,
  timerHandle: null,
  startedAt: 0,
  selectedSourceId: null,
  selectedClaimId: null,
  catFilter: "all",
  yearFilter: "all",
  providerFilter: "all",
  accessFilter: "all",
  searchQuery: "",
  claimLabelFilter: "all",
  compareSelectedIds: [],
  introActive: false,
  introBrandTimer: null,
  introEndTimer: null,
};

const $ = (id) => document.getElementById(id);

const CP1252_MAP = {
  "\x80": "€", "\x82": ",", "\x84": '"', "\x85": "…",
  "\x86": "†", "\x87": "‡", "\x89": "‰", "\x8b": "‹",
  "\x91": "’", "\x92": "’", "\x93": "“", "\x94": "”",
  "\x95": "•", "\x96": "–", "\x97": "—", "\x99": "™",
  "\x9b": "›", "\xa0": " ",
};

function sanitizeText(value) {
  return String(value ?? "")
    .replace(/[\x80-\x9f\xa0]/g, (ch) => CP1252_MAP[ch] ?? " ")
    .replace(/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/g, " ");
}

function esc(value) {
  return sanitizeText(value)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

function preferredSourceUrl(s) {
  const raw = String(s?.url || "").trim();
  if (raw && /^http:\/\/(?:dx\.)?doi\.org\//i.test(raw)) {
    return raw.replace(/^http:\/\/(?:dx\.)?doi\.org\//i, "https://doi.org/");
  }
  if (!raw && s?.doi) return `https://doi.org/${String(s.doi).trim()}`;
  return raw;
}

function truncateWord(text, maxLen = 175) {
  const s = sanitizeText(text).replace(/\s+/g, " ").trim();
  if (s.length <= maxLen) return s;
  const cut = s.slice(0, maxLen);
  const lastSpace = cut.lastIndexOf(" ");
  return (lastSpace > maxLen * 0.6 ? cut.slice(0, lastSpace) : cut).replace(/[,;:\s]+$/, "") + "…";
}

function safeHref(url) {
  try {
    const u = new URL(url);
    return u.protocol === "http:" || u.protocol === "https:" ? u.href : "#";
  } catch { return "#"; }
}

function showToast(msg) {
  const el = $("toast");
  if (!el) return;
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.add("hidden"), 2600);
}

async function copyText(text, okMsg) {
  try {
    await navigator.clipboard.writeText(text);
    showToast(okMsg);
  } catch {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand("copy"); showToast(okMsg); }
    catch { showToast("Copy blocked — please select and copy manually."); }
    ta.remove();
  }
}

/* ==================== THEME ==================== */
function applyTheme(theme) {
  const dark = theme === "dark";
  document.body.classList.toggle("theme-dark", dark);
  document.body.classList.toggle("theme-light", !dark);
  $("themeIconSun")?.classList.toggle("hidden", dark);
  $("themeIconMoon")?.classList.toggle("hidden", !dark);
  const metaTheme = $("themeColorMeta");
  if (metaTheme) metaTheme.setAttribute("content", dark ? "#120f0d" : "#fff8f0");
  try { localStorage.setItem(THEME_KEY, dark ? "dark" : "light"); } catch { /* ignore */ }
}

/* ==================== LOCAL STORAGE (REAL HISTORY & SAVED) ==================== */
function readStore(key) {
  try { return JSON.parse(localStorage.getItem(key) || "[]"); } catch { return []; }
}
function writeStore(key, arr) {
  try { localStorage.setItem(key, JSON.stringify(arr.slice(0, 15))); } catch { /* ignore */ }
}

function saveToHistory(data) {
  const q = data.question || state.lastQuery;
  if (!q) return;
  const list = readStore(HISTORY_KEY).filter((x) => x.question !== q);
  list.unshift({
    id: `${Date.now()}`,
    question: q,
    savedAt: new Date().toLocaleString(),
    mode: data.analysis_mode || "heuristic_fallback",
    sourcesCount: (data.sources || []).length,
    claimsCount: (data.verification?.verified_claims || []).length,
    data,
    timeline: [...state.timelineEvents],
  });
  writeStore(HISTORY_KEY, list);
}

function isCurrentReportSaved() {
  const q = state.lastResult?.question;
  if (!q) return false;
  return readStore(SAVED_KEY).some((x) => x.question === q);
}

function updateSaveReportBtn() {
  const btn = $("saveReportBtn");
  if (!btn) return;
  const saved = isCurrentReportSaved();
  btn.textContent = saved ? "Saved ✓" : "Save Report";
  btn.setAttribute("aria-pressed", saved ? "true" : "false");
}

function saveCurrentReport() {
  if (!state.lastResult) { showToast("Run a research query first."); return; }
  const q = state.lastResult.question;
  const list = readStore(SAVED_KEY).filter((x) => x.question !== q);
  list.unshift({
    id: `${Date.now()}`,
    question: q,
    savedAt: new Date().toLocaleString(),
    mode: state.lastResult.analysis_mode || "heuristic_fallback",
    sourcesCount: (state.lastResult.sources || []).length,
    data: state.lastResult,
    timeline: [...state.timelineEvents],
  });
  writeStore(SAVED_KEY, list);
  updateSaveReportBtn();
  showToast("Saved to Saved Reports!");
  if (state.currentView === "saved") renderArchive("savedGrid", SAVED_KEY, "No saved reports yet.", true);
}

function renderArchive(containerId, storeKey, emptyMsg, allowPdf) {
  const el = $(containerId);
  if (!el) return;
  const items = readStore(storeKey);
  if (!items.length) {
    el.innerHTML = `<div class="empty-state" style="grid-column:1/-1;">${esc(emptyMsg)}</div>`;
    return;
  }
  el.innerHTML = items.map((item, idx) => `
    <article class="card archive-card">
      <div class="badge-row">
        <span class="badge ${String(item.mode).startsWith("llm") ? "green" : "gold"}">${esc(item.mode)}</span>
        <span class="badge">${Number(item.sourcesCount || 0)} sources</span>
      </div>
      <h3>${esc(item.question)}</h3>
      <p>${esc(item.savedAt || "")}</p>
      <div class="archive-actions">
        <button type="button" class="btn-orange-research sm" data-open-idx="${idx}">Open Report</button>
        ${allowPdf ? `<button type="button" class="btn-outline-sm" data-pdf-idx="${idx}">PDF</button>` : ""}
        <button type="button" class="btn-outline-sm" data-del-idx="${idx}">Remove</button>
      </div>
    </article>
  `).join("");

  el.querySelectorAll("[data-open-idx]").forEach((btn) => btn.addEventListener("click", () => {
    const entry = items[Number(btn.dataset.openIdx)];
    if (!entry?.data) return;
    openSavedEntry(entry, "report");
  }));
  el.querySelectorAll("[data-pdf-idx]").forEach((btn) => btn.addEventListener("click", () => {
    const entry = items[Number(btn.dataset.pdfIdx)];
    if (!entry?.data) return;
    openSavedEntry(entry, "report");
    setTimeout(() => window.print(), 220);
  }));
  el.querySelectorAll("[data-del-idx]").forEach((btn) => btn.addEventListener("click", () => {
    writeStore(storeKey, items.filter((_, i) => i !== Number(btn.dataset.delIdx)));
    renderArchive(containerId, storeKey, emptyMsg, allowPdf);
    if (storeKey === SAVED_KEY) updateSaveReportBtn();
  }));
}

function openSavedEntry(entry, targetTab = "results") {
  state.lastResult = entry.data;
  state.lastQuery = entry.question;
  state.timelineEvents = entry.timeline || [];
  $("wsQueryInput").value = entry.question;
  switchView("research");
  renderResults(entry.data);
  activateWsTab(targetTab);
}

/* ==================== VIEW & TAB NAVIGATION ==================== */
function switchView(view) {
  state.currentView = view;
  ["home", "research", "history", "saved"].forEach((v) => {
    $(`view-${v}`)?.classList.toggle("hidden", v !== view);
  });
  document.querySelectorAll(".nav-pill[data-view], .mbn-item[data-view]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === view);
  });
  $("mobileMenu")?.classList.add("hidden");
  $("mobileMenuBtn")?.setAttribute("aria-expanded", "false");

  if (view === "history") renderArchive("historyGrid", HISTORY_KEY, "No real research searches saved in this browser yet.", false);
  if (view === "saved") renderArchive("savedGrid", SAVED_KEY, "No saved reports yet. Click 'Save Report' on any completed investigation.", true);
  if (view === "home") fetchEngineStatus();
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function activateWsTab(tab) {
  state.activeWsTab = tab;
  document.querySelectorAll(".ws-tab[data-wstab]").forEach((b) => b.classList.toggle("active", b.dataset.wstab === tab));
  document.querySelectorAll(".ws-panel").forEach((p) => p.classList.toggle("active", p.id === `panel-${tab}`));
  if (tab === "report") updateSaveReportBtn();
}

/* ==================== PRESERVED FULL-SCREEN INTRO VIDEO ==================== */
function cleanupIntroVideo() {
  const v = $("introVideo");
  if (!v) return;
  try { v.pause(); v.removeAttribute("src"); v.load(); } catch { /* ignore */ }
}

function finishIntro() {
  const curtain = $("introCurtain");
  if (!curtain || !state.introActive) return;
  state.introActive = false;
  clearTimeout(state.introBrandTimer);
  clearTimeout(state.introEndTimer);
  try { sessionStorage.setItem(INTRO_KEY, "1"); } catch { /* ignore */ }

  curtain.classList.add("is-leaving");
  document.body.classList.remove("intro-locked");
  setTimeout(() => {
    curtain.classList.add("hidden");
    curtain.classList.remove("is-leaving", "is-video-ready", "is-brand-visible");
    cleanupIntroVideo();
  }, 820);
}

function playCinemaIntro(force = false) {
  const curtain = $("introCurtain");
  const video = $("introVideo");
  if (!curtain || !video) return;
  const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reduced && !force) { curtain.classList.add("hidden"); return; }
  let seen = false;
  try { seen = sessionStorage.getItem(INTRO_KEY) === "1"; } catch { seen = false; }
  if (seen && !force) { curtain.classList.add("hidden"); return; }

  clearTimeout(state.introBrandTimer);
  clearTimeout(state.introEndTimer);
  state.introActive = true;
  document.body.classList.add("intro-locked");
  curtain.classList.remove("hidden", "is-leaving", "is-video-ready", "is-brand-visible");

  const src = video.getAttribute("data-src");
  if (src) { video.src = src; video.muted = true; video.currentTime = 0; }

  const showBrand = () => { if (state.introActive) curtain.classList.add("is-brand-visible"); };
  video.onloadeddata = () => { if (state.introActive) curtain.classList.add("is-video-ready"); };
  video.ontimeupdate = () => {
    if (state.introActive && video.duration && video.currentTime >= video.duration * 0.54) showBrand();
  };
  video.onended = () => { showBrand(); clearTimeout(state.introEndTimer); state.introEndTimer = setTimeout(finishIntro, 1250); };
  video.onerror = () => { showBrand(); clearTimeout(state.introEndTimer); state.introEndTimer = setTimeout(finishIntro, 1000); };

  state.introBrandTimer = setTimeout(showBrand, 3200);
  state.introEndTimer = setTimeout(finishIntro, 9200);
  const p = video.play();
  if (p && typeof p.catch === "function") p.catch(() => { showBrand(); state.introEndTimer = setTimeout(finishIntro, 1500); });
}

/* ==================== ENGINE STATUS ==================== */
async function fetchEngineStatus() {
  try {
    const res = await fetch(apiUrl("/status"));
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    const llm = data.llm || {};
    const online = llm.mode === "llm_assisted";
    const label = online ? `LLM: ${llm.active_provider}` : "Heuristic Mode";
    $("modeDot").classList.remove("online", "heuristic");
    $("modeDot").classList.add(online ? "online" : "heuristic");
    $("modeLabel").textContent = label;
    return data;
  } catch {
    $("modeLabel").textContent = "Offline";
    return null;
  }
}

async function openStatusModal() {
  $("statusModal").classList.remove("hidden");
  $("statusModalBody").innerHTML = `<p class="hint">Checking backend <code>/status</code>…</p>`;
  const data = await fetchEngineStatus();
  if (!data) {
    $("statusModalBody").innerHTML = `<div class="alert-box error"><div><strong>Backend unreachable</strong><p>${API_BASE ? `Could not reach <code>${esc(API_BASE)}</code>.` : "Start FastAPI backend with <code>uvicorn backend.main:app --reload</code>."}</p></div></div>`;
    return;
  }
  const llm = data.llm || {};
  const acad = data.academic_sources || [];
  $("statusModalBody").innerHTML = `
    <div style="margin-bottom:10px;"><span class="badge ${llm.mode === "llm_assisted" ? "green" : "gold"}">${esc(llm.mode === "llm_assisted" ? `LLM Assisted · ${llm.active_provider} (${llm.active_model})` : "Heuristic Mode")}</span></div>
    <p style="font-size:0.85rem;color:var(--text-2);">${esc(llm.note || "")}</p>
    ${acad.length ? `<div style="margin:12px 0;"><strong style="font-size:0.8rem;">Connected Academic Databases:</strong><div class="badge-row" style="margin-top:6px;">${acad.map((a) => `<span class="badge blue">${esc(a.name)}</span>`).join("")}</div></div>` : ""}
    ${(llm.configured_providers || []).map((p) => `
      <div class="provider-card">
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <strong>${esc(p.name)}</strong>
          ${p.configured ? `<span class="badge green">Configured</span>` : `<span class="badge">Not set</span>`}
        </div>
        <div style="font-size:0.76rem;color:var(--text-2);margin-top:3px;">Model: <code>${esc(p.model)}</code></div>
        <div style="font-size:0.74rem;color:var(--text-muted);">${esc(p.note)}</div>
      </div>`).join("")}
  `;
}

/* ==================== LIVE RESEARCH STREAMING (PANEL 2) ==================== */
function startTimer() {
  stopTimer();
  state.startedAt = performance.now();
  state.timerHandle = setInterval(() => {
    $("progressTimer").textContent = `${((performance.now() - state.startedAt) / 1000).toFixed(1)}s`;
  }, 150);
}
function stopTimer() { if (state.timerHandle) { clearInterval(state.timerHandle); state.timerHandle = null; } }

function updateStepper6(stage) {
  const stepIdx = STAGE_TO_STEP[stage];
  if (stepIdx === undefined) return;
  document.querySelectorAll("#stepper6 .st-node").forEach((node) => {
    const idx = Number(node.dataset.step);
    node.classList.remove("is-active", "is-done");
    if (stage === "completed" || idx < stepIdx) node.classList.add("is-done");
    else if (idx === stepIdx) node.classList.add("is-active");
  });
}

function renderLiveDbPills() {
  const entries = Object.entries(state.liveDbStats);
  $("liveDbPills").innerHTML = entries.map(([prov, info]) => {
    const cls = info.status === "completed" ? "green" : (info.status === "failed" ? "red" : "gold");
    const label = info.status === "completed" ? `${prov}: ${info.count}` : (info.status === "failed" ? `${prov}: failed` : `${prov}…`);
    return `<span class="badge ${cls}">${esc(label)}</span>`;
  }).join("");
}

function setSubmitDisabled(disabled) {
  $("heroSubmitBtn").disabled = disabled;
  $("wsSubmitBtn").disabled = disabled;
}

async function runResearch(question, maxSources, useLlm) {
  const q = (question || "").trim();
  if (q.length < 2) return;
  if (state.abortController) state.abortController.abort();
  state.abortController = new AbortController();
  state.lastQuery = q;
  state.timelineEvents = [];
  state.liveDbStats = {};

  switchView("research");
  $("wsQueryInput").value = q;
  $("errorBanner").classList.add("hidden");
  $("wsEmptyState").classList.add("hidden");
  $("wsResults").classList.add("hidden");
  $("wsProgress").classList.remove("hidden");
  $("progressSubtitle").textContent = `Investigating: "${q}"`;
  $("progressPct").textContent = "2%";
  $("progressFill").style.width = "2%";
  $("liveSourcesCount").textContent = "0";
  $("liveActivityFeed").innerHTML = "";
  $("liveDbPills").innerHTML = "";
  updateStepper6("query_agent");
  setSubmitDisabled(true);
  startTimer();

  try {
    const res = await fetch(apiUrl("/research/stream"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q, max_sources: Number(maxSources) || 8, use_llm: Boolean(useLlm) }),
      signal: state.abortController.signal,
    });
    if (!res.ok || !res.body) throw new Error(`Server returned HTTP ${res.status}`);

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let gotResult = false;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const chunks = buffer.split("\n\n");
      buffer = chunks.pop() || "";

      for (const chunk of chunks) {
        let evType = "message";
        const dataLines = [];
        for (const line of chunk.split("\n")) {
          if (line.startsWith(":")) continue;
          if (line.startsWith("event:")) evType = line.slice(6).trim();
          else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
        }
        if (!dataLines.length) continue;
        let payload;
        try { payload = JSON.parse(dataLines.join("\n")); } catch { continue; }
        if (evType === "progress") handleProgress(payload);
        else if (evType === "result") {
          gotResult = true;
          stopTimer();
          state.lastResult = payload;
          saveToHistory(payload);
          renderResults(payload);
          activateWsTab("results");
        } else if (evType === "error") throw new Error(payload.detail || "Research error");
      }
    }
    if (!gotResult) throw new Error("Stream ended before returning final results.");
  } catch (err) {
    if (err.name === "AbortError") {
      $("wsProgress").classList.add("hidden");
      if (state.lastResult) $("wsResults").classList.remove("hidden");
      else $("wsEmptyState").classList.remove("hidden");
      showToast("Research cancelled.");
      return;
    }
    stopTimer();
    $("wsProgress").classList.add("hidden");
    $("errorBanner").classList.remove("hidden");
    $("errorBannerText").textContent = err.message || "Unexpected error communicating with backend.";
    if (state.lastResult) $("wsResults").classList.remove("hidden");
    else $("wsEmptyState").classList.remove("hidden");
  } finally {
    setSubmitDisabled(false);
  }
}

function handleProgress(ev) {
  const pct = Math.max(0, Math.min(100, Number(ev.percent) || 0));
  const elapsed = `${((performance.now() - state.startedAt) / 1000).toFixed(1)}s`;
  const stage = ev.stage || "agent";
  const detail = ev.detail || ev.label || "";
  state.timelineEvents.push({ stage, label: ev.label || "", detail, elapsed });

  $("progressPct").textContent = `${pct}%`;
  $("progressFill").style.width = `${pct}%`;
  updateStepper6(stage);

  // Track real per-provider counts as real academic search SSE events arrive
  if (stage.startsWith("search_") && stage !== "search_agent") {
    const prov = stage.replace("search_", "");
    const returnedMatch = detail.match(/returned\s+(\d+)\s+record/i);
    if (returnedMatch) {
      const prev = state.liveDbStats[prov]?.count || 0;
      state.liveDbStats[prov] = { status: "completed", count: prev + Number(returnedMatch[1]) };
    } else if (/failed/i.test(detail)) {
      state.liveDbStats[prov] = { status: "failed", count: state.liveDbStats[prov]?.count || 0 };
    } else if (!state.liveDbStats[prov]) {
      state.liveDbStats[prov] = { status: "running", count: 0 };
    }
    const totalLive = Object.values(state.liveDbStats).reduce((acc, p) => acc + (p.count || 0), 0);
    if (totalLive > 0) $("liveSourcesCount").textContent = String(totalLive);
    renderLiveDbPills();
  }

  const row = document.createElement("div");
  row.className = "act-row";
  row.innerHTML = `<span>${esc(detail)}</span><span class="act-time">${esc(elapsed)}</span>`;
  $("liveActivityFeed").appendChild(row);
  $("liveActivityFeed").scrollTop = $("liveActivityFeed").scrollHeight;
}

/* ==================== HELPERS ==================== */
function labelColor(label) {
  if (label === "Supported") return "green";
  if (label === "Partially Supported") return "blue";
  if (label === "Conflicting" || label === "Unsupported") return "red";
  return "gold";
}

function sourceStatusBadge(s) {
  if (s.credibility?.retraction_status === "retracted") return ["Retracted", "red"];
  if (s.source_category === "A") return ["Verified", "green"];
  if (s.source_category === "B") return ["Preprint", "gold"];
  if (s.source_category === "C") return ["Report", "blue"];
  return ["Repository", "blue"];
}

function formatApaCitation(s) {
  const authors = Array.isArray(s.authors) && s.authors.length
    ? (s.authors.slice(0, 4).join(", ") + (s.authors.length > 4 ? " et al." : ""))
    : (s.author || "Unknown author(s)");
  const year = s.publication_year || (s.published_date ? String(s.published_date).slice(0, 4) : "n.d.");
  const venue = s.journal || s.publisher || s.domain || "Repository";
  const idPart = s.doi ? ` https://doi.org/${s.doi}` : (preferredSourceUrl(s) ? ` ${preferredSourceUrl(s)}` : "");
  return `${authors} (${year}). ${s.title || "Untitled"}. ${venue}.${idPart}`;
}

function extractSection(md, regex) {
  const m = (md || "").match(regex);
  return m ? m[1].trim() : "";
}

function headingAnchorId(title) {
  const low = title.toLowerCase();
  if (low.includes("executive summary")) return "sec-exec";
  if (low.includes("key findings")) return "sec-findings";
  if (low.includes("overall answer")) return "sec-analysis";
  if (low.includes("matrix")) return "sec-matrix";
  if (low.includes("contradiction")) return "sec-conflicts";
  if (low.includes("important note") || low.includes("gap")) return "sec-gaps";
  if (low.includes("sources") || low.includes("citation") || low.includes("reference")) return "sec-refs";
  return "";
}

function renderMarkdownSafe(md, citationsById) {
  let html = esc(md || "");
  html = html.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
  html = html.replace(/\[(S\d+)\]/g, (_m, sid) => {
    const info = citationsById[sid];
    return `<a href="#source-${sid}" class="cite-pill" data-cite-id="${sid}" title="${esc(info ? info.title : sid)}">${sid}</a>`;
  });
  html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");

  const out = [];
  let inList = false;
  let tableRows = [];
  const flushTable = () => {
    if (!tableRows.length) return;
    const isSep = (r) => r.every((c) => /^:?-{2,}:?$/.test(c.trim()));
    const bodyRows = tableRows.filter((r, i) => !(i === 1 && isSep(r)));
    const head = bodyRows[0] || [];
    const rest = bodyRows.slice(1);
    out.push(`<p class="mobile-swipe-hint">&larr; Swipe table to see all columns &rarr;</p><div class="table-scroll" style="margin:6px 0 12px;"><table class="telemetry-table">${head.length ? `<thead><tr>${head.map((c) => `<th>${c.trim()}</th>`).join("")}</tr></thead>` : ""}${rest.length ? `<tbody>${rest.map((r) => `<tr>${r.map((c) => `<td>${c.trim()}</td>`).join("")}</tr>`).join("")}</tbody>` : ""}</table></div>`);
    tableRows = [];
  };

  for (const line of html.split("\n")) {
    const t = line.trim();
    if (t.startsWith("|") && t.endsWith("|") && t.split("|").length >= 4) {
      if (inList) { out.push("</ul>"); inList = false; }
      tableRows.push(t.slice(1, -1).split("|"));
      continue;
    }
    flushTable();
    if (!t) { if (inList) { out.push("</ul>"); inList = false; } continue; }
    if (t === "---") { if (inList) { out.push("</ul>"); inList = false; } out.push("<hr>"); }
    else if (t.startsWith("### ")) { if (inList) { out.push("</ul>"); inList = false; } out.push(`<h3>${t.slice(4)}</h3>`); }
    else if (t.startsWith("## ")) {
      if (inList) { out.push("</ul>"); inList = false; }
      const title = t.slice(3);
      const aid = headingAnchorId(title);
      out.push(`<h2${aid ? ` id="${aid}"` : ""}>${title}</h2>`);
    }
    else if (t.startsWith("# ")) { if (inList) { out.push("</ul>"); inList = false; } out.push(`<h1>${t.slice(2)}</h1>`); }
    else if (t.startsWith("&gt; ")) { if (inList) { out.push("</ul>"); inList = false; } out.push(`<blockquote>${t.slice(5)}</blockquote>`); }
    else if (/^[-*]\s+/.test(t)) { if (!inList) { out.push("<ul>"); inList = true; } out.push(`<li>${t.replace(/^[-*]\s+/, "")}</li>`); }
    else { if (inList) { out.push("</ul>"); inList = false; } out.push(`<p>${t}</p>`); }
  }
  flushTable();
  if (inList) out.push("</ul>");
  return out.join("\n");
}

function wireCiteLinks(el) {
  el.querySelectorAll("[data-cite-id]").forEach((a) => {
    a.addEventListener("click", (e) => {
      e.preventDefault();
      const sid = a.dataset.citeId;
      activateWsTab("results");
      state.selectedSourceId = sid;
      state.selectedClaimId = null;
      renderPaperList();
      renderEvidenceCheckPanel();
      const card = document.getElementById(`source-${sid}`);
      if (card) requestAnimationFrame(() => card.scrollIntoView({ behavior: "smooth", block: "center" }));
    });
  });
}

/* ==================== RENDER COMPLETED RESULTS ==================== */
function renderResults(data) {
  $("wsEmptyState").classList.add("hidden");
  $("wsProgress").classList.add("hidden");
  $("wsResults").classList.remove("hidden");

  const sources = data.sources || [];
  const claims = data.verification?.verified_claims || [];
  const contra = data.contradictions || {};
  const sum = data.search_summary || {};
  const reportObj = data.final_report || {};
  const fullMd = reportObj.report || "";
  const citationsById = {};
  (reportObj.citations || []).forEach((c) => (citationsById[c.source_id] = c));

  // Tab header & badges
  $("tabSourcesCount").textContent = String(sources.length);
  const usedNames = Array.from(new Set((data.llm_usage?.providers_used || []).map((p) => String(p).split(":")[0]).filter(Boolean)));
  const modeBadgeText = data.analysis_mode === "llm_assisted"
    ? `LLM · ${usedNames.join(" + ") || "active"}`
    : "Heuristic Mode";
  $("resultsMetaBadges").innerHTML = `
    <span class="badge ${data.analysis_mode === "llm_assisted" ? "green" : "gold"}">${esc(modeBadgeText)}</span>
    <span class="badge">${esc(data.elapsed_seconds)}s</span>
    <span class="badge blue">${claims.length} claims</span>
    ${(contra.total_pairs_flagged || 0) > 0 ? `<span class="badge red">${contra.total_pairs_flagged} conflicts</span>` : ""}
  `;

  // Category sidebar counts (100% real)
  const cntA = sources.filter((s) => s.source_category === "A").length;
  const cntB = sources.filter((s) => s.source_category === "B").length;
  const cntC = sources.filter((s) => s.source_category === "C").length;
  const cntOther = sources.length - cntA - cntB - cntC;
  $("cntAll").textContent = `(${sources.length})`;
  $("cntA").textContent = `(${cntA})`;
  $("cntB").textContent = `(${cntB})`;
  $("cntC").textContent = `(${cntC})`;
  $("cntOther").textContent = `(${cntOther})`;

  // Dynamic Year & Database dropdowns
  const years = Array.from(new Set(sources.map((s) => s.publication_year || (s.published_date ? Number(String(s.published_date).slice(0, 4)) : null)).filter(Boolean))).sort((a, b) => b - a);
  $("yearFilter").innerHTML = `<option value="all">All Years</option>` + years.map((y) => `<option value="${y}">${y}</option>`).join("");

  const provs = Array.from(new Set(sources.flatMap((s) => (s.providers && s.providers.length ? s.providers : [s.provider]).filter(Boolean)))).sort();
  $("providerFilter").innerHTML = `<option value="all">All Databases</option>` + provs.map((p) => `<option value="${esc(p)}">${esc(p)}</option>`).join("");

  // Coverage inline pills
  const acadEntries = Object.values(data.academic_providers || {});
  $("inlineCoverageStrip").innerHTML = acadEntries.map((p) => {
    const cls = p.status === "completed" ? "green" : (p.status === "partial" ? "gold" : "red");
    return `<span class="badge ${cls}">${esc(p.display_name || p.provider)}: ${Number(p.records_returned || 0)}</span>`;
  }).join("") + `<span class="badge">${Number(sum.duplicates_removed || 0)} duplicates merged</span>`;

  // Reset filters cleanly
  state.catFilter = "all";
  state.yearFilter = "all";
  state.providerFilter = "all";
  state.accessFilter = "all";
  state.searchQuery = "";
  state.claimLabelFilter = "all";
  state.selectedSourceId = sources[0]?.source_id || null;
  state.selectedClaimId = null;
  state.compareSelectedIds = sources.slice(0, 4).map((s) => s.source_id);
  $("sourceSearchInput").value = "";
  $("claimLabelFilter").value = "all";
  document.querySelectorAll("#catFilterList .cat-row").forEach((b) => b.classList.toggle("active", b.dataset.cat === "all"));

  renderPaperList();
  renderEvidenceCheckPanel();
  renderFinalReport(data, fullMd, citationsById);
  renderSourceComparison(sources, claims);
  renderActivityAndCoverage(data);
}

function getFilteredSources() {
  const sources = state.lastResult?.sources || [];
  const q = (state.searchQuery || "").trim().toLowerCase();
  return sources.filter((s) => {
    if (state.catFilter === "other") {
      if (["A", "B", "C"].includes(s.source_category)) return false;
    } else if (state.catFilter !== "all" && s.source_category !== state.catFilter) return false;

    if (state.yearFilter !== "all") {
      const sy = String(s.publication_year || (s.published_date ? String(s.published_date).slice(0, 4) : ""));
      if (sy !== state.yearFilter) return false;
    }
    if (state.providerFilter !== "all") {
      const provs = s.providers && s.providers.length ? s.providers : [s.provider];
      if (!provs.includes(state.providerFilter)) return false;
    }
    if (state.accessFilter === "full_text" && !String(s.content_access || "").startsWith("full_text")) return false;
    if (state.accessFilter === "abstract_only" && s.content_access !== "abstract_only") return false;

    if (q) {
      const hay = `${s.title || ""} ${(s.authors || []).join(" ")} ${s.journal || ""} ${s.doi || ""} ${s.abstract || ""}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
}

function renderPaperList() {
  const list = getFilteredSources();
  const container = $("resultsPaperList");
  if (!list.length) {
    container.innerHTML = `<div class="empty-state">No sources match your active filters.</div>`;
    return;
  }
  container.innerHTML = list.map((s) => {
    const [stText, stColor] = sourceStatusBadge(s);
    const selected = state.selectedSourceId === s.source_id;
    const provs = (s.providers && s.providers.length ? s.providers : [s.provider]).filter(Boolean);
    const authors = (s.authors && s.authors.length)
      ? (s.authors.slice(0, 3).join(", ") + (s.authors.length > 3 ? " et al." : ""))
      : (s.author || "Authors not listed");
    const year = s.publication_year || (s.published_date ? String(s.published_date).slice(0, 4) : "n.d.");
    const venue = s.journal || s.publisher || s.domain || "";
    const accessLabel = s.content_access === "abstract_only" ? "Abstract only" : (String(s.content_access || "").startsWith("full_text") ? "Full text" : "Metadata");
    const excerpt = (s.abstract || s.excerpt || s.snippet || "").slice(0, 210);
    const citeStr = formatApaCitation(s);

    return `<article class="r-paper-card ${selected ? "is-selected" : ""}" id="source-${esc(s.source_id)}" data-select-sid="${esc(s.source_id)}">
      <div class="rp-top">
        <h3 class="rp-title">${esc(s.title)}</h3>
        <span class="badge ${stColor}">${esc(stText)}</span>
      </div>
      <div class="rp-meta">Authors: ${esc(authors)} &middot; <strong>${esc(year)}</strong> &middot; ${esc(venue)}</div>
      <div class="badge-row" style="margin-bottom:6px;">
        <span class="badge orange">${esc(s.source_id)}</span>
        ${provs.map((p) => `<span class="badge blue">${esc(p)}</span>`).join("")}
        <span class="badge">${esc(accessLabel)}</span>
        ${s.discovery_role === "counter_evidence" ? `<span class="badge gold">Counter-evidence</span>` : ""}
      </div>
      ${excerpt ? `<p class="rp-excerpt">${esc(excerpt)}${(s.abstract || "").length > 210 ? "…" : ""}</p>` : `<p class="rp-excerpt" style="color:var(--text-muted);">No abstract deposited by upstream provider.</p>`}
      <div class="rp-foot">
        <span style="font-size:0.74rem;color:var(--text-muted);">${s.doi ? `DOI: <a href="${safeHref(`https://doi.org/${s.doi}`)}" target="_blank" rel="noopener noreferrer">${esc(s.doi)}</a>` : esc(s.domain || "")}</span>
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          <button type="button" class="btn-tiny mobile-jump-ev" data-jump-ev="${esc(s.source_id)}">Check Evidence &darr;</button>
          <button type="button" class="btn-tiny" data-copy-cite="${esc(citeStr)}">Copy Citation</button>
          <a class="btn-tiny" href="${safeHref(preferredSourceUrl(s))}" target="_blank" rel="noopener noreferrer">View Source &rarr;</a>
        </div>
      </div>
    </article>`;
  }).join("");

  container.querySelectorAll("[data-select-sid]").forEach((card) => {
    card.addEventListener("click", (e) => {
      if (e.target.closest("a, button")) return;
      state.selectedSourceId = card.dataset.selectSid;
      state.selectedClaimId = null;
      renderPaperList();
      renderEvidenceCheckPanel();
    });
  });
  container.querySelectorAll("[data-copy-cite]").forEach((btn) => {
    btn.addEventListener("click", (e) => { e.stopPropagation(); copyText(btn.dataset.copyCite, "Citation copied!"); });
  });
  container.querySelectorAll("[data-jump-ev]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      state.selectedSourceId = btn.dataset.jumpEv;
      state.selectedClaimId = null;
      renderPaperList();
      renderEvidenceCheckPanel();
      $("evidenceCheckPane")?.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  });

  const rejected = state.lastResult?.relevance_analysis?.rejected_sources || [];
  const failed = state.lastResult?.failed_sources || [];
  if (rejected.length) {
    $("rejectedSourcesWrap").classList.remove("hidden");
    $("rejectedSourcesWrap").innerHTML = `<details class="drawer-box"><summary>Filtered irrelevant/thin (${rejected.length})</summary><ul style="margin:6px 0 0;padding-left:18px;">${rejected.map((r) => `<li><a href="${safeHref(r.url)}" target="_blank" rel="noopener noreferrer">${esc(r.title)}</a> — ${esc(r.reason)}</li>`).join("")}</ul></details>`;
  } else $("rejectedSourcesWrap").classList.add("hidden");
  if (failed.length) {
    $("failedSourcesWrap").classList.remove("hidden");
    $("failedSourcesWrap").innerHTML = `<details class="drawer-box"><summary>Blocked or metadata-only skipped (${failed.length})</summary><ul style="margin:6px 0 0;padding-left:18px;">${failed.map((f) => `<li><strong>${esc(f.title || f.url)}</strong> — <code>${esc(f.reason)}</code></li>`).join("")}</ul></details>`;
  } else $("failedSourcesWrap").classList.add("hidden");
}

function renderEvidenceCheckPanel() {
  const body = $("evidenceDetailBody");
  const allClaims = state.lastResult?.verification?.verified_claims || [];
  if (!allClaims.length) {
    body.innerHTML = `<div class="empty-state">No extracted claims available to inspect.</div>`;
    return;
  }

  let pool = allClaims;
  if (state.claimLabelFilter !== "all") {
    pool = pool.filter((c) => (c.verification_label || "Insufficient Evidence") === state.claimLabelFilter);
  }
  const sourcePool = state.selectedSourceId
    ? pool.filter((c) => c.source_id === state.selectedSourceId)
    : pool;
  const activeList = sourcePool.length ? sourcePool : pool;

  if (!activeList.length) {
    body.innerHTML = `<div class="empty-state">No claims match "${esc(state.claimLabelFilter)}".</div>`;
    return;
  }

  const activeClaim = activeList.find((c) => c.claim_id === state.selectedClaimId) || activeList[0];
  state.selectedClaimId = activeClaim.claim_id;
  const label = activeClaim.verification_label || "Insufficient Evidence";
  const color = labelColor(label);
  const pub = activeClaim.publication_details || {};
  const conflicts = Array.isArray(activeClaim.conflicts) ? activeClaim.conflicts : [];
  const citeText = formatApaCitation({
    authors: pub.authors, journal: pub.journal, publisher: pub.publisher,
    publication_year: pub.publication_year, published_date: activeClaim.published_date,
    title: activeClaim.source_title, doi: pub.doi, url: activeClaim.source_url, domain: activeClaim.source_domain,
  });

  const related = activeList.filter((c) => c.claim_id !== activeClaim.claim_id).slice(0, 6);

  body.innerHTML = `
    <div class="badge-row">
      <span class="badge ${color}">${esc(label)}</span>
      <span class="badge">${activeClaim.citation_valid === false ? "Passage unconfirmed" : "Passage verified"}</span>
      ${pub.provider ? `<span class="badge blue">${esc(pub.provider)}</span>` : ""}
    </div>
    <p class="ev-claim-title">Claim: ${esc(activeClaim.claim)}</p>
    <div class="ev-box support">
      <strong>Supporting Evidence</strong>
      "${esc(activeClaim.supporting_passage || activeClaim.claim)}"
      <div style="margin-top:6px;font-size:0.75rem;opacity:0.9;">&mdash; [${esc(activeClaim.source_id)}] ${esc(activeClaim.source_title || activeClaim.source_domain)} (${esc(pub.publication_year || activeClaim.published_date || "n.d.")})</div>
    </div>
    ${conflicts.length ? conflicts.slice(0, 2).map((cf) => `<div class="ev-box oppose">
      <strong>Conflicting / Opposing Finding</strong>
      "${esc(cf.against_claim || "")}"
      <div style="margin-top:5px;font-size:0.74rem;">${esc(cf.reason || "")}</div>
      ${cf.against_source ? `<a class="btn-tiny" href="${safeHref(cf.against_source)}" target="_blank" rel="noopener noreferrer" style="margin-top:6px;">Open opposing source &rarr;</a>` : ""}
    </div>`).join("") : ""}
    <p style="font-size:0.77rem;color:var(--text-muted);margin:0 0 8px;">${esc(activeClaim.reason || "")}</p>
    <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:12px;">
      <a class="btn-tiny" href="${safeHref(activeClaim.source_url)}" target="_blank" rel="noopener noreferrer">Open Paper &rarr;</a>
      <button type="button" class="btn-tiny" id="evCopyCiteBtn">Copy Citation</button>
    </div>
    ${related.length ? `<details open><summary style="font-size:0.82rem;font-weight:700;cursor:pointer;">Related Findings (${related.length})</summary>
      <div class="ev-related-list">${related.map((rc) => `<button type="button" class="ev-rel-btn" data-pick-cid="${esc(rc.claim_id)}"><strong>${esc(rc.verification_label || "")}</strong> &middot; ${esc(rc.claim.slice(0, 96))}${rc.claim.length > 96 ? "…" : ""}</button>`).join("")}</div>
    </details>` : ""}
  `;

  $("evCopyCiteBtn")?.addEventListener("click", () => copyText(citeText, "Citation copied!"));
  body.querySelectorAll("[data-pick-cid]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.selectedClaimId = btn.dataset.pickCid;
      renderEvidenceCheckPanel();
    });
  });
}

function renderEvidenceBarChart(labelCounts) {
  const rows = [
    { key: "Supported", short: "Supp.", color: "#f47a20" },
    { key: "Partially Supported", short: "Partial", color: "#f59e42" },
    { key: "Conflicting", short: "Confl.", color: "#dc2626" },
    { key: "Insufficient Evidence", short: "Insuff.", color: "#d99a32" },
    { key: "Unsupported", short: "Unsupp.", color: "#9a8a7b" },
  ];
  const vals = rows.map((r) => Number(labelCounts?.[r.key] || 0));
  const maxVal = Math.max(1, ...vals);
  const w = 230, h = 136, base = 108, barW = 28, gap = 14, startX = 16;

  const bars = rows.map((r, i) => {
    const v = vals[i];
    const bh = Math.max(v > 0 ? 6 : 2, Math.round((v / maxVal) * 78));
    const x = startX + i * (barW + gap);
    const y = base - bh;
    return `<rect x="${x}" y="${y}" width="${barW}" height="${bh}" rx="4" fill="${r.color}" opacity="${v > 0 ? 1 : 0.28}"/>
      <text x="${x + barW / 2}" y="${y - 5}" text-anchor="middle" font-size="10" font-weight="700" fill="var(--text)">${v}</text>
      <text x="${x + barW / 2}" y="${base + 14}" text-anchor="middle" font-size="9" fill="var(--text-muted)">${r.short}</text>`;
  }).join("");

  $("evidenceBarChart").innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%" role="img" aria-label="Real claim verification distribution">
    <line x1="10" y1="${base}" x2="${w - 10}" y2="${base}" stroke="var(--border)" stroke-width="1"/>
    ${bars}
  </svg>`;
}

function renderFinalReport(data, fullMd, citationsById) {
  const reportObj = data.final_report || {};
  $("reportQuestionLine").textContent = data.question || "";
  $("reportModeNote").textContent = `Generated in ${reportObj.analysis_mode || data.analysis_mode} · ${(data.sources || []).length} sources · ${(data.verification?.verified_claims || []).length} claims · Inline [S#] citations validated.`;

  const execMd = extractSection(fullMd, /##\s*1\.\s*Executive Summary\s*\n([\s\S]*?)(?=\n##\s|$)/i) || data.verification?.reason || "";
  $("sec-exec").innerHTML = `<h2>1. Executive Summary</h2>${renderMarkdownSafe(execMd, citationsById)}`;
  wireCiteLinks($("sec-exec"));

  renderEvidenceBarChart(data.verification?.label_counts || {});

  const gaps = reportObj.overall_answer?.important_notes || [];
  const gapsBox = $("sec-gaps-callout");
  if (gaps.length && gapsBox) {
    gapsBox.classList.remove("hidden");
    gapsBox.innerHTML = `<h3>Research Gaps &amp; What Could Not Be Verified</h3><ul>${gaps.map((g) => `<li>${renderMarkdownSafe(g, citationsById).replace(/^<p>|<\/p>$/g, "")}</li>`).join("")}</ul>`;
    wireCiteLinks(gapsBox);
  } else if (gapsBox) gapsBox.classList.add("hidden");

  // Reset TOC highlight cleanly to Executive Summary on render/reopen.
  document.querySelectorAll(".toc-link").forEach((b) => b.classList.toggle("active", b.dataset.toc === "sec-exec"));
  updateSaveReportBtn();

  // Render full report minus duplicated # title & ## 1. Executive Summary
  const trimmedMd = fullMd
    .replace(/^#\s+GARUDA Research Report\s*\n+/i, "")
    .replace(/\*\*Research Question:\*\*[^\n]*\n?/i, "")
    .replace(/##\s*1\.\s*Executive Summary\s*\n[\s\S]*?(?=\n##\s|$)/i, "");
  $("reportBody").innerHTML = renderMarkdownSafe(trimmedMd, citationsById);
  wireCiteLinks($("reportBody"));

  $("reportLimitsList").innerHTML = (data.limitations || []).map((l) => `<li>${esc(l)}</li>`).join("");
}

function extractDim(text, patterns, fallback, skipRe = null) {
  const t = sanitizeText(text || "");
  for (const re of patterns) {
    const flags = re.flags.includes("g") ? re.flags : `${re.flags}g`;
    const matches = t.matchAll(new RegExp(re.source, flags));
    for (const m of matches) {
      const val = (m && m[0] ? m[0].trim() : "");
      if (!val) continue;
      if (skipRe && skipRe.test(val)) continue;
      return truncateWord(val, 175);
    }
  }
  return fallback;
}

function renderSourceComparison(sources, claims) {
  const picker = $("comparePicker");
  const wrap = $("compareTableWrap");
  if (!sources.length) { picker.innerHTML = ""; wrap.innerHTML = `<div class="empty-state">No sources available to compare.</div>`; return; }

  picker.innerHTML = sources.map((s) => {
    const checked = state.compareSelectedIds.includes(s.source_id);
    return `<label class="compare-chip"><input type="checkbox" value="${esc(s.source_id)}" ${checked ? "checked" : ""}/> <strong>${esc(s.source_id)}</strong> ${esc((s.title || "").slice(0, 28))}${(s.title || "").length > 28 ? "…" : ""}</label>`;
  }).join("");
  picker.querySelectorAll("input[type='checkbox']").forEach((cb) => cb.addEventListener("change", () => {
    if (cb.checked && !state.compareSelectedIds.includes(cb.value)) state.compareSelectedIds.push(cb.value);
    else if (!cb.checked) state.compareSelectedIds = state.compareSelectedIds.filter((id) => id !== cb.value);
    renderSourceComparison(sources, claims);
  }));

  const sel = sources.filter((s) => state.compareSelectedIds.includes(s.source_id));
  if (!sel.length) { wrap.innerHTML = `<div class="empty-state">Select at least one paper above.</div>`; return; }

  const firstClaim = {};
  claims.forEach((c) => { if (!firstClaim[c.source_id]) firstClaim[c.source_id] = c.claim; });
  const cols = sel.map((s) => {
    const abs = s.abstract || s.excerpt || "";
    const lims = [];
    if (s.content_access === "abstract_only") lims.push("Abstract only (full text not open-access).");
    if (s.credibility?.peer_review_status === "preprint_not_peer_reviewed") lims.push("Preprint — not peer-reviewed.");
    if (s.credibility?.retraction_status === "retracted") lims.push("RETRACTED.");
    const al = extractDim(abs, [/(?:limitation(?:s)?|however|cannot establish)[^.?!]{8,130}\./i], "");
    if (al) lims.push(al);
    return {
      sid: s.source_id, title: s.title, url: preferredSourceUrl(s),
      year: s.publication_year || s.published_date || "Unknown",
      objective: extractDim(abs, [
        /(?:(?:the\s+)?(?:purpose|objective|aim)\s+of\s+this\s+(?:study|paper|research|review)[^.?!]{10,165}\.)/i,
        /(?:this\s+(?:study|paper|research|review|article)\s+(?:aims?|aimed|examines?|examined|investigates?|investigated|explores?|explored|evaluates?|evaluated|assesses?|assessed|analyzes?|analyzed|sought)[^.?!]{10,165}\.)/i,
        /(?:we\s+(?:aim(?:ed)?|examine[d]?|investigate[d]?|explore[d]?|evaluate[d]?|assess(?:ed)?)[^.?!]{10,165}\.)/i,
      ], "Not stated in abstract"),
      sample: extractDim(abs, [
        /\b(?:n\s*=\s*(?:\d{1,3}(?:[\s,]\d{3})+|\d+)|(?:\d{1,3}(?:[\s,]\d{3})+|\d{2,6})\s+(?:university\s+|college\s+|undergraduate\s+|graduate\s+|medical\s+|school\s+)?(?:students?|participants?|respondents?|patients?|subjects?|deaths?|adults?))\b[^.?!]*[.?!]?/i,
        /(?:sample\s+of|surveyed|recruited|cohort\s+of)[^.?!]*[.?!]/i,
      ], "Not specified in abstract", /\b(?:limitation|generalizab|small sample)\b/i),
      method: extractDim(abs, [
        /\b(?:systematic review|meta-analysis|randomized controlled trial|longitudinal|cross-sectional|questionnaire|online survey|survey|regression|factor analysis|qualitative|quantitative|mixed-methods?|experimental)\b[^.?!]*[.?!]?/i,
      ], "Not stated in abstract"),
      finding: truncateWord(firstClaim[s.source_id] || (abs || "No finding extracted."), 175),
      limits: lims.join(" ") || "None explicitly noted.",
    };
  });
  const head = `<tr><th>Dimension</th>${cols.map((c) => `<th><a href="${safeHref(c.url)}" target="_blank" rel="noopener noreferrer">${esc(c.sid)}: ${esc(truncateWord(c.title || "", 48))}</a></th>`).join("")}</tr>`;
  const row = (lbl, key) => `<tr><td class="dim-col">${lbl}</td>${cols.map((c) => `<td>${esc(c[key])}</td>`).join("")}</tr>`;
  wrap.innerHTML = `<p class="mobile-swipe-hint">&larr; Swipe table to compare all papers &rarr;</p><table class="compare-table"><thead>${head}</thead><tbody>${row("Publication Year", "year")}${row("Research Objective", "objective")}${row("Population / Sample", "sample")}${row("Methodology", "method")}${row("Key Findings", "finding")}${row("Limitations", "limits")}</tbody></table>`;
}

function renderActivityAndCoverage(data) {
  const providers = Object.values(data.academic_providers || {});
  const sum = data.search_summary || {};
  $("coverageSummaryCard").innerHTML = `<h3>Database Source Coverage</h3>
    <p class="hint">Subject area: <code>${esc(data.source_routing?.subject_area || "general")}</code> &middot; Unique papers: <strong>${(data.sources || []).length}</strong> &middot; Duplicates merged: <strong>${Number(sum.duplicates_removed || 0)}</strong> &middot; Counter-evidence added: <strong>${Number(data.counter_evidence_summary?.new_sources_added || 0)}</strong></p>
    <div class="table-scroll"><table class="telemetry-table"><thead><tr><th>Database</th><th>Status</th><th>Records</th><th>Mode</th><th>Notes / Errors</th></tr></thead><tbody>
      ${providers.length ? providers.map((p) => `<tr><td><strong>${esc(p.display_name || p.provider)}</strong></td><td><span class="badge ${p.status === "completed" ? "green" : (p.status === "partial" ? "gold" : "red")}">${esc(p.status)}</span></td><td>${Number(p.records_returned || 0)}</td><td>${p.cached ? "Cached" : "Live"}</td><td>${esc((p.errors || []).join("; ") || "—")}</td></tr>`).join("") : '<tr><td colspan="5">No academic database summary returned.</td></tr>'}
    </tbody></table></div>`;

  $("timelineSummaryCard").innerHTML = `<h3>Research Timeline</h3>${state.timelineEvents.length ? `<div class="timeline-list">${state.timelineEvents.map((ev) => `<div class="timeline-item"><div class="timeline-head"><span class="log-tag">${esc(ev.stage)}</span><strong>${esc(ev.label)}</strong><span class="badge">${esc(ev.elapsed)}</span></div><p>${esc(ev.detail)}</p></div>`).join("")}</div>` : `<div class="empty-state">No timeline captured for this run.</div>`}`;

  const u = data.llm_usage || {};
  const stageRows = Object.entries(u.calls_by_stage || {});
  $("telemetrySummaryCard").innerHTML = `<h3>Execution Telemetry</h3><table class="telemetry-table"><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody>
    <tr><td>Analysis Mode</td><td><code>${esc(data.analysis_mode)}</code></td></tr>
    <tr><td>LLM Providers Used</td><td>${esc((u.providers_used || []).join(", ") || "None (Heuristic)")}</td></tr>
    <tr><td>Elapsed / Calls (ok/fail)</td><td>${esc(data.elapsed_seconds)}s · ${u.calls_succeeded || 0}/${u.calls_failed || 0}</td></tr>
    <tr><td>Tokens (In / Out)</td><td>${u.input_tokens || 0} / ${u.output_tokens || 0}</td></tr>
    <tr><td>Full-Text / Abstract-Only</td><td>${Number(sum.full_text_count || 0)} / ${Number(sum.abstract_only_count || 0)}</td></tr>
    <tr><td>Re-plan Iterations</td><td>${Number(data.replan_iterations || 0)}</td></tr>
  </tbody></table>${stageRows.length ? `<div style="margin-top:12px;"><strong style="font-size:0.74rem;text-transform:uppercase;letter-spacing:0.05em;color:var(--text-muted);">Stage Routing</strong><div class="badge-row" style="margin-top:6px;">${stageRows.map(([st, pm]) => `<span class="badge">${esc(st)}: <code>${esc(pm.split(":")[0])}</code></span>`).join("")}</div></div>` : ""}`;
}

/* ==================== WIRE EVENTS ==================== */
function wireEvents() {
  $("skipIntroBtn").addEventListener("click", finishIntro);
  $("aboutReplayBtn")?.addEventListener("click", () => playCinemaIntro(true));
  $("aboutStartResearchBtn")?.addEventListener("click", () => {
    window.scrollTo({ top: 0, behavior: "smooth" });
    setTimeout(() => $("heroQueryInput")?.focus(), 400);
  });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && state.introActive) finishIntro(); });

  $("brandHome").addEventListener("click", (e) => { e.preventDefault(); switchView("home"); });
  document.querySelectorAll("[data-view]").forEach((b) => b.addEventListener("click", () => switchView(b.dataset.view)));
  $("mobileMenuBtn").addEventListener("click", () => {
    const menu = $("mobileMenu");
    const willOpen = menu.classList.contains("hidden");
    menu.classList.toggle("hidden", !willOpen);
    $("mobileMenuBtn").setAttribute("aria-expanded", willOpen ? "true" : "false");
  });
  $("themeToggleBtn").addEventListener("click", () => applyTheme(document.body.classList.contains("theme-dark") ? "light" : "dark"));

  $("modePill").addEventListener("click", openStatusModal);
  $("closeModalBtn").addEventListener("click", () => $("statusModal").classList.add("hidden"));
  $("statusModal").addEventListener("click", (e) => { if (e.target.id === "statusModal") $("statusModal").classList.add("hidden"); });

  $("heroSearchForm").addEventListener("submit", (e) => { e.preventDefault(); runResearch($("heroQueryInput").value, $("heroMaxSources").value, $("heroUseLlm").checked); });
  $("wsSearchForm").addEventListener("submit", (e) => { e.preventDefault(); runResearch($("wsQueryInput").value, $("wsMaxSources").value, $("wsUseLlm").checked); });
  $("wsBackHomeBtn").addEventListener("click", () => switchView("home"));
  $("cancelRunBtn").addEventListener("click", () => { if (state.abortController) state.abortController.abort(); });
  $("retryBtn").addEventListener("click", () => { if (state.lastQuery) runResearch(state.lastQuery, $("wsMaxSources").value, $("wsUseLlm").checked); });

  document.querySelectorAll(".example-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const q = chip.dataset.query;
      $("heroQueryInput").value = q;
      $("wsQueryInput").value = q;
      runResearch(q, $("heroMaxSources").value, $("heroUseLlm").checked);
    });
  });

  document.querySelectorAll(".ws-tab[data-wstab]").forEach((b) => b.addEventListener("click", () => activateWsTab(b.dataset.wstab)));
  $("goReportBtn").addEventListener("click", () => activateWsTab("report"));

  // Mobile collapsible filter drawer toggle
  $("mobileFilterToggle")?.addEventListener("click", () => {
    const card = $("resultsFiltersCard");
    if (!card) return;
    const isOpen = card.classList.toggle("is-open");
    $("mobileFilterToggle").setAttribute("aria-expanded", isOpen ? "true" : "false");
    const lbl = $("mobileFilterLabel");
    if (lbl) lbl.textContent = isOpen ? "Hide" : "Filters";
  });

  // Left Source Explorer filters
  document.querySelectorAll("#catFilterList .cat-row").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.catFilter = btn.dataset.cat;
      document.querySelectorAll("#catFilterList .cat-row").forEach((b) => b.classList.toggle("active", b === btn));
      renderPaperList();
    });
  });
  $("yearFilter").addEventListener("change", (e) => { state.yearFilter = e.target.value; renderPaperList(); });
  $("providerFilter").addEventListener("change", (e) => { state.providerFilter = e.target.value; renderPaperList(); });
  $("accessFilter").addEventListener("change", (e) => { state.accessFilter = e.target.value; renderPaperList(); });
  $("sourceSearchInput").addEventListener("input", (e) => { state.searchQuery = e.target.value || ""; renderPaperList(); });
  $("claimLabelFilter").addEventListener("change", (e) => { state.claimLabelFilter = e.target.value; state.selectedClaimId = null; renderEvidenceCheckPanel(); });

  // Report Table of Contents scrolling
  document.querySelectorAll(".toc-link[data-toc]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".toc-link").forEach((b) => b.classList.toggle("active", b === btn));
      const target = document.getElementById(btn.dataset.toc);
      if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  });

  // Report actions
  $("exportPdfBtn").addEventListener("click", () => {
    if (!state.lastResult) { showToast("Run a research query first."); return; }
    activateWsTab("report");
    window.print();
  });
  $("copyAllCitationsBtn").addEventListener("click", () => {
    const sources = state.lastResult?.sources || [];
    if (!sources.length) return;
    copyText(sources.map((s) => `[${s.source_id}] ${formatApaCitation(s)}`).join("\n"), `Copied ${sources.length} citation(s)!`);
  });
  $("copyReportBtn").addEventListener("click", () => {
    const md = state.lastResult?.final_report?.report || "";
    if (md) copyText(md, "Markdown report copied!");
  });
  $("downloadReportBtn").addEventListener("click", () => {
    const md = state.lastResult?.final_report?.report || "";
    if (!md) return;
    const blob = new Blob([md], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${(state.lastResult?.question || "garuda-report").toLowerCase().replace(/[^a-z0-9]+/g, "-").slice(0, 42)}.md`;
    document.body.appendChild(a); a.click(); a.remove(); URL.revokeObjectURL(url);
    showToast("Downloaded Markdown report.");
  });
  $("saveReportBtn").addEventListener("click", saveCurrentReport);
  $("clearHistoryBtn").addEventListener("click", () => {
    writeStore(HISTORY_KEY, []);
    renderArchive("historyGrid", HISTORY_KEY, "No real research searches saved in this browser yet.", false);
    showToast("History cleared.");
  });
}

function initScrollReveal() {
  const els = document.querySelectorAll(".reveal");
  if (!els.length) return;
  const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reduced || !("IntersectionObserver" in window)) {
    els.forEach((el) => el.classList.add("is-visible"));
    return;
  }
  const io = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) {
        entry.target.classList.add("is-visible");
        io.unobserve(entry.target);
      }
    });
  }, { threshold: 0.12, rootMargin: "0px 0px -30px 0px" });
  els.forEach((el) => io.observe(el));
}

document.addEventListener("DOMContentLoaded", () => {
  let savedTheme = "light";
  try { savedTheme = localStorage.getItem(THEME_KEY) || "light"; } catch { /* ignore */ }
  applyTheme(savedTheme);
  wireEvents();
  initScrollReveal();
  fetchEngineStatus();
  playCinemaIntro(false);
});
