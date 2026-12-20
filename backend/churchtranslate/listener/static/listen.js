// Phone listener page. Plain JS, no build, no third-party code. Text is only ever set with textContent.
"use strict";

const $ = (id) => document.getElementById(id);
const store = {
  get(k, d) { try { const v = localStorage.getItem("ct." + k); return v === null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem("ct." + k, JSON.stringify(v)); } catch { /* private mode */ } },
};

// Verbo Live phone app (owner 2026-11-23, free download from verbolive.com): inside the app this same page only shows
// the text and the controls; the app keeps the connection and plays the sound itself, so it goes on with the screen
// locked. In a phone browser `native` is null and nothing below changes.
const native = window.VerboApp
  ? { send: (o) => window.VerboApp.post(JSON.stringify(o)) }
  : window.webkit && window.webkit.messageHandlers && window.webkit.messageHandlers.verbo
    ? { send: (o) => window.webkit.messageHandlers.verbo.postMessage(JSON.stringify(o)) }
    : null;

const state = {
  seq: -1, session: null, started: false, mode: store.get("mode", "both"),
  english: store.get("english", false), allowEnglish: true, size: store.get("size", 20),
  volume: store.get("volume", 1), muted: false, theme: store.get("theme", null),
  queue: [], current: null, played: new Set(), lines: new Map(), ws: null, retry: 0, ended: false, live: "",
  appQueue: 0, appBusy: false,  // app only: sentences waiting / sound playing in the app
  // screen-off mode (owner 2026-12-06), phone browsers only: one continuous stream instead of a clip per sentence.
  // On unless the listener turns it off (owner 2026-12-20: after Mute all the voice must return on locked phones too)
  screenOff: !native && store.get("screenoff", true), streaming: false,
};
// sound still playing or waiting on this phone (browser: this page's player; app: the app's player)
const busy = () => (native ? state.appBusy : !!state.current || state.queue.length > 0);
const player = $("player");
const streamPlayer = $("stream");

// ------------------------------------------------------------------ language of the page
// English → Russian: the page is Russian (as written in index.html). Russian → English (RE7): the same page in English;
// the main text is the English interpretation and the optional second line is the speaker's Russian.
const EN = {
  title: "Service interpretation", lang: "English", headphones: "🎧 Please use headphones during the service.",
  how: "How to listen", both: "Voice and text", audio: "Voice only", text: "Text only", start: "Start listening",
  noapp: "No app and no sign-up. Your phone only receives the interpretation.",
  samewifi: "You are on the church Wi‑Fi. Direct is faster and works without internet.",
  direct: "Connect directly", stay: "Stay", golive: "Back to live", paused: "Your phone paused the sound.",
  resume: "Resume sound", updated: "This page has been updated.", update: "Update", loading: "Loading…", lines: "Interpretation", volume: "Volume", smaller: "Smaller text",
  bigger: "Larger text", theme: "Light or dark theme", mute: "Mute", unmute: "Unmute",
  connecting: "Connecting…", reconnecting: "Reconnecting…", online: "Connected", offline: "No connection — reconnecting…",
  wifi: "Church Wi‑Fi", internet: "Internet", wifiTitle: "Your phone is connected directly to the church computer",
  internetTitle: "Through the internet (Cloudflare)", waiting: "Waiting for the service to begin…",
  ended: "The service has ended. Thank you for joining us!",
  soon: "The service is live. The interpretation will appear here in a few seconds.",
  artist: "English interpretation", srcBtn: "RU", srcTitle: "Show the Russian text",
  liveLabel: "🎙 Speaker now (Russian, not final):",
  getapp: "Have the Verbo Live app? Open it in the app: the sound keeps going with the screen locked.",
  screenoff: "Keep playing with the screen off",
  screenoffHint: "The voice comes as one continuous sound and keeps going when the screen turns off.",
};
const RU = {
  mute: "Выключить звук", unmute: "Включить звук", connecting: "Подключение…", reconnecting: "Переподключение…",
  online: "На связи", offline: "Нет связи — переподключение…", wifi: "Wi‑Fi церкви", internet: "Интернет",
  wifiTitle: "Телефон подключён напрямую к компьютеру церкви", internetTitle: "Через интернет (Cloudflare)",
  waiting: "Ожидаем начала служения…", ended: "Служение окончено. Спасибо, что были с нами!",
  soon: "Служение идёт. Перевод появится здесь через несколько секунд.", artist: "Русский перевод",
  title: "Перевод служения", srcBtn: "EN", srcTitle: "Показывать английский текст",
};
const ORIGINAL = {};
for (const el of document.querySelectorAll("[data-i18n]")) ORIGINAL[el.dataset.i18n] = el.textContent;
for (const el of document.querySelectorAll("[data-i18n-aria]")) ORIGINAL[el.dataset.i18nAria] = el.getAttribute("aria-label");
const english = () => !!(state.session && state.session.target === "en");
const t = (k) => (english() ? EN[k] : RU[k] ?? ORIGINAL[k]);
let pageLang = "ru";
function applyLanguage() {
  const lang = english() ? "en" : "ru";
  if (lang === pageLang) return;
  pageLang = lang;
  document.documentElement.lang = lang;
  for (const el of document.querySelectorAll("[data-i18n]")) el.textContent = t(el.dataset.i18n);
  for (const el of document.querySelectorAll("[data-i18n-aria]")) el.setAttribute("aria-label", t(el.dataset.i18nAria));
  $("en-btn").textContent = t("srcBtn");
  $("en-btn").title = t("srcTitle");
  $("mute-btn").setAttribute("aria-label", t(state.muted ? "unmute" : "mute"));
  $("conn-text").textContent = t(connKey);
  renderPath();
  for (const li of state.lines.values()) li.children[0].lang = lang;
}
const MAX_LINES = 80;

// ------------------------------------------------------------------ connection
function connect() {
  if (native) {
    // the app sends every event it receives from the church computer, plus its own "_..." events
    window.verboNative = (ev) => handle(ev);
    native.send({ type: "attach" });
    return;
  }
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const q = state.session ? `?after=${state.seq}&session=${encodeURIComponent(state.session.id)}` : "";
  const ws = new WebSocket(`${proto}//${location.host}/ws${q}`);
  state.ws = ws;
  setConn("wait", state.retry ? "reconnecting" : "connecting");
  let alive = Date.now();
  const watchdog = setInterval(() => { if (Date.now() - alive > 25000) ws.close(); }, 5000); // server pings every 10 s
  ws.onopen = () => { state.retry = 0; setConn("ok", "online"); checkVersion(); };
  ws.onmessage = (m) => { alive = Date.now(); handle(JSON.parse(m.data)); };
  ws.onclose = () => {
    clearInterval(watchdog);
    setConn("bad", "offline");
    const wait = Math.min(10000, 1000 * 2 ** state.retry++);
    setTimeout(connect, wait);
  };
}
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && state.ws && state.ws.readyState > 1) connect();
});

let connKey = "connecting";
let pathRemote = false;
function renderPath() {
  $("path").textContent = t(pathRemote ? "internet" : "wifi");
  $("path").title = t(pathRemote ? "internetTitle" : "wifiTitle");
}
function setConn(kind, key) {
  connKey = key;
  $("conn").className = "conn " + kind;
  $("conn-text").textContent = t(key);
}

function handle(ev) {
  if (typeof ev.seq === "number") state.seq = Math.max(state.seq, ev.seq);
  const d = ev.data;
  switch (ev.type) {
    case "snapshot":
      state.session = d.session;
      state.allowEnglish = d.english;
      state.lines.clear();
      $("lines").replaceChildren();
      for (const s of d.sentences) upsert(s);
      state.live = d.live || "";
      state.seq = d.seq;
      applyLanguage();
      applyEnglish();
      renderSession();
      break;
    case "session":
      if (!state.session || state.session.id !== d.id) {
        state.lines.clear();
        $("lines").replaceChildren();
        state.queue = [];
        state.ended = false;
      }
      state.session = d;
      applyLanguage();
      renderSession();
      break;
    case "sentence": upsert(d); break;
    case "live": state.live = d.text || ""; renderLive(); break;
    case "speak": if (!native) { if (state.streaming) streamMark(d); else onSpeak(ev.seq, d); } break;
    case "stop":
      if (!native && state.current && state.current.id === d.id) { player.pause(); state.current = null; mark(null); }
      break;
    case "spoken": break;
    case "hello":
      if (d.same_network && d.local_url) {
        $("direct").hidden = false;
        $("direct-btn").onclick = () => {
          $("direct").hidden = true;
          if (native) native.send({ type: "switch", url: d.local_url }); else location.href = d.local_url;
        };
      }
      pathRemote = d.path === "remote";
      renderPath();
      break;
    case "ping":
      if (ev.t && state.ws && state.ws.readyState === 1) state.ws.send(JSON.stringify({ type: "pong", t: ev.t }));
      break;
    // ---- events from the phone app only
    case "_conn": setConn(d.kind, d.key); break;
    case "_started":
      state.started = !!d.started;
      if (d.mode) state.mode = d.mode;
      renderStatus();
      break;
    case "_audio":
      state.appBusy = !!d.busy;
      state.appQueue = d.queue || 0;
      if ("now" in d) mark(d.now || null);
      renderBehind();
      renderStatus();
      break;
    case "_paused": $("tap").hidden = !d.paused; break;
  }
}

// ------------------------------------------------------------------ subtitles
function upsert(s) {
  // main line = the interpretation; second line = the speaker's own words (optional)
  const main = english() ? s.en : s.ru, source = english() ? s.ru : s.en;
  if (!main) return;
  let li = state.lines.get(s.id);
  if (!li) {
    li = document.createElement("li");
    li.dataset.n = s.n;
    li.append(document.createElement("span"));
    const refs = document.createElement("span"); refs.className = "refs"; li.append(refs); // passage, main language
    const en = document.createElement("span"); en.className = "en"; li.append(en);
    const srefs = document.createElement("span"); srefs.className = "en refs"; li.append(srefs); // under the original
    const list = $("lines");
    const after = [...list.children].find((x) => Number(x.dataset.n) > s.n);
    list.insertBefore(li, after || null);
    state.lines.set(s.id, li);
    while (list.children.length > MAX_LINES) { const first = list.firstElementChild; state.lines.forEach((v, k) => v === first && state.lines.delete(k)); first.remove(); }
  }
  li.children[0].textContent = main;
  li.children[0].lang = english() ? "en" : "ru";
  // the Bible passage right below the interpretation AND below the original, each in its language and Bible
  const mainRefs = (english() ? s.refs_en : s.refs_ru) || s.refs || [];
  const sourceRefs = (english() ? s.refs_ru : s.refs_en) || [];
  li.children[1].lang = english() ? "en" : "ru";
  li.children[1].textContent = mainRefs.length ? "📖 " + mainRefs.join(", ") : "";
  li.children[2].lang = english() ? "ru" : "en";
  li.children[2].textContent = state.allowEnglish && source ? source : "";
  li.children[3].lang = english() ? "ru" : "en";
  li.children[3].textContent = state.allowEnglish && source && sourceRefs.length ? "📖 " + sourceRefs.join(", ") : "";
  if (state.mode !== "audio") follow();
  renderStatus();
}

// The speaker's words as he speaks, before they are translated: shown as he says them, never as the translation.
function renderLive() {
  const show = state.started && state.mode !== "audio" && state.allowEnglish && !!state.live && !!state.session
    && state.session.live;
  $("live").hidden = !show;
  $("live-text").textContent = show ? state.live : "";
  $("live-text").lang = english() ? "ru" : "en";
  if (show) follow();
}

function follow() {
  const nearBottom = window.innerHeight + window.scrollY > document.body.scrollHeight - 220;
  if (nearBottom) requestAnimationFrame(() => window.scrollTo({ top: document.body.scrollHeight, behavior: "smooth" }));
}

function mark(id) {
  for (const li of state.lines.values()) li.classList.remove("now");
  const li = id && state.lines.get(id);
  if (li) { li.classList.add("now"); follow(); }
}

function renderSession() {
  $("session-name").textContent = state.session && state.session.name ? state.session.name : t("title");
  renderStatus();
}

function renderStatus() {
  const el = $("status");
  let text = "";
  if (!state.session) text = t("waiting");
  else if (!state.session.live && !busy()) text = t("ended");
  else if (!state.lines.size) text = t("soon");
  el.textContent = text;
  el.hidden = !text || (!state.started && !state.session);
  $("start").hidden = state.started;
  $("controls").hidden = !state.started;
  renderLive();
  if ("mediaSession" in navigator && state.session) {
    navigator.mediaSession.metadata = new MediaMetadata({ title: state.session.name || t("title"), artist: t("artist") });
  }
}

// ------------------------------------------------------------------ audio: in order, never overlapping, each sentence once
function onSpeak(seq, d) {
  // Each clip has its own audio URL (random part): "already played" goes by it, not by the event number - live
  // 2026-11-22 the event numbers restarted with the app and a phone that stayed open skipped NEW sentences
  const key = d.audio || seq;
  if (!state.started || state.mode === "text" || state.played.has(key)) return;
  state.played.add(key);
  const item = { seq, id: d.id, url: d.audio };
  // A clip arrives only once its last word is spoken: it began ~duration + 0.35 s ago on the church voice. Play it a
  // fixed PLAY_DELAY_MS after that start, so the phone keeps the church voice's own timing (no added holes).
  // age_ms = how long ago the church voice began this clip (server, from 2026-11-22). Local voice / Plan B clips are
  // sent as the church voice STARTS them (age ~0): play at once, in step. GPT-Live phrases (Plan A) arrive when
  // they END: play them PLAY_DELAY_MS after they began. An older server sends no age_ms: play at once (as before).
  const age = Number(d.age_ms);
  item.due = Number.isFinite(age) && age > 1000 ? Date.now() - age + PLAY_DELAY_MS : Date.now();
  state.queue.push(item);
  // Download while the previous sentence is still playing: the next one then starts at once. Live 2026-11-18 the
  // phone fetched each sentence only when its turn came and fell further behind the church voice every sentence.
  item.ready = fetch(d.audio).then((r) => (r.ok ? r.blob() : null)).then((b) => {
    if (b) item.blob = URL.createObjectURL(b);
  }).catch(() => {});
  playNext();
}

// Sentences waiting on this phone: speak a little faster until it is back with the church voice.
const CATCH_UP_RATE = 1.15;
function setRate() {
  const head = state.queue[0];
  const rate = head && Date.now() > head.due + 2000 ? CATCH_UP_RATE : 1;  // only when really behind
  player.defaultPlaybackRate = rate;
  player.playbackRate = rate;
  player.preservesPitch = true;
}

// Live 2026-11-22: short phrases (6 s max, 0.35 s pause) arrive as 0.5-3 s clips, each only once spoken to its end.
// Playing each on arrival left 0.4-4.5 s holes; a "wait N s from silence" buffer made holes longer (N added after every
// pastor pause). Instead every clip plays PLAY_DELAY_MS after it started on the church voice: constant delay, the
// pastor's own pauses kept as they were, nothing added.
const PLAY_DELAY_MS = 4000;
let dueTimer = null;

// Live 2026-11-22 (phone stutter): a clip played before its download finished streamed through Cloudflare and stalled
// mid-word, and a speed change applied to the clip already playing warbled it. Now: the speed is chosen only when a
// clip starts, and a clip starts once it is downloaded (or after READY_WAIT_MS, then streamed as before).
const READY_WAIT_MS = 4000;

function playNext() {
  renderBehind();
  if (state.current || !state.queue.length) { renderStatus(); return; }
  const head = state.queue[0];
  const wait = head.due - Date.now();
  if (wait > 30) {
    if (!dueTimer) dueTimer = setTimeout(() => { dueTimer = null; playNext(); }, wait);
    return;
  }
  if (!head.blob && !head.readyDone) {
    if (!head.readyWait) {
      head.readyWait = true;
      const done = () => { if (!head.readyDone) { head.readyDone = true; playNext(); } };
      Promise.resolve(head.ready).then(done, done);
      setTimeout(done, READY_WAIT_MS);
    }
    return;
  }
  const item = state.queue.shift();
  state.current = item;
  if (item.blob) { player.src = item.blob; } else { player.src = item.url; }
  setRate();
  player.volume = state.volume;
  player.muted = state.muted;
  mark(item.id);
  player.play().then(() => { $("tap").hidden = true; }).catch(() => {
    // Autoplay blocked (phone locked, low-power mode, another app took audio): ask for one tap.
    $("tap").hidden = false;
  });
  renderBehind();
}

// ------------------------------------------------------------------ screen-off mode: one endless stream (like radio)
// A phone browser suspends this page's JS when the screen turns off, so the next sentence's clip never starts. The
// stream is one <audio> that never ends: the church computer sends each sentence when the church voice plays it and
// silence in between, and the browser keeps playing it locked. The text still comes over the connection as before.
const STREAM_LAG_MS = 800;  // roughly how far the stream plays behind the church voice (0.5 s measured, desktop Chrome)
// The browser's own "buffered ahead" figure is not the real delay (desktop Chrome: 2.25 s shown, 0.5 s measured), so
// the first figure after it starts is taken as normal; 4 s more than that (after a network hiccup): start from now.
const STREAM_MAX_LAG_S = 4;
let streamFails = 0, streamPlayed = false, streamRetry = null, streamMarkTimer = null, streamBase = null;
function startStream() {
  clearTimeout(streamRetry); streamRetry = null;
  state.streaming = true;
  streamBase = null;
  streamPlayer.src = "/stream.mp3?t=" + Date.now();  // a new connection, never a cached copy
  streamPlayer.volume = state.volume;
  streamPlayer.muted = state.muted;
  return streamPlayer.play().then(() => { $("tap").hidden = true; }).catch(() => { $("tap").hidden = false; });
}
function streamMark(d) {
  setTimeout(() => {
    mark(d.id);
    clearTimeout(streamMarkTimer);
    streamMarkTimer = setTimeout(() => mark(null), (Number(d.duration_s) || 0) * 1000);
  }, STREAM_LAG_MS);
}
streamPlayer.addEventListener("playing", () => { streamFails = 0; streamPlayed = true; $("buffering").hidden = true; });
streamPlayer.addEventListener("waiting", () => { $("buffering").hidden = false; });
// the phone (or another app, a call) paused it: one tap starts it again from now
streamPlayer.addEventListener("pause", () => { if (state.streaming && !streamRetry) $("tap").hidden = false; });
function streamLost() {
  if (!state.streaming || streamRetry) return;
  // An older church computer has no stream: after 3 failures without ever playing, use the clips as before
  if (!streamPlayed && ++streamFails >= 3) { state.streaming = false; streamPlayer.removeAttribute("src"); return; }
  if (streamPlayed) streamFails++;
  streamRetry = setTimeout(startStream, Math.min(10000, 1000 * 2 ** Math.min(streamFails, 4)));
}
streamPlayer.addEventListener("error", streamLost);
streamPlayer.addEventListener("ended", streamLost);
function streamLag() {
  const b = streamPlayer.buffered;
  return b.length ? b.end(b.length - 1) - streamPlayer.currentTime : 0;
}
function checkStreamLag() {
  if (!state.streaming || streamPlayer.paused || !streamPlayed) return;
  const lag = streamLag();
  if (streamBase === null) streamBase = lag;
  else if (lag > streamBase + STREAM_MAX_LAG_S) startStream();
}
setInterval(checkStreamLag, 5000);
document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible") checkStreamLag(); });

function release(item) { if (item && item.blob) { URL.revokeObjectURL(item.blob); item.blob = null; } }
player.addEventListener("ended", () => { release(state.current); state.current = null; mark(null); playNext(); });
player.addEventListener("error", () => { release(state.current); state.current = null; playNext(); });
player.addEventListener("waiting", () => { $("buffering").hidden = false; });
player.addEventListener("playing", () => { $("buffering").hidden = true; });

function renderBehind() {
  const n = native ? state.appQueue : state.queue.length;
  $("behind").hidden = n < 2;
  $("behind-text").textContent = english()
    ? `You are ${n} ${n === 1 ? "sentence" : "sentences"} behind.`
    : `Вы отстаёте на ${n} ${plural(n, "фразу", "фразы", "фраз")}.`;
}

function plural(n, one, few, many) {
  const m10 = n % 10, m100 = n % 100;
  if (m10 === 1 && m100 !== 11) return one;
  if (m10 >= 2 && m10 <= 4 && (m100 < 12 || m100 > 14)) return few;
  return many;
}

$("live-btn").addEventListener("click", () => {
  // The listener chose to skip ahead; the text of skipped sentences stays on screen.
  if (native) { native.send({ type: "skip" }); return; }
  const last = state.queue.pop();
  state.queue.forEach(release);
  state.queue = last ? [last] : [];
  if (state.current) { player.pause(); state.current = null; }
  playNext();
});
$("direct-no").addEventListener("click", () => { $("direct").hidden = true; });
// A newer phone page (fixes) is on the church computer: reload at once if nobody is listening yet, otherwise offer
// it (a reload stops the sound and phones need one tap on Start again).
let pageVersion = null;
async function checkVersion() {
  try {
    const r = await fetch("/version", { cache: "no-store" });
    const v = r.ok ? (await r.json()).v : null;
    if (!v) return;
    if (pageVersion === null) { pageVersion = v; return; }
    if (v === pageVersion) return;
    if (!state.started) { location.reload(); return; }
    $("update").hidden = false;
  } catch { /* offline: the next check tries again */ }
}
setInterval(checkVersion, 60000);
checkVersion();
$("update-btn").addEventListener("click", () => location.reload());
$("tap-btn").addEventListener("click", () => {
  if (native) { $("tap").hidden = true; native.send({ type: "resume" }); return; }
  if (state.streaming) { startStream(); return; }  // from now, not from where it paused
  player.play().then(() => { $("tap").hidden = true; }).catch(() => {}); });

// ------------------------------------------------------------------ controls
$("start-btn").addEventListener("click", async () => {
  state.mode = document.querySelector('input[name="mode"]:checked').value;
  store.set("mode", state.mode);
  state.started = true;
  if (native) {
    native.send({ type: "start", mode: state.mode, volume: state.volume, muted: state.muted });
  } else if (state.mode !== "text" && state.screenOff) {
    startStream();  // started by this tap, so the phone allows its sound
  } else if (state.mode !== "text") {
    // iOS/Android only allow sound after a tap: play a short silence now to unlock this audio element.
    player.src = "/silence.mp3";
    try { await player.play(); } catch { /* still unlocked on most phones */ }
  }
  renderStatus();
  follow();
});
for (const r of document.querySelectorAll('input[name="mode"]')) r.checked = r.value === state.mode;
$("screenoff").checked = state.screenOff;
$("screenoff").addEventListener("change", (e) => { state.screenOff = e.target.checked; store.set("screenoff", state.screenOff); });

$("mute-btn").addEventListener("click", () => {
  state.muted = !state.muted;
  player.muted = state.muted;
  streamPlayer.muted = state.muted;
  if (native) native.send({ type: "volume", volume: state.volume, muted: state.muted });
  $("mute-btn").textContent = state.muted ? "🔇" : "🔊";
  $("mute-btn").setAttribute("aria-pressed", String(state.muted));
  $("mute-btn").setAttribute("aria-label", t(state.muted ? "unmute" : "mute"));
});
$("volume").value = state.volume;
$("volume").addEventListener("input", (e) => {
  state.volume = Number(e.target.value);
  player.volume = state.volume;
  streamPlayer.volume = state.volume;
  store.set("volume", state.volume);
  if (native) native.send({ type: "volume", volume: state.volume, muted: state.muted });
});

function applySize() { document.documentElement.style.setProperty("--size", state.size + "px"); store.set("size", state.size); }
$("smaller").addEventListener("click", () => { state.size = Math.max(14, state.size - 2); applySize(); });
$("bigger").addEventListener("click", () => { state.size = Math.min(40, state.size + 2); applySize(); });

function applyEnglish() {
  document.body.classList.toggle("no-en", !state.english);
  $("en-btn").setAttribute("aria-pressed", String(state.english));
  $("en-btn").hidden = !state.allowEnglish;
  store.set("english", state.english);
}
$("en-btn").addEventListener("click", () => { state.english = !state.english; applyEnglish(); });

function applyTheme() {
  if (state.theme) document.documentElement.dataset.theme = state.theme; else delete document.documentElement.dataset.theme;
  store.set("theme", state.theme);
}
$("theme-btn").addEventListener("click", () => {
  const dark = state.theme ? state.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  state.theme = dark ? "light" : "dark";
  applyTheme();
});

// "No app and no sign-up" would be wrong inside the app
if (native) { const noapp = document.querySelector('[data-i18n="noapp"]'); if (noapp) noapp.hidden = true; }
// The app already plays with the screen locked: no screen-off switch there
if (native) $("screenoff-row").hidden = true;
// Android browser: offer the free Verbo Live app (opens this same church in the app; without the app installed
// the phone goes to the download page on verbolive.com)
if (!native && /Android/i.test(navigator.userAgent)) {
  const fallback = encodeURIComponent("https://verbolive.com/app");
  $("getapp-link").href = `intent://open?url=${encodeURIComponent(location.origin)}#Intent;scheme=verbolive;`
    + `package=com.verbolive.listen;S.browser_fallback_url=${fallback};end`;
  $("getapp").hidden = false;
}
applySize(); applyEnglish(); applyTheme(); renderStatus();
connect();
