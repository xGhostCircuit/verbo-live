// Operator interface in Russian (P12 §2 "Interface language: English by default, Russian available", step RE10).
//
// The screens are written in English. When the operator picks Русский, this layer replaces interface phrases on the
// page with their Russian translation (ru.json, reviewed term list in docs). Only EXACT interface phrases match, so the
// sermon text, translations, device and voice names are never changed. With English chosen it does nothing at all.
import RU from "./ru.json";

const exact = new Map<string, string>();
const patterns: [RegExp, string][] = [];
const norm = (s: string) => s.replace(/\s+/g, " ").trim();
const esc = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

for (const [k, v] of Object.entries(RU as Record<string, string>)) {
  if (v === undefined || k === v) continue; // "" is allowed: the English plural "s" disappears in Russian
  if (/\{\d+\}/.test(k)) {
    if (!/[A-Za-z]{2}/.test(k.replace(/\{\d+\}/g, ""))) continue; // only numbers and dots: would match anything
    const re = "^" + esc(norm(k)).replace(/\\\{(\d+)\\\}/g, "(?<g$1>.*?)") + "$";
    patterns.push([new RegExp(re, "s"), v]);
  } else exact.set(norm(k), v);
}
patterns.sort((a, b) => b[0].source.length - a[0].source.length);

/** The Russian for an interface phrase, keeping its surrounding spaces; null when it is not an interface phrase. */
export function translateText(s: string): string | null {
  const t = norm(s);
  if (!t || !/[A-Za-z]/.test(t)) return null;
  if (/[А-Яа-яЁё]/.test(t) && !/[A-Za-z]{3}/.test(t)) return null; // already Russian
  let r = exact.get(t);
  if (r === undefined) {
    for (const [re, v] of patterns) {
      const m = re.exec(t);
      if (m?.groups) {
        const g = m.groups;
        r = v.replace(/\{(\d+)\}/g, (_x, n: string) => translateText(g[`g${n}`] ?? "") ?? g[`g${n}`] ?? "");
        break;
      }
    }
  }
  if (r === undefined) return null;
  const lead = /^\s*/.exec(s)?.[0] ?? "";
  const trail = /\s*$/.exec(s)?.[0] ?? "";
  return lead + r + trail;
}

const ATTRS = ["placeholder", "title", "aria-label"] as const;
const SKIP = new Set(["SCRIPT", "STYLE", "TEXTAREA", "CODE", "PRE"]);
let observer: MutationObserver | null = null;
let current: "en" | "ru" = "en";

function skipped(el: Element | null): boolean {
  for (let e = el; e; e = e.parentElement) {
    if (SKIP.has(e.tagName) || e.getAttribute("translate") === "no") return true;
    // sermon text, translations, verses and glossary terms carry their language (lang="en"/"ru"): never touched
    if (e !== document.documentElement && e.hasAttribute("lang")) return true;
  }
  return false;
}

function translateNode(node: Node) {
  if (node.nodeType === Node.TEXT_NODE) {
    if (skipped(node.parentElement)) return;
    const r = translateText(node.nodeValue ?? "");
    if (r !== null && r !== node.nodeValue) node.nodeValue = r;
    return;
  }
  if (node.nodeType !== Node.ELEMENT_NODE) return;
  const el = node as Element;
  if (skipped(el)) return;
  for (const a of ATTRS) {
    const v = el.getAttribute(a);
    if (v) {
      const r = translateText(v);
      if (r !== null && r !== v) el.setAttribute(a, r);
    }
  }
  const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT);
  for (let n = walker.nextNode(); n; n = walker.nextNode()) {
    if (n.nodeType === Node.TEXT_NODE) {
      if (skipped(n.parentElement)) continue;
      const r = translateText(n.nodeValue ?? "");
      if (r !== null && r !== n.nodeValue) n.nodeValue = r;
    } else {
      const e = n as Element;
      for (const a of ATTRS) {
        const v = e.getAttribute(a);
        if (v) {
          const r = translateText(v);
          if (r !== null && r !== v) e.setAttribute(a, r);
        }
      }
    }
  }
}

/** Switch the operator interface language. Back to English reloads the page (the screens are English already). */
export function setInterfaceLanguage(lang: "en" | "ru") {
  if (lang === current) return;
  if (lang === "en") {
    observer?.disconnect();
    observer = null;
    current = "en";
    location.reload();
    return;
  }
  current = "ru";
  document.documentElement.lang = "ru";
  translateNode(document.body);
  observer = new MutationObserver((records) => {
    for (const r of records) {
      if (r.type === "characterData") translateNode(r.target);
      else if (r.type === "attributes" && r.attributeName) {
        const el = r.target as Element;
        const v = el.getAttribute(r.attributeName);
        const t = v && !skipped(el) ? translateText(v) : null;
        if (t !== null && t !== v) el.setAttribute(r.attributeName, t);
      } else r.addedNodes.forEach(translateNode);
    }
  });
  observer.observe(document.body, {
    subtree: true,
    childList: true,
    characterData: true,
    attributes: true,
    attributeFilter: [...ATTRS],
  });
}

export const interfaceLanguage = () => current;
