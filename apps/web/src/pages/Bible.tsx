import { useEffect, useState, type SubmitEvent } from "react";
import { ArrowRight, BookOpen, Check, Copy, Search } from "lucide-react";
import { api } from "../lib/api";
import type { BibleBook, BibleLookup, BibleSearchHit, BibleVerse } from "../lib/types";
import { Badge, Button, Card, Empty, cx, inputCls } from "../components/ui";

interface Edition {
  name: string;
  source: string;
  license: string;
  versification: string;
}

function CopyButton({ text, label }: { text: string; label: string }) {
  const [done, setDone] = useState(false);
  return (
    <button
      aria-label={label}
      title={label}
      className="text-faint hover:text-fg shrink-0 mt-1"
      onClick={() => {
        void navigator.clipboard.writeText(text).then(() => {
          setDone(true);
          setTimeout(() => setDone(false), 1200);
        });
      }}
    >
      {done ? <Check size={14} className="text-ok" /> : <Copy size={14} />}
    </button>
  );
}

function VerseList({
  verses,
  refLabel,
  highlight,
}: {
  verses: BibleVerse[];
  refLabel: (v: BibleVerse) => string;
  highlight?: Set<string>;
}) {
  return (
    <ol lang="ru" className="flex flex-col gap-1.5 text-[15px] leading-relaxed">
      {verses.map((v) => {
        const key = `${v.chapter}:${v.verse}`;
        return (
          <li
            key={key}
            id={`v-${v.chapter}-${v.verse}`}
            className={cx("group flex gap-3 rounded-lg px-2 py-1", highlight?.has(key) && "bg-accent-soft")}
          >
            <span className="tabular text-xs text-faint w-10 shrink-0 pt-1 text-right font-mono">{key}</span>
            <span className="flex-1">{v.text}</span>
            <CopyButton text={`${refLabel(v)} «${v.text}»`} label={`Copy ${key}`} />
          </li>
        );
      })}
    </ol>
  );
}

export default function Bible({ initialQuery }: { initialQuery?: string | null }) {
  const [books, setBooks] = useState<BibleBook[]>([]);
  const [edition, setEdition] = useState<Edition | null>(null);
  const [q, setQ] = useState(initialQuery ?? "");
  const [results, setResults] = useState<BibleLookup[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [book, setBook] = useState("JHN");
  const [chapter, setChapter] = useState(3);
  const [chapterVerses, setChapterVerses] = useState<BibleVerse[]>([]);
  const [sq, setSq] = useState("");
  const [hits, setHits] = useState<BibleSearchHit[] | null>(null);

  const bookOf = (code: string) => books.find((b) => b.code === code);

  useEffect(() => {
    api<{ books: BibleBook[]; edition: Edition }>("/api/bible/books")
      .then((r) => {
        setBooks(r.books);
        setEdition(r.edition);
      })
      .catch((e: Error) => setError(e.message));
  }, []);

  useEffect(() => {
    api<{ verses: { verse: number; text: string }[] }>(`/api/bible/chapter/${book}/${chapter}`)
      .then((r) => setChapterVerses(r.verses.map((v) => ({ ...v, chapter }))))
      .catch(() => setChapterVerses([]));
  }, [book, chapter]);

  const lookup = async (query: string) => {
    setError(null);
    try {
      const r = await api<{ results: BibleLookup[] }>(`/api/bible/lookup?q=${encodeURIComponent(query)}`);
      setResults(r.results);
      const first = r.results[0];
      if (first) {
        setBook(first.book);
        setChapter(first.syn_chapter);
      }
    } catch (e) {
      setResults(null);
      setError((e as Error).message);
    }
  };

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- runs the lookup handed over from Live Studio
    if (initialQuery) void lookup(initialQuery);
  }, [initialQuery]);

  const onLookup = (e: SubmitEvent) => {
    e.preventDefault();
    if (q.trim()) void lookup(q.trim());
  };

  const onSearch = async (e: SubmitEvent) => {
    e.preventDefault();
    if (sq.trim().length < 3) return;
    try {
      setHits(
        (await api<{ results: BibleSearchHit[] }>(`/api/bible/search?q=${encodeURIComponent(sq.trim())}`))
          .results,
      );
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const highlight = new Set(
    (results ?? [])
      .filter((r) => r.book === book)
      .flatMap((r) => r.verses.map((v) => `${v.chapter}:${v.verse}`)),
  );
  const cur = bookOf(book);
  const shortRef = (code: string) => (v: BibleVerse) =>
    `${bookOf(code)?.ru_short ?? code} ${v.chapter}:${v.verse}`;

  return (
    <div className="p-5 grid grid-cols-1 xl:grid-cols-[minmax(380px,460px)_1fr] gap-4 h-full min-h-0">
      <div className="flex flex-col gap-4 min-h-0">
        <Card
          title="Look up a reference"
          subtitle="Type it the way the speaker says it, in English numbering."
          actions={<Badge tone="accent">EN → Синод.</Badge>}
        >
          <form onSubmit={onLookup} className="flex gap-2">
            <input
              className={cx(inputCls, "flex-1")}
              value={q}
              onChange={(e) => setQ(e.target.value)}
              placeholder="Psalm 68:1-3, John 3:16, Romans 8"
              aria-label="English Bible reference"
            />
            <Button variant="primary" type="submit" icon={<ArrowRight size={14} />}>
              Look up
            </Button>
          </form>
          {error && <div className="text-xs text-danger mt-2">{error}</div>}
          {results?.map((r) => (
            <div key={r.en_ref} className="mt-3 rounded-lg border border-line p-3">
              <div className="flex items-center gap-2 flex-wrap">
                <span className="text-sm">{r.en_ref}</span>
                <ArrowRight size={13} className="text-faint" />
                <span className="text-sm font-semibold" lang="ru">
                  {r.syn_ref}
                </span>
                {r.renumbered ? (
                  <Badge tone="warn">numbering differs</Badge>
                ) : (
                  <Badge tone="ok">same numbers</Badge>
                )}
              </div>
              {r.renumbered && (
                <p className="text-xs text-muted mt-1.5">
                  Russian listeners' Bibles use the Synodal numbers. The translation says «{r.syn_ref}».
                </p>
              )}
            </div>
          ))}
        </Card>

        <Card title="Search the Russian text" className="flex-1" bodyClass="flex-1 flex flex-col min-h-0">
          <form onSubmit={onSearch} className="flex gap-2">
            <input
              className={cx(inputCls, "flex-1")}
              value={sq}
              onChange={(e) => setSq(e.target.value)}
              placeholder="Пастырь мой"
              lang="ru"
              aria-label="Search Russian Bible text"
            />
            <Button type="submit" icon={<Search size={14} />} disabled={sq.trim().length < 3}>
              Search
            </Button>
          </form>
          <div className="flex-1 overflow-auto mt-3 min-h-0">
            {hits === null ? null : hits.length === 0 ? (
              <div className="text-xs text-muted">No verse contains that text.</div>
            ) : (
              <ul className="flex flex-col gap-1">
                {hits.map((h) => (
                  <li key={`${h.book}${h.chapter}:${h.verse}`}>
                    <button
                      className="text-left w-full rounded-lg px-2 py-1.5 hover:bg-surface-3"
                      onClick={() => {
                        setBook(h.book);
                        setChapter(h.chapter);
                        setResults(null);
                      }}
                    >
                      <div className="text-xs font-semibold text-accent" lang="ru">
                        {bookOf(h.book)?.ru_short} {h.chapter}:{h.verse}
                      </div>
                      <div className="text-sm text-muted line-clamp-2" lang="ru">
                        {h.text}
                      </div>
                    </button>
                  </li>
                ))}
                {hits.length === 50 && <li className="text-xs text-faint px-2">First 50 verses shown.</li>}
              </ul>
            )}
          </div>
        </Card>
      </div>

      <Card
        title={
          <span lang="ru">
            {book === "PSA" ? "Псалом" : (cur?.ru ?? book)} {chapter}
          </span>
        }
        subtitle={edition ? `${edition.name} · ${edition.license} · Synodal numbering` : undefined}
        className="min-h-[480px] min-w-0"
        bodyClass="flex-1 flex flex-col min-h-0"
        actions={
          <>
            <select
              className={cx(inputCls, "h-8 w-56")}
              value={book}
              aria-label="Book"
              onChange={(e) => {
                setBook(e.target.value);
                setChapter(1);
                setResults(null);
              }}
            >
              {books.map((b) => (
                <option key={b.code} value={b.code}>
                  {b.ru} ({b.en})
                </option>
              ))}
            </select>
            <select
              className={cx(inputCls, "h-8 w-20")}
              value={chapter}
              aria-label="Chapter"
              onChange={(e) => {
                setChapter(Number(e.target.value));
                setResults(null);
              }}
            >
              {Array.from({ length: cur?.chapters ?? 1 }, (_, i) => i + 1).map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </>
        }
      >
        <div className="flex-1 overflow-auto min-h-0">
          {chapterVerses.length === 0 ? (
            <Empty icon={<BookOpen size={28} />} title="Loading…" />
          ) : (
            <VerseList verses={chapterVerses} refLabel={shortRef(book)} highlight={highlight} />
          )}
        </div>
      </Card>
    </div>
  );
}
