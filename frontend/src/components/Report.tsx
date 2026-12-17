import type { Analysis, Segment } from '../api'

const pct = (x: number) => Math.round(x * 100)
// Reveal timing: the whole cascade ends within about 1.4 s, however long the text.
// Highlighter strength follows the probability: faint at 0.5, full at 1.0.
const markerAlpha = (p: number) => (p < 0.5 ? (p >= 0.3 ? 0.18 : 0) : 0.35 + 0.65 * ((p - 0.5) / 0.5))

function headline(a: Analysis) {
  // One section: the share can only be 0% or 100%, so show how sure the model is instead.
  if (a.segments.length === 1) {
    const p = pct(a.segments[0].prob_ai)
    return { big: `${p}%`, line: 'chance this text is AI-written.', tone: p >= 50 ? 'ai' as const : 'human' as const }
  }
  const share = pct(a.ai_share)
  if (share === 0) return { big: '0%', line: 'of this text is likely AI-written.', tone: 'human' as const }
  if (share === 100) return { big: '100%', line: 'of this text is likely AI-written.', tone: 'ai' as const }
  return { big: `${share}%`, line: 'of this text is likely AI-written. The rest reads as human.', tone: share >= 50 ? 'ai' as const : 'mixed' as const }
}

function Verdict({ a }: { a: Analysis }) {
  const h = headline(a)
  const flagged = a.segments.filter((s) => s.prob_ai >= 0.5).length
  return (
    <header className="rise grid gap-6 border-b-2 border-ink pb-8 md:grid-cols-[auto_1fr] md:items-end md:gap-10">
      <div className="flex items-baseline gap-3">
        <span className="count font-serif text-[clamp(4.5rem,14vw,8.5rem)] leading-[0.85] font-medium tracking-tight">
          {h.big.replace('%', '')}<span className="text-[0.45em] align-top">%</span>
        </span>
      </div>
      <div className="max-w-xl">
        <p className="font-serif text-2xl leading-snug sm:text-[1.7rem]">
          {h.line}
        </p>
        <p className="mt-3 text-[0.95rem] text-muted">
          {flagged} of {a.segments.length} {a.segments.length === 1 ? 'section' : 'sections'} marked
          · {a.words.toLocaleString()} words
          {a.filename && ` · ${a.filename}`}
        </p>
      </div>
      <div className="md:col-span-2">
        {a.warnings.map((w) => (
          <p key={w} className="mb-2 rounded-sm bg-marker/60 px-3 py-2 text-sm text-[var(--on-marker)]">{w}</p>
        ))}
        <p className="text-sm text-muted">
          <strong className="font-semibold text-ink">An estimate, not proof.</strong> Use the marks to decide what to look at more closely, never as the only evidence.
          AI models the detector never trained on, such as Claude, are often missed, and formulaic human writing is sometimes marked.
        </p>
      </div>
    </header>
  )
}

function Margin({ s }: { s: Segment }) {
  const ai = s.prob_ai >= 0.5
  const reasons = (ai ? s.signals.towards_ai : s.signals.towards_human).slice(0, 3)
  return (
    <aside className="text-sm text-muted">
      <p className={`font-hand text-[1.75rem] leading-none ${ai ? 'text-ink' : s.band === 'uncertain' ? 'text-ink/70' : 'text-human'}`}
        style={{ transform: `rotate(${ai ? -3 : 2}deg)` }}>
        {ai ? 'Likely AI' : s.band === 'uncertain' ? 'Unsure' : '✓ Human'}
      </p>
      {reasons.length > 0 && (
        <p className="mt-2 leading-snug">
          <span className="sr-only">Signals: </span>{reasons.join(', ')}
        </p>
      )}
    </aside>
  )
}

function Minibar({ segs }: { segs: Segment[] }) {
  const total = segs.reduce((n, s) => n + s.words, 0)
  return (
    <nav aria-label="Where the marked sections are" className="sticky top-24 hidden h-[calc(100vh-8rem)] max-h-[36rem] w-3 flex-col gap-[3px] lg:flex">
      {segs.map((s, i) => (
        <a key={i} href={`#seg-${i}`} title={`Section ${i + 1}: ${pct(s.prob_ai)}% chance AI`}
          className="block min-h-2 w-full rounded-[2px] ring-ink/40 hover:ring-2"
          style={{ flexGrow: s.words / total, background: s.prob_ai >= 0.3 ? `rgb(242 229 48 / ${Math.max(markerAlpha(s.prob_ai), .3)})`  : 'var(--bar-idle)' }} />
      ))}
    </nav>
  )
}

export default function Report({ a, onEdit, onNew }: { a: Analysis; onEdit: () => void; onNew: () => void }) {
  return (
    <div>
      <Verdict a={a} />
      <div className="mt-8 flex gap-6">
        <article className="min-w-0 flex-1 rounded-sm bg-paper px-5 py-8 shadow-[0_1px_0_var(--sheet-edge),0_18px_40px_-24px_rgb(0_0_0/.35)] sm:px-10 sm:py-12">
          {a.segments.map((s, i) => (
            <section key={i} id={`seg-${i}`}
              className="rise grid gap-x-8 gap-y-2 border-b border-rule py-5 first:pt-0 last:border-0 last:pb-0 md:grid-cols-[minmax(0,1fr)_11rem]"
              style={{ '--delay': `${100 + i * Math.min(60, 300 / a.segments.length)}ms` } as React.CSSProperties}>
              <p className="font-serif text-[1.13rem] leading-[1.8]">
                <span className={markerAlpha(s.prob_ai) > 0 ? 'marker' : ''}
                  style={{ '--hl': `rgb(242 229 48 / ${markerAlpha(s.prob_ai)})`, color: markerAlpha(s.prob_ai) >= 0.45 ? 'var(--on-marker)' : undefined, '--delay': `${200 + i * Math.min(120, 500 / a.segments.length)}ms`,
                           '--dur': `${Math.min(350 + s.words * 1.5, 650)}ms` } as React.CSSProperties}>
                  {s.text}
                </span>
              </p>
              <Margin s={s} />
            </section>
          ))}
        </article>
        <Minibar segs={a.segments} />
      </div>
      <div className="mt-6 flex flex-wrap gap-3">
        <button onClick={onEdit} className="h-11 rounded-full border border-ink/25 bg-paper px-5 text-sm font-medium hover:border-ink">Edit this text</button>
        <button onClick={onNew} className="h-11 rounded-full bg-ink px-5 text-sm font-semibold text-paper hover:bg-ink/85">Check another text</button>
      </div>
      <details className="mt-8 max-w-3xl text-sm text-muted">
        <summary className="cursor-pointer font-medium text-ink">How to read this</summary>
        <ul className="mt-3 list-disc space-y-1.5 pl-5">
          <li>The text is split into sections of at least 120 words; each is scored on its own. Shorter sections were too unreliable in our tests.</li>
          <li>The highlighter gets stronger as the model becomes more confident a section is AI-written. Faint marks mean "unsure".</li>
          <li>The whole text on its own scores {pct(a.prob_ai)}%{a.above_strict_threshold ? ', above our strict threshold (which marked under 1% of human texts in testing)' : ''}. This can differ from the big number: in a mostly human document, the human parts dominate the whole-text score.</li>
          <li>Section scores: {a.segments.map((s) => `${pct(s.prob_ai)}%`).join(', ')} chance of AI. A section is marked "Likely AI" at 50% or more.</li>
          <li>{a.segments.length === 1 ? 'This text is one section, so the big number is that section\'s score. For longer texts it' : 'The big number'} is the share of words in sections scored 50% or more. In tests on mixed documents it was within 20 points of the truth 72% of the time, and tended to underestimate.</li>
          <li>The margin lists the strongest signals: words and writing habits the model learned from 9,000 labelled texts.</li>
        </ul>
      </details>
    </div>
  )
}
