import { useRef, useState } from 'react'
import samples from '../samples.json'

const ACCEPT = '.txt,.md,.docx,.pdf'
const MAX_CHARS = 60000
const countWords = (t: string) => (t.trim() ? t.trim().split(/\s+/).length : 0)

interface Props {
  text: string
  setText: (t: string) => void
  busy: boolean
  onAnalyze: (t: string) => void
  onFile: (f: File) => void
}

export default function Composer({ text, setText, busy, onAnalyze, onFile }: Props) {
  const [dragging, setDragging] = useState(false)
  const fileInput = useRef<HTMLInputElement>(null)
  const words = countWords(text)
  const tooLong = text.length > MAX_CHARS
  const canRun = !busy && words > 0 && !tooLong

  const drop = (e: React.DragEvent) => {
    e.preventDefault()
    setDragging(false)
    const file = e.dataTransfer.files[0]
    if (file) onFile(file)
  }

  return (
    <section
      onDragOver={(e) => { e.preventDefault(); setDragging(true) }}
      onDragLeave={(e) => { if (e.currentTarget === e.target) setDragging(false) }}
      onDrop={drop}
      className="relative"
    >
      <div className="relative overflow-hidden rounded-sm bg-paper shadow-[0_1px_0_var(--sheet-edge),0_18px_40px_-24px_rgb(0_0_0/.35)]">
        <label htmlFor="draft" className="sr-only">Text to check</label>
        <textarea
          id="draft"
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => { if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && canRun) onAnalyze(text) }}
          placeholder="Paste an essay, report or abstract here. Keep the paragraph breaks: each paragraph is checked on its own."
          className="block min-h-[22rem] w-full resize-y bg-transparent px-6 pt-7 pb-24 font-serif text-[1.13rem] leading-[1.75] text-ink outline-none placeholder:text-muted/70 sm:min-h-[26rem] sm:px-12 sm:pt-10"
        />
        {busy && <div className="scan" aria-hidden />}
        <div className="absolute inset-x-0 bottom-0 flex flex-wrap items-center gap-3 border-t border-rule bg-paper/95 px-4 py-3 backdrop-blur sm:px-6">
          <span className={`count text-sm ${tooLong ? 'font-semibold text-alert' : 'text-muted'}`}>
            {words.toLocaleString()} words{tooLong && ' · too long (60,000 characters max)'}
            {!tooLong && words > 0 && words < 150 && ' · under 150 words is less reliable'}
          </span>
          <div className="ml-auto flex items-center gap-2">
            <input ref={fileInput} type="file" accept={ACCEPT} className="hidden"
              onChange={(e) => { const f = e.target.files?.[0]; if (f) onFile(f); e.target.value = '' }} />
            <button type="button" onClick={() => fileInput.current?.click()} disabled={busy}
              className="h-11 rounded-full border border-ink/20 px-4 text-sm font-medium hover:border-ink disabled:opacity-40">
              Upload file
            </button>
            <button type="button" onClick={() => onAnalyze(text)} disabled={!canRun}
              className="h-11 rounded-full bg-ink px-6 text-sm font-semibold text-paper transition hover:bg-ink/85 disabled:cursor-not-allowed disabled:opacity-35">
              {busy ? 'Reading…' : 'Check text'}
            </button>
          </div>
        </div>
        {dragging && (
          <div className="pointer-events-none absolute inset-2 grid place-items-center rounded-sm border-2 border-dashed border-ink bg-marker/40">
            <p className="font-hand text-4xl text-[var(--on-marker)]">Drop it here: .docx, .pdf or .txt</p>
          </div>
        )}
      </div>

      <div className="mt-5 flex flex-wrap items-center gap-2">
        <span className="mr-1 text-sm text-muted">Try a sample:</span>
        {samples.map((s) => (
          <button key={s.id} type="button" disabled={busy} title={s.note}
            onClick={() => { setText(s.text); onAnalyze(s.text) }}
            className="h-11 rounded-full bg-paper px-4 text-sm font-medium shadow-[0_1px_0_var(--sheet-edge)] hover:bg-marker hover:text-[var(--on-marker)] disabled:opacity-40">
            {s.label}
          </button>
        ))}
        <span className="ml-auto hidden text-xs text-muted sm:inline">Ctrl + Enter to check · drop a file anywhere on the page</span>
      </div>
    </section>
  )
}
