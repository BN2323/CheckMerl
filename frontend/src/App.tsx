import { Backdrop } from './components/Backdrop'
import { useEffect, useState } from 'react'
import { analyzeFile, analyzeText, type Analysis } from './api'
import Composer from './components/Composer'
import Report from './components/Report'
import About from './components/About'

const DRAFT_KEY = 'checkmerl:draft'
const readDraft = () => { try { return localStorage.getItem(DRAFT_KEY) ?? '' } catch { return '' } }
const useHash = () => {
  const [hash, setHash] = useState(location.hash)
  useEffect(() => { const f = () => setHash(location.hash); addEventListener('hashchange', f); return () => removeEventListener('hashchange', f) }, [])
  return hash
}
type Theme = 'light' | 'dark'
const THEME_KEY = 'checkmerl:theme'
const useTheme = () => {
  const [theme, setTheme] = useState<Theme>(() => (document.documentElement.classList.contains('dark') ? 'dark' : 'light'))
  useEffect(() => {
    document.documentElement.classList.toggle('dark', theme === 'dark')
    try { localStorage.setItem(THEME_KEY, theme) } catch { /* storage unavailable */ }
  }, [theme])
  return [theme, () => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))] as const
}

function ThemeSwitch({ theme, toggle }: { theme: Theme; toggle: () => void }) {
  const dark = theme === 'dark'
  return (
    <button type="button" onClick={toggle} aria-label={dark ? 'Switch to light mode' : 'Switch to dark mode'} title={dark ? 'Light mode' : 'Dark mode'}
      className="grid h-11 w-11 place-items-center rounded-full hover:bg-paper">
      {dark ? (
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" aria-hidden>
          <circle cx="12" cy="12" r="4.5" /><path d="M12 2v2M12 20v2M2 12h2M20 12h2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" />
        </svg>
      ) : (
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinejoin="round" aria-hidden>
          <path d="M20.5 14.5A8.5 8.5 0 0 1 9.5 3.5a8.5 8.5 0 1 0 11 11Z" />
        </svg>
      )}
    </button>
  )
}

// Keep the scanner visible long enough to read as feedback (analysis itself takes ~0.2 s).
const atLeast = <T,>(p: Promise<T>, ms = 400) => Promise.all([p, new Promise((r) => setTimeout(r, ms))]).then(([v]) => v)

export default function App() {
  const hash = useHash()
  const [theme, toggleTheme] = useTheme()
  const [text, setText] = useState(readDraft)
  const [result, setResult] = useState<Analysis | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [slow, setSlow] = useState(false)

  useEffect(() => { try { localStorage.setItem(DRAFT_KEY, text) } catch { /* storage unavailable */ } }, [text])

  const run = async (job: () => Promise<Analysis>) => {
    setBusy(true); setError('')
    // Free hosting sleeps when idle; the first request can take up to a minute.
    const timer = setTimeout(() => setSlow(true), 4000)
    try {
      const r = await atLeast(job())
      setResult(r)
      scrollTo({ top: 0 })
    } catch (e) {
      setError((e as Error).message)
    } finally {
      clearTimeout(timer); setSlow(false); setBusy(false)
    }
  }
  const goHome = () => { if (location.hash) location.hash = '' }

  return (
    <div className="flex min-h-screen flex-col">
      <Backdrop busy={busy} />
      <header className="sticky top-0 z-10 border-b border-ink/10 bg-desk/90 backdrop-blur">
        <div className="mx-auto flex h-16 max-w-6xl items-center gap-2 px-4 sm:gap-6 sm:px-6">
          <a href="#" onClick={() => setResult(null)} className="flex items-center gap-2.5 text-lg font-semibold tracking-tight">
            <img src="/favicon.svg" alt="" className="h-7 w-7" />CheckMerl
          </a>
          <nav className="ml-auto flex items-center gap-1 text-sm font-medium whitespace-nowrap">
            <a href="#" onClick={() => setResult(null)} className={`rounded-full px-3 py-2.5 sm:px-4 ${hash !== '#about' ? 'bg-ink text-paper' : 'hover:bg-paper'}`}>Detector</a>
            <a href="#about" className={`rounded-full px-3 py-2.5 sm:px-4 ${hash === '#about' ? 'bg-ink text-paper' : 'hover:bg-paper'}`}><span className="sm:hidden">Results</span><span className="hidden sm:inline">How well it works</span></a>
          </nav>
          <ThemeSwitch theme={theme} toggle={toggleTheme} />
        </div>
      </header>

      <main className="mx-auto w-full max-w-6xl flex-1 px-4 pt-10 pb-20 sm:px-6 sm:pt-14">
        {hash === '#about' ? <About /> : result ? (
          <Report a={result} onEdit={() => { setResult(null); goHome() }} onNew={() => { setResult(null); setText('') }} />
        ) : (
          <>
            <div className="mb-8 grid gap-4 md:grid-cols-[1fr_auto] md:items-end">
              <h1 className="max-w-3xl font-serif text-[clamp(2.3rem,5.4vw,3.6rem)] leading-[1.03] font-medium tracking-tight">
                See which parts of a paper <span className="marker" style={{ color: 'var(--on-marker)', '--hl': '#f2e530', '--delay': '300ms', '--dur': '1100ms' } as React.CSSProperties}>read as AI-written</span>, and why.
              </h1>
              <p className="max-w-xs text-[0.95rem] text-muted md:text-right">
                Paragraph-by-paragraph marks for essays, reports and abstracts in English. An estimate for review, never proof.
              </p>
            </div>
            {slow && <p role="status" className="mb-4 rounded-sm bg-marker px-4 py-3 text-sm font-medium text-[var(--on-marker)]">Waking up the server (free hosting sleeps when idle). This can take up to a minute; your text is safe.</p>}
            {error && <p role="alert" className="mb-4 rounded-sm bg-alert px-4 py-3 text-sm font-medium text-paper">{error}</p>}
            <Composer text={text} setText={setText} busy={busy}
              onAnalyze={(t) => run(() => analyzeText(t))}
              onFile={(f) => run(() => analyzeFile(f))} />
          </>
        )}
      </main>

      <footer className="border-t border-ink/10">
        <div className="mx-auto flex max-w-6xl flex-wrap gap-x-6 gap-y-2 px-4 py-6 text-sm text-muted sm:px-6">
          <span>Group 07 · Fundamental of Machine Learning · CADT 2026</span>
          <span className="sm:ml-auto">Your text is analyzed and not stored.</span>
        </div>
      </footer>
    </div>
  )
}
