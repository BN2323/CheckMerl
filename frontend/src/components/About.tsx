import { useEffect, useState } from 'react'
import { getModelInfo, type ModelInfo } from '../api'

const STEPS = [
  ['Clean', 'Line breaks, quotes and dashes are normalized exactly as in training, so the model sees familiar input.'],
  ['Split', 'The text is cut into sections of at least 120 words, following your paragraphs.'],
  ['Score', 'A logistic regression model weighs 50,000 words and phrases plus 15 writing-style measures, such as how much sentence length varies.'],
  ['Explain', 'For every section, the signals that pushed the score most are written in the margin.'],
]
const TEAM = ['Tha Bunnaroth', 'Ki Arifin', 'Try Bunheng', 'Sout Panhavon']

export default function About() {
  const [info, setInfo] = useState<ModelInfo | null>(null)
  const [error, setError] = useState('')
  useEffect(() => { getModelInfo().then(setInfo).catch((e: Error) => setError(e.message)) }, [])

  return (
    <div className="rise max-w-4xl">
      <h1 className="font-serif text-[clamp(2.2rem,5vw,3.3rem)] leading-[1.05] font-medium">
        It catches ChatGPT well. It misses AI models it has never seen.
      </h1>
      <p className="mt-5 max-w-2xl text-lg text-muted">
        CheckMerl is a machine learning course project. Below are its real test results on texts it never saw during training, including where it fails.
      </p>

      <section className="mt-12">
        <h2 className="mb-5 text-sm font-semibold">Test results</h2>
        {error && <p className="text-alert">{error}</p>}
        {!info && !error && <p className="text-muted">Loading results…</p>}
        <div className="space-y-6">
          {info?.results.map((r) => {
            const value = r.accuracy ?? r.ai_caught ?? 0
            const weak = value < 60
            return (
              <div key={r.test}>
                <div className="flex items-baseline justify-between gap-4">
                  <p className="font-medium">{r.test}</p>
                  <p className={`count font-serif text-3xl ${weak ? 'text-alert' : ''}`}>{value}%</p>
                </div>
                <div className="mt-2 h-3 overflow-hidden rounded-full bg-paper">
                  <div className={`h-full rounded-full ${weak ? 'bg-alert' : 'bg-ink'}`} style={{ width: `${value}%` }} />
                </div>
                <p className="mt-1.5 text-sm text-muted">
                  {r.accuracy !== undefined ? 'judged correctly' : 'of AI essays caught'}
                  {r.humans_flagged !== undefined && ` · ${r.humans_flagged}% of human texts wrongly marked`}
                </p>
              </div>
            )
          })}
        </div>
        {info && <p className="mt-6 text-sm text-muted">Trained on {info.trained_on}.</p>}
      </section>

      <section className="mt-14 grid gap-px overflow-hidden rounded-sm bg-rule sm:grid-cols-2 lg:grid-cols-4">
        {STEPS.map(([t, d], i) => (
          <div key={t} className="bg-paper p-6">
            <p className="font-hand text-3xl">{i + 1}. {t}</p>
            <p className="mt-2 text-sm leading-relaxed text-muted">{d}</p>
          </div>
        ))}
      </section>

      <section className="mt-14 grid gap-10 md:grid-cols-2">
        <div>
          <h2 className="mb-4 text-sm font-semibold">Limits you should know</h2>
          <ul className="space-y-2.5">
            {info?.limitations.map((l) => (
              <li key={l} className="border-l-4 border-marker pl-3 leading-snug">{l}</li>
            ))}
          </ul>
        </div>
        <div>
          <h2 className="mb-4 text-sm font-semibold">Data</h2>
          <ul className="space-y-2.5 text-sm leading-relaxed text-muted">
            <li><a className="font-medium text-ink underline decoration-marker decoration-4 underline-offset-2" href="https://huggingface.co/datasets/NicolaiSivesind/ChatGPT-Research-Abstracts">ChatGPT-Research-Abstracts</a>: arXiv abstracts paired with ChatGPT versions.</li>
            <li><a className="font-medium text-ink underline decoration-marker decoration-4 underline-offset-2" href="https://github.com/vivek3141/ghostbuster-data">Ghostbuster</a> (Verma et al., 2024): student essays by humans, ChatGPT and Claude.</li>
            <li><a className="font-medium text-ink underline decoration-marker decoration-4 underline-offset-2" href="https://huggingface.co/datasets/liamdugan/raid">RAID</a> (Dugan et al., 2024): abstracts from GPT-4, Llama, Mistral and Cohere, used only for testing.</li>
          </ul>
          <h2 className="mt-8 mb-3 text-sm font-semibold">Group 07 · Fundamental of Machine Learning, CADT</h2>
          <p className="text-muted">{TEAM.join(' · ')}</p>
        </div>
      </section>
    </div>
  )
}
