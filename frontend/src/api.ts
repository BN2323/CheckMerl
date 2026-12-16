export type Band = 'likely_ai' | 'uncertain' | 'likely_human'
export interface Signals { towards_ai: string[]; towards_human: string[] }
export interface Segment { text: string; words: number; prob_ai: number; band: Band; signals: Signals }
export interface Analysis {
  model: string; words: number; prob_ai: number; band: Band; above_strict_threshold: boolean
  ai_share: number; signals: Signals; segments: Segment[]; warnings: string[]; filename?: string
}
export interface ModelInfo {
  model: string; trained_on: string; limitations: string[]
  results: { test: string; accuracy?: number; humans_flagged?: number; ai_caught?: number }[]
}

const BASE = import.meta.env.VITE_API_URL ?? ''

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(BASE + path, init)
  } catch {
    throw new Error('Cannot reach the server. Check your connection and try again.')
  }
  if (!res.ok) {
    const body = await res.json().catch(() => null)
    const detail = typeof body?.detail === 'string' ? body.detail : `Request failed (${res.status}).`
    throw new Error(detail)
  }
  return res.json() as Promise<T>
}

export const analyzeText = (text: string) =>
  call<Analysis>('/api/analyze', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text }) })

export const analyzeFile = (file: File) => {
  const form = new FormData()
  form.append('file', file)
  return call<Analysis>('/api/analyze-file', { method: 'POST', body: form })
}

export const getModelInfo = () => call<ModelInfo>('/api/model-info')
