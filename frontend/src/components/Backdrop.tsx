import { useEffect, useRef } from 'react'

// Words the model actually learned: AI-leaning (left) and human-leaning (right) from our
// coefficients and EDA, so the background is the detector's own vocabulary.
const AI = ['delve', 'furthermore', 'our findings', 'this study', 'implications', 'in conclusion', 'crucial', 'additionally', 'overall', 'insights', 'pivotal', 'moreover']
const HUMAN = ['because', 'only', 'three', 'not', 'from', 'however', 'I think', 'are', 'actually', 'there is', 'maybe', 'but']

// Fixed pseudo-random layout so the page looks the same on every load.
const rand = (i: number) => { const x = Math.sin(i * 9301 + 49297) * 233280; return x - Math.floor(x) }
const WORDS = [...AI.map((w) => ({ w, ai: true })), ...HUMAN.map((w) => ({ w, ai: false }))].map((o, i) => ({
  ...o,
  // Side margins only, so words never cross the headline or the text box on wide screens.
  left: i % 2 ? 1 + rand(i) * 14 : 81 + rand(i) * 13,
  size: 0.9 + rand(i + 50) * 1.6,          // rem
  dur: 34 + rand(i + 100) * 30,           // seconds for one trip up the screen
  delay: -rand(i + 150) * 64,             // start mid-trip so words are spread out
  sway: (rand(i + 200) - 0.5) * 4,       // vw sideways drift
}))

const IDLE = 1, BUSY = 7 // speed while the model reads the text

export function Backdrop({ busy }: { busy: boolean }) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    // Ease the speed up and down (changing playbackRate keeps each word where it is: no jumps).
    const anims = ref.current?.getAnimations({ subtree: true }) ?? []
    let frame = 0
    const step = () => {
      let done = true
      for (const a of anims) {
        const target = busy ? BUSY : IDLE, r = a.playbackRate
        const next = r + (target - r) * 0.08
        a.playbackRate = Math.abs(target - next) < 0.02 ? target : next
        if (a.playbackRate !== target) done = false
      }
      if (!done) frame = requestAnimationFrame(step)
    }
    frame = requestAnimationFrame(step)
    return () => cancelAnimationFrame(frame)
  }, [busy])

  return (
    <div ref={ref} className={`floaters ${busy ? 'is-busy' : ''}`} aria-hidden>
      {WORDS.map((o) => (
        <span key={o.w} className={o.ai ? 'ai' : ''}
          style={{ left: `${o.left}%`, fontSize: `${o.size}rem`, animationDuration: `${o.dur}s`,
            animationDelay: `${o.delay}s`, '--sway': `${o.sway}vw` } as React.CSSProperties}>
          {o.w}
        </span>
      ))}
    </div>
  )
}
