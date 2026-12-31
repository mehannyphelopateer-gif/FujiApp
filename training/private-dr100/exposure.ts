import type { LinearFrame } from '@/lib/raw/round11Processor'

// A manual adjustment after the DR100 automatic preview. Map peak RGB through
// a smooth shoulder, scaling the other channels together to preserve hue.
export function expose(frame: LinearFrame, stops: number): LinearFrame {
  if (!Number.isFinite(stops) || Math.abs(stops) > 1) throw Error('Invalid exposure')
  if (stops === 0) return frame
  const {width, height, data} = frame
  const n = width * height
  if (!n || data.length !== 3*n) throw Error('Invalid exposure frame')
  const out = new Float32Array(data.length)
  const gain = 2 ** stops
  for (let i=0; i<n; i++) {
    const peak = Math.max(data[i], data[i+n], data[i+2*n])
    const scale = gain / (1 + (gain-1)*peak)
    out[i] = data[i]*scale
    out[i+n] = data[i+n]*scale
    out[i+2*n] = data[i+2*n]*scale
  }
  return {width, height, data:out}
}

// Key the edit to this decoded input, never to display order or a reference.
export async function editKey(raw: LinearFrame) {
  const digest = await crypto.subtle.digest('SHA-256', new Uint8Array(raw.data.slice().buffer))
  const hash = Array.from(new Uint8Array(digest), b=>b.toString(16).padStart(2,'0')).join('')
  return 'private-dr100-exposure-v1/'+raw.width+'x'+raw.height+'/'+hash
}
