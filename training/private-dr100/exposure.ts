import type { LinearFrame } from '@/lib/raw/round11Processor'

// Map peak RGB through
// a smooth shoulder, scaling the other channels together to preserve hue.
export function expose(frame: LinearFrame, stops: number, shadows = false): LinearFrame {
  if (!Number.isFinite(stops) || Math.abs(stops) > 1) throw Error('Invalid exposure')
  if (stops === 0) return frame
  const {width, height, data} = frame
  const n = width * height
  if (!n || data.length !== 3*n) throw Error('Invalid exposure frame')
  const out = new Float32Array(data.length)
  const gain = 2 ** stops
  for (let i=0; i<n; i++) {
    const peak = Math.max(data[i], data[i+n], data[i+2*n])
    let local = gain
    if (shadows) {
      // Add another metered stop fraction at middle gray. Fade toward
      // highlights and bound the total lift even in the deepest shadows.
      const gray = .18
      const y = .2126*data[i] + .7152*data[i+n] + .0722*data[i+2*n]
      const falloff = (2*gray / (gray + Math.max(0,y))) ** 2
      local = 2 ** Math.min(.5, stops * (1 + falloff))
    }
    const scale = local / (1 + (local-1)*peak)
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

// Meter a positive lift only when both middle gray and the neural ensemble
// suggest more light. Use the existing curve agreement to attenuate the lift.
export function autoStops(frame: LinearFrame, model: LinearFrame, weight: number) {
  if (!Number.isFinite(weight) || weight < 0 || weight > 1/3) throw Error('Invalid tone weight')
  if (!weight) return 0
  const n = frame.width * frame.height
  if (!n || frame.width !== model.width || frame.height !== model.height ||
      frame.data.length !== 3*n || model.data.length !== 3*n) throw Error('Invalid meter inputs')
  function mean(data: Float32Array) {
    let sum = 0
    for (let i=0; i<n; i++) sum += .2126*data[i] + .7152*data[n+i] + .0722*data[2*n+i]
    return sum/n
  }
  const current = mean(frame.data), predicted = mean(model.data)
  if (!Number.isFinite(current+predicted)) throw Error('Invalid meter reading')
  if (current <= 0 || current >= .18 || predicted <= current) return 0
  // Travel at most halfway to middle gray in stops, capped at half a stop.
  // Squaring normalized weight suppresses uncertain predictions smoothly.
  return Math.min(.5, .5*Math.log2(.18/current), Math.log2(predicted/current)) * (3*weight)**2
}
