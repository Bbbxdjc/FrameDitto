export class PairTimeline {
  constructor(fps) {
    this.frameMs = 1000 / fps;
    this.historyFrames = 30 * fps;
    this.audio = new Map();
    this.sentPackets = 0;
  }

  addPacket(opening) {
    this.sentPackets++;
    // Each source frame spans two consecutive 20 ms PCM packets.
    if (this.sentPackets % 2 !== 0) return;
    const index = this.sentPackets / 2 - 1;
    this.audio.set(index, opening);
    this.audio.delete(index - this.historyFrames);
  }

  openingAt(index) {
    return this.audio.get(index);
  }

  behindMs(index) {
    return Math.round((this.sentPackets / 2 - index) * this.frameMs);
  }
}

export function decodeFrame(packet) {
  if (packet.byteLength < 7) throw new Error('The server returned an incomplete video frame.');
  const data = new DataView(packet);
  const index = data.getUint32(0, false);
  const timed = data.getUint16(4, false) !== 0xffd8;
  const offset = timed ? 52 : 4;
  if (packet.byteLength < offset + 3 || data.getUint16(offset, false) !== 0xffd8) {
    throw new Error('The server returned an unsupported video format.');
  }
  const stamps = timed ? Array.from({ length: 6 }, (_, i) => data.getFloat64(4 + i * 8, false)) : null;
  return { index, stamps, jpeg: new Blob([new Uint8Array(packet, offset)], { type: 'image/jpeg' }) };
}

export function mouthOpening(pcm, previous, gainDb, seconds) {
  let power = 0;
  for (const value of pcm) power += value * value;
  const dbfs = 10 * Math.log10(Math.max(power / pcm.length, 1e-12));
  const target = Math.max(0, Math.min(1, (dbfs + gainDb + 43) / 26));
  const tau = target > previous ? .022 : .080;
  const opening = previous + (-Math.expm1(-seconds / tau)) * (target - previous);
  return target === 0 && opening < .012 ? 0 : opening;
}
