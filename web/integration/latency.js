const series = [
  'capture', 'upload', 'context', 'hubert', 'render', 'encode', 'queue', 'download', 'paint', 'total',
];

export class StreamLatency {
  constructor(panel) {
    this.panel = panel;
    this.audioStarts = new Map();
    this.window = [];
    this.count = 0;
    this.clock = null;
    this.lastUpdate = -Infinity;
    this.refresh();
  }

  clockReply({ client, received, sent }, now) {
    const rtt = now - client - (sent - received);
    if (!Number.isFinite(rtt) || rtt < 0) return;
    if (this.clock && this.clock.rtt <= rtt) return;
    this.clock = { rtt, offset: (received - client + sent - now) / 2 };
    if (this.window.length === 0) this.refresh();
  }

  noteAudio(packetIndex, capture, sent) {
    if (packetIndex % 2 !== 0) return;
    const frame = packetIndex / 2;
    this.audioStarts.set(frame, { capture, sent });
    this.audioStarts.delete(frame - 750);
  }

  noteFrame(index, stamps, arrival, paint) {
    const input = this.audioStarts.get(index);
    if (!input || !stamps || !this.clock) return;
    const [received, window, features, rendered, encoded, sent] = stamps;
    const offset = this.clock.offset;
    const upload = received - offset - input.sent;
    const download = arrival - (sent - offset);
    if (upload < -2 || download < -2) return;
    this.first ??= Math.round(paint - input.capture);
    if (index < 75) {
      if (this.count === 0 && index % 20 === 0) this.refresh();
      return;
    }
    this.window.push({
      capture: input.sent - input.capture,
      upload: Math.max(0, upload),
      context: window - received,
      hubert: features - window,
      render: rendered - features,
      encode: encoded - rendered,
      queue: sent - encoded,
      download: Math.max(0, download),
      paint: paint - arrival,
      total: paint - input.capture,
    });
    this.count++;
    if (this.window.length > 750) this.window.shift();
    if (paint - this.lastUpdate >= 750) {
      this.refresh();
      this.lastUpdate = paint;
    }
  }

  refresh() {
    const cells = this.panel.querySelectorAll('[data-series]');
    cells.forEach(row => {
      const [median, upper] = row.querySelectorAll('td');
      const name = row.dataset.series;
      if (!series.includes(name) || !this.window.length) {
        median.textContent = upper.textContent = '—';
        return;
      }
      const values = this.window.map(sample => sample[name]).sort((a, b) => a - b);
      const value = fraction => values[Math.ceil(values.length * fraction) - 1].toFixed(1);
      median.textContent = value(.5);
      upper.textContent = value(.95);
    });
    const clock = this.clock ?
      'Minimum RTT ' + this.clock.rtt.toFixed(1) + ' ms · One-way estimate uncertainty ±' + (this.clock.rtt / 2).toFixed(1) + ' ms' :
      'Aligning the browser and server clocks';
    this.panel.querySelector('.latency-status').textContent =
      this.window.length + ' frames · ' + clock + (this.first === undefined ? '' : ' · First frame ' + this.first + ' ms');
  }
}
