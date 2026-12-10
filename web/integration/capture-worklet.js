class SharedMic extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.length = options.processorOptions.blockSamples;
    this.block = new Float32Array(this.length);
    this.used = 0;
    this.history = new Float32Array(30 * sampleRate + 1);
    this.cursor = 0;
    this.delaySamples = null;
    this.targetDelaySamples = 0;
    this.port.onmessage = ({ data }) => {
      if (data.type !== 'delay' || !Number.isFinite(data.samples)) return;
      this.targetDelaySamples = Math.max(0, Math.min(this.history.length - 1, Math.round(data.samples)));
      if (this.delaySamples === null) this.delaySamples = this.targetDelaySamples;
    };
  }

  process(inputs, outputs) {
    const mono = inputs[0][0];
    if (!mono) return true;
    const output = outputs[0][0];
    const delay = this.delaySamples;
    for (let i = 0; i < mono.length; i++) {
      const sample = mono[i];
      this.history[this.cursor] = sample;
      if (delay !== null) {
        const read = this.cursor - delay;
        output[i] = this.history[read < 0 ? read + this.history.length : read];
      }
      if (++this.cursor === this.history.length) this.cursor = 0;
      if (this.used === 0) this.firstSample = currentFrame + i;
      this.block[this.used++] = sample;
      if (this.used === this.length) {
        this.port.postMessage({ pcm: this.block, firstSample: this.firstSample }, [this.block.buffer]);
        this.block = new Float32Array(this.length);
        this.used = 0;
      }
    }
    // Adjust the monitor gradually as the frame arrival cadence varies.
    if (delay !== null) this.delaySamples += Math.sign(this.targetDelaySamples - delay);
    return true;
  }
}

registerProcessor("shared-mic", SharedMic);
