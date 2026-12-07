class PhoneMicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.turnId = 0;
    this.samples = new Float32Array(Math.round(sampleRate * 0.032));
    this.size = 0;
    this.port.onmessage = ({ data }) => {
      if (data.finish && this.turnId) {
        if (this.size) this.send(this.size);
        this.send(0);
        this.turnId = 0;
      } else {
        this.turnId = data.turnId || 0;
      }
      this.size = 0;
    };
  }

  send(size) {
    const packet = new ArrayBuffer(4 + size * 2);
    const view = new DataView(packet);
    view.setUint32(0, this.turnId, true);
    for (let i = 0; i < size; i++) {
      const value = Math.max(-1, Math.min(1, this.samples[i]));
      view.setInt16(4 + i * 2, Math.round(value * (value < 0 ? 32768 : 32767)), true);
    }
    this.port.postMessage(packet, [packet]);
  }

  process(inputs) {
    const input = inputs[0]?.[0];
    if (!this.turnId || !input) return true;
    for (const value of input) {
      this.samples[this.size++] = value;
      if (this.size === this.samples.length) {
        this.send(this.size);
        this.size = 0;
      }
    }
    return true;
  }
}

registerProcessor("hrd2-phone-mic", PhoneMicProcessor);
