const assets = "/hrd2-assets/";

export class PhoneMic {
  async open() {
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      throw new Error("Open the robot’s HTTPS address to use your phone mic.");
    }
    this.context = new AudioContext();
    const ready = this.context.resume();
    const permission = navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
    }).then((stream) => {
      if (this.context.state === "closed") {
        for (const track of stream.getTracks()) track.stop();
        throw new Error("Microphone setup was interrupted.");
      }
      this.stream = stream;
      return stream;
    });
    try {
      const [stream] = await Promise.all([
        permission, ready, this.context.audioWorklet.addModule(assets + "phone-worklet.js"),
      ]);
      this.source = this.context.createMediaStreamSource(stream);
      this.node = new AudioWorkletNode(this.context, "hrd2-phone-mic");
      this.node.port.onmessage = ({ data: packet }) => this.send(packet);
      this.source.connect(this.node).connect(this.context.destination);
    } catch (error) {
      this.close();
      throw error;
    }
  }

  connect(sessionId, key, onState, onFinish) {
    this.socket?.close();
    const scheme = location.protocol === "https:" ? "wss:" : "ws:";
    const url = new URL(`${scheme}//${location.host}/api/session/${encodeURIComponent(sessionId)}/microphone`);
    url.search = new URLSearchParams({ rate: this.context.sampleRate, key });
    const socket = new WebSocket(url);
    this.socket = socket;
    socket.onopen = () => {
      if (this.socket === socket) onState(true);
    };
    socket.onclose = () => {
      if (this.socket !== socket) return;
      this.setTurn(0);
      onState(false);
    };
    socket.onmessage = ({ data }) => onFinish(JSON.parse(data));
    for (const track of this.stream.getAudioTracks()) {
      track.onended = () => this.socket?.close();
    }
  }

  get connected() {
    return this.socket?.readyState === WebSocket.OPEN;
  }

  setTurn(turnId) {
    if (this.turnId === turnId) return;
    this.turnId = turnId;
    this.node?.port.postMessage({ turnId });
  }

  finish(turnId) {
    if (this.turnId === turnId) {
      this.node.port.postMessage({ finish: true });
      return;
    }
    const packet = new ArrayBuffer(4);
    new DataView(packet).setUint32(0, turnId, true);
    this.socket.send(packet);
  }

  send(packet) {
    if (!this.connected || new DataView(packet).getUint32(0, true) !== this.turnId) return;
    if (this.socket.bufferedAmount > 64 * 1024) {
      this.socket.close();
      return;
    }
    this.socket.send(packet);
  }

  close() {
    const socket = this.socket;
    this.socket = null;
    socket?.close();
    this.source?.disconnect();
    this.node?.disconnect();
    for (const track of this.stream?.getTracks() ?? []) track.stop();
    if (this.context && this.context.state !== "closed") this.context.close().catch(() => {});
  }
}
