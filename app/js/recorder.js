// Microphone recording.
//
// Important detail for cough analysis: phones "improve" voice calls with echo
// cancellation, noise suppression and automatic gain control. Those filters
// treat a cough as noise and cut it, so we switch all three OFF. The training
// recordings (CODA, Zambia, TBscreen) were made without such processing too.

export class Recorder {
  constructor() {
    this.chunks = [];
    this.length = 0;
    this.sampleRate = 0;
  }

  /** Ask for the microphone and start collecting samples. */
  async start(onChunk) {
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
        channelCount: 1,
      },
    });
    // Keep the device's own sample rate (usually 48 kHz). We resample to
    // 16 kHz ourselves with the same algorithm as Python (dsp.js resample).
    this.ctx = new AudioContext();
    this.sampleRate = this.ctx.sampleRate;
    await this.ctx.audioWorklet.addModule("js/capture-worklet.js");
    this.source = this.ctx.createMediaStreamSource(this.stream);
    this.node = new AudioWorkletNode(this.ctx, "tynys-capture", {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      channelCount: 1,
      channelCountMode: "explicit",   // stereo microphones are averaged to mono
    });
    // Some browsers only run nodes that lead to the speakers, so we connect
    // to the output through a gain of 0 (silent).
    this.mute = this.ctx.createGain();
    this.mute.gain.value = 0;
    this.node.port.onmessage = (e) => {
      this.chunks.push(e.data);
      this.length += e.data.length;
      if (onChunk) onChunk(e.data);
    };
    this.source.connect(this.node).connect(this.mute).connect(this.ctx.destination);
    if (this.ctx.state === "suspended") await this.ctx.resume();
  }

  /** Everything recorded so far as one array. */
  samples() {
    const out = new Float32Array(this.length);
    let offset = 0;
    for (const c of this.chunks) {
      out.set(c, offset);
      offset += c.length;
    }
    return out;
  }

  /** Stop the microphone and return {samples, sampleRate}. */
  async stop() {
    try {
      this.source?.disconnect();
      this.node?.disconnect();
      this.stream?.getTracks().forEach((t) => t.stop());
      await this.ctx?.close();
    } catch (err) {
      console.warn("recorder stop:", err);
    }
    return { samples: this.samples(), sampleRate: this.sampleRate };
  }
}

/** Loudness of the last few milliseconds in dBFS (for the level meter). */
export function levelDb(chunk) {
  let sum = 0;
  for (let i = 0; i < chunk.length; i++) sum += chunk[i] * chunk[i];
  return 10 * Math.log10(sum / Math.max(1, chunk.length) + 1e-12);
}
