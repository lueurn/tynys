// Runs on the browser's audio thread. The browser hands us the microphone
// signal in blocks of 128 samples; we collect 2048 of them and post a copy to
// the main thread (fewer messages = less work for a cheap phone).

class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buffer = new Float32Array(2048);
    this.filled = 0;
  }

  process(inputs) {
    const channel = inputs[0] && inputs[0][0];       // first input, first (mono) channel
    if (channel) {
      for (let i = 0; i < channel.length; i++) {
        this.buffer[this.filled++] = channel[i];
        if (this.filled === this.buffer.length) {
          this.port.postMessage(this.buffer.slice(0));
          this.filled = 0;
        }
      }
    }
    return true;                                    // keep running until disconnected
  }
}

registerProcessor("tynys-capture", CaptureProcessor);
