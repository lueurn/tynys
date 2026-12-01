// Reading and writing WAV files without the browser's help.
//
// Why not AudioContext.decodeAudioData? It silently resamples the file to the
// AudioContext's rate with the browser's own algorithm, so the app would hear
// a slightly different signal than Python does. For WAV we read the samples
// ourselves (exactly like the Python library soundfile) and resample with our
// own resampler from dsp.js. Other formats (mp3, m4a, ...) fall back to the
// browser decoder (see main.js).

/**
 * Parse a RIFF/WAVE file. Supports PCM 8/16/24/32-bit and 32/64-bit float,
 * any number of channels (mixed down to mono by averaging, like Python).
 * @returns {{samples: Float32Array, sampleRate: number}}
 */
export function parseWav(buffer) {
  const view = new DataView(buffer);
  const tag = (o) => String.fromCharCode(view.getUint8(o), view.getUint8(o + 1), view.getUint8(o + 2), view.getUint8(o + 3));
  if (buffer.byteLength < 12 || tag(0) !== "RIFF" || tag(8) !== "WAVE") throw new Error("not a WAV file");

  let fmt = null;
  let dataOffset = -1;
  let dataLength = 0;
  let offset = 12;
  while (offset + 8 <= buffer.byteLength) {            // walk the chunks
    const id = tag(offset);
    const size = view.getUint32(offset + 4, true);
    const body = offset + 8;
    if (id === "fmt ") {
      let format = view.getUint16(body, true);
      const channels = view.getUint16(body + 2, true);
      const sampleRate = view.getUint32(body + 4, true);
      const bits = view.getUint16(body + 14, true);
      if (format === 0xfffe && size >= 26) format = view.getUint16(body + 24, true);  // WAVE_FORMAT_EXTENSIBLE
      fmt = { format, channels, sampleRate, bits };
    } else if (id === "data") {
      dataOffset = body;
      dataLength = Math.min(size, buffer.byteLength - body);
      break;
    }
    offset = body + size + (size % 2);                 // chunks are word-aligned
  }
  if (!fmt || dataOffset < 0) throw new Error("WAV file without fmt or data chunk");

  const { format, channels, sampleRate, bits } = fmt;
  const bytes = bits / 8;
  const frames = Math.floor(dataLength / (bytes * channels));
  const read = sampleReader(view, format, bits);
  const out = new Float32Array(frames);
  for (let i = 0; i < frames; i++) {
    let sum = 0;
    for (let c = 0; c < channels; c++) sum += read(dataOffset + (i * channels + c) * bytes);
    out[i] = sum / channels;
  }
  return { samples: out, sampleRate };
}

/** Returns a function offset -> sample in [-1, 1), scaled like libsndfile. */
function sampleReader(view, format, bits) {
  if (format === 3 && bits === 32) return (o) => view.getFloat32(o, true);
  if (format === 3 && bits === 64) return (o) => view.getFloat64(o, true);
  if (format !== 1) throw new Error(`unsupported WAV format ${format}`);
  if (bits === 8) return (o) => (view.getUint8(o) - 128) / 128;
  if (bits === 16) return (o) => view.getInt16(o, true) / 32768;
  if (bits === 24) {
    return (o) => {
      let v = view.getUint8(o) | (view.getUint8(o + 1) << 8) | (view.getUint8(o + 2) << 16);
      if (v & 0x800000) v -= 0x1000000;                 // sign-extend 24 -> 32 bit
      return v / 8388608;
    };
  }
  if (bits === 32) return (o) => view.getInt32(o, true) / 2147483648;
  throw new Error(`unsupported WAV bit depth ${bits}`);
}

/** Mono float32 WAV (lossless, so Python reads back exactly the same numbers). */
export function encodeWav(samples, sampleRate) {
  const n = samples.length;
  const buffer = new ArrayBuffer(44 + n * 4);
  const view = new DataView(buffer);
  const writeTag = (o, s) => { for (let i = 0; i < 4; i++) view.setUint8(o + i, s.charCodeAt(i)); };
  writeTag(0, "RIFF");
  view.setUint32(4, 36 + n * 4, true);
  writeTag(8, "WAVE");
  writeTag(12, "fmt ");
  view.setUint32(16, 16, true);            // fmt chunk size
  view.setUint16(20, 3, true);             // format 3 = IEEE float
  view.setUint16(22, 1, true);             // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 4, true);  // bytes per second
  view.setUint16(32, 4, true);             // bytes per frame
  view.setUint16(34, 32, true);            // bits per sample
  writeTag(36, "data");
  view.setUint32(40, n * 4, true);
  for (let i = 0; i < n; i++) view.setFloat32(44 + i * 4, samples[i], true);
  return buffer;
}
