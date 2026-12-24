// Periodically transcribe the current recording for a live draft preview.
function makeWave(chunks, sourceRate) {
  const length = chunks.reduce((total, chunk) => total + chunk.length, 0);
  const samples = new Float32Array(length);
  let offset = 0;
  for (const chunk of chunks) { samples.set(chunk, offset); offset += chunk.length; }
  const rate = 16000;
  const count = Math.floor(length * rate / sourceRate);
  const buffer = new ArrayBuffer(44 + count * 2);
  const view = new DataView(buffer);
  const write = (at, value) => { for (let i = 0; i < value.length; i++) view.setUint8(at + i, value.charCodeAt(i)); };
  write(0, 'RIFF'); view.setUint32(4, 36 + count * 2, true); write(8, 'WAVE');
  write(12, 'fmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true);
  view.setUint16(22, 1, true); view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true); write(36, 'data'); view.setUint32(40, count * 2, true);
  for (let i = 0; i < count; i++) {
    const position = i * sourceRate / rate;
    const left = Math.floor(position);
    const fraction = position - left;
    const sample = samples[left] * (1 - fraction) + (samples[Math.min(left + 1, length - 1)] || 0) * fraction;
    view.setInt16(44 + i * 2, Math.max(-1, Math.min(1, sample)) * 32767, true);
  }
  return new Blob([buffer], { type: 'audio/wav' });
}

export function startLiveTranscript(stream, apiBase, onText, onError) {
  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  if (!AudioContextClass) return () => {};
  let context;
  let source;
  let processor;
  let mute;
  let timer;
  let controller;
  let active = true;
  let heardSpeech = false;
  let sampleCount = 0;
  let pending = false;
  let lastRequestAt = 0;
  let reportedError = false;
  const chunks = [];

  function stop() {
    active = false;
    window.clearInterval(timer);
    controller?.abort();
    if (processor) processor.onaudioprocess = null;
    source?.disconnect();
    processor?.disconnect();
    mute?.disconnect();
    context?.close().catch(() => {});
  }

  try {
    context = new AudioContextClass();
    source = context.createMediaStreamSource(stream);
    processor = context.createScriptProcessor(4096, 1, 1);
    mute = context.createGain();
    mute.gain.value = 0;
    processor.onaudioprocess = (event) => {
      if (!active || sampleCount >= context.sampleRate * 30) return;
      const samples = event.inputBuffer.getChannelData(0);
      chunks.push(new Float32Array(samples));
      sampleCount += samples.length;
      if (samples.some((sample) => Math.abs(sample) > 0.025)) heardSpeech = true;
    };
    source.connect(processor);
    processor.connect(mute);
    mute.connect(context.destination);
    context.resume().catch(() => {});
    timer = window.setInterval(async () => {
      if (!active || !heardSpeech || pending || sampleCount < context.sampleRate / 2) return;
      if (lastRequestAt && performance.now() - lastRequestAt < (reportedError ? 5000 : 1500)) return;
      pending = true;
      lastRequestAt = performance.now();
      controller = new AbortController();
      try {
        const form = new FormData();
        form.append('audio', makeWave(chunks, context.sampleRate), 'preview.wav');
        const response = await fetch(`${apiBase}/v1/transcribe`, { method: 'POST', body: form, signal: controller.signal });
        if (!response.ok) throw new Error('Live transcription is unavailable. Check the EVA backend.');
        const result = await response.json();
        reportedError = false;
        if (active && result.transcription?.trim()) onText(result.transcription.trim());
      } catch (error) {
        if (active && error.name !== 'AbortError' && !reportedError) {
          reportedError = true;
          onError?.('Live transcription is unavailable. Check the EVA backend.');
        }
      }
      finally { pending = false; }
    }, 700);
  } catch { stop(); }
  return stop;
}
