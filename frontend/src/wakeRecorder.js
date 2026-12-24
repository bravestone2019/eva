// Capture short speech segments for EVA's local Whisper wake listener.
export function startWakeRecorder({ apiBase, onTranscript, onError }) {
  let active = true;
  let stream;
  let context;
  let recorder;
  let interval;
  let retry;
  let controller;

  function stop() {
    active = false;
    window.clearInterval(interval);
    window.clearTimeout(retry);
    controller?.abort();
    if (recorder && recorder.state !== 'inactive') recorder.stop();
    stream?.getTracks().forEach((track) => track.stop());
    context?.close().catch(() => {});
  }

  async function listen() {
    try {
      if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder || !window.AudioContext) {
        throw new Error('Microphone recording is unavailable in this browser.');
      }
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (!active) { stream.getTracks().forEach((track) => track.stop()); return; }
      context = new AudioContext();
      await context.resume();
      if (!active) return;
      const analyser = context.createAnalyser();
      analyser.fftSize = 1024;
      context.createMediaStreamSource(stream).connect(analyser);
      const samples = new Uint8Array(analyser.fftSize);

      function recordSegment() {
        if (!active) return;
        const mimeType = ['audio/webm;codecs=opus', 'audio/ogg;codecs=opus', 'audio/mp4']
          .find((type) => MediaRecorder.isTypeSupported(type));
        recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
        const current = recorder;
        const chunks = [];
        const started = performance.now();
        let lastSpeech = 0;
        current.ondataavailable = (event) => { if (event.data.size) chunks.push(event.data); };
        current.onstop = async () => {
          window.clearInterval(interval);
          if (!active) return;
          if (lastSpeech && chunks.length) {
            const type = current.mimeType || 'audio/webm';
            const extension = type.includes('mp4') ? 'm4a' : type.includes('ogg') ? 'ogg' : 'webm';
            const form = new FormData();
            form.append('audio', new Blob(chunks, { type }), `wake.${extension}`);
            controller = new AbortController();
            try {
              const response = await fetch(`${apiBase}/v1/transcribe`, { method: 'POST', body: form, signal: controller.signal });
              if (!response.ok) throw new Error('Local wake transcription is unavailable. Check the EVA backend.');
              const result = await response.json();
              if (active) await onTranscript(result.transcription || '');
            } catch (error) {
              if (active && error.name !== 'AbortError') onError(error.message, false);
            }
          }
          if (active) retry = window.setTimeout(recordSegment, 200);
        };
        current.start();
        interval = window.setInterval(() => {
          analyser.getByteTimeDomainData(samples);
          let energy = 0;
          for (const sample of samples) energy += ((sample - 128) / 128) ** 2;
          const now = performance.now();
          if (Math.sqrt(energy / samples.length) > 0.018) lastSpeech = now;
          if ((lastSpeech && now - lastSpeech > 800) || now - started > 10000 || (lastSpeech && now - started > 6000)) {
            if (current.state === 'recording') current.stop();
          }
        }, 80);
      }
      recordSegment();
    } catch (error) {
      if (active) onError(error.message || 'Microphone access was blocked.', true);
      stop();
    }
  }
  listen();
  return stop;
}
