import { ClassicalPortrait, drawContained } from './classical.js';
import { StreamLatency } from './latency.js';
import { PairTimeline, decodeFrame, mouthOpening } from './timeline.js';

const el = id => document.getElementById(id);
const params = new URLSearchParams(location.search);
const embedded = window.parent !== window && params.has('presentation');
const gallery = embedded ? await import('../presentation/heroes.js').catch(() => null) : null;
if (embedded) {
  document.body.classList.add('presentation-embed', 'dock-view');
  window.addEventListener('message', event => {
    if (event.origin !== location.origin || event.source !== window.parent) return;
    if (event.data?.type === 'frameditto-embed') {
      document.body.classList.toggle('dock-view', !event.data.expanded);
    } else if (event.data?.type === 'frameditto-hero') {
      loadHero(event.data.id);
    }
  });
}
const c0 = new ClassicalPortrait(el('c0'));
const dittoCanvas = el('ditto');
const ditto = dittoCanvas.getContext('2d', { alpha: false });
const dittoImage = el('ditto-image');
const modelSelect = el('model');
const latencyPanel = el('latency');
const packetSeconds = .02;
const profiles = {
  ditto: 'Original Ditto', ditto_gru: 'Ditto + GRU', frame80: 'Frame80', frame80_gru: 'Frame80 + GRU',
};
let runtime = null, image = null, upload = null, loading = false;
let queuedHero = null;
let portraitPreset = null;
let gainDb = 0, live = null, syncEnabled = embedded;
el('sync').setAttribute('aria-pressed', String(syncEnabled));
let previousStreamClosed = Promise.resolve();

const connection = (message, running = false) => {
  if (el('connection').textContent !== message) el('connection').textContent = message;
  el('connection').classList.toggle('live', running);
};
function error(message = '') {
  el('error').textContent = /\p{Script=Han}/u.test(message)
    ? 'Something went wrong. Please try again.'
    : message;
  el('error').hidden = !message;
}
function controls() {
  el('start').disabled = !runtime?.ready || !upload || !c0.mesh || loading || !!live;
  el('stop').disabled = !live;
  modelSelect.disabled = !runtime?.ready || modelSelect.options.length < 2;
  el('sample').disabled = !!live || loading;
  el('choose').disabled = !!live || loading;
  latencyPanel.hidden = !runtime?.timing_profile || modelSelect.value !== runtime.timing_profile;
}
async function checkServer() {
  try {
    const response = await fetch('/api/integration');
    if (!response.ok) throw new Error('The GPU server is unreachable.');
    const config = await response.json();
    if (config.protocol !== 'frameditto-jpeg-v1' || config.sample_rate !== 16000 ||
        config.fps !== 25 || !config.landmarks_url) {
      throw new Error('The GPU server is running an incompatible API version.');
    }
    if (embedded && (config.profile !== 'frame80_gru' || !config.fixed_motion_reference)) {
      throw new Error('This demo requires Frame80 + GRU + Anchor.');
    }
    runtime = config;
    const choices = !embedded && runtime.profiles?.length ? runtime.profiles : [runtime.profile];
    modelSelect.replaceChildren(...choices.filter(Boolean).map(profile => {
      const name = profiles[profile] || profile;
      const label = profile === runtime.profile && runtime.fixed_motion_reference ? name + ' + Anchor' : name;
      return new Option(label, profile);
    }));
    modelSelect.value = runtime.profile || '';
    connection(runtime.ready ? 'GPU ready' : 'Model unavailable');
  } catch (cause) {
    connection('GPU unavailable');
    error(cause.message);
  }
  controls();
}

async function setPortrait(input, hero = null) {
  if (live || loading) return;
  loading = true;
  controls();
  error();
  el('instruction').textContent = hero?.mouthPoints ? 'Loading preset portrait…' : 'Detecting mouth landmarks…';
  try {
    const file = await input;
    if (file.size > 20 * 1024 * 1024) throw new Error('Choose an image under 20 MB.');
    const original = await createImageBitmap(file);
    const scale = Math.min(1, 768 / Math.max(original.width, original.height));
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(original.width * scale));
    canvas.height = Math.max(1, Math.round(original.height * scale));
    drawContained(canvas.getContext('2d', { alpha: false }), original);
    original.close();
    const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', .94));
    if (!blob) throw new Error('Could not decode this image.');

    await serverReady;
    if (!runtime?.ready) throw new Error('The GPU model is still loading. Try refreshing in a moment.');
    let points = hero?.mouthPoints;
    if (!points) {
      const form = new FormData();
      form.append('file', blob, 'portrait.jpg');
      const response = await fetch(runtime.landmarks_url, { method: 'POST', body: form });
      const result = await response.json();
      if (response.status === 422) {
        throw new Error('No clear mouth detected. Choose a portrait with the mouth fully visible.');
      }
      if (!response.ok) throw new Error('Mouth landmark detection failed. Try uploading the portrait again.');
      points = result.points;
    }
    if (!Array.isArray(points) || points.length !== 4 ||
        points.some(point => !Array.isArray(point) || point.length !== 2 ||
          point.some(value => !Number.isFinite(value) || value < 0 || value > 1))) {
      throw new Error('The server returned invalid mouth landmarks. Try a different portrait.');
    }

    const bitmap = await createImageBitmap(blob);
    image?.close();
    image = bitmap;
    upload = null;
    c0.setImage(image);
    drawContained(ditto, image);
    el('timing').textContent = 'Waiting for live video';
    const { left, top, right, bottom } = c0.box;
    if (embedded) {
      const { width, height } = el('c0');
      document.body.style.setProperty('--portrait-width', (right - left) / width * 100 + '%');
      document.body.style.setProperty('--portrait-height', (bottom - top) / height * 100 + '%');
    }
    try {
      c0.setPoints(points.map(([x, y]) => [left + x * (right - left), top + y * (bottom - top)]));
    } catch {
      throw new Error('The mouth is too small or too close to the edge. Try a closer portrait.');
    }
    upload = blob;
    portraitPreset = hero?.livePreset ?? null;
    el('live-title').textContent = hero ? hero.name + ' · Live Lip Sync' : 'Live Lip Sync';
    el('instruction').textContent = (hero?.mouthPoints ? 'Portrait ready. ' : 'Mouth landmarks detected. ') +
      'Start the microphone, then speak when capture begins.';
  } catch (cause) {
    el('instruction').textContent = upload ? 'Keep this portrait or upload another one.' : 'Upload a clear portrait with the entire face visible.';
    error(cause.message || 'Could not load the image. Check the file format.');
  } finally {
    loading = false;
    controls();
    if (queuedHero) {
      const id = queuedHero;
      queuedHero = null;
      loadHero(id);
    }
  }
}

function loadExample() {
  if (live || loading) return;
  const example = fetch('/api/integration/example').then(response => {
    if (!response.ok) throw new Error('The example portrait is unavailable.');
    return response.blob();
  });
  setPortrait(example);
}

function loadHero(id) {
  const hero = gallery?.heroes.find(choice => choice.id === id);
  if (!hero) return;
  if (live) stopSession('Portrait changed');
  if (loading) {
    queuedHero = hero.id;
    return;
  }
  setPortrait(fetch(gallery.heroPhoto(hero)).then(response => {
    if (!response.ok) throw new Error('Could not load this hero. Choose another portrait or try again.');
    return response.blob();
  }), hero);
}

function stopSession(message = 'Stopped', failure = '') {
  const session = live;
  if (!session) return;
  live = null;
  session.abort.abort();
  clearTimeout(session.timer);
  clearInterval(session.clockTimer);
  session.meter?.refresh();
  session.packet = null;
  if (session.directFrame) {
    if (!dittoImage.hidden && dittoImage.naturalWidth) drawContained(ditto, dittoImage);
    dittoImage.hidden = true;
    dittoCanvas.hidden = false;
    dittoImage.removeAttribute('src');
    URL.revokeObjectURL(session.directFrame.url);
  }
  if (session.node) {
    session.node.port.onmessage = null;
    session.node.port.close();
    session.node.disconnect();
  }
  const socket = session.socket;
  if (socket && socket.readyState < WebSocket.CLOSING) {
    previousStreamClosed = new Promise(resolve => {
      const timeout = setTimeout(() => {
        socket.close();
        resolve();
      }, 12000);
      socket.addEventListener('close', () => {
        clearTimeout(timeout);
        resolve();
      }, { once: true });
      if (socket.readyState === WebSocket.OPEN) socket.send('stop');
      else socket.close();
    });
  }
  session.mic?.getTracks().forEach(track => track.stop());
  session.context?.close().catch(() => {});
  connection(message);
  if (failure) error(failure);
  controls();
}
async function decodeSynchronizedFrames(session) {
  if (session.decoding) return;
  session.decoding = true;
  try {
    while (live === session && syncEnabled && session.packet) {
      const { payload, arrival } = session.packet;
      const { index, jpeg, stamps } = decodeFrame(payload);
      session.packet = null;
      const bitmap = await createImageBitmap(jpeg);
      try {
        if (live === session && syncEnabled) showPairedFrame(session, index, bitmap, stamps, arrival);
      } finally {
        bitmap.close();
      }
    }
  } catch (cause) {
    if (live === session && syncEnabled) stopSession('Video error', cause.message);
  } finally {
    session.decoding = false;
  }
}

function showPairedFrame(session, index, frame, stamps, arrival) {
  if (index <= session.shown) return;
  const opening = session.timeline.openingAt(index);
  if (opening === undefined) return;
  c0.render(opening);
  drawContained(ditto, frame);
  if (dittoCanvas.hidden) {
    dittoCanvas.hidden = false;
    dittoImage.hidden = true;
  }
  frameDisplayed(session, index, stamps, arrival);
}

function showDirectFrame(session, { payload, arrival }) {
  const { index, jpeg, stamps } = decodeFrame(payload);
  const previous = session.directFrame;
  if (index <= session.shown || (previous && index <= previous.index)) return;
  const url = URL.createObjectURL(jpeg);
  session.directFrame = { index, url, stamps, arrival };
  dittoImage.src = url;
  if (previous) URL.revokeObjectURL(previous.url);
}

dittoImage.onload = () => {
  const session = live;
  const frame = session?.directFrame;
  if (!frame || frame.url !== dittoImage.currentSrc || frame.index <= session.shown) return;
  if (syncEnabled) {
    showPairedFrame(session, frame.index, dittoImage, frame.stamps, frame.arrival);
    return;
  }
  if (dittoImage.hidden) {
    dittoImage.hidden = false;
    dittoCanvas.hidden = true;
  }
  frameDisplayed(session, frame.index, frame.stamps, frame.arrival);
};
dittoImage.onerror = () => {
  if (!syncEnabled && live?.directFrame?.url === dittoImage.currentSrc && !dittoImage.naturalWidth) {
    stopSession('Video error', 'Could not decode the video frame.');
  }
};

function frameDisplayed(session, index, stamps, arrival) {
  session.meter?.noteFrame(index, stamps, arrival, performance.now());
  session.skipped += index - session.shown - 1;
  session.shown = index;
  clearTimeout(session.timer);
  session.timer = setTimeout(() => stopSession('Video timed out', 'The GPU stopped sending frames. Restart the microphone to reconnect.'), 12000);
  updateReadout(session);
}

function updateReadout(session) {
  const index = session.shown;
  const latencyMs = session.timeline.behindMs(index);
  if (latencyMs !== session.monitorLatencyMs) {
    session.monitorLatencyMs = latencyMs;
    session.node.port.postMessage({ type: 'delay', samples: latencyMs * runtime.sample_rate / 1000 });
  }
  connection(syncEnabled ? 'Live and in sync' : 'Live', true);
  el('timing').textContent = (syncEnabled ? 'Matched frame #' : 'Ditto #') + index +
    ' · Audio lead ' + latencyMs + ' ms · ' + session.skipped + ' frames skipped';
}

function monitorLevel() {
  return el('monitor').checked ? Number(el('monitor-volume').value) / 100 : 0;
}

function updateMonitor() {
  el('monitor-volume').disabled = !el('monitor').checked;
  if (live?.monitorGain) {
    live.monitorGain.gain.setTargetAtTime(monitorLevel(), live.context.currentTime, .015);
  }
}

function beginCapture(session) {
  if (session.started || live !== session) return;
  session.started = true;
  const context = session.context;
  const input = context.createMediaStreamSource(session.mic);
  session.monitorGain = context.createGain();
  session.monitorGain.gain.value = monitorLevel();
  session.node.port.onmessage = ({ data }) => {
    if (live !== session || session.socket.readyState !== WebSocket.OPEN) return;
    if (session.socket.bufferedAmount > runtime.sample_rate * 4) {
      stopSession('Network backlog', 'Audio is backing up. Check the connection to the GPU server, then try again.');
      return;
    }
    const { pcm, firstSample } = data;
    const sent = performance.now();
    const age = Math.max(packetSeconds, context.currentTime - firstSample / context.sampleRate) * 1000;
    session.socket.send(pcm.buffer);
    session.meter?.noteAudio(session.timeline.sentPackets, sent - age, sent);
    session.opening = mouthOpening(pcm, session.opening, gainDb, packetSeconds);
    session.timeline.addPacket(session.opening);
    if (!syncEnabled) c0.render(session.opening);
  };
  input.connect(session.node).connect(session.monitorGain).connect(context.destination);
  connection('Waiting for the first GPU frame…');
  el('timing').textContent = 'Microphone is live. Start speaking.';
}

async function start() {
  if (live || el('start').disabled) return;
  if (!navigator.mediaDevices?.getUserMedia || !window.AudioContext) {
    error('Microphone access requires localhost or HTTPS. Open this page in Chrome or Edge.');
    return;
  }
  error();
  const waitForPreviousStream = previousStreamClosed;
  const session = {
    abort: new AbortController(), packet: null, opening: 0, skipped: 0, shown: -1,
    timeline: new PairTimeline(runtime.fps),
    profile: modelSelect.value,
    portraitPreset,
  };
  if (session.profile === runtime.timing_profile) session.meter = new StreamLatency(latencyPanel);
  live = session;
  controls();
  connection('Waiting for microphone access…');
  try {
    session.context = new AudioContext({ sampleRate: runtime.sample_rate, latencyHint: 'interactive' });
    // Use the context creation and permission request from the same user gesture.
    const resume = session.context.resume();
    resume.catch(() => {});
    const microphone = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true }, video: false,
    });
    if (live !== session) { microphone.getTracks().forEach(track => track.stop()); return; }
    session.mic = microphone;
    microphone.getAudioTracks()[0].addEventListener('ended', () => {
      if (live === session) stopSession('Microphone disconnected', 'Reconnect your microphone and try again.');
    });
    connection('Connecting to the GPU server…');
    session.timer = setTimeout(() => stopSession('Start timed out', 'Check the GPU service and connection, then try again.'), 60000);
    await resume;
    if (!session.context.audioWorklet || session.context.sampleRate !== runtime.sample_rate) {
      throw new Error('16 kHz audio is unavailable. Use desktop Chrome or Edge.');
    }
    await session.context.audioWorklet.addModule(new URL('./capture-worklet.js', import.meta.url));
    if (live !== session) return;
    session.node = new AudioWorkletNode(session.context, 'shared-mic', {
      numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1],
      channelCount: 1, channelCountMode: 'explicit',
      processorOptions: { blockSamples: Math.round(runtime.sample_rate * packetSeconds) },
    });
    session.node.addEventListener('processorerror', () => {
      if (live === session) stopSession('Audio processing error', 'Restart the microphone.');
    });

    await waitForPreviousStream;
    if (live !== session) return;
    let imageId = session.portraitPreset;
    if (!imageId) {
      const form = new FormData();
      form.append('file', upload, 'portrait.jpg');
      const response = await fetch(runtime.upload_url, {
        method: 'POST', body: form, signal: session.abort.signal,
      });
      const result = await response.json();
      if (!response.ok || !result.id) throw new Error(result.detail || 'Could not upload the photo.');
      imageId = result.id;
    }
    if (live !== session) return;

    const url = new URL(runtime.live_url_prefix + encodeURIComponent(imageId), location.href);
    url.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
    if (session.profile) url.searchParams.set('profile', session.profile);
    if (session.meter) url.searchParams.set('timing', '1');
    const socket = session.socket = new WebSocket(url);
    socket.binaryType = 'arraybuffer';
    socket.onmessage = ({ data }) => {
      if (live !== session) return;
      const arrival = performance.now();
      if (typeof data === 'string') {
        try {
          const signal = JSON.parse(data);
          if (signal.error) stopSession('GPU service error', signal.error);
          else if (signal.type === 'ready') {
            if (session.meter) {
              const ping = () => {
                if (socket.readyState === WebSocket.OPEN) socket.send('clock:' + performance.now());
              };
              ping();
              session.clockTimer = setInterval(ping, 1000);
            }
            beginCapture(session);
          } else if (signal.type === 'clock') session.meter?.clockReply(signal, arrival);
          else if (signal.type === 'preparing') connection('Preparing the portrait on the GPU…');
        } catch (cause) {
          stopSession('Connection error', cause.message);
        }
        return;
      }
      if (syncEnabled) {
        // Keep the latest waiting frame if decoding falls behind.
        session.packet = { payload: data, arrival };
        decodeSynchronizedFrames(session);
      } else {
        try {
          showDirectFrame(session, { payload: data, arrival });
        } catch (cause) {
          stopSession('Video error', cause.message);
        }
      }
    };
    socket.onerror = () => { if (live === session) stopSession('Connection failed', 'Check the GPU service and WebSocket forwarding.'); };
    socket.onclose = () => { if (live === session) stopSession('Disconnected', 'The GPU service ended the connection.'); };
  } catch (cause) {
    if (live === session) {
      const message = cause.name === 'NotAllowedError' ? 'Allow microphone access in your browser and system settings.' : cause.message;
      stopSession('Could not start', message);
    }
  }
}

el('choose').onclick = () => el('file').click();
el('file').onchange = event => {
  const file = event.target.files[0];
  event.target.value = '';
  if (file) setPortrait(file);
};
el('sample').onclick = loadExample;
el('start').onclick = start;
el('stop').onclick = () => stopSession();
modelSelect.onchange = () => {
  controls();
  if (live) {
    stopSession('Switching models…');
    start();
  }
};
el('gain').oninput = event => {
  gainDb = Number(event.target.value);
  el('gain-value').textContent = gainDb + ' dB';
};
el('monitor').onchange = updateMonitor;
el('monitor-volume').oninput = updateMonitor;
el('sync').onclick = () => {
  syncEnabled = !syncEnabled;
  el('sync').setAttribute('aria-pressed', String(syncEnabled));
  const session = live;
  if (!session?.started) return;
  if (!syncEnabled) session.packet = null;
  const opening = syncEnabled ? session.timeline.openingAt(session.shown) : session.opening;
  if (opening !== undefined) c0.render(opening);
  if (session.shown < 0) return;
  if (opening === undefined) {
    connection('Waiting for a matching video frame…');
    el('timing').textContent = 'Waiting to synchronize both views';
    return;
  }
  updateReadout(session);
};
el('fullscreen').onclick = async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await el('stage').requestFullscreen();
  } catch { error('Could not enter fullscreen.'); }
};
document.addEventListener('fullscreenchange', () => {
  el('fullscreen').textContent = document.fullscreenElement ? 'Exit Fullscreen' : 'Fullscreen';
});
window.addEventListener('keydown', event => {
  if (event.key === 'Escape' && embedded) {
    window.parent.postMessage({ type: 'frameditto-minimize' }, location.origin);
  }
});
window.addEventListener('pagehide', () => stopSession());
controls();
const serverReady = checkServer();
const initialHero = gallery?.heroes.find(hero => hero.id === params.get('hero'));
if (initialHero) loadHero(initialHero.id);
else loadExample();
