/* EGJ live – worker: esegue il modello fuori dal thread della pagina (l'interfaccia resta reattiva).
   La pagina manda 'init' con la cartella in cui ha trovato il motore ONNX; ogni errore torna alla pagina. */
let session = null;
const CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
const say = (type, extra) => self.postMessage(Object.assign({ type }, extra || {}));

function init(base) {
  const tries = base === CDN ? [CDN] : [base || './', CDN];
  let last = '';
  for (const b of tries) {
    try {
      const abs = new URL(b, self.location.href).href;
      importScripts(abs + 'ort.wasm.min.js');
      ort.env.wasm.numThreads = 1; ort.env.wasm.proxy = false; ort.env.wasm.wasmPaths = abs;
      importScripts(new URL('egj_core.js', self.location.href).href);
      return say('ready', { info: 'motore ONNX ' + (ort.env.versions ? ort.env.versions.web : '') + ' caricato nel worker da ' + (b === CDN ? 'jsDelivr' : (b === './' ? 'live/' : b)) });
    } catch (err) { last = (err && err.message) || String(err); }
  }
  say('fatal', { msg: 'caricamento librerie nel worker: ' + last });
}

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === 'init') init(m.base);
    else if (m.type === 'load') {
      const t0 = performance.now();
      session = await ort.InferenceSession.create(new Uint8Array(m.bytes), { executionProviders: ['wasm'] });
      say('loaded', { ms: Math.round(performance.now() - t0) });
    } else if (m.type === 'run') {
      if (!session) throw new Error('modello non caricato');
      const t0 = performance.now(), S = EGJ.SIZE, inName = session.inputNames[0], outName = session.outputNames[0];
      const run = async (flip) => (await session.run({ [inName]: new ort.Tensor('float32', EGJ.toTensor(m.rgba, flip), [1, 3, S, S]) }))[outName].data;
      const l1 = await run(false), l2 = m.tta ? await run(true) : null;
      const r = EGJ.measure(EGJ.averageProb(l1, l2), m.w, m.h);
      if (r.ok) { r.egj_ok = EGJ.isEGJ(r); Object.assign(r, EGJ.collarPolys(r.ellisse, r.estremi)); }
      r.ms = Math.round(performance.now() - t0);
      say('result', { id: m.id, r });
    }
  } catch (err) {
    say(m.type === 'load' ? 'fatal' : 'error', { id: m.id, msg: (m.type === 'load' ? 'caricamento modello: ' : '') + (err && err.message || err) });
  }
};
