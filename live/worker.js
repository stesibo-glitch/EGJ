/* EGJ live – worker: esegue il modello fuori dal thread della pagina (l'interfaccia resta reattiva).
   Ogni errore viene rimandato alla pagina (tipo 'fatal' o 'error') e mostrato nella diagnostica. */
let session = null;
const say = (type, extra) => self.postMessage(Object.assign({ type }, extra || {}));
try {
  importScripts('ort/ort.wasm.min.js', 'egj_core.js');
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.wasm.wasmPaths = new URL('ort/', self.location.href).href;
  say('ready', { info: 'libreria ONNX ' + (ort.env.versions ? ort.env.versions.web : '?') + ' caricata nel worker' });
} catch (err) {
  say('fatal', { msg: 'caricamento librerie nel worker: ' + (err && err.message || err) });
}

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === 'load') {
      const t0 = performance.now();
      session = await ort.InferenceSession.create(new Uint8Array(m.bytes), { executionProviders: ['wasm'] });
      say('loaded', { ms: Math.round(performance.now() - t0), inputs: session.inputNames, outputs: session.outputNames });
    } else if (m.type === 'run') {
      if (!session) throw new Error('modello non caricato');
      const t0 = performance.now(), S = EGJ.SIZE, inName = session.inputNames[0], outName = session.outputNames[0];
      const run = async (flip) => (await session.run({ [inName]: new ort.Tensor('float32', EGJ.toTensor(m.rgba, flip), [1, 3, S, S]) }))[outName].data;
      const l1 = await run(false), l2 = m.tta ? await run(true) : null;
      const p = EGJ.averageProb(l1, l2);
      const r = EGJ.measure(p, m.w, m.h);
      if (r.ok) { r.egj_ok = EGJ.isEGJ(r); Object.assign(r, EGJ.collarPolys(r.ellisse, r.estremi)); }
      r.ms = Math.round(performance.now() - t0);
      say('result', { id: m.id, r });
    }
  } catch (err) {
    say(m.type === 'load' ? 'fatal' : 'error', { id: m.id, msg: (m.type === 'load' ? 'caricamento modello: ' : '') + (err && err.message || err) });
  }
};
