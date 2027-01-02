# 2027-01-02 — Local GGUF auto-unload guard & offline neural semantic search

Two additions chosen by the user after the v5.1.6 local-model unload fix.

## Feature 1 — Local GGUF auto-unload + live memory readout

### Goal
- Unload an idle Local GGUF worker automatically after a configurable period
  (default 15 minutes, `0` = off) so RAM/VRAM are returned without user action.
- Show live worker memory in the Local GGUF Models dialog (`~MB RSS`, PID,
  running/not running) and in the AI Assistant Settings usage summary.

### Design
- `LocalLlama` config gains `autoUnloadMinutes` (default `15`; integer 0–1440,
  normalised by `normalizeConfig`). Stored under `localLlama` in settings.json
  via the existing `local-llama:save-config` / `local-llama:load` allow-lists
  (add the key to both whitelists in `src/main.js`).
- `LocalLlamaWorker.js` handles request method `metrics` →
  `{ pid, rss, heapUsed, heapTotal, external, arrayBuffers, uptimeSeconds }`
  from `process.memoryUsage()`.
- `LocalLlamaHost.js`:
  - `getMetrics()`: no worker → `{ running: false, pid: null, rss: 0, heapUsed: 0,
    external: 0, loaded }`; worker alive → send `metrics` request (does **not**
    count as user activity) and merge `{ running: true, loaded, modelName,
    gpuBackend }`.
  - Idle timer: armed when a worker exists and `autoUnloadMinutes > 0`; cleared
    while any activity request (`loadModel`, `generate`, `embed`, `detectGpu`,
    `saveConfig`-driven reload) is pending and re-armed when activity settles
    with zero pending activity; `metrics` requests never reset it. On fire: if
    activity pending, re-arm briefly (e.g. 5 s); else call `unloadModel()` and
    invoke optional `onAutoUnload(status)` hook (errors swallowed). Timer is
    `.unref()`ed. `unloadModel()`/`dispose()`/`saveConfig()` reschedule/clear.
  - New option `onAutoUnload` passed by `main.js` →
    `broadcastAiAssistantSettingsChanged('local-llama')`.
- IPC: add `local-llama:metrics` handler and preload whitelist entry (returns
  `getMetrics()`); `local-llama:status` also includes `metrics` (awaited,
  failure-tolerant) so existing status consumers get it for free.
- UI:
  - `local-models-dialog.js`: new "Auto-unload when idle" select (`Off`, 5, 10,
    15, 30, 60 minutes; `data-role="auto-unload"`), included in config
    apply/validate/save/load patches; new memory line
    (`data-role="memory"`, e.g. `Worker process: 412.3 MB RSS (PID 12345)` /
    `Worker process: not running`) updated on open and polled every ~2.5 s via
    `local-llama:metrics` while the dialog is open (interval cleared on close).
  - AI Assistant Settings modal usage summary appends worker memory when
    `localStatusCache.metrics && metrics.running` (e.g. `· worker 412 MB`).
- Help/CLAUDE.md notes updated.

### Tests
- `tests/main/LocalLlama.test.js`: `normalizeConfig` default/clamp for
  `autoUnloadMinutes`.
- `tests/main/LocalLlamaHost.test.js`: fake-timer idle auto-unload (fires,
  kills worker, calls `onAutoUnload`, status loaded false); activity resets
  timer; `metrics` requests do not reset it; `autoUnloadMinutes: 0` disables;
  `getMetrics()` no-worker and running-worker shapes.
- `tests/local-models-dialog.test.js`: auto-unload field renders/saves,
  patch includes `autoUnloadMinutes`, memory line renders from status and polls.
- `tests/ai-assistant-plugin.test.js`: usage summary shows worker memory when
  loaded with metrics.

## Feature 2 — Offline neural semantic search (replace dead @xenova/transformers tier)

### Problem
`SemanticEngine.neuralEngine()` requires `@xenova/transformers`, which is not a
dependency, so `getEngine('transformers')` / `DocQA.ask()` silently fall back to
TF-IDF even though `LocalEmbeddings` (feature hashing) and the Local GGUF
embedder (`ragLocalGgufEmbedder` → `localLlamaManager.embed`) already exist.
The doc-qa IPC paths already use the persistent `RagIndex`, so this fixes the
pluggable engine layer and `DocQA.ask`.

### Design
- `LocalEmbeddings.js`: add `createNeuralEmbeddingEngine({ embed, modelName,
  maxChunkChars, cacheSize, batchSize })`:
  - `embed` is an async `texts => number[][]` embedder (e.g. Local GGUF worker).
  - Batch embed with an LRU-ish text→vector cache (default 500 entries);
    truncate chunk text to `maxChunkChars` (2000); cosine similarity (reuse
    `cosineSimilarity` / `SCORE_EPSILON`); hit shape identical to
    `createLocalEmbeddingEngine` (`filePath, snippet, score, mtimeMs, offset,
    matchedTerms?`); sorted score desc then filePath/offset; throws on backend
    errors (validation of vector count/length).
  - Returns `{ name: 'neural:<modelName>', isNeural: true, isLocalEmbedding:
    true, dimensions: null | number, rank }`.
- `SemanticEngine.js`:
  - Remove the undeclared `@xenova/transformers` path.
  - Add `setNeuralEmbedderProvider(fn)` / `getNeuralEmbedderProvider()`;
    `neuralEngine(opts)` resolves an embedder from `opts.embed`/`opts.embedder`
    or the registered provider (sync/async, returning `{ embed, modelName }` or
    a bare function). If no embedder resolves → fall back to `hybridEngine(opts)`
    (local-hash; `isNeural: false`, `isLocalEmbedding: true`). If the neural
    engine's `rank()` throws (model unavailable / backend error) → delegate that
    call to a local hybrid engine fallback (with a one-time console.warn).
  - `getEngine` names: `'neural' | 'local-gguf' | 'gguf' | 'transformers' |
    'transformers:<model>'` → `neuralEngine(opts)`; existing `tf-idf`, `local*`,
    `hybrid`, unknown fallback unchanged.
  - Update docs/comments; export new API.
- `DocQA.js`: `ask({ engine })` accepts a string engine name (resolved via
  `SemanticEngine.getEngine`) in addition to an engine object; default remains
  TF-IDF for compatibility. Update header comment.
- `main.js`: register the Local GGUF embedder provider once after
  `localLlamaManager` is created:
  `SemanticEngine.setNeuralEmbedderProvider(async () => ({ embed: (texts) =>
  ragLocalGgufEmbedder(texts), modelName: path.basename(config.modelPath ||
  'local-gguf') }))`.
- Tests:
  - `tests/main/LocalEmbeddings.test.js`: neural engine ranking with fake
    embedder (deterministic vectors), cache reuse (embed called once per unique
    text), batching, invalid vector count/length errors, snippet/shape/order,
    truncation; update the old “transformers fallback → tf-idf” expectation to
    the new hybrid offline fallback.
  - `tests/main/SemanticEngine.test.js`: `getEngine('neural')` with injected
    provider returns neural engine and ranks; provider failure / no provider
    falls back to hybrid local-hash; `transformers` alias maps to offline
    neural fallback; lazy rank fallback when embed throws.
  - `tests/main/DocQA.test.js`: `ask` accepts engine string `'local'`/`'neural'`
    (with fake provider) and still works.

## Files touched
- `src/main/LocalLlama.js`, `src/main/LocalLlamaHost.js`, `src/main/LocalLlamaWorker.js`
- `src/main/LocalEmbeddings.js`, `src/main/SemanticEngine.js`, `src/main/DocQA.js`
- `src/main.js`, `src/preload.js`
- `src/renderer/local-models-dialog.js`, `src/plugins/built-in/ai-assistant/index.js`
- `src/renderer/app.bundle.js` (rebuild), `src/main/HelpGuide.js` (text), `CLAUDE.md`
- Tests: `tests/main/LocalLlama.test.js`, `tests/main/LocalLlamaHost.test.js`,
  `tests/main/LocalEmbeddings.test.js`, `tests/main/SemanticEngine.test.js`,
  `tests/main/DocQA.test.js`, `tests/local-models-dialog.test.js`,
  `tests/ai-assistant-plugin.test.js`

## Verification
- Targeted Jest suites, `npx eslint` zero warnings, `npm run build:renderer`.
- Real-node smoke: host load + generate + `getMetrics()` + fake-idle auto-unload
  (or short timer) kills worker; `createNeuralEmbeddingEngine` using
  `ragLocalGgufEmbedder`-equivalent worker embed over real GGUF; e2e smoke 43/43.
