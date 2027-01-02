/**
 * Semantic engine — pluggable interface for DocQA's ranking algorithm.
 *
 * Default engine: term-frequency (TF-idF style) using the WorkspaceSearch
 * ranking. Always present, no install, runs in milliseconds.
 *
 * Neural tier (fully offline): the `neural` engine wraps an injected async
 * embedder (in the app, the built-in Local GGUF embedding worker) and ranks
 * queries and chunks by cosine similarity. No `@xenova/transformers`
 * dependency, no model download, no network. When no embedder is available
 * (or an embedding call fails), it falls back to the `hybrid` engine.
 *
 * Local fallback tier: the `local-hash` engine (LocalEmbeddings) provides
 * dependency-free deterministic feature-hashed embeddings, and `hybrid`
 * blends WorkspaceSearch lexical scores with those local embeddings.
 *
 * The DocQA.ask() function takes an `engine` arg (optional). When omitted,
 * the default is used. A neural or local embedding engine ranks chunks by
 * cosine similarity; the `transformers` engine name is kept as a deprecated
 * alias for the offline neural engine. The interface is intentionally
 * minimal so swapping engines is a one-line change in callers.
 *
 * @module SemanticEngine
 */

const { search } = require('./WorkspaceSearch');
const {
  createLocalEmbeddingEngine,
  createNeuralEmbeddingEngine,
  createHybridEmbeddingEngine,
} = require('./LocalEmbeddings');

let neuralEmbedderProvider = null;

/**
 * Register (or clear, passing null) the async provider that resolves the
 * local neural embedder. The provider may return either an embed function
 * or `{ embed, modelName }`.
 *
 * @param {Function|null} provider
 */
function setNeuralEmbedderProvider(provider) {
  neuralEmbedderProvider = typeof provider === 'function' ? provider : null;
}

/**
 * Return the currently registered neural embedder provider, if any.
 *
 * @returns {Function|null}
 */
function getNeuralEmbedderProvider() {
  return neuralEmbedderProvider;
}

/**
 * Default engine: delegates to WorkspaceSearch's term-frequency ranking.
 * No setup, no IO, always available.
 */
function defaultEngine() {
  return {
    name: 'tf-idf',
    isNeural: false,
    /**
     * Rank chunks by relevance to `question`. Returns the same shape as
     * WorkspaceSearch.search(): [{filePath, snippet, score, ...}]
     *
     * @param {string} question
     * @param {Array<{path:string, content:string, mtimeMs?:number}>} chunks
     * @returns {Promise<Array>}
     */
    async rank(question, chunks) {
      // WorkspaceSearch.search expects raw "files" — each chunk is a file.
      // We pass them through and translate the per-chunk paths back.
      const r = search({ query: question, files: chunks, limit: chunks.length });
      return r;
    },
  };
}

/**
 * Offline neural engine backed by an injected local embedder (for example
 * the built-in Local GGUF worker).
 *
 * The embedder is resolved from, in order: `opts.embed`, `opts.embedder`,
 * or the registered `neuralEmbedderProvider` (which may resolve to an embed
 * function or `{ embed, modelName }`). When none is available the engine
 * degrades to the `hybrid` local-hash + lexical engine. If an embedding call
 * fails at runtime, ranking falls back to `hybrid` and warns once.
 *
 * @param {object} [opts]
 * @param {Function} [opts.embed] async `(texts) => vectors`
 * @param {Function} [opts.embedder] alias for opts.embed
 * @param {string} [opts.modelName='local-gguf']
 * @param {string} [opts.model] legacy model-name override
 * @param {number} [opts.maxChunkChars=2000]
 * @returns {Promise<object>} engine with rank(question, chunks)
 */
async function neuralEngine(opts = {}) {
  let embed = null;
  let resolvedModelName = null;

  if (typeof opts.embed === 'function') {
    embed = opts.embed;
  } else if (typeof opts.embedder === 'function') {
    embed = opts.embedder;
  } else if (typeof neuralEmbedderProvider === 'function') {
    let resolved = null;
    try {
      resolved = await neuralEmbedderProvider();
    } catch {
      resolved = null;
    }
    if (typeof resolved === 'function') {
      embed = resolved;
    } else if (resolved && typeof resolved === 'object' && typeof resolved.embed === 'function') {
      embed = resolved.embed;
      if (typeof resolved.modelName === 'string' && resolved.modelName.trim()) {
        resolvedModelName = resolved.modelName.trim();
      }
    }
  }

  if (!embed) return hybridEngine(opts);

  const modelName =
    resolvedModelName ||
    (typeof opts.modelName === 'string' && opts.modelName.trim()) ||
    (typeof opts.model === 'string' && opts.model.trim()) ||
    'local-gguf';
  const neural = createNeuralEmbeddingEngine({
    embed,
    modelName,
    maxChunkChars: opts.maxChunkChars,
  });
  const fallback = hybridEngine(opts);
  let warned = false;

  return {
    ...neural,
    isNeural: opts.isNeural !== false,
    async rank(question, chunks) {
      try {
        return await neural.rank(question, chunks);
      } catch (err) {
        if (!warned) {
          warned = true;
          console.warn(
            '[SemanticEngine] Local neural embedding failed — using hybrid fallback:',
            err && err.message ? err.message : err
          );
        }
        return fallback.rank(question, chunks);
      }
    },
  };
}

/**
 * Local hashing engine — deterministic feature-hashed embeddings with zero
 * external dependencies (not a learned model; `isNeural: false`,
 * `isLocalEmbedding: true`). Graceful fallback when the neural model is
 * unavailable.
 *
 * @param {object} [opts] dimensions / ngramRange / maxChunkChars / removeStopwords
 * @returns {object} engine with name 'local-hash'
 */
function localEngine(opts = {}) {
  return createLocalEmbeddingEngine(opts);
}

/**
 * Hybrid engine — combines WorkspaceSearch lexical scores (normalised) with
 * local embedding cosine similarity.
 *
 * @param {object} [opts] weights + local embedding options
 * @returns {object} engine with name 'hybrid'
 */
function hybridEngine(opts = {}) {
  return createHybridEmbeddingEngine(opts);
}

/**
 * Parse dimensions from a `local-hash:<dims>` engine name.
 * Returns null when the suffix is missing or not a positive finite number.
 */
function parseLocalHashDimensions(name) {
  const raw = name.slice('local-hash:'.length);
  if (!raw) return null;
  const n = Number(raw);
  return Number.isFinite(n) && n > 0 ? n : null;
}

/**
 * Get an engine by name.
 *
 *   - 'tf-idf' (default)           → WorkspaceSearch term-frequency engine
 *   - 'local' | 'local-hash' |
 *     'hashing' | 'local-hash:<d>' → local hashing embeddings (`<d>` overrides dimensions)
 *   - 'hybrid'                     → lexical + local embeddings
 *   - 'neural' | 'local-gguf' |
 *     'gguf'                       → offline neural engine, hybrid fallback
 *   - 'transformers' | 'transformers:<model>' → deprecated alias for the
 *     offline neural engine (falls back to hybrid when no embedder is set)
 *
 * Unknown names fall back to defaultEngine().
 *
 * @param {string} [name='tf-idf']
 * @param {object} [opts]
 * @returns {Promise<object>} engine
 */
async function getEngine(name = 'tf-idf', opts = {}) {
  const raw = typeof name === 'string' ? name.trim() : '';
  const key = raw.toLowerCase();
  if (key === 'tf-idf') return defaultEngine();
  if (key === 'local' || key === 'local-hash' || key === 'hashing') {
    return localEngine(opts);
  }
  if (key.startsWith('local-hash:')) {
    const dims = parseLocalHashDimensions(key);
    if (dims !== null) return localEngine({ ...opts, dimensions: dims });
    return localEngine(opts);
  }
  if (key === 'hybrid') return hybridEngine(opts);
  if (key === 'neural' || key === 'local-gguf' || key === 'gguf') {
    return neuralEngine(opts);
  }
  if (key === 'transformers' || key.startsWith('transformers:')) {
    const suffix = raw.startsWith('transformers:')
      ? raw.slice('transformers:'.length).trim()
      : '';
    return neuralEngine({
      ...opts,
      modelName: opts.modelName || (suffix ? suffix : undefined),
    });
  }
  return defaultEngine();
}

module.exports = {
  defaultEngine,
  neuralEngine,
  localEngine,
  hybridEngine,
  getEngine,
  setNeuralEmbedderProvider,
  getNeuralEmbedderProvider,
};
