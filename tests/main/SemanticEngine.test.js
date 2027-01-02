/**
 * @jest-environment node
 *
 * SemanticEngine tests — verify the engine interface contract and the
 * offline neural tier — provider resolution, fallback to hybrid local-hash
 * embeddings, and the deprecated `transformers` alias.
 */
const SemanticEngine = require('../../src/main/SemanticEngine');
const WorkspaceSearch = require('../../src/main/WorkspaceSearch');

function fakeEmbed(texts) {
  return Promise.resolve(
    texts.map((text) => {
      const lower = text.toLowerCase();
      return [lower.includes('banana') ? 1 : 0, lower.includes('rust') ? 1 : 0];
    })
  );
}

afterEach(() => {
  SemanticEngine.setNeuralEmbedderProvider(null);
});

describe('SemanticEngine.defaultEngine', () => {
  test('returns an engine object with the right shape', () => {
    const e = SemanticEngine.defaultEngine();
    expect(e.name).toBe('tf-idf');
    expect(e.isNeural).toBe(false);
    expect(typeof e.rank).toBe('function');
  });

  test('rank() returns WorkspaceSearch-style results', async () => {
    const e = SemanticEngine.defaultEngine();
    const chunks = [
      { path: 'a.md', content: 'rust async with tokio', mtimeMs: 1 },
      { path: 'b.md', content: 'unrelated content', mtimeMs: 1 },
    ];
    const r = await e.rank('rust async', chunks);
    expect(r.length).toBeGreaterThan(0);
    // First result should match the query
    expect(r[0].filePath).toBe('a.md');
    // Shape matches WorkspaceSearch
    for (const hit of r) {
      expect(hit).toHaveProperty('filePath');
      expect(hit).toHaveProperty('score');
      expect(hit).toHaveProperty('snippet');
    }
  });

  test('rank() filters out non-matching chunks', async () => {
    const e = SemanticEngine.defaultEngine();
    const r = await e.rank('rust', [
      { path: 'x.md', content: 'totally unrelated prose about cats' },
      { path: 'y.md', content: 'rust rust rust everywhere' },
    ]);
    expect(r.every((hit) => hit.filePath === 'y.md')).toBe(true);
  });
});

describe('SemanticEngine.getEngine', () => {
  test('returns the default engine for "tf-idf"', async () => {
    const e = await SemanticEngine.getEngine('tf-idf');
    expect(e.isNeural).toBe(false);
  });

  test('returns the default engine for an unknown name (graceful fallback)', async () => {
    const e = await SemanticEngine.getEngine('not-a-real-engine');
    expect(e.isNeural).toBe(false);
    expect(e.name).toBe('tf-idf');
  });

  test('transformers alias without a provider falls back to hybrid', async () => {
    const e = await SemanticEngine.getEngine('transformers', { allowRemote: false });
    expect(e.name).toBe('hybrid');
    expect(e.isNeural).toBe(false);
    expect(e.isLocalEmbedding).toBe(true);
  });

  test('neural engine without a provider falls back to hybrid', async () => {
    const e = await SemanticEngine.getEngine('neural');
    expect(e.name).toBe('hybrid');
    expect(e.isNeural).toBe(false);
    expect(e.isLocalEmbedding).toBe(true);
  });

  test('provider returning { embed, modelName } builds a neural engine', async () => {
    SemanticEngine.setNeuralEmbedderProvider(async () => ({
      embed: fakeEmbed,
      modelName: 'local-test-model',
    }));
    expect(typeof SemanticEngine.getNeuralEmbedderProvider()).toBe('function');

    const e = await SemanticEngine.getEngine('neural');
    expect(e.isNeural).toBe(true);
    expect(e.isLocalEmbedding).toBe(true);
    expect(e.name).toBe('neural:local-test-model');

    const hits = await e.rank('banana', [
      { path: 'a.md', content: 'rust async', mtimeMs: 1 },
      { path: 'b.md', content: 'banana bread', mtimeMs: 2 },
    ]);
    expect(hits.map((h) => h.filePath)).toEqual(['b.md']);
  });

  test('provider returning a bare function is accepted', async () => {
    SemanticEngine.setNeuralEmbedderProvider(async () => fakeEmbed);
    const e = await SemanticEngine.getEngine('neural');
    expect(e.isNeural).toBe(true);
    expect(e.name).toBe('neural:local-gguf');

    const hits = await e.rank('rust', [
      { path: 'a.md', content: 'rust async' },
      { path: 'b.md', content: 'banana bread' },
    ]);
    expect(hits.map((h) => h.filePath)).toEqual(['a.md']);
  });

  test('provider resolving to null falls back to hybrid', async () => {
    SemanticEngine.setNeuralEmbedderProvider(async () => null);
    const e = await SemanticEngine.getEngine('neural');
    expect(e.name).toBe('hybrid');
    expect(e.isNeural).toBe(false);
  });

  test('getEngine accepts direct embed/embedder options and model name overrides', async () => {
    const direct = await SemanticEngine.getEngine('neural', { embed: fakeEmbed });
    expect(direct.isNeural).toBe(true);
    expect(direct.name).toBe('neural:local-gguf');

    const aliased = await SemanticEngine.getEngine('local-gguf', { embed: fakeEmbed });
    expect(aliased.name).toBe('neural:local-gguf');

    const embedderOpt = await SemanticEngine.getEngine('neural', {
      embedder: fakeEmbed,
      modelName: 'custom-model',
    });
    expect(embedderOpt.name).toBe('neural:custom-model');

    const transformers = await SemanticEngine.getEngine('transformers:custom-model', {
      embed: fakeEmbed,
    });
    expect(transformers.name).toBe('neural:custom-model');
  });

  test('runtime embedding failure falls back to hybrid local-hash ranking', async () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
    try {
      SemanticEngine.setNeuralEmbedderProvider(async () => ({
        modelName: 'broken-model',
        embed: async () => {
          throw new Error('gguf worker offline');
        },
      }));
      const e = await SemanticEngine.getEngine('neural');
      expect(e.isNeural).toBe(true);
      expect(e.name).toBe('neural:broken-model');

      const hits = await e.rank('rust async', [
        { path: 'a.md', content: 'rust async runtime', mtimeMs: 1 },
        { path: 'b.md', content: 'banana bread recipe', mtimeMs: 2 },
      ]);
      expect(hits.length).toBeGreaterThan(0);
      expect(hits[0].filePath).toBe('a.md');
      expect(warn).toHaveBeenCalledTimes(1);

      await e.rank('rust async', [{ path: 'a.md', content: 'rust async runtime', mtimeMs: 1 }]);
      expect(warn).toHaveBeenCalledTimes(1);
    } finally {
      warn.mockRestore();
    }
  });

  test('default engine is consistent across calls', () => {
    const a = SemanticEngine.defaultEngine();
    const b = SemanticEngine.defaultEngine();
    expect(a).not.toBe(b);
    expect(a.name).toBe(b.name);
  });
});

describe('SemanticEngine — WorkspaceSearch parity', () => {
  test('default engine returns the same shape WorkspaceSearch.search would', async () => {
    const files = [
      { path: '/a.md', content: 'rust async programming', mtimeMs: 1 },
      { path: '/b.md', content: 'python web dev', mtimeMs: 2 },
    ];
    const e = SemanticEngine.defaultEngine();
    const engineResult = await e.rank('rust', files);
    const directResult = WorkspaceSearch.search({ query: 'rust', files, limit: files.length });
    expect(engineResult.map((r) => r.filePath)).toEqual(directResult.map((r) => r.filePath));
    expect(engineResult[0].score).toBe(directResult[0].score);
  });
});
