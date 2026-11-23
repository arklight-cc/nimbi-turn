import { existsSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Kernel } from '@arklight/nimbi-kernel';
import { describe, expect, it } from 'vitest';
import { turnFeatures, TurnDetector, TurnModule, TurnWorker, TURN_MODEL } from '../src/index.ts';

const modelDir = join('data', 'models', 'smart-turn-v3');
// The model is downloaded separately, so the real tests run only where it exists (skipped in CI)
const haveModel = existsSync(join(modelDir, TURN_MODEL.file));
const dataRoot = () => mkdtempSync(join(tmpdir(), 'turn-'));

describe('Smart Turn input features', () => {
  it("8 s, 80 x 800, in Whisper's range (clipped at max - 8, then (x + 4) / 4)", () => {
    const tone = Float32Array.from({ length: 16000 }, (_, i) => 0.3 * Math.sin((2 * Math.PI * 440 * i) / 16000));
    const f = turnFeatures(tone);
    expect(f.length).toBe(80 * 800);
    let max = -Infinity;
    let min = Infinity;
    for (const v of f) {
      max = Math.max(max, v);
      min = Math.min(min, v);
    }
    expect(max - min).toBeLessThanOrEqual(2 + 1e-6); // 8 / 4
    // every frame of the padded silence has the same value
    expect(f[10]).toBeCloseTo(f[300]!, 6);
  });

  it('uses the last 8 s of longer audio', () => {
    const a = new Float32Array(16000 * 10);
    for (let i = 0; i < a.length; i++) a[i] = Math.sin(i / (i < 32000 ? 3 : 7));
    expect(turnFeatures(a)).toEqual(turnFeatures(a.subarray(32000)));
  });
});

describe('the turn module', () => {
  it('without the model: starts, provides nothing, and says where to get it', async () => {
    const k = new Kernel({ config: { turn: { modelDir: join(tmpdir(), 'no-such-model-dir') } }, dataRoot: dataRoot() });
    k.add(new TurnModule());
    await k.start();
    expect(k.services.has('turn')).toBe(false);
    expect(k.logs.recent().some((r) => r.level === 'warn' && r.msg.includes(TURN_MODEL.repo))).toBe(true);
    await k.stop();
  });

  it.skipIf(!haveModel)(
    'real: the same probability in this process and in the child process',
    async () => {
      const d = (await TurnDetector.load(modelDir))!;
      const p = await d.complete(new Float32Array(16000));
      expect(p).toBeGreaterThanOrEqual(0);
      expect(p).toBeLessThanOrEqual(1);
      await d.dispose();
      const w = await TurnWorker.start(modelDir);
      try {
        expect(await w.complete(new Float32Array(16000))).toBeCloseTo(p, 5);
      } finally {
        w.dispose();
      }
    },
    60_000,
  );

  it.skipIf(!haveModel)(
    'real: the module provides `turn`',
    async () => {
      const k = new Kernel({ config: { turn: { modelDir } }, dataRoot: dataRoot() });
      k.add(new TurnModule());
      await k.start();
      try {
        const p = await k.services.get('turn').complete(new Float32Array(16000));
        expect(p).toBeGreaterThanOrEqual(0);
        expect(p).toBeLessThanOrEqual(1);
      } finally {
        await k.stop();
      }
    },
    60_000,
  );
});
