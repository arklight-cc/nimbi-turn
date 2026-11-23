import { existsSync } from 'node:fs';
import { join } from 'node:path';
import { FRAMES, N_MELS, turnFeatures } from './features.ts';

/**
 * The model: smart-turn-v3.2-cpu.onnx from https://huggingface.co/pipecat-ai/smart-turn-v3
 * (BSD-2, about 8.7 MB, Whisper tiny's encoder plus a classifier).
 */
export const TURN_MODEL = {
  repo: 'pipecat-ai/smart-turn-v3',
  file: 'smart-turn-v3.2-cpu.onnx',
  sizeMB: 8.7,
};

type Ort = typeof import('onnxruntime-node');

/**
 * Runs Smart Turn in this process. Use TurnWorker instead when speech recognition (sherpa-onnx) is
 * loaded in the same process: their onnxruntime builds clash (see worker.ts).
 */
export class TurnDetector {
  private constructor(
    private readonly ort: Ort,
    private readonly session: import('onnxruntime-node').InferenceSession,
  ) {}

  /** null when the model file is not in dir. */
  static async load(dir: string): Promise<TurnDetector | null> {
    const path = join(dir, TURN_MODEL.file);
    if (!existsSync(path)) return null;
    const ort = await import('onnxruntime-node');
    const session = await ort.InferenceSession.create(path, { interOpNumThreads: 1, intraOpNumThreads: 2, graphOptimizationLevel: 'all' });
    return new TurnDetector(ort, session);
  }

  /** How likely the speaker has finished (0 to 1). audio: 16 kHz mono, from the start of the utterance. */
  async complete(audio: Float32Array): Promise<number> {
    const feats = turnFeatures(audio);
    const r = await this.session.run({ input_features: new this.ort.Tensor('float32', feats, [1, N_MELS, FRAMES]) });
    const v = (r[this.session.outputNames[0]!]!.data as Float32Array)[0]!;
    // The output is named logits, but the official notes say it is already a probability. Apply a sigmoid when outside 0..1
    return v >= 0 && v <= 1 ? v : 1 / (1 + Math.exp(-v));
  }

  async dispose(): Promise<void> {
    await this.session.release();
  }
}
