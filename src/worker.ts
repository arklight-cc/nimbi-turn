/**
 * Runs end-of-turn detection (Smart Turn) in a child process.
 * In the main process, speech recognition (sherpa-onnx) loads an older onnxruntime.dll first, and loading
 * onnxruntime-node next to it fails with "The operating system cannot run %1" (the same reason embeddings
 * run in their own process).
 */
import { TurnDetector } from './detector.ts';

export type TurnWorkerRequest = { id: number; audio: Float32Array };
export type TurnWorkerReply =
  | { type: 'ready' }
  | { type: 'fatal'; error: string }
  | { type: 'result'; id: number; p: number }
  | { type: 'error'; id: number; error: string };

/** Environment variable that carries the model folder. */
export const TURN_DIR_ENV = 'NIMBI_TURN_DIR';

// Only run as a worker when started by TurnWorker (this file is also imported for its types and constants)
if (process.send && process.env[TURN_DIR_ENV] !== undefined) {
  const send = (m: TurnWorkerReply) => process.send?.(m);
  process.on('disconnect', () => process.exit(0)); // end together with the parent
  try {
    const det = await TurnDetector.load(process.env[TURN_DIR_ENV]!);
    if (!det) {
      send({ type: 'fatal', error: 'no model' });
      process.exit(1);
    }
    process.on('message', (m: TurnWorkerRequest) => {
      det
        .complete(m.audio)
        .then((p) => send({ type: 'result', id: m.id, p }))
        .catch((e: unknown) => send({ type: 'error', id: m.id, error: e instanceof Error ? e.message : String(e) }));
    });
    send({ type: 'ready' });
  } catch (e) {
    send({ type: 'fatal', error: e instanceof Error ? e.message : String(e) });
    process.exit(1);
  }
}
