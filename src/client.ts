import { fork, type ChildProcess } from 'node:child_process';
import { existsSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import type { TurnService } from '@arklight/nimbi-kernel';
import { TURN_MODEL } from './detector.ts';
import { TURN_DIR_ENV, type TurnWorkerReply, type TurnWorkerRequest } from './worker.ts';
import { tsxExecArgv } from '@arklight/nimbi-kernel';

/** End-of-turn detection in a child process (see worker.ts). start fails when the model is missing or does not load. */
export class TurnWorker implements TurnService {
  private nextId = 1;
  private readonly waiting = new Map<number, { resolve: (p: number) => void; reject: (e: Error) => void }>();

  private constructor(private readonly child: ChildProcess) {
    child.on('message', (m: TurnWorkerReply) => {
      if (m.type !== 'result' && m.type !== 'error') return;
      const w = this.waiting.get(m.id);
      if (!w) return;
      this.waiting.delete(m.id);
      if (m.type === 'result') w.resolve(m.p);
      else w.reject(new Error(m.error));
    });
    const failAll = (e: Error) => {
      for (const w of this.waiting.values()) w.reject(e);
      this.waiting.clear();
    };
    child.on('error', failAll);
    child.on('exit', () => failAll(new Error('the end-of-turn process exited')));
  }

  static start(dir: string): Promise<TurnWorker> {
    if (!existsSync(join(dir, TURN_MODEL.file))) return Promise.reject(new Error(`no model: ${join(dir, TURN_MODEL.file)}`));
    const child = fork(fileURLToPath(new URL('./worker.ts', import.meta.url)), [], {
      execArgv: tsxExecArgv(),
      env: { ...process.env, [TURN_DIR_ENV]: dir },
      serialization: 'advanced', // pass Float32Array as is
      stdio: ['ignore', 'inherit', 'inherit', 'ipc'],
    });
    return new Promise((resolve, reject) => {
      const fail = (e: Error) => {
        child.kill();
        reject(e);
      };
      const exited = (code: number | null) => fail(new Error(`the end-of-turn process exited before starting (${code})`));
      child.once('error', fail);
      child.once('exit', exited);
      child.once('message', (m: TurnWorkerReply) => {
        child.off('error', fail);
        child.off('exit', exited);
        if (m.type === 'ready') resolve(new TurnWorker(child));
        else fail(new Error(m.type === 'fatal' ? m.error : 'could not start end-of-turn detection'));
      });
    });
  }

  complete(audio: Float32Array): Promise<number> {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.waiting.set(id, { resolve, reject });
      this.child.send({ id, audio } satisfies TurnWorkerRequest);
    });
  }

  dispose(): void {
    this.child.kill();
  }
}
