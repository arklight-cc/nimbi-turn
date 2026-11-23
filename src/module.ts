import { join } from 'node:path';
import { parseSection, z, type ModuleContext, type NimbiModule } from '@arklight/nimbi-kernel';
import { TurnWorker } from './client.ts';
import { TURN_MODEL } from './detector.ts';

export const turnConfigSchema = z.object({
  /** The folder that holds smart-turn-v3.2-cpu.onnx. */
  modelDir: z.string().default(join('data', 'models', 'smart-turn-v3')),
});
export type TurnConfig = z.output<typeof turnConfigSchema>;

/**
 * Provides the `turn` service. Without the model it provides nothing and says so; users of `turn`
 * then end an utterance after a fixed gap.
 */
export class TurnModule implements NimbiModule {
  readonly id = 'turn';
  readonly configSection = 'turn';
  readonly provides = ['turn'];
  readonly needs = [];
  private worker: TurnWorker | null = null;

  async start(ctx: ModuleContext): Promise<void> {
    const cfg = parseSection(turnConfigSchema, ctx.config, 'turn');
    try {
      this.worker = await TurnWorker.start(cfg.modelDir);
    } catch (e) {
      ctx.log.warn(
        `end-of-turn detection is off (${e instanceof Error ? e.message : String(e)}). ` +
          `Model: ${TURN_MODEL.file} from https://huggingface.co/${TURN_MODEL.repo} (about ${TURN_MODEL.sizeMB} MB) into ${cfg.modelDir}`,
      );
      return;
    }
    ctx.services.provide('turn', this.worker);
    ctx.log.info('end-of-turn detection: Smart Turn v3.2');
  }

  async stop(): Promise<void> {
    this.worker?.dispose();
    this.worker = null;
  }
}
