import type { ModuleCatalog } from '@arklight/nimbi-kernel';
import { TurnModule } from './module.ts';

export * from './client.ts';
export * from './detector.ts';
export * from './features.ts';
export * from './module.ts';

/** The modules this package offers to `nimbi run` (the kernel's [kernel] packages). */
export const nimbiModules: ModuleCatalog = {
  'turn': () => new TurnModule(),
};
