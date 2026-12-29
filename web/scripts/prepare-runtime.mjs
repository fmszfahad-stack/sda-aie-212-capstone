import { copyFile, mkdir } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';

const source = new URL('../node_modules/onnxruntime-web/dist/', import.meta.url);
const target = new URL('../public/runtime/', import.meta.url);
await mkdir(fileURLToPath(target), { recursive: true });
for (const name of ['ort-wasm-simd-threaded.wasm', 'ort-wasm-simd-threaded.mjs']) {
  await copyFile(new URL(name, source), new URL(name, target));
}
