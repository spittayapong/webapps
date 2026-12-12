// Builds exes/histo-mri-mapper/wasm (wasm32-unknown-unknown, +simd128 via the workspace's
// .cargo/config.toml) and copies the module to ./wasm (gitignored).
import { execFileSync } from 'node:child_process';
import { copyFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../../../', import.meta.url));
const crateDir = join(root, 'exes/histo-mri-mapper');
const targetDir = process.env.CARGO_TARGET_DIR ?? join(crateDir, 'target');
execFileSync('cargo', ['build', '--release', '--target', 'wasm32-unknown-unknown', '-p', 'histo-mri-mapper-wasm'], {
  cwd: crateDir,
  stdio: 'inherit',
  env: { ...process.env, CARGO_TARGET_DIR: targetDir },
});
const out = fileURLToPath(new URL('../wasm/', import.meta.url));
mkdirSync(out, { recursive: true });
copyFileSync(join(targetDir, 'wasm32-unknown-unknown/release/histo_mri_mapper_wasm.wasm'), join(out, 'histo_mri_mapper.wasm'));
console.log(`histo-mri-mapper: wrote ${join(out, 'histo_mri_mapper.wasm')}`);
