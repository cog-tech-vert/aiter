import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { mkdir, writeFile, rename } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { resolve } from 'node:path';
import { buildSnapshot } from './model.mjs';

const exec = promisify(execFile);
export async function fetchSnapshot() {
  const [issues, prs] = await Promise.all([
    exec('gh', ['issue', 'list', '-R', 'ROCm/aiter', '--state', 'all', '--limit', '10000', '--json', 'number,title,body,labels,url,updatedAt,assignees,state,stateReason,closedAt'], { maxBuffer: 64 * 1024 * 1024, timeout: 120000 }),
    exec('gh', ['pr', 'list', '-R', 'cog-tech-vert/aiter', '--state', 'all', '--limit', '1000', '--json', 'number,title,state,url'], { maxBuffer: 8 * 1024 * 1024, timeout: 120000 }),
  ]);
  const parsed = JSON.parse(issues.stdout);
  if (parsed.length >= 10000) throw new Error('Issue limit reached; refusing an incomplete refresh.');
  const snapshot = buildSnapshot(parsed, JSON.parse(prs.stdout));
  if (!snapshot.issues.length) throw new Error('Empty source response; keeping the last successful snapshot.');
  return snapshot;
}

export async function persistSnapshot(snapshot, dir) {
  await mkdir(dir, { recursive: true });
  await writeFile(resolve(dir, 'snapshot.tmp.json'), JSON.stringify(snapshot, null, 2));
  await rename(resolve(dir, 'snapshot.tmp.json'), resolve(dir, 'snapshot.json'));
}

if (process.argv[1] && fileURLToPath(import.meta.url) === resolve(process.argv[1])) {
  const snapshot = await fetchSnapshot();
  await persistSnapshot(snapshot, fileURLToPath(new URL('./data', import.meta.url)));
  console.log(`Synced ${snapshot.issues.length} Triton issues from ${snapshot.scannedIssues} upstream issues.`);
}
