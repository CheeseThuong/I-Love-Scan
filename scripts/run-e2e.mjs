import { spawn } from 'node:child_process';
import https from 'node:https';
import path from 'node:path';

const PORT = 4173;
const URL = `https://127.0.0.1:${PORT}/`;

function probeHttps() {
  return new Promise((resolve) => {
    const req = https.get(URL, { rejectUnauthorized: false, timeout: 1500 }, (res) => {
      res.resume();
      resolve(res.statusCode === 200);
    });
    req.on('error', () => resolve(false));
    req.on('timeout', () => {
      req.destroy();
      resolve(false);
    });
  });
}

async function waitForServer(maxMs = 30_000) {
  const deadline = Date.now() + maxMs;
  while (Date.now() < deadline) {
    if (await probeHttps()) return true;
    await new Promise((r) => setTimeout(r, 400));
  }
  return false;
}

async function main() {
  const viteBin = path.resolve(process.cwd(), 'node_modules/vite/bin/vite.js');
  const server = spawn(
    process.execPath,
    [viteBin, 'preview', '--port', String(PORT), '--strictPort', '--host', '127.0.0.1'],
    { stdio: ['ignore', 'pipe', 'pipe'] }
  );

  try {
    const ready = await waitForServer();
    if (!ready) {
      throw new Error(`Vite preview failed to start on ${URL}`);
    }

    const pwCli = path.resolve(process.cwd(), 'node_modules/@playwright/test/cli.js');
    const args = [pwCli, 'test', ...process.argv.slice(2)];
    const exitCode = await new Promise((resolve) => {
      const child = spawn(process.execPath, args, { stdio: 'inherit' });
      child.on('exit', (code) => resolve(code ?? 1));
    });

    server.kill('SIGKILL');
    process.exit(exitCode);
  } catch (err) {
    server.kill('SIGKILL');
    console.error(err);
    process.exit(1);
  }
}

main();

