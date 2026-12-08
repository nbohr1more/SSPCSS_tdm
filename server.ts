import express from 'express';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname);

const ALLOWED_ROOT_ENTRIES = new Set([
  'framework',
  'glprogs',
  'idlib',
  'renderer',
  'sys',
  'README.md',
  'LICENSE',
]);

const TEXT_EXTENSIONS = new Set([
  '.cpp',
  '.h',
  '.c',
  '.mm',
  '.glsl',
  '.fs',
  '.vs',
  '.md',
  '.txt',
  '.cmake',
  '.conf',
  '.py',
  '.props',
  '.natvis',
  '.patch',
]);

interface TreeNode {
  name: string;
  path: string;
  type: 'dir' | 'file';
  size?: number;
  children?: TreeNode[];
}

interface ParsedCVar {
  name: string;
  defaultValue: string;
  flags: string;
  description: string;
  file: string;
  line: number;
}

interface ShaderNode {
  path: string;
  includes: string[];
  category: 'shadow_mask' | 'stencil' | 'shadow_map' | 'interaction' | 'shared' | 'other';
}

interface SearchHit {
  file: string;
  line: number;
  text: string;
}

function resolveSafePath(relPath: string): string | null {
  const cleaned = relPath.replace(/^\/+/, '');
  const topSegment = cleaned.split('/')[0];
  if (!topSegment || !ALLOWED_ROOT_ENTRIES.has(topSegment)) {
    return null;
  }
  const abs = path.resolve(ROOT_DIR, cleaned);
  if (abs !== ROOT_DIR && !abs.startsWith(ROOT_DIR + path.sep)) {
    return null;
  }
  return abs;
}

async function buildTree(relDir: string): Promise<TreeNode[]> {
  const absDir = path.join(ROOT_DIR, relDir);
  const entries = await fs.readdir(absDir, { withFileTypes: true });
  const nodes: TreeNode[] = [];

  for (const entry of entries) {
    if (entry.name.startsWith('.')) continue;
    const relPath = relDir ? `${relDir}/${entry.name}` : entry.name;
    if (!relDir && !ALLOWED_ROOT_ENTRIES.has(entry.name)) continue;

    if (entry.isDirectory()) {
      const children = await buildTree(relPath);
      if (children.length > 0) {
        nodes.push({
          name: entry.name,
          path: relPath,
          type: 'dir',
          children,
        });
      }
    } else if (entry.isFile()) {
      const ext = path.extname(entry.name).toLowerCase();
      if (relDir.startsWith('sys/win32/rc/res') || relDir.startsWith('sys/osx')) {
        if (!TEXT_EXTENSIONS.has(ext)) continue;
      }
      const stat = await fs.stat(path.join(ROOT_DIR, relPath));
      nodes.push({
        name: entry.name,
        path: relPath,
        type: 'file',
        size: stat.size,
      });
    }
  }

  nodes.sort((a, b) => {
    if (a.type !== b.type) return a.type === 'dir' ? -1 : 1;
    return a.name.localeCompare(b.name);
  });
  return nodes;
}

async function collectFiles(relDir: string, out: string[]): Promise<void> {
  const absDir = path.join(ROOT_DIR, relDir);
  let entries;
  try {
    entries = await fs.readdir(absDir, { withFileTypes: true });
  } catch {
    return;
  }
  for (const entry of entries) {
    if (entry.name.startsWith('.')) continue;
    const relPath = relDir ? `${relDir}/${entry.name}` : entry.name;
    if (!relDir && !ALLOWED_ROOT_ENTRIES.has(entry.name)) continue;
    if (entry.isDirectory()) {
      await collectFiles(relPath, out);
    } else if (entry.isFile()) {
      const ext = path.extname(entry.name).toLowerCase();
      if (TEXT_EXTENSIONS.has(ext) || !ext) {
        out.push(relPath);
      }
    }
  }
}

function unquoteCppLiterals(raw: string): string {
  const parts: string[] = [];
  const strRegex = /"((?:[^"\\]|\\.)*)"/g;
  let match: RegExpExecArray | null;
  while ((match = strRegex.exec(raw)) !== null) {
    parts.push(match[1].replace(/\\n/g, ' ').replace(/\\"/g, '"'));
  }
  return parts.join('').replace(/\s+/g, ' ').trim();
}

async function parseRendererCVars(): Promise<ParsedCVar[]> {
  const files: string[] = [];
  await collectFiles('renderer', files);
  const cvars: ParsedCVar[] = [];
  const cvarRegex = /idCVar(?:Bool)?\s+\w+\s*\(([\s\S]*?)\)\s*;/g;

  for (const file of files) {
    if (!file.endsWith('.cpp')) continue;
    const content = await fs.readFile(path.join(ROOT_DIR, file), 'utf-8');
    let m: RegExpExecArray | null;
    cvarRegex.lastIndex = 0;
    while ((m = cvarRegex.exec(content)) !== null) {
      const block = m[1];
      const line = content.slice(0, m.index).split('\n').length;

      // Split top-level comma arguments
      const args: string[] = [];
      let inStr = false;
      let escaped = false;
      let start = 0;
      for (let i = 0; i < block.length; i++) {
        const ch = block[i];
        if (escaped) {
          escaped = false;
          continue;
        }
        if (ch === '\\') {
          escaped = true;
          continue;
        }
        if (ch === '"') {
          inStr = !inStr;
          continue;
        }
        if (!inStr && ch === ',') {
          args.push(block.slice(start, i).trim());
          start = i + 1;
        }
      }
      args.push(block.slice(start).trim());

      if (args.length >= 4) {
        const name = unquoteCppLiterals(args[0]);
        const defaultValue = unquoteCppLiterals(args[1]);
        const flags = args[2].replace(/\s+/g, ' ').trim();
        const description = unquoteCppLiterals(args[3]);
        if (name) {
          cvars.push({ name, defaultValue, flags, description, file, line });
        }
      }
    }
  }

  cvars.sort((a, b) => a.name.localeCompare(b.name));
  return cvars;
}

async function parseShaderGraph(): Promise<ShaderNode[]> {
  const files: string[] = [];
  await collectFiles('glprogs', files);
  const nodes: ShaderNode[] = [];

  for (const file of files) {
    const content = await fs.readFile(path.join(ROOT_DIR, file), 'utf-8');
    const includes: string[] = [];
    const incRegex = /#pragma\s+tdm_include\s+"([^"]+)"/g;
    let m: RegExpExecArray | null;
    while ((m = incRegex.exec(content)) !== null) {
      const target = m[1].startsWith('glprogs/') ? m[1] : `glprogs/${m[1]}`;
      if (!includes.includes(target)) {
        includes.push(target);
      }
    }

    let category: ShaderNode['category'] = 'other';
    if (file.includes('/shadow_mask/')) category = 'shadow_mask';
    else if (file.includes('/stencil/')) category = 'stencil';
    else if (file.includes('/shadow_map/')) category = 'shadow_map';
    else if (file.includes('/interaction/')) category = 'interaction';
    else if (file.startsWith('glprogs/tdm_')) category = 'shared';

    nodes.push({ path: file, includes, category });
  }

  return nodes;
}

async function startServer() {
  const app = express();
  app.use(express.json());

  app.get('/api/overview', async (_req, res) => {
    try {
      const moduleCounts: Record<string, number> = {};
      for (const dir of ['glprogs', 'renderer', 'framework', 'idlib', 'sys']) {
        const list: string[] = [];
        await collectFiles(dir, list);
        moduleCounts[dir] = list.length;
      }
      const [cvars, shaders, readme] = await Promise.all([
        parseRendererCVars(),
        parseShaderGraph(),
        fs.readFile(path.join(ROOT_DIR, 'README.md'), 'utf-8').catch(() => ''),
      ]);
      res.json({ moduleCounts, cvars, shaders, readme });
    } catch (err) {
      res.status(500).json({ error: String(err) });
    }
  });

  app.get('/api/tree', async (_req, res) => {
    try {
      const tree = await buildTree('');
      res.json({ tree });
    } catch (err) {
      res.status(500).json({ error: String(err) });
    }
  });

  app.get('/api/file', async (req, res) => {
    const relPath = typeof req.query.path === 'string' ? req.query.path : '';
    const abs = resolveSafePath(relPath);
    if (!abs) {
      res.status(400).json({ error: 'Invalid or disallowed file path' });
      return;
    }
    try {
      const stat = await fs.stat(abs);
      if (!stat.isFile()) {
        res.status(400).json({ error: 'Path is not a file' });
        return;
      }
      const content = await fs.readFile(abs, 'utf-8');
      const includes: string[] = [];
      const incRegex = /#(?:include|pragma\s+tdm_include)\s+"([^"]+)"/g;
      let m: RegExpExecArray | null;
      while ((m = incRegex.exec(content)) !== null) {
        const ref = m[1];
        if (relPath.startsWith('glprogs/') && !ref.includes('/')) {
          includes.push(`glprogs/${ref}`);
        } else {
          includes.push(ref);
        }
      }
      res.json({ path: relPath, content, size: stat.size, includes });
    } catch (err) {
      res.status(404).json({ error: String(err) });
    }
  });

  app.get('/api/search', async (req, res) => {
    const q = typeof req.query.q === 'string' ? req.query.q.trim() : '';
    if (q.length < 2) {
      res.json({ hits: [] });
      return;
    }
    try {
      const files: string[] = [];
      for (const dir of ['glprogs', 'renderer', 'framework', 'idlib', 'sys']) {
        await collectFiles(dir, files);
      }
      const needle = q.toLowerCase();
      const hits: SearchHit[] = [];
      for (const file of files) {
        const ext = path.extname(file).toLowerCase();
        if (!TEXT_EXTENSIONS.has(ext)) continue;
        const content = await fs.readFile(path.join(ROOT_DIR, file), 'utf-8');
        if (!content.toLowerCase().includes(needle)) continue;
        const lines = content.split('\n');
        for (let i = 0; i < lines.length; i++) {
          if (lines[i].toLowerCase().includes(needle)) {
            hits.push({
              file,
              line: i + 1,
              text: lines[i].trim().slice(0, 180),
            });
            if (hits.length >= 120) break;
          }
        }
        if (hits.length >= 120) break;
      }
      res.json({ hits });
    } catch (err) {
      res.status(500).json({ error: String(err) });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.join(ROOT_DIR, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(3000, '0.0.0.0', () => {
    console.log('SSPCSS desktop code-slice inspector running on http://0.0.0.0:3000');
  });
}

startServer();
