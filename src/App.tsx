import { useEffect, useMemo, useState } from 'react';
import {
  BookOpen,
  ChevronDown,
  ChevronRight,
  Code2,
  FileCode2,
  Folder,
  FolderOpen,
  GitBranch,
  Layers,
  Search,
  SlidersHorizontal,
  X,
} from 'lucide-react';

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

interface OverviewResponse {
  moduleCounts: Record<string, number>;
  cvars: ParsedCVar[];
  shaders: ShaderNode[];
  readme: string;
}

interface FileResponse {
  path: string;
  content: string;
  size: number;
  includes: string[];
}

interface SearchHit {
  file: string;
  line: number;
  text: string;
}

type ActiveTab = 'browser' | 'pipeline' | 'cvars' | 'readme';

const KEY_SLICE_FILES = [
  { label: 'shadow_mask.frag.glsl', path: 'glprogs/stages/shadow_mask/shadow_mask.frag.glsl', tag: 'Pass 1' },
  { label: 'shadow_filter.frag.glsl', path: 'glprogs/stages/shadow_mask/shadow_filter.frag.glsl', tag: 'Pass 2' },
  { label: 'tdm_shadowstencilsoft.glsl', path: 'glprogs/tdm_shadowstencilsoft.glsl', tag: 'SSABSS' },
  { label: 'tdm_shadowstencilsoft_ssabss.glsl', path: 'glprogs/tdm_shadowstencilsoft_ssabss.glsl', tag: 'Blocker' },
  { label: 'tdm_shadowmaps.glsl', path: 'glprogs/tdm_shadowmaps.glsl', tag: 'Maps' },
  { label: 'stencil_penumbra.frag.glsl', path: 'glprogs/stages/stencil/stencil_penumbra.frag.glsl', tag: 'Pre-pass' },
  { label: 'InteractionStage.cpp', path: 'renderer/backend/stages/InteractionStage.cpp', tag: 'C++' },
  { label: 'StencilShadowStage.cpp', path: 'renderer/backend/stages/StencilShadowStage.cpp', tag: 'C++' },
  { label: 'ShadowMapStage.cpp', path: 'renderer/backend/stages/ShadowMapStage.cpp', tag: 'C++' },
];

const PIPELINE_STAGES = [
  {
    step: '01',
    title: 'G-Buffer & Light-Space Shadow Map',
    description:
      'Renders scene depth & view normals, plus the 6-face cube-atlas shadow map depth buffer from the light origin.',
    files: [
      'glprogs/stages/depth/depth.frag.glsl',
      'glprogs/stages/shadow_map/shadow_map.vert.glsl',
      'renderer/backend/stages/ShadowMapStage.cpp',
    ],
  },
  {
    step: '02',
    title: 'Hard Shadow & Blocker Gap Mask Pass',
    description:
      'Reconstructs world position from depth, computes central bilinear hard shadow mask (R) and mean blocker gap in world units (G) via shadow map search or screen-space depth cone search.',
    files: [
      'glprogs/stages/shadow_mask/shadow_mask.frag.glsl',
      'glprogs/stages/stencil/stencil_penumbra.frag.glsl',
      'glprogs/tdm_shadowmaps.glsl',
      'glprogs/tdm_shadowstencilsoft_ssabss.glsl',
    ],
  },
  {
    step: '03',
    title: 'Anisotropic SSABSS Screen-Space Filter',
    description:
      'Builds tangent-plane basis with light-grazing normal foreshortening, projects blur ellipse to screen UV space, and applies Vogel/Poisson disk filtering with analytic depth edge-stopping and two-penumbra umbra blend.',
    files: [
      'glprogs/stages/shadow_mask/shadow_filter.frag.glsl',
      'glprogs/tdm_shadowstencilsoft.glsl',
      'glprogs/tdm_poissondisk.glsl',
    ],
  },
  {
    step: '04',
    title: 'Interaction / Deferred Lighting Pass',
    description:
      'Evaluates direct light contribution multiplied by the filtered screen-space shadow factor in the surface interaction pass.',
    files: [
      'renderer/backend/stages/InteractionStage.cpp',
      'glprogs/stages/interaction/interaction.shadowmap.fs.glsl',
      'glprogs/stages/interaction/interaction.stencil.fs.glsl',
    ],
  },
];

function TreeBranch({
  nodes,
  expanded,
  selectedPath,
  onToggleDir,
  onSelectFile,
  depth = 0,
}: {
  nodes: TreeNode[];
  expanded: Set<string>;
  selectedPath: string;
  onToggleDir: (path: string) => void;
  onSelectFile: (path: string) => void;
  depth?: number;
}) {
  return (
    <div>
      {nodes.map((node) => {
        if (node.type === 'dir') {
          const isOpen = expanded.has(node.path);
          return (
            <div key={node.path}>
              <button
                type="button"
                onClick={() => onToggleDir(node.path)}
                style={{ paddingLeft: `${depth * 12 + 8}px` }}
                className="w-full flex items-center gap-1.5 py-1 pr-2 text-left text-xs text-zinc-300 hover:bg-zinc-800/70 rounded transition-colors"
              >
                {isOpen ? (
                  <ChevronDown className="w-3.5 h-3.5 text-zinc-500 shrink-0" />
                ) : (
                  <ChevronRight className="w-3.5 h-3.5 text-zinc-500 shrink-0" />
                )}
                {isOpen ? (
                  <FolderOpen className="w-3.5 h-3.5 text-amber-400/90 shrink-0" />
                ) : (
                  <Folder className="w-3.5 h-3.5 text-amber-400/80 shrink-0" />
                )}
                <span className="truncate font-medium">{node.name}</span>
              </button>
              {isOpen && node.children && (
                <TreeBranch
                  nodes={node.children}
                  expanded={expanded}
                  selectedPath={selectedPath}
                  onToggleDir={onToggleDir}
                  onSelectFile={onSelectFile}
                  depth={depth + 1}
                />
              )}
            </div>
          );
        }

        const isSelected = selectedPath === node.path;
        return (
          <button
            key={node.path}
            type="button"
            onClick={() => onSelectFile(node.path)}
            style={{ paddingLeft: `${depth * 12 + 24}px` }}
            className={`w-full flex items-center gap-1.5 py-1 pr-2 text-left text-xs rounded transition-colors ${
              isSelected
                ? 'bg-amber-500/15 text-amber-300 font-medium'
                : 'text-zinc-400 hover:bg-zinc-800/60 hover:text-zinc-200'
            }`}
          >
            <FileCode2 className="w-3.5 h-3.5 shrink-0 opacity-75" />
            <span className="truncate">{node.name}</span>
          </button>
        );
      })}
    </div>
  );
}

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('browser');
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [tree, setTree] = useState<TreeNode[]>([]);
  const [expandedDirs, setExpandedDirs] = useState<Set<string>>(
    () => new Set(['glprogs', 'glprogs/stages', 'glprogs/stages/shadow_mask', 'glprogs/stages/stencil', 'renderer', 'renderer/backend', 'renderer/backend/stages'])
  );
  const [selectedFile, setSelectedFile] = useState<string>('glprogs/stages/shadow_mask/shadow_filter.frag.glsl');
  const [highlightLine, setHighlightLine] = useState<number | null>(null);
  const [fileData, setFileData] = useState<FileResponse | null>(null);
  const [loadingFile, setLoadingFile] = useState(false);

  const [searchQuery, setSearchQuery] = useState('');
  const [searchHits, setSearchHits] = useState<SearchHit[]>([]);
  const [searching, setSearching] = useState(false);

  const [cvarFilter, setCvarFilter] = useState('');
  const [cvarScope, setCvarScope] = useState<'shadow' | 'all'>('shadow');

  useEffect(() => {
    fetch('/api/overview')
      .then((r) => r.json())
      .then((data: OverviewResponse) => setOverview(data))
      .catch(() => {});

    fetch('/api/tree')
      .then((r) => r.json())
      .then((data: { tree: TreeNode[] }) => setTree(data.tree || []))
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (!selectedFile) return;
    setLoadingFile(true);
    fetch(`/api/file?path=${encodeURIComponent(selectedFile)}`)
      .then((r) => r.json())
      .then((data: FileResponse) => {
        setFileData(data);
        setLoadingFile(false);
      })
      .catch(() => setLoadingFile(false));
  }, [selectedFile]);

  useEffect(() => {
    const q = searchQuery.trim();
    if (q.length < 2) {
      setSearchHits([]);
      return;
    }
    const timer = setTimeout(() => {
      setSearching(true);
      fetch(`/api/search?q=${encodeURIComponent(q)}`)
        .then((r) => r.json())
        .then((data: { hits: SearchHit[] }) => {
          setSearchHits(data.hits || []);
          setSearching(false);
        })
        .catch(() => setSearching(false));
    }, 200);
    return () => clearTimeout(timer);
  }, [searchQuery]);

  const openFile = (filePath: string, line?: number) => {
    const parts = filePath.split('/');
    setExpandedDirs((prev) => {
      const next = new Set(prev);
      for (let i = 1; i < parts.length; i++) {
        next.add(parts.slice(0, i).join('/'));
      }
      return next;
    });
    setSelectedFile(filePath);
    setHighlightLine(line ?? null);
    setActiveTab('browser');
  };

  const toggleDir = (dirPath: string) => {
    setExpandedDirs((prev) => {
      const next = new Set(prev);
      if (next.has(dirPath)) next.delete(dirPath);
      else next.add(dirPath);
      return next;
    });
  };

  const filteredCVars = useMemo(() => {
    if (!overview) return [];
    const q = cvarFilter.trim().toLowerCase();
    return overview.cvars.filter((c) => {
      if (cvarScope === 'shadow') {
        const n = c.name.toLowerCase();
        if (!n.includes('shadow') && !n.includes('ssabss') && !n.includes('stencil')) {
          return false;
        }
      }
      if (!q) return true;
      return (
        c.name.toLowerCase().includes(q) ||
        c.description.toLowerCase().includes(q) ||
        c.file.toLowerCase().includes(q)
      );
    });
  }, [overview, cvarFilter, cvarScope]);

  const lines = useMemo(() => {
    if (!fileData?.content) return [];
    return fileData.content.split('\n');
  }, [fileData]);

  return (
    <div className="h-screen w-screen flex flex-col bg-zinc-950 text-zinc-100 select-none">
      {/* Top Bar */}
      <header className="h-12 shrink-0 border-b border-zinc-800 bg-zinc-900/80 px-4 flex items-center justify-between gap-4">
        <div className="flex items-center gap-3 min-w-0">
          <div className="w-7 h-7 rounded bg-amber-500/15 border border-amber-500/30 flex items-center justify-center text-amber-400">
            <Code2 className="w-4 h-4" />
          </div>
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <h1 className="text-sm font-semibold tracking-tight text-zinc-100 truncate">
                SSPCSS_tdm
              </h1>
              <span className="text-[11px] font-mono px-1.5 py-0.5 rounded bg-zinc-800 text-zinc-300 border border-zinc-700">
                Desktop C++ / GLSL 330 Slice
              </span>
            </div>
          </div>
        </div>

        <nav className="flex items-center gap-1 bg-zinc-950/80 p-1 rounded-lg border border-zinc-800">
          <button
            type="button"
            onClick={() => setActiveTab('browser')}
            className={`flex items-center gap-1.5 px-3 py-1 rounded text-xs font-medium transition-colors ${
              activeTab === 'browser' ? 'bg-zinc-800 text-amber-300' : 'text-zinc-400 hover:text-zinc-200'
            }`}
          >
            <FileCode2 className="w-3.5 h-3.5" />
            Code Browser
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('pipeline')}
            className={`flex items-center gap-1.5 px-3 py-1 rounded text-xs font-medium transition-colors ${
              activeTab === 'pipeline' ? 'bg-zinc-800 text-amber-300' : 'text-zinc-400 hover:text-zinc-200'
            }`}
          >
            <Layers className="w-3.5 h-3.5" />
            4-Pass Pipeline
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('cvars')}
            className={`flex items-center gap-1.5 px-3 py-1 rounded text-xs font-medium transition-colors ${
              activeTab === 'cvars' ? 'bg-zinc-800 text-amber-300' : 'text-zinc-400 hover:text-zinc-200'
            }`}
          >
            <SlidersHorizontal className="w-3.5 h-3.5" />
            CVars ({overview ? overview.cvars.length : '...'})
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('readme')}
            className={`flex items-center gap-1.5 px-3 py-1 rounded text-xs font-medium transition-colors ${
              activeTab === 'readme' ? 'bg-zinc-800 text-amber-300' : 'text-zinc-400 hover:text-zinc-200'
            }`}
          >
            <BookOpen className="w-3.5 h-3.5" />
            README
          </button>
        </nav>

        <div className="hidden lg:flex items-center gap-3 text-[11px] font-mono text-zinc-400">
          {overview &&
            Object.entries(overview.moduleCounts).map(([dir, count]) => (
              <span key={dir}>
                {dir}/ <span className="text-zinc-200">{count}</span>
              </span>
            ))}
        </div>
      </header>

      {/* Main Content */}
      {activeTab === 'browser' && (
        <div className="flex-1 min-h-0 flex">
          {/* Left Sidebar: Search + Key Files + Tree */}
          <aside className="w-76 shrink-0 border-r border-zinc-800 bg-zinc-900/40 flex flex-col min-h-0">
            <div className="p-2.5 border-b border-zinc-800">
              <div className="relative">
                <Search className="w-3.5 h-3.5 text-zinc-500 absolute left-2.5 top-2.5" />
                <input
                  type="text"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="Search C++ & GLSL slice..."
                  className="w-full bg-zinc-950 border border-zinc-800 rounded pl-8 pr-7 py-1.5 text-xs text-zinc-200 placeholder:text-zinc-600 focus:outline-none focus:border-amber-500/50"
                />
                {searchQuery && (
                  <button
                    type="button"
                    onClick={() => setSearchQuery('')}
                    className="absolute right-2 top-2 text-zinc-500 hover:text-zinc-300"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>
            </div>

            {searchQuery.trim().length >= 2 ? (
              <div className="flex-1 overflow-y-auto p-2 space-y-1">
                <div className="px-1.5 py-1 text-[11px] font-mono text-zinc-500">
                  {searching ? 'Searching...' : `${searchHits.length} matches`}
                </div>
                {searchHits.map((hit, idx) => (
                  <button
                    key={`${hit.file}:${hit.line}:${idx}`}
                    type="button"
                    onClick={() => openFile(hit.file, hit.line)}
                    className="w-full text-left p-2 rounded hover:bg-zinc-800/70 border border-transparent hover:border-zinc-700/60 transition-colors"
                  >
                    <div className="text-[11px] font-mono text-amber-300 truncate">
                      {hit.file}:{hit.line}
                    </div>
                    <div className="text-[11px] font-mono text-zinc-400 truncate mt-0.5">{hit.text}</div>
                  </button>
                ))}
              </div>
            ) : (
              <div className="flex-1 overflow-y-auto flex flex-col">
                <div className="p-2 border-b border-zinc-800/80">
                  <div className="px-1.5 pb-1.5 text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                    Key SSPCSS / SSABSS Files
                  </div>
                  <div className="space-y-0.5">
                    {KEY_SLICE_FILES.map((item) => (
                      <button
                        key={item.path}
                        type="button"
                        onClick={() => openFile(item.path)}
                        className={`w-full flex items-center justify-between gap-2 px-2 py-1 rounded text-xs transition-colors ${
                          selectedFile === item.path
                            ? 'bg-amber-500/15 text-amber-300'
                            : 'text-zinc-300 hover:bg-zinc-800/60'
                        }`}
                      >
                        <span className="truncate font-mono text-[11px]">{item.label}</span>
                        <span className="text-[10px] font-mono px-1.5 py-0.2 rounded bg-zinc-800 text-zinc-400 shrink-0">
                          {item.tag}
                        </span>
                      </button>
                    ))}
                  </div>
                </div>

                <div className="p-1.5 flex-1 overflow-y-auto">
                  <div className="px-2 py-1 text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                    Repository Tree
                  </div>
                  <TreeBranch
                    nodes={tree}
                    expanded={expandedDirs}
                    selectedPath={selectedFile}
                    onToggleDir={toggleDir}
                    onSelectFile={(p) => openFile(p)}
                  />
                </div>
              </div>
            )}
          </aside>

          {/* Code Viewer */}
          <main className="flex-1 min-w-0 flex flex-col bg-zinc-950">
            <div className="h-10 shrink-0 border-b border-zinc-800 bg-zinc-900/40 px-4 flex items-center justify-between gap-4">
              <div className="flex items-center gap-2 min-w-0">
                <span className="text-xs font-mono text-zinc-200 truncate">{selectedFile}</span>
                {fileData && (
                  <span className="text-[11px] font-mono text-zinc-500 shrink-0">
                    {lines.length} lines · {(fileData.size / 1024).toFixed(1)} KB
                  </span>
                )}
              </div>
              {fileData && fileData.includes.length > 0 && (
                <div className="flex items-center gap-1.5 overflow-x-auto max-w-[50%]">
                  <GitBranch className="w-3.5 h-3.5 text-zinc-500 shrink-0" />
                  {fileData.includes.slice(0, 5).map((inc) => (
                    <button
                      key={inc}
                      type="button"
                      onClick={() => openFile(inc)}
                      className="text-[11px] font-mono px-2 py-0.5 rounded bg-zinc-800/80 hover:bg-zinc-700 text-amber-300/90 shrink-0 transition-colors"
                    >
                      {inc.split('/').pop()}
                    </button>
                  ))}
                </div>
              )}
            </div>

            <div className="flex-1 overflow-auto select-text font-mono text-xs leading-5">
              {loadingFile ? (
                <div className="p-6 text-zinc-500">Loading source file...</div>
              ) : (
                <table className="w-full border-collapse">
                  <tbody>
                    {lines.map((line, i) => {
                      const lineNum = i + 1;
                      const isTarget = highlightLine === lineNum;
                      return (
                        <tr
                          key={lineNum}
                          className={isTarget ? 'bg-amber-500/15' : 'hover:bg-zinc-900/50'}
                        >
                          <td className="w-14 px-3 text-right text-zinc-600 select-none border-r border-zinc-900 align-top">
                            {lineNum}
                          </td>
                          <td className="px-4 whitespace-pre text-zinc-200">{line || ' '}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              )}
            </div>
          </main>
        </div>
      )}

      {activeTab === 'pipeline' && (
        <main className="flex-1 overflow-y-auto p-6">
          <div className="max-w-5xl mx-auto space-y-6">
            <div>
              <h2 className="text-base font-semibold text-zinc-100">
                SSPCSS & SSABSS Desktop Rendering Pipeline
              </h2>
              <p className="text-xs text-zinc-400 mt-1">
                Mapped directly from the GLSL 330 shaders in <code className="text-zinc-200">glprogs/</code> and backend stages in{' '}
                <code className="text-zinc-200">renderer/backend/stages/</code>. Click any file to inspect it in the Code Browser.
              </p>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {PIPELINE_STAGES.map((stage) => (
                <div
                  key={stage.step}
                  className="rounded-lg border border-zinc-800 bg-zinc-900/50 p-4 flex flex-col justify-between gap-3"
                >
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-mono px-2 py-0.5 rounded bg-amber-500/15 text-amber-300 border border-amber-500/30">
                        Pass {stage.step}
                      </span>
                      <h3 className="text-sm font-semibold text-zinc-100">{stage.title}</h3>
                    </div>
                    <p className="text-xs text-zinc-400 mt-2 leading-relaxed">{stage.description}</p>
                  </div>
                  <div className="flex flex-wrap gap-1.5 pt-2 border-t border-zinc-800/80">
                    {stage.files.map((f) => (
                      <button
                        key={f}
                        type="button"
                        onClick={() => openFile(f)}
                        className="text-[11px] font-mono px-2 py-1 rounded bg-zinc-950 border border-zinc-800 hover:border-amber-500/50 text-zinc-300 hover:text-amber-300 transition-colors"
                      >
                        {f}
                      </button>
                    ))}
                  </div>
                </div>
              ))}
            </div>

            {overview && (
              <div className="rounded-lg border border-zinc-800 bg-zinc-900/40 p-4">
                <h3 className="text-sm font-semibold text-zinc-100 mb-3">
                  GLSL <code className="text-amber-300">#pragma tdm_include</code> Dependency Graph
                </h3>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5 max-h-96 overflow-y-auto pr-1">
                  {overview.shaders
                    .filter((s) => s.includes.length > 0)
                    .map((s) => (
                      <div
                        key={s.path}
                        className="p-2.5 rounded border border-zinc-800/80 bg-zinc-950/70 flex flex-col gap-1.5"
                      >
                        <button
                          type="button"
                          onClick={() => openFile(s.path)}
                          className="text-left text-xs font-mono text-zinc-200 hover:text-amber-300 truncate"
                        >
                          {s.path}
                        </button>
                        <div className="flex flex-wrap gap-1">
                          {s.includes.map((inc) => (
                            <button
                              key={inc}
                              type="button"
                              onClick={() => openFile(inc)}
                              className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-zinc-800 text-zinc-400 hover:text-amber-300"
                            >
                              → {inc.replace('glprogs/', '')}
                            </button>
                          ))}
                        </div>
                      </div>
                    ))}
                </div>
              </div>
            )}
          </div>
        </main>
      )}

      {activeTab === 'cvars' && (
        <main className="flex-1 overflow-y-auto p-6">
          <div className="max-w-6xl mx-auto space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-base font-semibold text-zinc-100">
                  Extracted Desktop Renderer CVars
                </h2>
                <p className="text-xs text-zinc-400 mt-0.5">
                  Parsed directly from <code className="text-zinc-200">renderer/</code> C++ sources. Click a source location to jump to its definition.
                </p>
              </div>
              <div className="flex items-center gap-2">
                <div className="flex rounded-md border border-zinc-800 bg-zinc-900 p-0.5 text-xs">
                  <button
                    type="button"
                    onClick={() => setCvarScope('shadow')}
                    className={`px-2.5 py-1 rounded ${
                      cvarScope === 'shadow' ? 'bg-zinc-800 text-amber-300' : 'text-zinc-400'
                    }`}
                  >
                    Shadow / SSABSS
                  </button>
                  <button
                    type="button"
                    onClick={() => setCvarScope('all')}
                    className={`px-2.5 py-1 rounded ${
                      cvarScope === 'all' ? 'bg-zinc-800 text-amber-300' : 'text-zinc-400'
                    }`}
                  >
                    All Renderer CVars
                  </button>
                </div>
                <input
                  type="text"
                  value={cvarFilter}
                  onChange={(e) => setCvarFilter(e.target.value)}
                  placeholder="Filter CVars..."
                  className="bg-zinc-900 border border-zinc-800 rounded px-3 py-1.5 text-xs text-zinc-200 placeholder:text-zinc-600 focus:outline-none focus:border-amber-500/50"
                />
              </div>
            </div>

            <div className="rounded-lg border border-zinc-800 overflow-hidden bg-zinc-900/40">
              <table className="w-full text-left border-collapse text-xs">
                <thead className="bg-zinc-900 text-zinc-400 border-b border-zinc-800">
                  <tr>
                    <th className="py-2.5 px-3 font-medium">CVar Name</th>
                    <th className="py-2.5 px-3 font-medium w-24">Default</th>
                    <th className="py-2.5 px-3 font-medium">Description</th>
                    <th className="py-2.5 px-3 font-medium w-56">Source Location</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-zinc-800/70">
                  {filteredCVars.map((c) => (
                    <tr key={`${c.name}-${c.file}-${c.line}`} className="hover:bg-zinc-900/60">
                      <td className="py-2.5 px-3 font-mono text-amber-300 align-top whitespace-nowrap">
                        {c.name}
                      </td>
                      <td className="py-2.5 px-3 font-mono text-zinc-200 align-top">{c.defaultValue}</td>
                      <td className="py-2.5 px-3 text-zinc-400 align-top leading-relaxed">
                        {c.description || <span className="italic text-zinc-600">No description</span>}
                      </td>
                      <td className="py-2.5 px-3 align-top">
                        <button
                          type="button"
                          onClick={() => openFile(c.file, c.line)}
                          className="font-mono text-[11px] text-zinc-300 hover:text-amber-300 text-left"
                        >
                          {c.file.replace('renderer/', '')}:{c.line}
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </main>
      )}

      {activeTab === 'readme' && (
        <main className="flex-1 overflow-y-auto p-6 select-text">
          <div className="max-w-4xl mx-auto rounded-lg border border-zinc-800 bg-zinc-900/40 p-6">
            <h2 className="text-sm font-mono text-amber-300 mb-4">README.md</h2>
            <pre className="whitespace-pre-wrap font-sans text-sm text-zinc-300 leading-relaxed">
              {overview?.readme || 'Loading README.md...'}
            </pre>
          </div>
        </main>
      )}
    </div>
  );
}
