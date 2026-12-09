const { useState, useEffect, useRef, useMemo } = React;

// Initialize Mermaid in dark developer theme
if (window.mermaid) {
  window.mermaid.initialize({
    startOnLoad: false,
    theme: 'dark',
    securityLevel: 'strict',
    themeVariables: {
      primaryColor: '#1E293B',
      primaryTextColor: '#E2E8F0',
      primaryBorderColor: '#6366F1',
      lineColor: '#64748B',
      secondaryColor: '#0F172A',
      tertiaryColor: '#111827',
    },
  });
}

// ---------------------------------------------------------------------------
// Shared Utilities & UI Primitives
// ---------------------------------------------------------------------------
const renderSafeMarkdown = (mdText) => {
  if (!mdText) return '';
  const rawHtml = window.marked ? window.marked.parse(String(mdText)) : String(mdText);
  return window.DOMPurify ? window.DOMPurify.sanitize(rawHtml) : rawHtml;
};

const apiFetch = async (url, options = {}) => {
  const res = await fetch(url, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
};

const downloadTextFile = (filename, content) => {
  const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
};

const NAV_ITEMS = [
  { id: 'overview', label: 'Repository Overview', group: 'Core' },
  { id: 'explorer', label: 'Repository Explorer', group: 'Core' },
  { id: 'assistant', label: 'AI Code Assistant', group: 'Intelligence' },
  { id: 'explain', label: 'Code Explanation', group: 'Intelligence' },
  { id: 'graph', label: 'Dependency Graph', group: 'Analysis' },
  { id: 'impact', label: 'Change Impact Analyzer', group: 'Analysis' },
  { id: 'duplicates', label: 'Duplicate Code Detector', group: 'Analysis' },
  { id: 'tests', label: 'Test Recommendations', group: 'Quality' },
  { id: 'eval', label: 'RAG Evaluation', group: 'Quality' },
  { id: 'architecture', label: 'Architecture Generator', group: 'Design' },
  { id: 'history', label: 'Indexing & History', group: 'System' },
  { id: 'settings', label: 'Settings', group: 'System' },
];

const Badge = ({ children, color = 'slate' }) => {
  const styles = {
    slate: 'bg-slate-800 text-slate-300 border-slate-700',
    indigo: 'bg-indigo-950/70 text-indigo-300 border-indigo-700/60',
    cyan: 'bg-cyan-950/70 text-cyan-300 border-cyan-700/60',
    emerald: 'bg-emerald-950/70 text-emerald-300 border-emerald-700/60',
    amber: 'bg-amber-950/70 text-amber-300 border-amber-700/60',
    rose: 'bg-rose-950/70 text-rose-300 border-rose-700/60',
    violet: 'bg-violet-950/70 text-violet-300 border-violet-700/60',
  };
  return (
    <span className={`inline-flex items-center px-2 py-0.5 rounded text-[11px] font-mono border ${styles[color] || styles.slate}`}>
      {children}
    </span>
  );
};

const Card = ({ title, subtitle, actions, children, className = '' }) => (
  <div className={`bg-surface-900 border border-slate-800 rounded-xl overflow-hidden ${className}`}>
    {(title || actions) && (
      <div className="px-5 py-3.5 border-b border-slate-800 flex flex-wrap items-center justify-between gap-2 bg-surface-850/60">
        <div>
          {title && <h3 className="text-sm font-semibold text-slate-100">{title}</h3>}
          {subtitle && <p className="text-xs text-slate-400 mt-0.5">{subtitle}</p>}
        </div>
        {actions && <div className="flex items-center gap-2">{actions}</div>}
      </div>
    )}
    <div className="p-5">{children}</div>
  </div>
);

const StatCard = ({ label, value, hint, accent = 'indigo' }) => {
  const accents = {
    indigo: 'border-l-indigo-500',
    cyan: 'border-l-cyan-500',
    emerald: 'border-l-emerald-500',
    amber: 'border-l-amber-500',
    rose: 'border-l-rose-500',
  };
  return (
    <div className={`bg-surface-900 border border-slate-800 border-l-4 ${accents[accent] || accents.indigo} rounded-xl p-4`}>
      <div className="text-xs font-mono uppercase tracking-wider text-slate-400">{label}</div>
      <div className="text-2xl font-bold text-slate-100 mt-1 font-mono">{value}</div>
      {hint && <div className="text-xs text-slate-400 mt-1">{hint}</div>}
    </div>
  );
};

const ErrorBanner = ({ error, onDismiss }) => {
  if (!error) return null;
  return (
    <div className="bg-rose-950/50 border border-rose-700/60 text-rose-200 px-4 py-3 rounded-lg text-xs font-mono flex items-center justify-between gap-3">
      <span>{error}</span>
      {onDismiss && (
        <button onClick={onDismiss} className="text-rose-300 hover:text-white underline">Dismiss</button>
      )}
    </div>
  );
};

const EmptyIndexState = ({ onGoIndex }) => (
  <div className="bg-surface-900 border border-slate-800 rounded-xl p-10 text-center max-w-xl mx-auto my-8">
    <div className="w-12 h-12 rounded-xl bg-indigo-950 border border-indigo-700/60 text-indigo-300 flex items-center justify-center mx-auto mb-4 font-mono text-lg font-bold">
      CM
    </div>
    <h3 className="text-lg font-semibold text-slate-100">No Repository Indexed Yet</h3>
    <p className="text-sm text-slate-400 mt-2 mb-5">
      Index a local repository (like <code className="text-cyan-300 font-mono">./examples/sample_repo</code>) or a GitHub URL to unlock AST exploration, dependency graphs, impact analysis, duplicate detection, and RAG evaluation.
    </p>
    <button
      onClick={onGoIndex}
      className="px-4 py-2 bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold rounded-lg transition"
    >
      Open Indexing &amp; History
    </button>
  </div>
);

const CodeBlock = ({ code, language = 'python' }) => {
  const ref = useRef(null);
  useEffect(() => {
    if (ref.current && window.hljs) {
      ref.current.removeAttribute('data-highlighted');
      window.hljs.highlightElement(ref.current);
    }
  }, [code, language]);

  return (
    <pre className="m-0 overflow-x-auto custom-scrollbar">
      <code ref={ref} className={`language-${language || 'python'}`}>{code}</code>
    </pre>
  );
};

const CodeChunkCard = ({ chunk, defaultExpanded = false }) => {
  const [expanded, setExpanded] = useState(defaultExpanded);
  const [copied, setCopied] = useState(false);
  const meta = chunk.metadata || {};

  const copyCode = (e) => {
    e.stopPropagation();
    navigator.clipboard.writeText(chunk.code || '');
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  return (
    <div className="border border-slate-800 rounded-lg bg-surface-950 overflow-hidden">
      <div
        onClick={() => setExpanded(!expanded)}
        className="px-3.5 py-2 bg-surface-850 flex items-center justify-between cursor-pointer select-none border-b border-slate-800/80 text-xs"
      >
        <div className="flex items-center gap-2 font-mono truncate">
          <span className="text-indigo-400">{expanded ? '[-]' : '[+]'}</span>
          <span className="text-slate-100 font-semibold">{meta.file_path}:{meta.start_line}-{meta.end_line}</span>
          {meta.symbol_path && <Badge color="cyan">{meta.symbol_path}</Badge>}
        </div>
        <div className="flex items-center gap-2 shrink-0">
          {chunk.score !== undefined && (
            <span className="text-[11px] font-mono text-slate-400">
              score: {typeof chunk.score === 'number' ? chunk.score.toFixed(2) : chunk.score}
            </span>
          )}
          <button
            onClick={copyCode}
            className="text-[11px] font-mono px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-700"
          >
            {copied ? 'Copied' : 'Copy'}
          </button>
        </div>
      </div>
      {expanded && (
        <div className="p-3">
          <CodeBlock code={chunk.code} language={meta.language || 'python'} />
        </div>
      )}
    </div>
  );
};

const MermaidView = ({ chart, idSuffix }) => {
  const containerRef = useRef(null);
  const [renderErr, setRenderErr] = useState(null);

  useEffect(() => {
    let cancelled = false;
    const render = async () => {
      if (!chart || !containerRef.current || !window.mermaid) return;
      try {
        setRenderErr(null);
        const uid = `mmd_${idSuffix}_${Math.random().toString(36).slice(2, 8)}`;
        const { svg } = await window.mermaid.render(uid, chart);
        if (!cancelled && containerRef.current) {
          containerRef.current.innerHTML = svg;
        }
      } catch (err) {
        if (!cancelled) setRenderErr(err.message || 'Mermaid render error');
      }
    };
    render();
    return () => { cancelled = true; };
  }, [chart, idSuffix]);

  if (renderErr) {
    return (
      <div className="space-y-2">
        <ErrorBanner error={`Diagram render fallback: ${renderErr}`} />
        <pre className="bg-surface-950 p-3 rounded text-xs font-mono text-slate-300 overflow-x-auto">{chart}</pre>
      </div>
    );
  }
  return <div ref={containerRef} className="mermaid bg-surface-950 border border-slate-800 rounded-lg p-4 overflow-x-auto" />;
};

// ---------------------------------------------------------------------------
// 1. Repository Overview
// ---------------------------------------------------------------------------
const OverviewView = ({ persistDir, overview, loading, error, onRefresh, onNavigate, onSelectTarget }) => {
  if (loading) return <div className="text-sm font-mono text-slate-400 animate-pulse p-6">Loading repository overview...</div>;
  if (error) return <EmptyIndexState onGoIndex={() => onNavigate('history')} />;
  if (!overview) return <EmptyIndexState onGoIndex={() => onNavigate('history')} />;

  const langs = Object.entries(overview.languages || {});
  const totalFiles = Math.max(1, overview.file_count || 1);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-white">{overview.repo_name}</h2>
          <p className="text-xs font-mono text-slate-400 mt-0.5">
            Root: {overview.repo_root || persistDir} &bull; Commit: {overview.git_commit?.slice(0, 10) || 'unknown'} &bull; Indexed: {overview.indexed_at ? new Date(overview.indexed_at).toLocaleString() : 'N/A'}
          </p>
        </div>
        <button onClick={onRefresh} className="px-3 py-1.5 text-xs font-mono bg-slate-800 hover:bg-slate-700 border border-slate-700 rounded-lg text-slate-200">
          Refresh Stats
        </button>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard label="Indexed Files" value={overview.file_count} hint={`${langs.length} language(s)`} accent="indigo" />
        <StatCard label="AST Symbols" value={overview.symbol_count} hint={`${overview.chunk_count} total chunks`} accent="cyan" />
        <StatCard label="Call Edges" value={overview.graph_stats?.call_edges ?? 0} hint={`${overview.graph_stats?.import_edges ?? 0} import edges`} accent="emerald" />
        <StatCard label="Classes / Functions" value={`${overview.node_types?.class || 0} / ${(overview.node_types?.function || 0) + (overview.node_types?.method || 0)}`} hint="Classes / Functions+Methods" accent="amber" />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card title="Language Distribution" subtitle="Files parsed by Tree-sitter grammars">
          <div className="space-y-3">
            {langs.map(([lang, count]) => {
              const pct = Math.round((count / totalFiles) * 100);
              return (
                <div key={lang}>
                  <div className="flex justify-between text-xs font-mono mb-1">
                    <span className="text-slate-200 uppercase">{lang}</span>
                    <span className="text-slate-400">{count} files ({pct}%)</span>
                  </div>
                  <div className="w-full h-2 bg-slate-800 rounded-full overflow-hidden">
                    <div className="h-full bg-indigo-500 rounded-full" style={{ width: `${pct}%` }} />
                  </div>
                </div>
              );
            })}
          </div>
        </Card>

        <Card title="Quick Intelligence Actions" subtitle="Jump directly into analysis workflows">
          <div className="grid grid-cols-2 gap-3">
            {[
              { id: 'graph', title: 'Dependency Graph', desc: 'Explore interactive call & import graph' },
              { id: 'impact', title: 'Change Impact', desc: 'Trace direct & transitive blast radius' },
              { id: 'duplicates', title: 'Duplicate Detector', desc: 'Find exact, AST & semantic clones' },
              { id: 'eval', title: 'RAG Evaluation', desc: 'Measure Precision@K, Recall@K & MRR' },
            ].map((item) => (
              <button
                key={item.id}
                onClick={() => onNavigate(item.id)}
                className="text-left p-3.5 rounded-lg bg-surface-950 hover:bg-surface-800 border border-slate-800 hover:border-indigo-500/50 transition"
              >
                <div className="text-xs font-semibold text-indigo-300">{item.title}</div>
                <div className="text-[11px] text-slate-400 mt-1">{item.desc}</div>
              </button>
            ))}
          </div>
        </Card>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card title="Highest Complexity Symbols" subtitle="Click any symbol to analyze change impact">
          <div className="divide-y divide-slate-800">
            {(overview.top_complex || []).map((item) => (
              <div key={`${item.file_path}:${item.symbol_path}`} className="py-2.5 flex items-center justify-between gap-2 text-xs">
                <div className="truncate">
                  <button
                    onClick={() => { onSelectTarget(item.symbol_path); onNavigate('impact'); }}
                    className="font-mono text-cyan-300 hover:underline font-medium"
                  >
                    {item.symbol_path}
                  </button>
                  <div className="text-[11px] text-slate-500 font-mono">{item.file_path}:{item.start_line}-{item.end_line}</div>
                </div>
                <Badge color={item.complexity >= 6 ? 'rose' : 'amber'}>CC: {item.complexity}</Badge>
              </div>
            ))}
          </div>
        </Card>

        <Card title="Most Connected Symbols" subtitle="Highest incoming + outgoing call edges">
          <div className="divide-y divide-slate-800">
            {(overview.top_connected || []).map((item) => (
              <div key={`${item.file_path}:${item.symbol_path}`} className="py-2.5 flex items-center justify-between gap-2 text-xs">
                <div className="truncate">
                  <button
                    onClick={() => { onSelectTarget(item.symbol_path); onNavigate('explain'); }}
                    className="font-mono text-indigo-300 hover:underline font-medium"
                  >
                    {item.symbol_path}
                  </button>
                  <div className="text-[11px] text-slate-500 font-mono">{item.file_path}:{item.start_line}</div>
                </div>
                <div className="flex gap-1.5 shrink-0">
                  <Badge color="emerald">in: {item.called_by_count}</Badge>
                  <Badge color="cyan">out: {item.calls_count}</Badge>
                </div>
              </div>
            ))}
          </div>
        </Card>
      </div>
    </div>
  );
};

// ---------------------------------------------------------------------------
// 2. Repository Explorer
// ---------------------------------------------------------------------------
const ExplorerView = ({ persistDir, treeData, onSelectTarget, onNavigate }) => {
  const [filter, setFilter] = useState('');
  const [selectedFile, setSelectedFile] = useState(null);
  const [fileContent, setFileContent] = useState(null);
  const [loadingFile, setLoadingFile] = useState(false);
  const [err, setErr] = useState(null);

  const files = treeData?.files || [];
  const filteredFiles = useMemo(() => {
    const q = filter.trim().toLowerCase();
    if (!q) return files;
    return files.filter((f) =>
      f.file_path.toLowerCase().includes(q) ||
      f.symbols.some((s) => s.symbol_path.toLowerCase().includes(q))
    );
  }, [files, filter]);

  useEffect(() => {
    if (!selectedFile && files.length > 0) {
      loadFile(files[0].file_path);
    }
  }, [files]);

  const loadFile = async (filePath) => {
    setSelectedFile(filePath);
    setLoadingFile(true);
    setErr(null);
    try {
      const data = await apiFetch(`/api/explorer/file?persist_dir=${encodeURIComponent(persistDir)}&file_path=${encodeURIComponent(filePath)}`);
      setFileContent(data);
    } catch (e) {
      setErr(e.message);
    } finally {
      setLoadingFile(false);
    }
  };

  if (!files.length) return <EmptyIndexState onGoIndex={() => onNavigate('history')} />;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 h-[calc(100vh-175px)]">
      <div className="lg:col-span-4 bg-surface-900 border border-slate-800 rounded-xl flex flex-col overflow-hidden">
        <div className="p-3 border-b border-slate-800">
          <input
            type="text"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder="Filter files or symbols..."
            className="w-full bg-surface-950 border border-slate-700 rounded-lg px-3 py-2 text-xs font-mono text-slate-200 focus:outline-none focus:border-indigo-500"
          />
        </div>
        <div className="flex-1 overflow-y-auto custom-scrollbar p-2 space-y-1">
          {filteredFiles.map((f) => (
            <div key={f.file_path} className="rounded-lg overflow-hidden">
              <button
                onClick={() => loadFile(f.file_path)}
                className={`w-full text-left px-3 py-2 text-xs font-mono flex items-center justify-between rounded-lg transition ${
                  selectedFile === f.file_path ? 'bg-indigo-600/20 text-indigo-300 border border-indigo-500/40' : 'text-slate-300 hover:bg-surface-800'
                }`}
              >
                <span className="truncate">{f.file_path}</span>
                <Badge color="slate">{f.symbols.length}</Badge>
              </button>
              {selectedFile === f.file_path && f.symbols.length > 0 && (
                <div className="pl-4 pr-2 py-1 space-y-0.5">
                  {f.symbols.map((s) => (
                    <div key={s.chunk_id} className="flex items-center justify-between text-[11px] font-mono py-1 px-2 rounded hover:bg-surface-850 text-slate-400">
                      <span className="truncate text-cyan-300">{s.symbol_path}</span>
                      <span className="text-slate-500">L{s.start_line}-{s.end_line}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          ))}
        </div>
      </div>

      <div className="lg:col-span-8 bg-surface-900 border border-slate-800 rounded-xl flex flex-col overflow-hidden">
        <div className="px-4 py-3 border-b border-slate-800 bg-surface-850/60 flex flex-wrap items-center justify-between gap-2">
          <div className="font-mono text-xs text-slate-200 font-semibold">
            {fileContent?.file_path || selectedFile || 'Select a file'}
            {fileContent?.language && <span className="ml-2"><Badge color="indigo">{fileContent.language}</Badge></span>}
          </div>
          {selectedFile && (
            <div className="flex items-center gap-2">
              <button
                onClick={() => { onSelectTarget(selectedFile); onNavigate('explain'); }}
                className="px-2.5 py-1 text-[11px] font-mono bg-slate-800 hover:bg-slate-700 border border-slate-700 rounded text-slate-200"
              >
                Explain File
              </button>
              <button
                onClick={() => { onSelectTarget(selectedFile); onNavigate('impact'); }}
                className="px-2.5 py-1 text-[11px] font-mono bg-indigo-600/20 hover:bg-indigo-600/30 border border-indigo-500/40 rounded text-indigo-300"
              >
                Analyze Impact
              </button>
              <button
                onClick={() => { onSelectTarget(selectedFile); onNavigate('tests'); }}
                className="px-2.5 py-1 text-[11px] font-mono bg-emerald-600/20 hover:bg-emerald-600/30 border border-emerald-500/40 rounded text-emerald-300"
              >
                Recommend Tests
              </button>
            </div>
          )}
        </div>
        <div className="flex-1 overflow-y-auto custom-scrollbar p-4">
          <ErrorBanner error={err} />
          {loadingFile ? (
            <div className="text-xs font-mono text-slate-400 animate-pulse">Reading source file...</div>
          ) : fileContent ? (
            <CodeBlock code={fileContent.content} language={fileContent.language} />
          ) : null}
        </div>
      </div>
    </div>
  );
};

// ---------------------------------------------------------------------------
// 3. AI Code Assistant
// ---------------------------------------------------------------------------
const AssistantView = ({ persistDir, hasIndex, onNavigate }) => {
  const [question, setQuestion] = useState('');
  const [topK, setTopK] = useState(6);
  const [strategy, setStrategy] = useState('auto');
  const [provider, setProvider] = useState('');
  const [noLlm, setNoLlm] = useState(false);
  const [asking, setAsking] = useState(false);
  const [messages, setMessages] = useState([]);
  const endRef = useRef(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, asking]);

  if (!hasIndex) return <EmptyIndexState onGoIndex={() => onNavigate('history')} />;

  const handleAsk = async (e) => {
    e.preventDefault();
    if (!question.trim() || asking) return;
    const q = question.trim();
    setQuestion('');
    setMessages((prev) => [...prev, { id: Date.now(), role: 'user', text: q }]);
    setAsking(true);
    try {
      const data = await apiFetch('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question: q,
          persist_dir: persistDir,
          top_k: topK,
          strategy,
          provider: provider || null,
          no_llm: noLlm || provider === 'retrieval_only',
        }),
      });
      setMessages((prev) => [
        ...prev,
        {
          id: Date.now() + 1,
          role: 'assistant',
          text: data.answer,
          strategy: data.retrieval_strategy,
          provider: data.provider,
          model: data.model,
          note: data.note,
          chunks: data.chunks || [],
        },
      ]);
    } catch (err) {
      setMessages((prev) => [...prev, { id: Date.now() + 1, role: 'assistant', text: `Error: ${err.message}`, isError: true }]);
    } finally {
      setAsking(false);
    }
  };

  return (
    <div className="flex flex-col bg-surface-900 border border-slate-800 rounded-xl h-[calc(100vh-175px)] overflow-hidden">
      <div className="px-5 py-3 border-b border-slate-800 bg-surface-850/60 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-100">AI Code Assistant</h3>
          <p className="text-xs text-slate-400">Query-routed hybrid retrieval + multi-provider synthesis with file:line citations</p>
        </div>
        <div className="flex flex-wrap items-center gap-3 text-xs font-mono">
          <select
            value={provider}
            onChange={(e) => setProvider(e.target.value)}
            aria-label="LLM Provider"
            className="bg-surface-950 border border-slate-700 rounded px-2.5 py-1 text-slate-200"
          >
            <option value="">Provider: Auto (Environment)</option>
            <option value="gemini">Provider: Gemini</option>
            <option value="anthropic">Provider: Anthropic</option>
            <option value="retrieval_only">Provider: Retrieval Only</option>
          </select>
          <select
            value={strategy}
            onChange={(e) => setStrategy(e.target.value)}
            className="bg-surface-950 border border-slate-700 rounded px-2.5 py-1 text-slate-200"
          >
            <option value="auto">Strategy: Auto-Routed</option>
            <option value="conceptual">Strategy: Hybrid + Rerank</option>
            <option value="semantic">Strategy: Semantic Only</option>
            <option value="bm25">Strategy: BM25 Only</option>
          </select>
          <select
            value={topK}
            onChange={(e) => setTopK(Number(e.target.value))}
            className="bg-surface-950 border border-slate-700 rounded px-2.5 py-1 text-slate-200"
          >
            <option value={4}>top_k: 4</option>
            <option value={6}>top_k: 6</option>
            <option value={10}>top_k: 10</option>
          </select>
          <label className="flex items-center gap-1.5 text-slate-300 cursor-pointer">
            <input type="checkbox" checked={noLlm} onChange={(e) => setNoLlm(e.target.checked)} className="rounded bg-surface-950 border-slate-700" />
            Retrieval-only
          </label>
        </div>
      </div>

      <div className="flex-1 p-5 overflow-y-auto custom-scrollbar space-y-5">
        {messages.length === 0 ? (
          <div className="h-full flex flex-col items-center justify-center text-center max-w-lg mx-auto">
            <h4 className="text-base font-semibold text-slate-100 mb-2">Ask Anything About the Indexed Codebase</h4>
            <p className="text-xs text-slate-400 mb-5">Try one of these retrieval-routed sample queries:</p>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 w-full font-mono text-xs">
              {[
                'Where is authentication handled?',
                'explain validate_session_token',
                'what calls validate_session_token',
                'explain the logic in auth/session.py',
              ].map((q) => (
                <button
                  key={q}
                  onClick={() => setQuestion(q)}
                  className="text-left p-2.5 rounded-lg bg-surface-950 hover:bg-surface-800 border border-slate-800 text-cyan-300 transition"
                >
                  "{q}"
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((m) => (
            <div key={m.id} className={`flex flex-col ${m.role === 'user' ? 'items-end' : 'items-start'}`}>
              {m.role === 'user' ? (
                <div className="bg-indigo-600 text-white text-xs font-mono px-4 py-2.5 rounded-xl max-w-xl">{m.text}</div>
              ) : (
                <div className={`w-full rounded-xl p-5 space-y-4 border ${m.isError ? 'bg-rose-950/30 border-rose-700/60' : 'bg-surface-950 border-slate-800'}`}>
                  <div className="flex flex-wrap items-center justify-between gap-2 pb-2.5 border-b border-slate-800">
                    <div className="flex items-center gap-2">
                      <span className={`text-xs font-semibold ${m.isError ? 'text-rose-200' : 'text-slate-200'}`}>
                        {m.isError ? 'Provider / Query Error' : 'CodeMind Synthesis'}
                      </span>
                      {m.strategy && <Badge color="indigo">{m.strategy.toUpperCase()}</Badge>}
                      {m.provider && <Badge color={m.provider === 'gemini' ? 'cyan' : m.provider === 'anthropic' ? 'violet' : 'slate'}>{m.provider}</Badge>}
                    </div>
                    {m.chunks && <span className="text-[11px] font-mono text-slate-400">{m.chunks.length} chunks</span>}
                  </div>
                  <div
                    className="prose-dark text-sm leading-relaxed"
                    dangerouslySetInnerHTML={{ __html: renderSafeMarkdown(m.text) }}
                  />
                  {m.chunks && m.chunks.length > 0 && (
                    <div className="pt-3 border-t border-slate-800 space-y-2.5">
                      <div className="text-xs font-semibold text-slate-300">Retrieved Code Citations</div>
                      {m.chunks.map((c, idx) => (
                        <CodeChunkCard key={c.id || idx} chunk={c} defaultExpanded={idx === 0} />
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          ))
        )}
        {asking && <div className="text-xs font-mono text-indigo-300 animate-pulse">Classifying query &amp; running hybrid retrieval...</div>}
        <div ref={endRef} />
      </div>

      <form onSubmit={handleAsk} className="p-4 border-t border-slate-800 bg-surface-850/40 flex gap-3">
        <input
          type="text"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask about functions, modules, call chains, or architecture..."
          className="flex-1 bg-surface-950 border border-slate-700 rounded-lg px-4 py-2.5 text-xs font-mono text-slate-100 focus:outline-none focus:border-indigo-500"
        />
        <button
          type="submit"
          disabled={asking || !question.trim()}
          className="px-5 py-2.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-xs font-semibold text-white transition"
        >
          Send
        </button>
      </form>
    </div>
  );
};

// ---------------------------------------------------------------------------
// 4. Code Explanation
// ---------------------------------------------------------------------------
const ExplainView = ({ persistDir, treeData, selectedTarget, onSelectTarget, onNavigate }) => {
  const [target, setTarget] = useState(selectedTarget || '');
  const [useLlm, setUseLlm] = useState(true);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [err, setErr] = useState(null);

  const symbols = treeData?.symbols || [];
  const files = treeData?.files || [];

  useEffect(() => {
    if (selectedTarget) setTarget(selectedTarget);
    else if (!target && symbols.length > 0) setTarget(symbols[0].symbol_path);
  }, [selectedTarget, symbols]);

  if (!files.length) return <EmptyIndexState onGoIndex={() => onNavigate('history')} />;

  const runExplain = async () => {
    if (!target.trim()) return;
    setLoading(true);
    setErr(null);
    try {
      const data = await apiFetch('/api/explain', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ target: target.trim(), persist_dir: persistDir, use_llm: useLlm }),
      });
      setResult(data);
    } catch (e) {
      setErr(e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-5">
      <Card title="Code Explanation" subtitle="Deep AST + AI walkthrough of any file, class, or function">
        <div className="flex flex-wrap gap-3 items-center">
          <select
            value={target}
            onChange={(e) => { setTarget(e.target.value); onSelectTarget(e.target.value); }}
            className="flex-1 min-w-[260px] bg-surface-950 border border-slate-700 rounded-lg px-3 py-2 text-xs font-mono text-slate-200"
          >
            <optgroup label="Symbols">
              {symbols.map((s) => (
                <option key={s.chunk_id} value={s.symbol_path}>{s.symbol_path} ({s.file_path}:{s.start_line})</option>
              ))}
            </optgroup>
            <optgroup label="Files">
              {files.map((f) => (
                <option key={f.file_path} value={f.file_path}>{f.file_path}</option>
              ))}
            </optgroup>
          </select>
          <label className="flex items-center gap-1.5 text-xs font-mono text-slate-300">
            <input type="checkbox" checked={useLlm} onChange={(e) => setUseLlm(e.target.checked)} />
            Use configured LLM
          </label>
          <button
            onClick={runExplain}
            disabled={loading || !target}
            className="px-4 py-2 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white text-xs font-semibold rounded-lg"
          >
            {loading ? 'Analyzing...' : 'Explain Code'}
          </button>
        </div>
      </Card>

      <ErrorBanner error={err} onDismiss={() => setErr(null)} />

      {result && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <Card
            title={`Explanation: ${result.target}`}
            actions={<Badge color={result.source === 'static_ast' ? 'cyan' : 'indigo'}>{result.source}</Badge>}
            className="lg:col-span-6"
          >
            <div className="prose-dark text-sm" dangerouslySetInnerHTML={{ __html: renderSafeMarkdown(result.explanation) }} />
          </Card>
          <Card title="Source Chunks" className="lg:col-span-6">
            <div className="space-y-3">
              {(result.chunks || []).map((c, idx) => (
                <CodeChunkCard key={c.id || idx} chunk={c} defaultExpanded={idx === 0} />
              ))}
            </div>
          </Card>
        </div>
      )}
    </div>
  );
};

// ---------------------------------------------------------------------------
// 5. Interactive Dependency Graph (Cytoscape.js)
// ---------------------------------------------------------------------------
const DependencyGraphView = ({ persistDir, hasIndex, onNavigate, onSelectTarget }) => {
  const cyContainerRef = useRef(null);
  const cyInstanceRef = useRef(null);

  const [search, setSearch] = useState('');
  const [edgeTypes, setEdgeTypes] = useState(['calls', 'imports', 'inherits']);
  const [focusNode, setFocusNode] = useState('');
  const [depth, setDepth] = useState(2);
  const [layoutName, setLayoutName] = useState('cose');
  const [graphData, setGraphData] = useState(null);
  const [inspected, setInspected] = useState(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState(null);

  const fetchGraph = async (customFocus = focusNode) => {
    setLoading(true);
    setErr(null);
    try {
      const qs = new URLSearchParams({
        persist_dir: persistDir,
        search,
        edge_types: edgeTypes.join(','),
        focus_node: customFocus || '',
        depth: String(depth),
        max_nodes: '250',
      });
      const data = await apiFetch(`/api/graph?${qs.toString()}`);
      setGraphData(data);
    } catch (e) {
      setErr(e.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (hasIndex) fetchGraph();
  }, [hasIndex, persistDir]);

  const inspectNode = async (nodeId) => {
    try {
      const data = await apiFetch(`/api/graph/node/${encodeURIComponent(nodeId)}?persist_dir=${encodeURIComponent(persistDir)}`);
      setInspected(data);
    } catch (e) {
      setErr(e.message);
    }
  };

  useEffect(() => {
    if (!graphData || !cyContainerRef.current || !window.cytoscape) return;

    const elements = [];
    for (const n of graphData.nodes || []) {
      elements.push({
        data: {
          id: n.id,
          label: n.label,
          kind: n.kind,
          highlight: n.highlight || 'normal',
          full_name: n.full_name,
        },
      });
    }
    const nodeIds = new Set((graphData.nodes || []).map((n) => n.id));
    for (const e of graphData.edges || []) {
      if (nodeIds.has(e.source) && nodeIds.has(e.target)) {
        elements.push({
          data: {
            id: `${e.source}__${e.target}__${e.type}`,
            source: e.source,
            target: e.target,
            edgeType: e.type,
            confidence: e.confidence,
          },
        });
      }
    }

    if (cyInstanceRef.current) {
      cyInstanceRef.current.destroy();
    }

    const cy = window.cytoscape({
      container: cyContainerRef.current,
      elements,
      style: [
        {
          selector: 'node',
          style: {
            label: 'data(label)',
            color: '#E2E8F0',
            'font-size': '10px',
            'font-family': 'JetBrains Mono, monospace',
            'text-valign': 'bottom',
            'text-margin-y': 4,
            'background-color': '#3B82F6',
            width: 24,
            height: 24,
            'border-width': 2,
            'border-color': '#1E293B',
          },
        },
        { selector: 'node[kind="file"]', style: { 'background-color': '#6366F1', shape: 'round-rectangle', width: 28, height: 22 } },
        { selector: 'node[kind="class"]', style: { 'background-color': '#10B981', shape: 'diamond', width: 28, height: 28 } },
        { selector: 'node[kind="method"]', style: { 'background-color': '#06B6D4' } },
        { selector: 'node[highlight="focus"]', style: { 'border-color': '#F59E0B', 'border-width': 4, width: 34, height: 34 } },
        { selector: 'node[highlight="direct"]', style: { 'border-color': '#F43F5E', 'border-width': 3 } },
        { selector: 'node[highlight="indirect"]', style: { 'border-color': '#A855F7', 'border-width': 2.5 } },
        {
          selector: 'edge',
          style: {
            width: 1.6,
            'line-color': '#475569',
            'target-arrow-color': '#475569',
            'target-arrow-shape': 'triangle',
            'curve-style': 'bezier',
          },
        },
        { selector: 'edge[edgeType="calls"]', style: { 'line-color': '#38BDF8', 'target-arrow-color': '#38BDF8' } },
        { selector: 'edge[edgeType="imports"]', style: { 'line-color': '#818CF8', 'target-arrow-color': '#818CF8', 'line-style': 'dashed' } },
        { selector: 'edge[edgeType="inherits"]', style: { 'line-color': '#10B981', 'target-arrow-color': '#10B981' } },
        { selector: 'edge[confidence="ambiguous"]', style: { 'line-style': 'dotted' } },
      ],
      layout: { name: layoutName, animate: false, padding: 24 },
    });

    cy.on('tap', 'node', (evt) => {
      const nid = evt.target.id();
      inspectNode(nid);
    });

    cyInstanceRef.current = cy;
    return () => {
      cy.destroy();
      cyInstanceRef.current = null;
    };
  }, [graphData, layoutName]);

  if (!hasIndex) return <EmptyIndexState onGoIndex={() => onNavigate('history')} />;

  const toggleEdgeType = (et) => {
    setEdgeTypes((prev) => (prev.includes(et) ? prev.filter((x) => x !== et) : [...prev, et]));
  };

  return (
    <div className="space-y-4">
      <Card
        title="Interactive Dependency Graph"
        subtitle="Click any node to inspect code & callers; double-filter to focus direct & indirect neighborhood"
        actions={
          graphData && (
            <div className="flex items-center gap-2 text-xs font-mono text-slate-400">
              <span>{graphData.nodes?.length || 0} / {graphData.total_graph_nodes} nodes</span>
              {graphData.truncated && <Badge color="amber">Subgraph Capped</Badge>}
            </div>
          )
        }
      >
        <div className="flex flex-wrap items-center gap-3">
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search symbol or file..."
            className="bg-surface-950 border border-slate-700 rounded-lg px-3 py-1.5 text-xs font-mono text-slate-200 w-52"
          />
          <div className="flex items-center gap-2 text-xs font-mono">
            {['calls', 'imports', 'inherits', 'contains'].map((et) => (
              <label key={et} className="flex items-center gap-1 cursor-pointer text-slate-300">
                <input type="checkbox" checked={edgeTypes.includes(et)} onChange={() => toggleEdgeType(et)} />
                {et}
              </label>
            ))}
          </div>
          <select
            value={layoutName}
            onChange={(e) => setLayoutName(e.target.value)}
            className="bg-surface-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs font-mono text-slate-200"
          >
            <option value="cose">Force Layout</option>
            <option value="breadthfirst">Hierarchy Layout</option>
            <option value="circle">Circle Layout</option>
          </select>
          <select
            value={depth}
            onChange={(e) => setDepth(Number(e.target.value))}
            className="bg-surface-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs font-mono text-slate-200"
          >
            <option value={1}>Depth: 1</option>
            <option value={2}>Depth: 2</option>
            <option value={3}>Depth: 3</option>
          </select>
          <button
            onClick={() => fetchGraph(focusNode)}
            disabled={loading}
            className="px-3.5 py-1.5 bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold rounded-lg"
          >
            {loading ? 'Loading...' : 'Apply Filters'}
          </button>
          {focusNode && (
            <button
              onClick={() => { setFocusNode(''); fetchGraph(''); }}
              className="px-3 py-1.5 bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-mono rounded-lg"
            >
              Reset Focus
            </button>
          )}
        </div>
        <div className="flex flex-wrap gap-3 mt-3 text-[11px] font-mono text-slate-400">
          <span><span className="inline-block w-2.5 h-2.5 rounded-sm bg-indigo-500 mr-1" />File</span>
          <span><span className="inline-block w-2.5 h-2.5 rounded-sm bg-emerald-500 mr-1" />Class</span>
          <span><span className="inline-block w-2.5 h-2.5 rounded-full bg-blue-500 mr-1" />Function</span>
          <span><span className="inline-block w-2.5 h-2.5 rounded-full bg-cyan-500 mr-1" />Method</span>
          <span>Ring: <span className="text-amber-400">Focus</span> / <span className="text-rose-400">Direct</span> / <span className="text-purple-400">Indirect</span></span>
        </div>
      </Card>

      <ErrorBanner error={err} onDismiss={() => setErr(null)} />

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-8 bg-surface-900 border border-slate-800 rounded-xl overflow-hidden h-[540px]">
          <div ref={cyContainerRef} className="w-full h-full" />
        </div>

        <div className="lg:col-span-4 bg-surface-900 border border-slate-800 rounded-xl p-4 h-[540px] overflow-y-auto custom-scrollbar">
          {!inspected ? (
            <div className="h-full flex items-center justify-center text-center text-xs text-slate-400 font-mono">
              Click any node in the graph to inspect its source code, callers, and callees.
            </div>
          ) : (
            <div className="space-y-4">
              <div>
                <div className="flex items-center justify-between gap-2">
                  <h4 className="text-sm font-bold text-white font-mono truncate">{inspected.node?.full_name}</h4>
                  <Badge color="indigo">{inspected.node?.kind}</Badge>
                </div>
                <p className="text-xs font-mono text-slate-400 mt-0.5">
                  {inspected.node?.file_path}:{inspected.node?.start_line}-{inspected.node?.end_line}
                </p>
                <div className="flex flex-wrap gap-2 mt-2.5">
                  <button
                    onClick={() => { setFocusNode(inspected.node.id); fetchGraph(inspected.node.id); }}
                    className="px-2.5 py-1 text-[11px] font-mono bg-amber-600/20 border border-amber-500/40 text-amber-300 rounded"
                  >
                    Highlight Dependencies
                  </button>
                  <button
                    onClick={() => { onSelectTarget(inspected.node.full_name); onNavigate('impact'); }}
                    className="px-2.5 py-1 text-[11px] font-mono bg-rose-600/20 border border-rose-500/40 text-rose-300 rounded"
                  >
                    Impact Report
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2 text-xs font-mono">
                <div className="bg-surface-950 p-2.5 rounded border border-slate-800">
                  <div className="text-slate-400 text-[10px] uppercase mb-1">Called By ({inspected.called_by?.length || 0})</div>
                  <div className="space-y-0.5 max-h-24 overflow-y-auto">
                    {(inspected.called_by || []).length ? inspected.called_by.map((x) => <div key={x} className="text-rose-300 truncate">{x}</div>) : <span className="text-slate-600">None</span>}
                  </div>
                </div>
                <div className="bg-surface-950 p-2.5 rounded border border-slate-800">
                  <div className="text-slate-400 text-[10px] uppercase mb-1">Calls ({inspected.calls?.length || 0})</div>
                  <div className="space-y-0.5 max-h-24 overflow-y-auto">
                    {(inspected.calls || []).length ? inspected.calls.map((x) => <div key={x} className="text-cyan-300 truncate">{x}</div>) : <span className="text-slate-600">None</span>}
                  </div>
                </div>
              </div>

              <div>
                <div className="text-xs font-mono text-slate-400 mb-1.5">Source Code</div>
                <CodeBlock code={inspected.code || ''} language={inspected.node?.language || 'python'} />
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

// ---------------------------------------------------------------------------
// 6. Change Impact Analyzer
// ---------------------------------------------------------------------------
const ImpactView = ({ persistDir, treeData, selectedTarget, onNavigate }) => {
  const [target, setTarget] = useState(selectedTarget || '');
  const [maxDepth, setMaxDepth] = useState(4);
  const [loading, setLoading] = useState(false);
  const [report, setReport] = useState(null);
  const [err, setErr] = useState(null);

  const symbols = treeData?.symbols || [];
  const files = treeData?.files || [];

  useEffect(() => {
    if (selectedTarget) setTarget(selectedTarget);
    else if (!target && symbols.length > 0) setTarget(symbols[0].symbol_path);
  }, [selectedTarget, symbols]);

  if (!files.length) return <EmptyIndexState onGoIndex={() => onNavigate('history')} />;

  const runAnalysis = async () => {
    if (!target.trim()) return;
    setLoading(true);
    setErr(null);
    try {
      const data = await apiFetch('/api/impact', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ target: target.trim(), persist_dir: persistDir, max_depth: maxDepth }),
      });
      setReport(data);
    } catch (e) {
      setErr(e.message);
    } finally {
      setLoading(false);
    }
  };

  const renderImpactSection = (title, items, badgeColor, badgeLabel) => (
    <Card
      title={`${title} (${items.length})`}
      actions={<Badge color={badgeColor}>{badgeLabel}</Badge>}
    >
      {items.length === 0 ? (
        <div className="text-xs font-mono text-slate-500">No items detected in this tier.</div>
      ) : (
        <div className="space-y-2.5">
          {items.map((it, idx) => (
            <div key={`${it.chunk_id}-${idx}`} className="p-3.5 rounded-lg bg-surface-950 border border-slate-800 space-y-1.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="font-mono text-xs text-slate-100 font-semibold">
                  {it.symbol_path} <span className="text-slate-400 font-normal">({it.file_path}:{it.start_line}-{it.end_line})</span>
                </div>
                <div className="flex items-center gap-1.5">
                  <Badge color={it.verification === 'verified_dependency' ? 'emerald' : 'amber'}>
                    {it.verification === 'verified_dependency' ? 'Verified AST/Import' : 'Predicted Risk'}
                  </Badge>
                  <Badge color="slate">hop {it.depth}</Badge>
                </div>
              </div>
              <div className="text-xs text-slate-300">{it.reason}</div>
              {it.chain && it.chain.length > 1 && (
                <div className="text-[11px] font-mono text-indigo-300">Chain: {it.chain.join(' <- ')}</div>
              )}
            </div>
          ))}
        </div>
      )}
    </Card>
  );

  return (
    <div className="space-y-5">
      <Card
        title="Change Impact Analyzer"
        subtitle="Identify direct callers, transitive dependencies, and predicted heuristic risks before modifying code"
      >
        <div className="flex flex-wrap gap-3 items-center">
          <select
            value={target}
            onChange={(e) => setTarget(e.target.value)}
            className="flex-1 min-w-[260px] bg-surface-950 border border-slate-700 rounded-lg px-3 py-2 text-xs font-mono text-slate-200"
          >
            <optgroup label="Functions &amp; Classes">
              {symbols.map((s) => (
                <option key={s.chunk_id} value={s.symbol_path}>{s.symbol_path} ({s.file_path}:{s.start_line})</option>
              ))}
            </optgroup>
            <optgroup label="Files">
              {files.map((f) => (
                <option key={f.file_path} value={f.file_path}>{f.file_path}</option>
              ))}
            </optgroup>
          </select>
          <select
            value={maxDepth}
            onChange={(e) => setMaxDepth(Number(e.target.value))}
            className="bg-surface-950 border border-slate-700 rounded-lg px-3 py-2 text-xs font-mono text-slate-200"
          >
            {[2, 3, 4, 5, 6].map((d) => <option key={d} value={d}>Max Depth: {d}</option>)}
          </select>
          <button
            onClick={runAnalysis}
            disabled={loading || !target}
            className="px-4 py-2 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white text-xs font-semibold rounded-lg"
          >
            {loading ? 'Tracing...' : 'Run Impact Analysis'}
          </button>
          {report && (
            <button
              onClick={() => downloadTextFile(`impact_report_${report.target.replace(/[^a-z0-9]/gi, '_')}.md`, report.report_markdown)}
              className="px-3.5 py-2 bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs font-mono text-slate-200 rounded-lg"
            >
              Export Markdown
            </button>
          )}
        </div>
      </Card>

      <ErrorBanner error={err} onDismiss={() => setErr(null)} />

      {report && (
        <div className="space-y-5">
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <StatCard label="Direct Impacts" value={report.summary.direct_count} hint="Verified direct callers/importers" accent="rose" />
            <StatCard label="Indirect Impacts" value={report.summary.indirect_count} hint="Verified multi-hop dependents" accent="amber" />
            <StatCard label="Potential Risks" value={report.summary.potential_count} hint="Predicted heuristic risks" accent="indigo" />
            <StatCard label="Affected Modules" value={report.summary.affected_module_count} hint={`${report.summary.outgoing_dependency_count} outgoing deps`} accent="cyan" />
          </div>

          {report.affected_modules?.length > 0 && (
            <Card title="Affected Modules Matrix">
              <div className="overflow-x-auto">
                <table className="w-full text-xs font-mono text-left">
                  <thead className="text-slate-400 border-b border-slate-800">
                    <tr>
                      <th className="py-2 pr-4">Module</th>
                      <th className="py-2 pr-4">Direct</th>
                      <th className="py-2 pr-4">Indirect</th>
                      <th className="py-2 pr-4">Potential</th>
                      <th className="py-2">Files</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {report.affected_modules.map((m) => (
                      <tr key={m.module}>
                        <td className="py-2 pr-4 text-slate-200 font-semibold">{m.module}</td>
                        <td className="py-2 pr-4 text-rose-300">{m.direct}</td>
                        <td className="py-2 pr-4 text-amber-300">{m.indirect}</td>
                        <td className="py-2 pr-4 text-indigo-300">{m.potential}</td>
                        <td className="py-2 text-slate-400">{m.files.join(', ')}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          )}

          {renderImpactSection('Direct Impacts', report.direct_impacts, 'rose', 'Direct')}
          {renderImpactSection('Indirect Impacts', report.indirect_impacts, 'amber', 'Indirect')}
          {renderImpactSection('Potential Risks', report.potential_impacts, 'indigo', 'Heuristic / Predicted')}
        </div>
      )}
    </div>
  );
};

// ---------------------------------------------------------------------------
// 7. Duplicate Code Detector
// ---------------------------------------------------------------------------
const DuplicatesView = ({ persistDir, hasIndex, onNavigate }) => {
  const [minLines, setMinLines] = useState(4);
  const [structThresh, setStructThresh] = useState(0.82);
  const [semThresh, setSemThresh] = useState(0.86);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [err, setErr] = useState(null);

  if (!hasIndex) return <EmptyIndexState onGoIndex={() => onNavigate('history')} />;

  const runScan = async () => {
    setLoading(true);
    setErr(null);
    try {
      const data = await apiFetch('/api/duplicates', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          persist_dir: persistDir,
          min_lines: minLines,
          structural_threshold: structThresh,
          semantic_threshold: semThresh,
          include_semantic: true,
        }),
      });
      setResult(data);
    } catch (e) {
      setErr(e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-5">
      <Card
        title="Duplicate & Similar Code Detector"
        subtitle="Multi-tier detection: Exact AST hash, Structural AST similarity (Type-2/3 clones), and Semantic embedding similarity"
      >
        <div className="flex flex-wrap gap-4 items-end text-xs font-mono">
          <div>
            <label className="block text-slate-400 mb-1">Min Function Lines</label>
            <input type="number" min={2} max={30} value={minLines} onChange={(e) => setMinLines(Number(e.target.value))} className="w-28 bg-surface-950 border border-slate-700 rounded-lg px-3 py-1.5 text-slate-200" />
          </div>
          <div>
            <label className="block text-slate-400 mb-1">Structural Threshold</label>
            <input type="number" step="0.02" min={0.5} max={1.0} value={structThresh} onChange={(e) => setStructThresh(Number(e.target.value))} className="w-32 bg-surface-950 border border-slate-700 rounded-lg px-3 py-1.5 text-slate-200" />
          </div>
          <div>
            <label className="block text-slate-400 mb-1">Semantic Threshold</label>
            <input type="number" step="0.02" min={0.5} max={1.0} value={semThresh} onChange={(e) => setSemThresh(Number(e.target.value))} className="w-32 bg-surface-950 border border-slate-700 rounded-lg px-3 py-1.5 text-slate-200" />
          </div>
          <button
            onClick={runScan}
            disabled={loading}
            className="px-4 py-2 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white font-sans font-semibold rounded-lg"
          >
            {loading ? 'Scanning AST & Vectors...' : 'Scan for Duplicates'}
          </button>
        </div>
      </Card>

      <ErrorBanner error={err} onDismiss={() => setErr(null)} />

      {result && (
        <div className="space-y-5">
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <StatCard label="Analyzed Functions" value={result.summary.analyzed_functions} accent="cyan" />
            <StatCard label="Exact Clone Groups" value={result.summary.exact_clusters} accent="rose" />
            <StatCard label="Structural Groups" value={result.summary.structural_clusters} accent="amber" />
            <StatCard label="Semantic Groups" value={result.summary.semantic_clusters} accent="indigo" />
          </div>

          {result.clusters.length === 0 ? (
            <Card title="Scan Complete">
              <div className="text-xs font-mono text-emerald-300">
                No duplicate clusters detected above the configured thresholds ({result.summary.analyzed_functions} functions scanned).
              </div>
            </Card>
          ) : (
            result.clusters.map((cl) => (
              <Card
                key={cl.cluster_id}
                title={`Cluster ${cl.cluster_id} — ${cl.member_count} functions across ${cl.files_involved.length} file(s)`}
                actions={
                  <div className="flex gap-2">
                    <Badge color={cl.clone_type === 'exact' ? 'rose' : cl.clone_type === 'structural' ? 'amber' : 'indigo'}>
                      {cl.clone_type.toUpperCase()}
                    </Badge>
                    <Badge color="emerald">Similarity: {Math.round(cl.max_similarity * 100)}%</Badge>
                  </div>
                }
              >
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                  {cl.members.map((m) => (
                    <div key={m.chunk_id} className="border border-slate-800 rounded-lg bg-surface-950 p-3 space-y-2">
                      <div className="flex justify-between text-xs font-mono">
                        <span className="text-cyan-300 font-semibold">{m.symbol_path}</span>
                        <span className="text-slate-400">{m.file_path}:{m.start_line}-{m.end_line}</span>
                      </div>
                      <CodeBlock code={m.code} language={m.language} />
                    </div>
                  ))}
                </div>
              </Card>
            ))
          )}
        </div>
      )}
    </div>
  );
};

// ---------------------------------------------------------------------------
// 8. Test Recommendations
// ---------------------------------------------------------------------------
const TestsView = ({ persistDir, treeData, selectedTarget, onNavigate }) => {
  const [target, setTarget] = useState(selectedTarget || '');
  const [useLlm, setUseLlm] = useState(false);
  const [loading, setLoading] = useState(false);
  const [rec, setRec] = useState(null);
  const [err, setErr] = useState(null);

  const symbols = treeData?.symbols || [];
  const files = treeData?.files || [];

  useEffect(() => {
    if (selectedTarget) setTarget(selectedTarget);
  }, [selectedTarget]);

  if (!files.length) return <EmptyIndexState onGoIndex={() => onNavigate('history')} />;

  const runRecommend = async () => {
    setLoading(true);
    setErr(null);
    try {
      const data = await apiFetch('/api/tests/recommend', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ persist_dir: persistDir, target: target.trim() || null, use_llm: useLlm }),
      });
      setRec(data);
    } catch (e) {
      setErr(e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-5">
      <Card title="AI Test Case Recommendation" subtitle="Map existing tests, detect uncovered branches, and generate pytest templates">
        <div className="flex flex-wrap gap-3 items-center">
          <select
            value={target}
            onChange={(e) => setTarget(e.target.value)}
            className="flex-1 min-w-[260px] bg-surface-950 border border-slate-700 rounded-lg px-3 py-2 text-xs font-mono text-slate-200"
          >
            <option value="">Auto-select Top High-Risk Functions</option>
            {symbols.map((s) => (
              <option key={s.chunk_id} value={s.symbol_path}>{s.symbol_path} ({s.file_path})</option>
            ))}
            {files.map((f) => (
              <option key={f.file_path} value={f.file_path}>{f.file_path}</option>
            ))}
          </select>
          <label className="flex items-center gap-1.5 text-xs font-mono text-slate-300">
            <input type="checkbox" checked={useLlm} onChange={(e) => setUseLlm(e.target.checked)} />
            AI Scenario Boost
          </label>
          <button
            onClick={runRecommend}
            disabled={loading}
            className="px-4 py-2 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white text-xs font-semibold rounded-lg"
          >
            {loading ? 'Analyzing Paths...' : 'Recommend Tests'}
          </button>
        </div>
      </Card>

      <ErrorBanner error={err} onDismiss={() => setErr(null)} />

      {rec && (
        <div className="space-y-5">
          <div className="bg-amber-950/40 border border-amber-700/60 text-amber-200 px-4 py-2.5 rounded-lg text-xs font-mono">
            {rec.disclaimer}
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <Card title={`Mapped Existing Tests (${rec.recommended_existing_tests.length})`} subtitle={`Detected ${rec.existing_test_files.length} test file(s)`}>
              {rec.recommended_existing_tests.length === 0 ? (
                <div className="text-xs font-mono text-slate-500">No existing tests mapped to this target.</div>
              ) : (
                <div className="space-y-2">
                  {rec.recommended_existing_tests.map((t) => (
                    <div key={t.chunk_id} className="p-3 bg-surface-950 border border-slate-800 rounded-lg text-xs">
                      <div className="font-mono text-emerald-300 font-semibold">{t.test_name}</div>
                      <div className="font-mono text-slate-400 text-[11px]">{t.file_path}:{t.start_line}-{t.end_line}</div>
                      <div className="text-slate-300 mt-1">{t.reasons.join(' • ')}</div>
                    </div>
                  ))}
                </div>
              )}
            </Card>

            <Card title={`Potentially Uncovered Paths (${rec.uncovered_paths.length})`}>
              {rec.uncovered_paths.length === 0 ? (
                <div className="text-xs font-mono text-emerald-300">No obvious uncovered branches detected.</div>
              ) : (
                <div className="space-y-2">
                  {rec.uncovered_paths.map((u, idx) => (
                    <div key={idx} className="p-3 bg-surface-950 border border-slate-800 rounded-lg text-xs space-y-1">
                      <div className="flex justify-between">
                        <span className="font-mono text-cyan-300 font-semibold">{u.symbol_path}</span>
                        <Badge color={u.severity === 'high' ? 'rose' : 'amber'}>{u.severity}</Badge>
                      </div>
                      <div className="text-[11px] font-mono text-slate-500">{u.file_path}:{u.start_line}-{u.end_line}</div>
                      <div className="text-slate-300">{u.reason}</div>
                    </div>
                  ))}
                </div>
              )}
            </Card>
          </div>

          <Card title={`Generated pytest Templates (${rec.pytest_templates.length})`} actions={<Badge color="amber">Not Executed</Badge>}>
            <div className="space-y-4">
              {rec.pytest_templates.map((t, idx) => (
                <div key={idx} className="border border-slate-800 rounded-lg bg-surface-950 p-3 space-y-2">
                  <div className="flex justify-between items-center text-xs font-mono">
                    <span className="text-indigo-300 font-semibold">{t.symbol_path} ({t.file_path}:{t.start_line}-{t.end_line})</span>
                    <button
                      onClick={() => navigator.clipboard.writeText(t.template_code)}
                      className="px-2.5 py-1 bg-slate-800 hover:bg-slate-700 rounded text-slate-200"
                    >
                      Copy pytest
                    </button>
                  </div>
                  <CodeBlock code={t.template_code} language="python" />
                </div>
              ))}
            </div>
          </Card>

          {rec.llm_suggestions && (
            <Card title="AI Suggested Test Scenarios">
              <div className="prose-dark text-sm" dangerouslySetInnerHTML={{ __html: renderSafeMarkdown(rec.llm_suggestions) }} />
            </Card>
          )}
        </div>
      )}
    </div>
  );
};

// ---------------------------------------------------------------------------
// 9. RAG Evaluation Dashboard
// ---------------------------------------------------------------------------
const EvalView = ({ persistDir, hasIndex, onNavigate }) => {
  const [topK, setTopK] = useState(6);
  const [provider, setProvider] = useState('');
  const [evalAnswers, setEvalAnswers] = useState(false);
  const [settingsInfo, setSettingsInfo] = useState(null);
  const [dataset, setDataset] = useState([]);
  const [currentRun, setCurrentRun] = useState(null);
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState(null);

  const loadHistoryAndDataset = async () => {
    try {
      const [ds, hist, cfg] = await Promise.all([
        apiFetch(`/api/eval/dataset?persist_dir=${encodeURIComponent(persistDir)}&max_cases=12`),
        apiFetch(`/api/eval/history?persist_dir=${encodeURIComponent(persistDir)}`),
        apiFetch('/api/settings').catch(() => null),
      ]);
      setDataset(ds.dataset || []);
      setHistory(hist.runs || []);
      if (cfg) setSettingsInfo(cfg);
      if (hist.runs?.length && !currentRun) setCurrentRun(hist.runs[0]);
    } catch (e) {
      setErr(e.message);
    }
  };

  useEffect(() => {
    if (hasIndex) loadHistoryAndDataset();
  }, [hasIndex, persistDir]);

  if (!hasIndex) return <EmptyIndexState onGoIndex={() => onNavigate('history')} />;

  const runEvaluation = async () => {
    setLoading(true);
    setErr(null);
    try {
      const data = await apiFetch('/api/eval/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          persist_dir: persistDir,
          strategies: ['auto', 'hybrid', 'semantic', 'bm25', 'no_rerank'],
          top_k: topK,
          evaluate_answers: provider === 'retrieval_only' ? false : evalAnswers,
          provider: provider || null,
        }),
      });
      setCurrentRun(data);
      setHistory((prev) => [data, ...prev]);
    } catch (e) {
      setErr(e.message);
    } finally {
      setLoading(false);
    }
  };

  const configuredProviderLabel = settingsInfo
    ? `${settingsInfo.llm_provider || 'retrieval_only'}${settingsInfo.llm_provider === 'gemini' ? ` (${settingsInfo.gemini_model})` : settingsInfo.llm_provider === 'anthropic' ? ` (${settingsInfo.default_llm_model})` : ''}`
    : 'loading...';

  const sampleLlmErrors = currentRun
    ? Array.from(
        new Set(
          (currentRun.strategies || [])
            .flatMap((s) => (s.cases || []).map((c) => c.llm_error).filter(Boolean))
        )
      ).slice(0, 3)
    : [];

  return (
    <div className="space-y-5">
      <Card
        title="RAG Evaluation Dashboard"
        subtitle="Measure real Precision@K, Recall@K, MRR, latency, citation accuracy, and answer faithfulness"
        actions={
          <Badge color={settingsInfo?.llm_provider && settingsInfo.llm_provider !== 'retrieval_only' ? 'cyan' : 'slate'}>
            Configured: {configuredProviderLabel}
          </Badge>
        }
      >
        <div className="flex flex-wrap gap-3 items-center">
          <select
            value={provider}
            onChange={(e) => setProvider(e.target.value)}
            aria-label="Evaluation LLM Provider"
            className="bg-surface-950 border border-slate-700 rounded-lg px-3 py-2 text-xs font-mono text-slate-200"
          >
            <option value="">Provider: Auto (Environment)</option>
            <option value="gemini">Provider: Gemini</option>
            <option value="anthropic">Provider: Anthropic</option>
            <option value="retrieval_only">Provider: Retrieval Only</option>
          </select>
          <select value={topK} onChange={(e) => setTopK(Number(e.target.value))} className="bg-surface-950 border border-slate-700 rounded-lg px-3 py-2 text-xs font-mono text-slate-200">
            <option value={4}>top_k: 4</option>
            <option value={6}>top_k: 6</option>
            <option value={10}>top_k: 10</option>
          </select>
          <label className="flex items-center gap-1.5 text-xs font-mono text-slate-300">
            <input
              type="checkbox"
              checked={provider === 'retrieval_only' ? false : evalAnswers}
              disabled={provider === 'retrieval_only'}
              onChange={(e) => setEvalAnswers(e.target.checked)}
            />
            Evaluate Answer Faithfulness
          </label>
          <button
            onClick={runEvaluation}
            disabled={loading}
            className="px-4 py-2 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white text-xs font-semibold rounded-lg"
          >
            {loading ? 'Running Experiment...' : `Run Evaluation (${dataset.length} Cases)`}
          </button>
        </div>
      </Card>

      <ErrorBanner error={err} onDismiss={() => setErr(null)} />

      {currentRun && (
        <div className="space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-mono text-slate-400">
            <div>
              Run <span className="text-indigo-300">{currentRun.run_id}</span> &bull; {new Date(currentRun.timestamp).toLocaleString()} &bull; {currentRun.llm_note}
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {currentRun.llm_provider && (
                <Badge color={currentRun.llm_provider === 'gemini' ? 'cyan' : currentRun.llm_provider === 'anthropic' ? 'violet' : 'slate'}>
                  provider: {currentRun.llm_provider}
                </Badge>
              )}
              {currentRun.llm_status && (
                <Badge color={currentRun.llm_status === 'completed' ? 'emerald' : currentRun.llm_status === 'partial_error' || currentRun.llm_status === 'error' ? 'amber' : 'slate'}>
                  llm: {currentRun.llm_status}
                </Badge>
              )}
              {typeof currentRun.llm_error_count === 'number' && currentRun.llm_error_count > 0 && (
                <Badge color="rose">LLM errors: {currentRun.llm_error_count}</Badge>
              )}
            </div>
          </div>

          {currentRun.llm_error_count > 0 && (
            <div className="bg-amber-950/40 border border-amber-700/60 text-amber-200 px-4 py-3 rounded-lg text-xs font-mono space-y-1">
              <div className="font-semibold">
                Warning: {currentRun.llm_error_count} LLM evaluation call(s) failed ({currentRun.llm_success_count || 0} succeeded). Failed calls keep null scores rather than fabricating metrics.
              </div>
              {sampleLlmErrors.map((msg, i) => (
                <div key={i} className="text-amber-300/90 truncate">&bull; {msg}</div>
              ))}
            </div>
          )}

          <Card title="Strategy Comparison Chart (Precision@K, Recall@K, MRR, Faithfulness)">
            <div className="space-y-4">
              {currentRun.strategies.map((s) => (
                <div key={s.strategy} className="space-y-1.5">
                  <div className="flex flex-wrap justify-between gap-2 text-xs font-mono">
                    <span className="text-slate-100 font-semibold uppercase">{s.strategy}</span>
                    <span className="text-slate-400">
                      P@{s.top_k}: {(s.precision_at_k * 100).toFixed(1)}% &bull; R@{s.top_k}: {(s.recall_at_k * 100).toFixed(1)}% &bull; MRR: {s.mrr.toFixed(3)}
                      {s.answer_faithfulness != null ? ` \u2022 Faith: ${(s.answer_faithfulness * 100).toFixed(1)}%` : s.llm_error_count > 0 ? ' \u2022 Faith: Failed' : ''} &bull; {s.avg_latency_ms}ms
                    </span>
                  </div>
                  <div className={`grid gap-2 ${s.answer_faithfulness != null ? 'grid-cols-4' : 'grid-cols-3'}`}>
                    <div className="h-2.5 bg-slate-800 rounded overflow-hidden" title="Precision@K">
                      <div className="h-full bg-indigo-500" style={{ width: `${Math.round(s.precision_at_k * 100)}%` }} />
                    </div>
                    <div className="h-2.5 bg-slate-800 rounded overflow-hidden" title="Recall@K">
                      <div className="h-full bg-emerald-500" style={{ width: `${Math.round(s.recall_at_k * 100)}%` }} />
                    </div>
                    <div className="h-2.5 bg-slate-800 rounded overflow-hidden" title="MRR">
                      <div className="h-full bg-cyan-500" style={{ width: `${Math.round(s.mrr * 100)}%` }} />
                    </div>
                    {s.answer_faithfulness != null && (
                      <div className="h-2.5 bg-slate-800 rounded overflow-hidden" title="Answer Faithfulness">
                        <div className="h-full bg-violet-500" style={{ width: `${Math.round(s.answer_faithfulness * 100)}%` }} />
                      </div>
                    )}
                  </div>
                </div>
              ))}
              <div className="flex flex-wrap gap-4 text-[11px] font-mono text-slate-400 pt-2">
                <span><span className="inline-block w-2.5 h-2.5 bg-indigo-500 mr-1 rounded-sm" />Precision@K</span>
                <span><span className="inline-block w-2.5 h-2.5 bg-emerald-500 mr-1 rounded-sm" />Recall@K</span>
                <span><span className="inline-block w-2.5 h-2.5 bg-cyan-500 mr-1 rounded-sm" />MRR</span>
                <span><span className="inline-block w-2.5 h-2.5 bg-violet-500 mr-1 rounded-sm" />Faithfulness</span>
              </div>
            </div>
          </Card>

          <Card title="Metrics Table">
            <div className="overflow-x-auto">
              <table className="w-full text-xs font-mono text-left">
                <thead className="text-slate-400 border-b border-slate-800">
                  <tr>
                    <th className="py-2 pr-4">Strategy</th>
                    <th className="py-2 pr-4">Precision@K</th>
                    <th className="py-2 pr-4">Recall@K</th>
                    <th className="py-2 pr-4">MRR</th>
                    <th className="py-2 pr-4">Avg Latency</th>
                    <th className="py-2 pr-4">Citation Acc</th>
                    <th className="py-2 pr-4">Faithfulness</th>
                    <th className="py-2 pr-4">LLM Errors</th>
                    <th className="py-2">Failures</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {currentRun.strategies.map((s) => (
                    <tr key={s.strategy}>
                      <td className="py-2 pr-4 text-indigo-300 font-semibold">{s.strategy}</td>
                      <td className="py-2 pr-4">{(s.precision_at_k * 100).toFixed(1)}%</td>
                      <td className="py-2 pr-4">{(s.recall_at_k * 100).toFixed(1)}%</td>
                      <td className="py-2 pr-4">{s.mrr.toFixed(3)}</td>
                      <td className="py-2 pr-4">{s.avg_latency_ms} ms</td>
                      <td className="py-2 pr-4">
                        {s.citation_accuracy != null ? `${(s.citation_accuracy * 100).toFixed(1)}%` : s.llm_error_count > 0 ? <span className="text-rose-300">Failed</span> : 'N/A'}
                      </td>
                      <td className="py-2 pr-4">
                        {s.answer_faithfulness != null ? `${(s.answer_faithfulness * 100).toFixed(1)}%` : s.llm_error_count > 0 ? <span className="text-rose-300">Failed</span> : 'N/A'}
                      </td>
                      <td className="py-2 pr-4">{s.llm_error_count ? <span className="text-amber-300">{s.llm_error_count}</span> : 0}</td>
                      <td className="py-2 text-rose-300">{s.failure_count}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>

          <Card title={`Retrieval Failures (${currentRun.failures.length})`} subtitle="Queries where MRR = 0 or Recall < 50%">
            {currentRun.failures.length === 0 ? (
              <div className="text-xs font-mono text-emerald-300">Zero retrieval failures in this run.</div>
            ) : (
              <div className="space-y-2 max-h-72 overflow-y-auto custom-scrollbar">
                {currentRun.failures.map((f, idx) => (
                  <div key={idx} className="p-3 bg-surface-950 border border-slate-800 rounded-lg text-xs font-mono space-y-1">
                    <div className="flex justify-between">
                      <span className="text-rose-300">[{f.strategy}] {f.question}</span>
                      <span className="text-slate-400">R={f.recall_at_k} MRR={f.reciprocal_rank}</span>
                    </div>
                    <div className="text-slate-400">Expected: {f.expected_symbols.join(', ') || '(file match)'}</div>
                    <div className="text-slate-500">Retrieved: {f.retrieved_symbols.join(', ') || '(none)'}</div>
                  </div>
                ))}
              </div>
            )}
          </Card>
        </div>
      )}

      {history.length > 0 && (
        <Card title="Stored Evaluation Runs">
          <div className="flex flex-wrap gap-2">
            {history.map((r) => (
              <button
                key={r.run_id}
                onClick={() => setCurrentRun(r)}
                className={`px-3 py-1.5 text-xs font-mono rounded-lg border ${
                  currentRun?.run_id === r.run_id ? 'bg-indigo-600/20 border-indigo-500 text-indigo-300' : 'bg-surface-950 border-slate-800 text-slate-400'
                }`}
              >
                {r.run_id} ({new Date(r.timestamp).toLocaleTimeString()})
              </button>
            ))}
          </div>
        </Card>
      )}
    </div>
  );
};

// ---------------------------------------------------------------------------
// 10. Architecture Generator
// ---------------------------------------------------------------------------
const ArchitectureView = ({ persistDir, hasIndex, onNavigate }) => {
  const [useLlm, setUseLlm] = useState(false);
  const [loading, setLoading] = useState(false);
  const [arch, setArch] = useState(null);
  const [activeDiagram, setActiveDiagram] = useState('system_flowchart');
  const [err, setErr] = useState(null);

  if (!hasIndex) return <EmptyIndexState onGoIndex={() => onNavigate('history')} />;

  const generate = async () => {
    setLoading(true);
    setErr(null);
    try {
      const data = await apiFetch('/api/architecture', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ persist_dir: persistDir, use_llm: useLlm }),
      });
      setArch(data);
    } catch (e) {
      setErr(e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-5">
      <Card title="Automatic Architecture Generator" subtitle="Generate Mermaid diagrams, module dependencies, entry points, and exportable architecture docs">
        <div className="flex flex-wrap gap-3 items-center">
          <label className="flex items-center gap-1.5 text-xs font-mono text-slate-300">
            <input type="checkbox" checked={useLlm} onChange={(e) => setUseLlm(e.target.checked)} />
            Include AI Narrative (requires configured LLM API key)
          </label>
          <button onClick={generate} disabled={loading} className="px-4 py-2 bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold rounded-lg">
            {loading ? 'Generating Diagrams...' : 'Generate Architecture'}
          </button>
          {arch && (
            <button
              onClick={() => downloadTextFile(`${arch.repo_name}_architecture.md`, arch.architecture_markdown)}
              className="px-3.5 py-2 bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs font-mono text-slate-200 rounded-lg"
            >
              Export Markdown
            </button>
          )}
        </div>
      </Card>

      <ErrorBanner error={err} onDismiss={() => setErr(null)} />

      {arch && (
        <div className="space-y-5">
          <Card
            title="Mermaid Architecture Diagrams"
            actions={
              <div className="flex gap-1.5 text-xs font-mono">
                {[
                  { id: 'system_flowchart', label: 'System Flowchart' },
                  { id: 'class_diagram', label: 'Class Diagram' },
                  { id: 'execution_sequence', label: 'Execution Sequence' },
                ].map((tab) => (
                  <button
                    key={tab.id}
                    onClick={() => setActiveDiagram(tab.id)}
                    className={`px-2.5 py-1 rounded ${activeDiagram === tab.id ? 'bg-indigo-600 text-white' : 'bg-slate-800 text-slate-300'}`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>
            }
          >
            <MermaidView chart={arch.diagrams[activeDiagram]} idSuffix={activeDiagram} />
          </Card>

          <Card title="Main Execution Flow">
            <div className="prose-dark text-sm" dangerouslySetInnerHTML={{ __html: renderSafeMarkdown(arch.execution_flow_explanation) }} />
          </Card>

          <Card title={`Project Modules (${arch.modules.length})`}>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {arch.modules.map((m) => (
                <div key={m.module} className="p-4 bg-surface-950 border border-slate-800 rounded-lg space-y-2 text-xs font-mono">
                  <div className="flex justify-between">
                    <span className="text-indigo-300 font-semibold">{m.module}</span>
                    <Badge color="cyan">{m.file_count} files</Badge>
                  </div>
                  <div className="text-slate-400">Files: {m.files.join(', ')}</div>
                  {m.depends_on.length > 0 && <div className="text-emerald-300">Depends on: {m.depends_on.join(', ')}</div>}
                </div>
              ))}
            </div>
          </Card>
        </div>
      )}
    </div>
  );
};

// ---------------------------------------------------------------------------
// 11. Indexing & History
// ---------------------------------------------------------------------------
const STAGE_LABELS = {
  uploading_zip: 'Uploading ZIP',
  validating_archive: 'Validating archive',
  extracting_files: 'Extracting files',
  discovering_files: 'Discovering source files',
  parsing_source_code: 'Parsing source code',
  generating_embeddings: 'Generating embeddings',
  saving_index: 'Saving index',
  completed: 'Completed',
  failed: 'Failed',
  starting: 'Starting',
  full_index: 'Full index',
};

const formatFileSize = (bytes) => {
  if (!bytes && bytes !== 0) return '';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
};

const IndexingHistoryView = ({ persistDir, onPersistDirChange, onIndexCompleted }) => {
  const [inputMode, setInputMode] = useState('path');
  const [repoPath, setRepoPath] = useState('./examples/sample_repo');
  const [repoUrl, setRepoUrl] = useState('');
  const [zipFile, setZipFile] = useState(null);
  const [zipRepoName, setZipRepoName] = useState('');
  const [uploadProgress, setUploadProgress] = useState(null);
  const [incremental, setIncremental] = useState(true);
  const [indexing, setIndexing] = useState(false);
  const [jobId, setJobId] = useState(null);
  const [jobStatus, setJobStatus] = useState(null);
  const [history, setHistory] = useState([]);
  const [err, setErr] = useState(null);
  const fileInputRef = useRef(null);

  const loadHistory = async () => {
    try {
      const data = await apiFetch(`/api/indexing/history?persist_dir=${encodeURIComponent(persistDir)}`);
      setHistory(data.history || []);
    } catch (e) {
      // ignore if persistDir does not exist yet
    }
  };

  useEffect(() => {
    loadHistory();
  }, [persistDir]);

  useEffect(() => {
    if (!indexing || !jobId) return;
    const timer = setInterval(async () => {
      try {
        const data = await apiFetch(`/api/index/${jobId}/status`);
        setJobStatus(data);
        if (data.status === 'completed') {
          setIndexing(false);
          setUploadProgress(null);
          clearInterval(timer);
          loadHistory();
          onIndexCompleted();
        } else if (data.status === 'failed') {
          setIndexing(false);
          setUploadProgress(null);
          setErr(data.error || 'Indexing failed');
          clearInterval(timer);
          loadHistory();
        }
      } catch (e) {
        console.error(e);
      }
    }, 800);
    return () => clearInterval(timer);
  }, [indexing, jobId]);

  const handleZipSelect = (e) => {
    const selected = e.target.files?.[0] || null;
    setErr(null);
    if (selected && !selected.name.toLowerCase().endsWith('.zip')) {
      setZipFile(null);
      setErr('Only .zip files are supported.');
      return;
    }
    setZipFile(selected);
    if (selected && !zipRepoName) {
      setZipRepoName(selected.name.replace(/\.zip$/i, ''));
    }
  };

  const uploadZipWithProgress = (file, targetPersistDir, customRepoName) =>
    new Promise((resolve, reject) => {
      const formData = new FormData();
      formData.append('file', file);
      formData.append('persist_dir', targetPersistDir);
      if (customRepoName && customRepoName.trim()) {
        formData.append('repo_name', customRepoName.trim());
      }

      const xhr = new XMLHttpRequest();
      xhr.open('POST', '/api/index/zip', true);

      xhr.upload.onprogress = (evt) => {
        if (evt.lengthComputable) {
          const pct = Math.round((evt.loaded / evt.total) * 100);
          setUploadProgress(pct);
          setJobStatus({
            status: 'running',
            stage: pct < 100 ? 'uploading_zip' : 'validating_archive',
            repo_name: customRepoName || file.name.replace(/\.zip$/i, ''),
            file_count: 0,
            files_discovered: 0,
            files_indexed: 0,
            chunk_count: 0,
          });
        }
      };

      xhr.onload = () => {
        let payload = {};
        try {
          payload = JSON.parse(xhr.responseText || '{}');
        } catch (_err) {
          payload = {};
        }
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(payload);
        } else {
          reject(new Error(payload.detail || `ZIP upload failed (${xhr.status})`));
        }
      };

      xhr.onerror = () => reject(new Error('Network error while uploading ZIP file.'));
      xhr.send(formData);
    });

  const startIndex = async (e) => {
    e.preventDefault();
    setErr(null);

    if (inputMode === 'zip') {
      if (!zipFile) {
        setErr('Please choose a .zip repository archive first.');
        return;
      }
      setIndexing(true);
      setUploadProgress(0);
      setJobStatus({
        status: 'running',
        stage: 'uploading_zip',
        repo_name: zipRepoName || zipFile.name.replace(/\.zip$/i, ''),
        file_count: 0,
        files_discovered: 0,
        files_indexed: 0,
        chunk_count: 0,
      });
      try {
        const data = await uploadZipWithProgress(
          zipFile,
          persistDir.trim() || './chroma_db',
          zipRepoName,
        );
        setJobStatus((prev) => ({
          ...(prev || {}),
          stage: 'extracting_files',
          repo_name: data.repo_name || prev?.repo_name,
          files_discovered: data.files_discovered || 0,
          file_count: data.files_discovered || 0,
        }));
        setJobId(data.job_id);
      } catch (uploadErr) {
        setIndexing(false);
        setUploadProgress(null);
        setJobStatus({ status: 'failed', stage: 'failed', file_count: 0, files_discovered: 0, files_indexed: 0, chunk_count: 0, error: uploadErr.message });
        setErr(uploadErr.message);
      }
      return;
    }

    setIndexing(true);
    setUploadProgress(null);
    setJobStatus({ status: 'running', stage: 'starting', file_count: 0, files_discovered: 0, files_indexed: 0, chunk_count: 0 });
    try {
      const data = await apiFetch('/api/index', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          repo_url: inputMode === 'url' ? repoUrl.trim() : null,
          repo_path: inputMode === 'path' ? repoPath.trim() : null,
          persist_dir: persistDir.trim() || './chroma_db',
          incremental,
        }),
      });
      setJobId(data.job_id);
    } catch (e) {
      setIndexing(false);
      setErr(e.message);
    }
  };

  return (
    <div className="space-y-5">
      <Card title="Repository Indexing" subtitle="Index via Local Path, GitHub URL, or browser ZIP upload (Render-compatible)">
        <form onSubmit={startIndex} className="space-y-4">
          <div className="flex flex-wrap gap-2 text-xs font-mono">
            <button type="button" onClick={() => setInputMode('path')} className={`px-3 py-1.5 rounded-lg border ${inputMode === 'path' ? 'bg-indigo-600/20 border-indigo-500 text-indigo-300' : 'bg-surface-950 border-slate-800 text-slate-400'}`}>
              Local Path
            </button>
            <button type="button" onClick={() => setInputMode('url')} className={`px-3 py-1.5 rounded-lg border ${inputMode === 'url' ? 'bg-indigo-600/20 border-indigo-500 text-indigo-300' : 'bg-surface-950 border-slate-800 text-slate-400'}`}>
              GitHub URL
            </button>
            <button type="button" onClick={() => setInputMode('zip')} className={`px-3 py-1.5 rounded-lg border ${inputMode === 'zip' ? 'bg-indigo-600/20 border-indigo-500 text-indigo-300' : 'bg-surface-950 border-slate-800 text-slate-400'}`}>
              Upload ZIP
            </button>
          </div>

          {inputMode === 'zip' ? (
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs font-mono">
              <div>
                <label className="block text-slate-400 mb-1">Repository ZIP Archive (.zip)</label>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".zip,application/zip"
                  onChange={handleZipSelect}
                  className="w-full bg-surface-950 border border-slate-700 rounded-lg px-3 py-1.5 text-slate-200 file:mr-3 file:py-1 file:px-2.5 file:rounded file:border-0 file:text-xs file:font-mono file:bg-indigo-600/20 file:text-indigo-300 hover:file:bg-indigo-600/30"
                />
                {zipFile && (
                  <div className="text-[11px] text-cyan-300 mt-1.5 truncate">
                    {zipFile.name} ({formatFileSize(zipFile.size)})
                  </div>
                )}
              </div>
              <div>
                <label className="block text-slate-400 mb-1">Repository Name (optional)</label>
                <input
                  type="text"
                  value={zipRepoName}
                  onChange={(e) => setZipRepoName(e.target.value)}
                  placeholder="Auto-detected from ZIP"
                  className="w-full bg-surface-950 border border-slate-700 rounded-lg px-3 py-2 text-slate-100"
                />
              </div>
              <div>
                <label className="block text-slate-400 mb-1">Chroma Persistence Directory</label>
                <input
                  type="text"
                  value={persistDir}
                  onChange={(e) => onPersistDirChange(e.target.value)}
                  className="w-full bg-surface-950 border border-slate-700 rounded-lg px-3 py-2 text-slate-100"
                />
              </div>
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs font-mono">
              <div>
                <label className="block text-slate-400 mb-1">{inputMode === 'path' ? 'Local Repo Path' : 'Git Clone URL'}</label>
                <input
                  type="text"
                  value={inputMode === 'path' ? repoPath : repoUrl}
                  onChange={(e) => (inputMode === 'path' ? setRepoPath(e.target.value) : setRepoUrl(e.target.value))}
                  placeholder={inputMode === 'path' ? './examples/sample_repo' : 'https://github.com/psf/requests'}
                  className="w-full bg-surface-950 border border-slate-700 rounded-lg px-3 py-2 text-slate-100"
                />
              </div>
              <div>
                <label className="block text-slate-400 mb-1">Chroma Persistence Directory</label>
                <input
                  type="text"
                  value={persistDir}
                  onChange={(e) => onPersistDirChange(e.target.value)}
                  className="w-full bg-surface-950 border border-slate-700 rounded-lg px-3 py-2 text-slate-100"
                />
              </div>
            </div>
          )}

          {uploadProgress !== null && (
            <div className="space-y-1 text-xs font-mono">
              <div className="flex justify-between text-slate-400">
                <span>Uploading ZIP archive...</span>
                <span className="text-cyan-300">{uploadProgress}%</span>
              </div>
              <div className="w-full h-2 bg-slate-800 rounded-full overflow-hidden">
                <div className="h-full bg-indigo-500 transition-all duration-150" style={{ width: `${uploadProgress}%` }} />
              </div>
            </div>
          )}

          <div className="flex flex-wrap items-center justify-between gap-3">
            {inputMode === 'zip' ? (
              <span className="text-[11px] font-mono text-slate-400">
                Extracts safely to an isolated temp directory, indexes via AST + ChromaDB, and cleans up temp files.
              </span>
            ) : (
              <label className="flex items-center gap-2 text-xs font-mono text-slate-300 cursor-pointer">
                <input type="checkbox" checked={incremental} onChange={(e) => setIncremental(e.target.checked)} />
                Incremental Indexing (only re-embed added/modified files &amp; prune deleted files)
              </label>
            )}
            <button
              type="submit"
              disabled={indexing || (inputMode === 'zip' && !zipFile)}
              className="px-5 py-2 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white text-xs font-semibold rounded-lg"
            >
              {indexing
                ? 'Indexing...'
                : inputMode === 'zip'
                ? 'Upload and Index'
                : incremental
                ? 'Run Incremental Index'
                : 'Run Clean Full Index'}
            </button>
          </div>
        </form>

        {jobStatus && (
          <div className="mt-4 pt-4 border-t border-slate-800 text-xs font-mono space-y-2">
            <div className="flex flex-wrap items-center gap-3">
              <Badge color={jobStatus.status === 'completed' ? 'emerald' : jobStatus.status === 'failed' ? 'rose' : 'indigo'}>
                {jobStatus.status.toUpperCase()}
              </Badge>
              {jobStatus.repo_name && <Badge color="cyan">{jobStatus.repo_name}</Badge>}
              <span className="text-slate-300">Stage: {STAGE_LABELS[jobStatus.stage] || jobStatus.stage}</span>
              <span className="text-slate-400">Discovered: {jobStatus.files_discovered ?? jobStatus.file_count}</span>
              <span className="text-slate-400">Indexed: {jobStatus.files_indexed ?? jobStatus.file_count}</span>
              <span className="text-slate-400">Chunks: {jobStatus.chunk_count}</span>
            </div>
            {jobStatus.diff_summary && (
              <div className="p-3 bg-surface-950 border border-slate-800 rounded-lg text-slate-300 flex flex-wrap gap-4">
                <span>Mode: <strong className="text-indigo-300">{jobStatus.diff_summary.mode}</strong></span>
                <span>Added: <strong className="text-emerald-300">{jobStatus.diff_summary.added?.length || 0}</strong></span>
                <span>Modified: <strong className="text-amber-300">{jobStatus.diff_summary.modified?.length || 0}</strong></span>
                <span>Deleted: <strong className="text-rose-300">{jobStatus.diff_summary.deleted?.length || 0}</strong></span>
                <span>Embeddings Generated: <strong className="text-cyan-300">{jobStatus.diff_summary.embeddings_generated}</strong></span>
                <span>Skipped: <strong className="text-slate-400">{jobStatus.diff_summary.embeddings_skipped}</strong></span>
              </div>
            )}
          </div>
        )}
      </Card>

      <ErrorBanner error={err} onDismiss={() => setErr(null)} />

      <Card title={`Indexing History (${history.length})`}>
        {history.length === 0 ? (
          <div className="text-xs font-mono text-slate-500">No indexing runs recorded for {persistDir} yet.</div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs font-mono text-left">
              <thead className="text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-2 pr-3">Job ID</th>
                  <th className="py-2 pr-3">Status</th>
                  <th className="py-2 pr-3">Mode</th>
                  <th className="py-2 pr-3">Target</th>
                  <th className="py-2 pr-3">Files / Chunks</th>
                  <th className="py-2 pr-3">+ / ~ / -</th>
                  <th className="py-2">Finished</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {history.map((h) => (
                  <tr key={h.job_id}>
                    <td className="py-2 pr-3 text-slate-300">{h.job_id}</td>
                    <td className="py-2 pr-3">
                      <Badge color={h.status === 'completed' ? 'emerald' : 'rose'}>{h.status}</Badge>
                    </td>
                    <td className="py-2 pr-3 text-indigo-300">{h.mode}</td>
                    <td className="py-2 pr-3 text-slate-300 max-w-xs truncate">{h.target}</td>
                    <td className="py-2 pr-3">{h.file_count || 0} / {h.chunk_count || 0}</td>
                    <td className="py-2 pr-3">
                      <span className="text-emerald-300">+{h.added_count || 0}</span>{' '}
                      <span className="text-amber-300">~{h.modified_count || 0}</span>{' '}
                      <span className="text-rose-300">-{h.deleted_count || 0}</span>
                    </td>
                    <td className="py-2 text-slate-400">{h.finished_at ? new Date(h.finished_at).toLocaleString() : '-'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  );
};

// ---------------------------------------------------------------------------
// 12. Settings
// ---------------------------------------------------------------------------
const SettingsView = ({ persistDir, onPersistDirChange }) => {
  const [settings, setSettings] = useState(null);
  const [backend, setBackend] = useState('local');
  const [localModel, setLocalModel] = useState('all-MiniLM-L6-v2');
  const [llmProvider, setLlmProvider] = useState('');
  const [geminiModel, setGeminiModel] = useState('gemini-2.5-flash');
  const [llmModel, setLlmModel] = useState('claude-sonnet-4-6');
  const [geminiKey, setGeminiKey] = useState('');
  const [anthropicKey, setAnthropicKey] = useState('');
  const [savedMsg, setSavedMsg] = useState('');
  const [err, setErr] = useState(null);

  useEffect(() => {
    apiFetch('/api/settings')
      .then((s) => {
        setSettings(s);
        setBackend(s.embedding_backend);
        setLocalModel(s.local_embedding_model);
        setLlmProvider(s.llm_provider || '');
        setGeminiModel(s.gemini_model || 'gemini-2.5-flash');
        setLlmModel(s.default_llm_model);
      })
      .catch((e) => setErr(e.message));
  }, []);

  const saveSettings = async (e) => {
    e.preventDefault();
    setErr(null);
    setSavedMsg('');
    try {
      const updated = await apiFetch('/api/settings', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          embedding_backend: backend,
          local_embedding_model: localModel,
          llm_provider: llmProvider,
          gemini_model: geminiModel,
          default_llm_model: llmModel,
          gemini_api_key: geminiKey || null,
          anthropic_api_key: anthropicKey || null,
        }),
      });
      setSettings(updated);
      setGeminiKey('');
      setAnthropicKey('');
      setSavedMsg('Runtime settings updated for active server session.');
    } catch (e) {
      setErr(e.message);
    }
  };

  return (
    <div className="space-y-5 max-w-3xl">
      <Card title="Platform Settings" subtitle="Configure workspace persistence directory, embeddings, and LLM synthesis">
        <form onSubmit={saveSettings} className="space-y-4 text-xs font-mono">
          <div>
            <label className="block text-slate-400 mb-1">Active Vector DB Directory (persist_dir)</label>
            <input type="text" value={persistDir} onChange={(e) => onPersistDirChange(e.target.value)} className="w-full bg-surface-950 border border-slate-700 rounded-lg px-3 py-2 text-slate-100" />
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div>
              <label className="block text-slate-400 mb-1">Embedding Backend</label>
              <select value={backend} onChange={(e) => setBackend(e.target.value)} className="w-full bg-surface-950 border border-slate-700 rounded-lg px-3 py-2 text-slate-100">
                <option value="local">Local (sentence-transformers)</option>
                <option value="openai">OpenAI Embeddings</option>
              </select>
            </div>
            <div>
              <label className="block text-slate-400 mb-1">Local Embedding Model</label>
              <input type="text" value={localModel} onChange={(e) => setLocalModel(e.target.value)} className="w-full bg-surface-950 border border-slate-700 rounded-lg px-3 py-2 text-slate-100" />
            </div>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div>
              <label className="block text-slate-400 mb-1">
                Active LLM Provider ({settings?.llm_provider || 'retrieval_only'})
              </label>
              <select value={llmProvider} onChange={(e) => setLlmProvider(e.target.value)} className="w-full bg-surface-950 border border-slate-700 rounded-lg px-3 py-2 text-slate-100">
                <option value="">Auto (Environment)</option>
                <option value="gemini">Gemini</option>
                <option value="anthropic">Anthropic</option>
                <option value="retrieval_only">Retrieval Only</option>
              </select>
            </div>
            <div>
              <label className="block text-slate-400 mb-1">Gemini Model</label>
              <input type="text" value={geminiModel} onChange={(e) => setGeminiModel(e.target.value)} className="w-full bg-surface-950 border border-slate-700 rounded-lg px-3 py-2 text-slate-100" />
            </div>
            <div>
              <label className="block text-slate-400 mb-1">Default Anthropic Model</label>
              <input type="text" value={llmModel} onChange={(e) => setLlmModel(e.target.value)} className="w-full bg-surface-950 border border-slate-700 rounded-lg px-3 py-2 text-slate-100" />
            </div>
          </div>
          <div>
            <label className="block text-slate-400 mb-1">
              Gemini API Key (Session Only — Current: {settings?.gemini_configured ? settings.gemini_key_masked : 'Not Set'})
            </label>
            <input
              type="password"
              value={geminiKey}
              onChange={(e) => setGeminiKey(e.target.value)}
              placeholder="Leave blank to keep existing .env / environment key"
              className="w-full bg-surface-950 border border-slate-700 rounded-lg px-3 py-2 text-slate-100"
            />
          </div>
          <div>
            <label className="block text-slate-400 mb-1">
              Anthropic API Key (Session Only — Current: {settings?.anthropic_configured ? settings.anthropic_key_masked : 'Not Set'})
            </label>
            <input
              type="password"
              value={anthropicKey}
              onChange={(e) => setAnthropicKey(e.target.value)}
              placeholder="Leave blank to keep existing .env / environment key"
              className="w-full bg-surface-950 border border-slate-700 rounded-lg px-3 py-2 text-slate-100"
            />
          </div>
          <button type="submit" className="px-4 py-2 bg-indigo-600 hover:bg-indigo-500 text-white font-sans font-semibold rounded-lg">
            Save Runtime Settings
          </button>
          {savedMsg && <div className="text-emerald-300">{savedMsg}</div>}
        </form>
      </Card>
      <ErrorBanner error={err} onDismiss={() => setErr(null)} />
    </div>
  );
};

// ---------------------------------------------------------------------------
// Root Application Shell
// ---------------------------------------------------------------------------
const App = () => {
  const [activeTab, setActiveTab] = useState('overview');
  const [persistDir, setPersistDir] = useState('./chroma_db');
  const [overview, setOverview] = useState(null);
  const [treeData, setTreeData] = useState(null);
  const [loadingOverview, setLoadingOverview] = useState(false);
  const [overviewErr, setOverviewErr] = useState(null);
  const [selectedTarget, setSelectedTarget] = useState('');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const loadRepoContext = async (dir = persistDir) => {
    setLoadingOverview(true);
    setOverviewErr(null);
    try {
      const [ov, tr] = await Promise.all([
        apiFetch(`/api/overview?persist_dir=${encodeURIComponent(dir)}`),
        apiFetch(`/api/explorer/tree?persist_dir=${encodeURIComponent(dir)}`),
      ]);
      setOverview(ov);
      setTreeData(tr);
    } catch (e) {
      setOverview(null);
      setTreeData(null);
      setOverviewErr(e.message);
    } finally {
      setLoadingOverview(false);
    }
  };

  useEffect(() => {
    loadRepoContext(persistDir);
  }, [persistDir]);

  const hasIndex = Boolean(overview);

  return (
    <div className="min-h-screen flex bg-surface-950 text-slate-200">
      {/* Sidebar Navigation */}
      <aside className={`${mobileMenuOpen ? 'fixed inset-y-0 left-0 z-40' : 'hidden'} md:flex md:w-64 flex-col bg-surface-900 border-r border-slate-800 shrink-0`}>
        <div className="px-5 py-4 border-b border-slate-800 flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-indigo-500 to-cyan-500 flex items-center justify-center font-mono font-bold text-white text-xs">
              CM
            </div>
            <div>
              <div className="text-sm font-bold text-white tracking-tight">CodeMind AI</div>
              <div className="text-[10px] font-mono text-slate-400">Repo Intelligence</div>
            </div>
          </div>
          <button onClick={() => setMobileMenuOpen(false)} className="md:hidden text-slate-400 text-xs">Close</button>
        </div>

        <nav className="flex-1 overflow-y-auto custom-scrollbar p-3 space-y-1">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              onClick={() => { setActiveTab(item.id); setMobileMenuOpen(false); }}
              className={`w-full text-left px-3 py-2 rounded-lg text-xs font-medium flex items-center justify-between transition ${
                activeTab === item.id
                  ? 'bg-indigo-600/20 text-indigo-300 border border-indigo-500/40'
                  : 'text-slate-400 hover:text-slate-100 hover:bg-surface-800'
              }`}
            >
              <span>{item.label}</span>
              <span className="text-[10px] font-mono text-slate-500">{item.group}</span>
            </button>
          ))}
        </nav>

        <div className="p-3.5 border-t border-slate-800 text-[11px] font-mono text-slate-400 space-y-1">
          <div className="flex items-center justify-between">
            <span>Index Status</span>
            <Badge color={hasIndex ? 'emerald' : 'amber'}>{hasIndex ? 'Ready' : 'Not Indexed'}</Badge>
          </div>
          <div className="truncate text-slate-500" title={persistDir}>DB: {persistDir}</div>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0">
        <header className="h-14 px-5 border-b border-slate-800 bg-surface-900/70 backdrop-blur flex items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <button onClick={() => setMobileMenuOpen(true)} className="md:hidden px-2.5 py-1 bg-slate-800 rounded text-xs font-mono">
              Menu
            </button>
            <h1 className="text-sm font-semibold text-slate-100">
              {NAV_ITEMS.find((n) => n.id === activeTab)?.label}
            </h1>
          </div>
          <div className="flex items-center gap-2 text-xs font-mono">
            {overview && <Badge color="cyan">{overview.repo_name}</Badge>}
            <button
              onClick={() => setActiveTab('history')}
              className="px-3 py-1 bg-indigo-600/20 hover:bg-indigo-600/30 border border-indigo-500/40 text-indigo-300 rounded-lg"
            >
              + Index Repo
            </button>
          </div>
        </header>

        <main className="flex-1 p-5 overflow-y-auto custom-scrollbar">
          {activeTab === 'overview' && (
            <OverviewView
              persistDir={persistDir}
              overview={overview}
              loading={loadingOverview}
              error={overviewErr}
              onRefresh={() => loadRepoContext(persistDir)}
              onNavigate={setActiveTab}
              onSelectTarget={setSelectedTarget}
            />
          )}
          {activeTab === 'explorer' && (
            <ExplorerView
              persistDir={persistDir}
              treeData={treeData}
              onSelectTarget={setSelectedTarget}
              onNavigate={setActiveTab}
            />
          )}
          {activeTab === 'assistant' && (
            <AssistantView persistDir={persistDir} hasIndex={hasIndex} onNavigate={setActiveTab} />
          )}
          {activeTab === 'explain' && (
            <ExplainView
              persistDir={persistDir}
              treeData={treeData}
              selectedTarget={selectedTarget}
              onSelectTarget={setSelectedTarget}
              onNavigate={setActiveTab}
            />
          )}
          {activeTab === 'graph' && (
            <DependencyGraphView
              persistDir={persistDir}
              hasIndex={hasIndex}
              onNavigate={setActiveTab}
              onSelectTarget={setSelectedTarget}
            />
          )}
          {activeTab === 'impact' && (
            <ImpactView
              persistDir={persistDir}
              treeData={treeData}
              selectedTarget={selectedTarget}
              onNavigate={setActiveTab}
            />
          )}
          {activeTab === 'duplicates' && (
            <DuplicatesView persistDir={persistDir} hasIndex={hasIndex} onNavigate={setActiveTab} />
          )}
          {activeTab === 'tests' && (
            <TestsView
              persistDir={persistDir}
              treeData={treeData}
              selectedTarget={selectedTarget}
              onNavigate={setActiveTab}
            />
          )}
          {activeTab === 'eval' && (
            <EvalView persistDir={persistDir} hasIndex={hasIndex} onNavigate={setActiveTab} />
          )}
          {activeTab === 'architecture' && (
            <ArchitectureView persistDir={persistDir} hasIndex={hasIndex} onNavigate={setActiveTab} />
          )}
          {activeTab === 'history' && (
            <IndexingHistoryView
              persistDir={persistDir}
              onPersistDirChange={setPersistDir}
              onIndexCompleted={() => loadRepoContext(persistDir)}
            />
          )}
          {activeTab === 'settings' && (
            <SettingsView persistDir={persistDir} onPersistDirChange={setPersistDir} />
          )}
        </main>

        {/* Global Ownership Footer Badge */}
        <footer className="sticky bottom-0 z-20 px-4 sm:px-5 py-2 border-t border-slate-800/60 bg-surface-950/90 backdrop-blur-sm flex items-center justify-end shrink-0">
          <div
            className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-surface-900/95 border border-purple-500/35 hover:border-purple-400/75 hover:bg-surface-850 hover:shadow-[0_0_14px_rgba(168,85,247,0.18)] text-[11px] font-mono tracking-wide text-slate-300 hover:text-white transition-all duration-200 select-none"
            title="CodeMind AI"
          >
            <span className="text-purple-400 font-semibold">&lt;/&gt;</span>
            <span>Built by Vishwa P</span>
          </div>
        </footer>
      </div>
    </div>
  );
};

ReactDOM.createRoot(document.getElementById('root')).render(<App />);
