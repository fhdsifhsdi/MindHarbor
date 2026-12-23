import React, { useEffect, useState } from 'react';
import { Database, Loader2, Plus, RefreshCw, Search, Sparkles, Trash2 } from 'lucide-react';
import { api } from '../api';
import type { MemoryItem, RagDoc, ReflectionItem } from '../types';

const SAMPLE_QUERIES = [
  '明天演讲心慌发抖怎么快速平复',
  '睡前大脑一直反刍睡不着',
  '同事把活推给我不好意思拒绝',
  '觉得自己全靠运气早晚会露馅',
];

const MODE_LABELS: Record<string, { label: string; desc: string; color: string }> = {
  dense: { label: 'Dense 向量', desc: '仅语义相似度', color: 'border-slate-200 bg-slate-50/70' },
  sparse: { label: 'Sparse BM25', desc: '仅关键词词频', color: 'border-amber-200 bg-amber-50/60' },
  hybrid: { label: 'Hybrid (RRF)', desc: '双路融合排名', color: 'border-sage-200 bg-sage-50/60' },
  hybrid_rerank: { label: 'Hybrid + Rerank', desc: '精排最终链路', color: 'border-sage-400 bg-sage-50' },
};

export const RetrievalMemoryView: React.FC = () => {
  const [query, setQuery] = useState(SAMPLE_QUERIES[0]);
  const [searching, setSearching] = useState(false);
  const [results, setResults] = useState<Record<string, { items: RagDoc[]; latency_ms: number; rerank_model: string }> | null>(null);

  const [memories, setMemories] = useState<MemoryItem[]>([]);
  const [reflections, setReflections] = useState<ReflectionItem[]>([]);
  const [newCat, setNewCat] = useState('睡眠状态');
  const [newContent, setNewContent] = useState('');

  const loadMem = async () => {
    const res = await api.getMemories();
    setMemories(res.memories);
    setReflections(res.reflections);
  };

  useEffect(() => {
    loadMem().catch(() => {});
    runCompare(SAMPLE_QUERIES[0]).catch(() => {});
  }, []);

  const runCompare = async (q?: string) => {
    const text = (q ?? query).trim();
    if (!text) return;
    setSearching(true);
    try {
      const res = await api.compareRetrieval(text, 5);
      setResults(res.results);
    } finally {
      setSearching(false);
    }
  };

  const handleAddMemory = async () => {
    if (!newContent.trim()) return;
    await api.addMemory(newCat, newContent.trim(), 0.85);
    setNewContent('');
    await loadMem();
  };

  const handleDeleteMemory = async (id: string) => {
    await api.deleteMemory(id);
    await loadMem();
  };

  return (
    <div className="max-w-[1520px] mx-auto p-4 space-y-4">
      {/* RAG 4-Way Comparison Playground */}
      <div className="rounded-2xl border border-sand-200 bg-white p-5">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 mb-4">
          <div>
            <h2 className="text-base font-semibold text-ink-900">混合检索 A/B 实时透视台</h2>
            <p className="text-xs text-ink-500 mt-0.5">
              同一查询同步对比 Dense 语义向量、Sparse BM25、RRF 融合与 Rerank 精排的 Top-5 排序差异
            </p>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {SAMPLE_QUERIES.map((sq) => (
              <button
                key={sq}
                onClick={() => {
                  setQuery(sq);
                  runCompare(sq);
                }}
                className="rounded-full border border-sand-200 bg-sand-50 px-2.5 py-1 text-[11px] text-ink-600 hover:border-sage-300 hover:text-sage-700 transition"
              >
                {sq.slice(0, 10)}…
              </button>
            ))}
          </div>
        </div>

        <div className="flex gap-2 mb-4">
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && runCompare()}
            className="flex-1 rounded-xl border border-sand-200 bg-sand-50/40 px-4 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-sage-200 focus:bg-white"
            placeholder="输入任意心理困扰场景，对比四路召回..."
          />
          <button
            onClick={() => runCompare()}
            disabled={searching}
            className="inline-flex items-center gap-1.5 rounded-xl bg-sage-500 px-4 py-2 text-sm font-medium text-white hover:bg-sage-600 disabled:opacity-60 transition"
          >
            {searching ? <Loader2 className="h-4 w-4 animate-spin" /> : <Search className="h-4 w-4" />}
            四路对比检索
          </button>
        </div>

        {results && (
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-3">
            {(['dense', 'sparse', 'hybrid', 'hybrid_rerank'] as const).map((m) => {
              const info = MODE_LABELS[m];
              const block = results[m];
              return (
                <div key={m} className={`rounded-2xl border p-3.5 ${info.color}`}>
                  <div className="flex items-center justify-between mb-2">
                    <div>
                      <div className="text-xs font-semibold text-ink-900">{info.label}</div>
                      <div className="text-[10px] text-ink-500">{info.desc}</div>
                    </div>
                    <span className="rounded-md bg-white px-2 py-0.5 text-[10px] font-medium text-ink-600 border border-sand-200 tabular-nums">
                      {block?.latency_ms ?? 0}ms
                    </span>
                  </div>
                  <div className="space-y-2">
                    {(block?.items || []).map((doc, idx) => (
                      <div key={doc.id} className="rounded-xl bg-white border border-sand-200 p-2.5 text-xs">
                        <div className="flex items-start justify-between gap-2">
                          <span className="font-medium text-ink-900 leading-snug">
                            <span className="text-sage-600 mr-1">#{idx + 1}</span>
                            {doc.title}
                          </span>
                          <span className="shrink-0 text-[10px] font-semibold text-sage-700 tabular-nums">
                            {doc.final_score.toFixed(3)}
                          </span>
                        </div>
                        <div className="mt-1 flex flex-wrap gap-1.5 text-[10px] text-ink-400 tabular-nums">
                          <span>{doc.category}</span>
                          <span>D:{doc.dense_score.toFixed(2)}</span>
                          <span>S:{doc.sparse_score.toFixed(2)}</span>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Bottom Split: Long-Term Memory + Reflections */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-7 rounded-2xl border border-sand-200 bg-white p-5">
          <div className="flex items-center justify-between mb-3">
            <div>
              <h3 className="text-sm font-semibold text-ink-900 flex items-center gap-1.5">
                <Database className="h-4 w-4 text-sage-600" />
                长期记忆画像与冲突消解
              </h3>
              <p className="text-[11px] text-ink-500 mt-0.5">
                相同 canonical_key 写入新事实时，旧记录会自动标记为 superseded（可测试：再添加一条“睡眠状态”记忆）
              </p>
            </div>
            <button onClick={loadMem} className="rounded-lg border border-sand-200 p-1.5 text-ink-500 hover:bg-sand-50">
              <RefreshCw className="h-3.5 w-3.5" />
            </button>
          </div>

          <div className="flex flex-wrap gap-2 mb-4">
            <select
              value={newCat}
              onChange={(e) => setNewCat(e.target.value)}
              className="rounded-xl border border-sand-200 bg-sand-50 px-3 py-1.5 text-xs"
            >
              <option>睡眠状态</option>
              <option>压力触发源</option>
              <option>应对偏好</option>
              <option>人际关系</option>
              <option>情绪线索</option>
            </select>
            <input
              value={newContent}
              onChange={(e) => setNewContent(e.target.value)}
              placeholder="手动新增或覆盖一条用户长期记忆（例如：近期已改善为23:30前入睡）"
              className="flex-1 min-w-[200px] rounded-xl border border-sand-200 bg-white px-3 py-1.5 text-xs"
            />
            <button
              onClick={handleAddMemory}
              className="inline-flex items-center gap-1 rounded-xl bg-sage-500 px-3 py-1.5 text-xs font-medium text-white hover:bg-sage-600"
            >
              <Plus className="h-3.5 w-3.5" />
              写入记忆
            </button>
          </div>

          <div className="space-y-2 max-h-[380px] overflow-y-auto pr-1">
            {memories.map((m) => (
              <div
                key={m.memory_id}
                className={`rounded-xl border p-3 flex items-start justify-between gap-3 ${
                  m.status === 'active'
                    ? 'border-sand-200 bg-white'
                    : 'border-amber-200 bg-amber-50/40 opacity-70'
                }`}
              >
                <div className="min-w-0">
                  <div className="flex items-center gap-2 text-[11px]">
                    <span className="rounded-md bg-sage-50 border border-sage-200 px-1.5 py-0.5 text-sage-700 font-medium">
                      {m.category}
                    </span>
                    <span className="text-ink-400 font-mono">{m.canonical_key}</span>
                    {m.status === 'superseded' && (
                      <span className="rounded-md bg-amber-100 px-1.5 py-0.5 text-amber-800 font-medium">
                        已冲突覆盖
                      </span>
                    )}
                  </div>
                  <p className={`mt-1 text-xs text-ink-900 ${m.status === 'superseded' ? 'line-through' : ''}`}>
                    {m.content}
                  </p>
                </div>
                <button
                  onClick={() => handleDeleteMemory(m.memory_id)}
                  className="text-ink-300 hover:text-rose-500 transition p-1"
                  title="删除"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            ))}
          </div>
        </div>

        <div className="lg:col-span-5 rounded-2xl border border-sand-200 bg-white p-5">
          <h3 className="text-sm font-semibold text-ink-900 flex items-center gap-1.5 mb-3">
            <Sparkles className="h-4 w-4 text-clay-500" />
            Reflection 反思沉淀日志
          </h3>
          <div className="space-y-2.5 max-h-[430px] overflow-y-auto pr-1">
            {reflections.length === 0 && (
              <div className="text-xs text-ink-400 py-10 text-center">暂无反思记录，先去对话台聊几句吧</div>
            )}
            {reflections.map((r) => (
              <div key={r.id} className="rounded-xl border border-sand-100 bg-sand-50/70 p-3 text-xs space-y-1.5">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="font-semibold text-ink-900">{r.emotion_shift}</span>
                  <span className="text-ink-400 font-mono">{r.trace_id}</span>
                </div>
                <p className="text-ink-700 leading-relaxed">{r.insight}</p>
                {r.memories_added.length > 0 && (
                  <div className="text-[10px] text-sage-700">+ 沉淀：{r.memories_added.join('；')}</div>
                )}
                {r.conflicts_resolved.length > 0 && (
                  <div className="text-[10px] text-amber-700">⟳ {r.conflicts_resolved.join('；')}</div>
                )}
                <div className="text-[10px] text-ink-400">回访建议：{r.follow_up_hint}</div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
