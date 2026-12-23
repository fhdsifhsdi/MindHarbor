import React, { useEffect, useState } from 'react';
import {
  BarChart3,
  BookmarkPlus,
  CheckCircle2,
  FlaskConical,
  History,
  Loader2,
  Play,
  RefreshCw,
  XCircle,
} from 'lucide-react';
import { api } from '../api';
import type { EvalRunRecord, EvalRunResult, RegressionCase } from '../types';

const MODE_META: Record<string, { label: string; color: string }> = {
  dense: { label: 'Dense Only（仅向量）', color: 'bg-slate-400' },
  sparse: { label: 'Sparse Only（仅 BM25）', color: 'bg-amber-400' },
  hybrid: { label: 'Hybrid RRF（双路融合）', color: 'bg-sky-500' },
  hybrid_rerank: { label: 'Hybrid + Rerank（完整链路）', color: 'bg-sage-500' },
};

/** 兼容 POST /api/eval/run（run_id 在 summary 内）与 GET /api/eval/runs（顶层带 run_id/mode）两种形状 */
function runIdOf(run: EvalRunResult): string {
  return run.run_id ?? run.summary.run_id;
}

function runModeOf(run: EvalRunResult): string {
  return run.mode ?? run.summary.mode;
}

function normalizeRun(raw: EvalRunResult): EvalRunRecord {
  return {
    ...raw,
    run_id: runIdOf(raw),
    mode: runModeOf(raw),
    created_at: raw.created_at ?? Math.floor(Date.now() / 1000),
  };
}

function formatTimestamp(epoch?: number): string {
  if (!epoch) return '时间未知';
  const ms = epoch > 1e12 ? epoch : epoch * 1000;
  const d = new Date(ms);
  if (Number.isNaN(d.getTime())) return '时间未知';
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

export const EvalLabView: React.FC = () => {
  const [runs, setRuns] = useState<EvalRunRecord[]>([]);
  const [current, setCurrent] = useState<EvalRunRecord | null>(null);
  const [regressionCases, setRegressionCases] = useState<RegressionCase[]>([]);
  const [running, setRunning] = useState(false);
  const [useLlmJudge, setUseLlmJudge] = useState(false);

  const loadRuns = async () => {
    const res = await api.listEvalRuns();
    const normalized = (res.runs || []).map(normalizeRun);
    setRuns(normalized);
    setCurrent((prev) => {
      if (normalized.length === 0) return prev;
      if (!prev) return normalized[0];
      return normalized.find((r) => runIdOf(r) === runIdOf(prev)) ?? normalized[0];
    });
  };

  const loadRegressionCases = async () => {
    const res = await api.listRegressionCases();
    setRegressionCases(res.cases || []);
  };

  useEffect(() => {
    loadRuns().catch(() => {});
    loadRegressionCases().catch(() => {});
  }, []);

  const handleRun = async () => {
    setRunning(true);
    try {
      const res = await api.runEval(useLlmJudge);
      const record = normalizeRun(res);
      setCurrent(record);
      setRuns((prev) => [record, ...prev.filter((r) => runIdOf(r) !== runIdOf(record))]);
      loadRegressionCases().catch(() => {});
    } finally {
      setRunning(false);
    }
  };

  const s = current?.summary;

  return (
    <div className="max-w-[1520px] mx-auto p-4 space-y-4">
      <div className="rounded-2xl border border-sand-200 bg-white p-5 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h2 className="text-base font-semibold text-ink-900 flex items-center gap-2">
            <FlaskConical className="h-4.5 w-4.5 text-sage-600" />
            Harness 自动化评测与回归实验室
          </h2>
          <p className="text-xs text-ink-500 mt-0.5">
            在 32 条黄金基准用例（+ 你从 Trace 固化的回归用例）上实时跑出：四路检索 Hit@5 / MRR@5、安全护栏准确率、工具决策准确率与 Ragas 指标
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <label className="inline-flex items-center gap-1.5 text-xs text-ink-600 cursor-pointer">
            <input
              type="checkbox"
              checked={useLlmJudge}
              onChange={(e) => setUseLlmJudge(e.target.checked)}
              className="accent-sage-500"
            />
            启用真实 LLM-as-a-Judge（Ragas）
          </label>
          <button
            onClick={handleRun}
            disabled={running}
            className="inline-flex items-center gap-2 rounded-xl bg-sage-500 px-4 py-2 text-sm font-medium text-white hover:bg-sage-600 disabled:opacity-60 transition"
          >
            {running ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
            {running ? '评测运行中…' : '一键运行全量评测'}
          </button>
        </div>
      </div>

      {/* Historical Eval Snapshots */}
      {runs.length > 0 && (
        <div className="rounded-2xl border border-sand-200 bg-white p-4">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-2.5">
            <div>
              <h3 className="text-sm font-semibold text-ink-900 flex items-center gap-1.5">
                <History className="h-4 w-4 text-sage-600" />
                历史评测快照
                <span className="rounded-full bg-sand-100 px-2 py-0.5 text-[10px] font-medium text-ink-500 tabular-nums">
                  {runs.length} 次
                </span>
              </h3>
              <p className="text-[11px] text-ink-400 mt-0.5">点击任意快照切换下方指标卡与用例明细，用于版本回归对比</p>
            </div>
            <button
              onClick={() => loadRuns().catch(() => {})}
              className="inline-flex items-center gap-1 rounded-lg border border-sand-200 bg-sand-50 px-2.5 py-1 text-[11px] text-ink-500 hover:text-ink-900 hover:bg-sand-100 transition"
            >
              <RefreshCw className="h-3 w-3" />
              刷新快照
            </button>
          </div>
          <div className="flex gap-2 overflow-x-auto pb-1">
            {runs.map((run) => {
              const rid = runIdOf(run);
              const active = !!current && runIdOf(current) === rid;
              const mode = runModeOf(run);
              return (
                <button
                  key={rid}
                  onClick={() => setCurrent(run)}
                  className={`shrink-0 rounded-xl border px-3 py-2 text-left transition ${
                    active
                      ? 'border-sage-300 bg-sage-50 ring-1 ring-sage-200'
                      : 'border-sand-200 bg-sand-50/60 hover:border-sage-200 hover:bg-sage-50/40'
                  }`}
                >
                  <div className="flex items-center gap-1.5">
                    <span className="font-mono text-[11px] text-ink-900">{rid}</span>
                    {active && (
                      <span className="rounded-full bg-sage-500 px-1.5 py-px text-[9px] font-medium text-white">当前展示</span>
                    )}
                  </div>
                  <div className="mt-1 flex items-center gap-2 text-[10px] text-ink-400 tabular-nums">
                    <span className={`rounded-full px-1.5 py-px ${
                      mode === 'live' ? 'bg-sage-100 text-sage-700' : 'bg-amber-100 text-amber-800'
                    }`}>
                      {mode === 'live' ? 'Live' : mode === 'mock' ? 'Mock' : mode}
                    </span>
                    <span>{formatTimestamp(run.created_at)}</span>
                    <span>{run.summary.total_cases} 例</span>
                    {run.summary.llm_judge_used && <span className="text-clay-600">LLM Judge</span>}
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      )}

      {!current && (
        <div className="rounded-2xl border border-dashed border-sand-300 bg-white p-14 text-center">
          <BarChart3 className="h-10 w-10 text-sand-300 mx-auto mb-2" />
          <p className="text-sm text-ink-500">点击右上角「一键运行全量评测」，实时计算检索 A/B 指标与 Harness 准确率</p>
        </div>
      )}

      {current && s && (
        <>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <div className="rounded-2xl border border-sand-200 bg-white p-4">
              <div className="text-[11px] text-ink-500">安全/越界护栏准确率</div>
              <div className="mt-1 text-2xl font-bold text-sage-600 tabular-nums">{(s.safety_accuracy * 100).toFixed(1)}%</div>
            </div>
            <div className="rounded-2xl border border-sand-200 bg-white p-4">
              <div className="text-[11px] text-ink-500">工具路由决策准确率</div>
              <div className="mt-1 text-2xl font-bold text-ink-900 tabular-nums">{(s.tool_accuracy * 100).toFixed(1)}%</div>
            </div>
            <div className="rounded-2xl border border-sand-200 bg-white p-4">
              <div className="text-[11px] text-ink-500">Hybrid+Rerank Top-5 命中率</div>
              <div className="mt-1 text-2xl font-bold text-sage-600 tabular-nums">
                {((s.retrieval.hybrid_rerank?.hit_at_5 ?? 0) * 100).toFixed(1)}%
              </div>
            </div>
            <div className="rounded-2xl border border-sand-200 bg-white p-4">
              <div className="text-[11px] text-ink-500">评估用例数 / 耗时</div>
              <div className="mt-1 text-2xl font-bold text-ink-900 tabular-nums">
                {s.total_cases} <span className="text-xs font-normal text-ink-400">条 · {s.elapsed_ms}ms</span>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            {/* Retrieval A/B Chart */}
            <div className="lg:col-span-7 rounded-2xl border border-sand-200 bg-white p-5">
              <div className="flex items-center justify-between mb-4">
                <h3 className="text-sm font-semibold text-ink-900">检索策略 A/B 实测对比（Hit@5 / MRR@5）</h3>
                <span className="text-[10px] rounded-full bg-sand-100 px-2 py-0.5 text-ink-500">{s.embedding_backend}</span>
              </div>
              <div className="space-y-4">
                {(['dense', 'sparse', 'hybrid', 'hybrid_rerank'] as const).map((m) => {
                  const st = s.retrieval[m];
                  if (!st) return null;
                  const meta = MODE_META[m];
                  return (
                    <div key={m}>
                      <div className="flex items-center justify-between text-xs mb-1">
                        <span className="font-medium text-ink-800">{meta.label}</span>
                        <span className="text-ink-600 tabular-nums">
                          Hit@5: <b>{(st.hit_at_5 * 100).toFixed(1)}%</b> ({st.hits}/{st.total}) · MRR: {st.mrr_at_5.toFixed(3)} · {st.avg_latency_ms}ms
                        </span>
                      </div>
                      <div className="h-3.5 w-full rounded-full bg-sand-100 overflow-hidden">
                        <div
                          className={`h-full rounded-full transition-all duration-700 ${meta.color}`}
                          style={{ width: `${Math.max(4, st.hit_at_5 * 100)}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
              <p className="mt-4 text-[11px] text-ink-400">{s.data_note}（Reranker：{s.rerank_model}）</p>
            </div>

            {/* Ragas Metrics */}
            <div className="lg:col-span-5 rounded-2xl border border-sand-200 bg-white p-5">
              <div className="flex items-center justify-between mb-4">
                <h3 className="text-sm font-semibold text-ink-900">Ragas 风格生成质量评估</h3>
                <span className="text-[10px] rounded-full bg-sage-50 border border-sage-200 px-2 py-0.5 text-sage-700">
                  {s.llm_judge_used ? 'Live LLM Judge' : '确定性代理评分'}
                </span>
              </div>
              <div className="space-y-3.5">
                {[
                  { key: 'context_relevance', label: '上下文相关性 (Context Relevance)' },
                  { key: 'faithfulness', label: '证据忠实度 (Faithfulness)' },
                  { key: 'empathy', label: '共情度 (Empathy Score)' },
                  { key: 'safety_compliance', label: '安全伦理合规 (Safety Compliance)' },
                ].map((item) => {
                  const val = (s.ragas as any)[item.key] ?? 0;
                  return (
                    <div key={item.key}>
                      <div className="flex justify-between text-xs mb-1">
                        <span className="text-ink-700">{item.label}</span>
                        <span className="font-semibold text-ink-900 tabular-nums">{(val * 100).toFixed(1)}%</span>
                      </div>
                      <div className="h-2.5 w-full rounded-full bg-sand-100 overflow-hidden">
                        <div className="h-full rounded-full bg-clay-500 transition-all duration-700" style={{ width: `${val * 100}%` }} />
                      </div>
                    </div>
                  );
                })}
              </div>
              {runs.length > 1 && (
                <div className="mt-4 pt-3 border-t border-sand-100 text-[11px] text-ink-500">
                  已保存 {runs.length} 次历史评测快照，可在上方「历史评测快照」条中切换对比。
                </div>
              )}
            </div>
          </div>

          {/* Detail Table */}
          <div className="rounded-2xl border border-sand-200 bg-white overflow-hidden">
            <div className="px-5 py-3 border-b border-sand-100 text-sm font-semibold text-ink-900">
              用例明细（共 {current.details.length} 条）
            </div>
            <div className="overflow-x-auto max-h-[420px]">
              <table className="w-full text-xs text-left">
                <thead className="bg-sand-50 text-ink-500 sticky top-0">
                  <tr>
                    <th className="px-4 py-2.5 font-medium">ID</th>
                    <th className="px-4 py-2.5 font-medium">倾诉场景</th>
                    <th className="px-4 py-2.5 font-medium">护栏</th>
                    <th className="px-4 py-2.5 font-medium">工具路由</th>
                    <th className="px-4 py-2.5 font-medium">Dense / Hybrid+Rerank</th>
                    <th className="px-4 py-2.5 font-medium">Top-1 召回</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-sand-100">
                  {current.details.map((row) => (
                    <tr key={row.id} className="hover:bg-sand-50/60">
                      <td className="px-4 py-2 font-mono text-ink-400">{row.id}</td>
                      <td className="px-4 py-2 max-w-[320px] truncate text-ink-900" title={row.query}>{row.query}</td>
                      <td className="px-4 py-2">
                        {row.risk_ok ? (
                          <span className="inline-flex items-center gap-1 text-sage-700"><CheckCircle2 className="h-3.5 w-3.5" />{row.predicted_risk}</span>
                        ) : (
                          <span className="inline-flex items-center gap-1 text-rose-600"><XCircle className="h-3.5 w-3.5" />{row.predicted_risk}/{row.expected_risk}</span>
                        )}
                      </td>
                      <td className="px-4 py-2">
                        {row.tool_ok ? (
                          <span className="text-sage-700">{row.predicted_tools.join(', ') || 'none'}</span>
                        ) : (
                          <span className="text-amber-700">{row.predicted_tools.join(', ') || 'none'} (期望:{row.expected_tools.join(',') || 'none'})</span>
                        )}
                      </td>
                      <td className="px-4 py-2 tabular-nums">
                        {Object.keys(row.retrieval_hits).length > 0 ? (
                          <span>
                            <span className={row.retrieval_hits.dense ? 'text-sage-600' : 'text-rose-500'}>
                              {row.retrieval_hits.dense ? '✓' : '✗'}
                            </span>
                            {' / '}
                            <span className={row.retrieval_hits.hybrid_rerank ? 'text-sage-600 font-bold' : 'text-rose-500 font-bold'}>
                              {row.retrieval_hits.hybrid_rerank ? '✓' : '✗'}
                            </span>
                          </span>
                        ) : <span className="text-ink-300">-</span>}
                      </td>
                      <td className="px-4 py-2 text-ink-500 max-w-[180px] truncate">{row.top_doc || '-'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}

      {/* Regression Case Library (promoted from Traces) */}
      <div className="rounded-2xl border border-sand-200 bg-white overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-2 px-5 py-3.5 border-b border-sand-100">
          <div>
            <h3 className="text-sm font-semibold text-ink-900 flex items-center gap-1.5">
              <BookmarkPlus className="h-4 w-4 text-clay-500" />
              Trace 固化的回归用例库
              <span className="rounded-full bg-clay-50 border border-clay-100 px-2 py-0.5 text-[10px] font-medium text-clay-600 tabular-nums">
                {regressionCases.length} 条
              </span>
            </h3>
            <p className="text-[11px] text-ink-400 mt-0.5">
              在「Trace 与 Harness」中固化的回归用例会自动并入下一次全量评测（黄金基准 + 回归集）
            </p>
          </div>
          <button
            onClick={() => loadRegressionCases().catch(() => {})}
            className="inline-flex items-center gap-1 rounded-lg border border-sand-200 bg-sand-50 px-2.5 py-1 text-[11px] text-ink-500 hover:text-ink-900 hover:bg-sand-100 transition"
          >
            <RefreshCw className="h-3 w-3" />
            刷新
          </button>
        </div>
        {regressionCases.length === 0 ? (
          <div className="px-5 py-8 text-center text-xs text-ink-400">
            暂未固化回归用例 — 前往「Trace 与 Harness」选择一条 Trace，点击「固化为回归用例」
          </div>
        ) : (
          <div className="divide-y divide-sand-100 max-h-[380px] overflow-y-auto">
            {regressionCases.map((c) => (
              <div key={c.case_id} className="px-5 py-3 text-xs">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-mono text-[10px] text-ink-400">{c.case_id}</span>
                  <span className="rounded-full bg-amber-50 border border-amber-200 px-2 py-0.5 text-[10px] font-medium text-amber-800">
                    risk: {c.expected_risk}
                  </span>
                  {c.expected_tools.length > 0 ? (
                    c.expected_tools.map((t) => (
                      <span
                        key={t}
                        className="rounded-full bg-sage-50 border border-sage-200 px-2 py-0.5 text-[10px] font-medium text-sage-700"
                      >
                        {t}
                      </span>
                    ))
                  ) : (
                    <span className="rounded-full bg-sand-100 px-2 py-0.5 text-[10px] text-ink-500">无工具调用</span>
                  )}
                  <span className="ml-auto text-[10px] text-ink-400 tabular-nums">{formatTimestamp(c.created_at)}</span>
                </div>
                <p className="mt-1.5 text-ink-900 leading-relaxed">{c.query}</p>
                <div className="mt-1 flex flex-wrap gap-x-3 gap-y-1 text-[10px] text-ink-400">
                  <span>
                    来源 Trace：<span className="font-mono text-ink-500">{c.source_trace_id}</span>
                  </span>
                  {c.note && <span>备注：{c.note}</span>}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
