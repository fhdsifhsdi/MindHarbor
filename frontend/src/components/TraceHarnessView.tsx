import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BookmarkPlus,
  Bug,
  CheckCircle2,
  RefreshCw,
  ShieldCheck,
  Sliders,
} from 'lucide-react';
import { api } from '../api';
import type { RuntimeConfig, TraceRecord } from '../types';

const SPAN_COLORS: Record<string, string> = {
  guardrail: 'bg-amber-400',
  agent: 'bg-sage-500',
  retriever: 'bg-sky-500',
  llm: 'bg-violet-500',
  tool: 'bg-clay-500',
  memory: 'bg-emerald-500',
  hitl: 'bg-rose-500',
};

interface Props {
  onConfigChanged?: () => void;
}

export const TraceHarnessView: React.FC<Props> = ({ onConfigChanged }) => {
  const [config, setConfig] = useState<RuntimeConfig | null>(null);
  const [models, setModels] = useState<string[]>([]);
  const [traces, setTraces] = useState<TraceRecord[]>([]);
  const [metrics, setMetrics] = useState<any>(null);
  const [selected, setSelected] = useState<TraceRecord | null>(null);
  const [promotedMsg, setPromotedMsg] = useState('');
  const [promoteError, setPromoteError] = useState(false);
  const promoteToastTimer = useRef<number | null>(null);

  const loadAll = async () => {
    const [cfgRes, trRes] = await Promise.all([api.getConfig(), api.listTraces(30)]);
    setConfig(cfgRes.runtime);
    setModels(cfgRes.available_models);
    setTraces(trRes.traces);
    setMetrics(trRes.metrics);
    if (trRes.traces.length > 0 && !selected) {
      setSelected(trRes.traces[0]);
    }
  };

  useEffect(() => {
    loadAll().catch(() => {});
    return () => {
      if (promoteToastTimer.current !== null) window.clearTimeout(promoteToastTimer.current);
    };
  }, []);

  const updateCfg = async (patch: Partial<RuntimeConfig>) => {
    const res = await api.patchConfig(patch);
    setConfig(res.runtime);
    onConfigChanged?.();
  };

  const showPromoteToast = (text: string, ok: boolean) => {
    setPromotedMsg(text);
    setPromoteError(!ok);
    if (promoteToastTimer.current !== null) window.clearTimeout(promoteToastTimer.current);
    promoteToastTimer.current = window.setTimeout(() => {
      setPromotedMsg('');
      promoteToastTimer.current = null;
    }, 5000);
  };

  const handlePromote = async (tr: TraceRecord) => {
    try {
      // Expected tools / risk are derived server-side from the stored Trace (Supervisor plan → executed tools → risk),
      // so the one-click promotion stays consistent with the regression dataset even for fault-injected traces.
      const res = await api.promoteRegression(
        tr.trace_id,
        tr.risk_level,
        [],
        `由 Trace ${tr.trace_id} 一键固化为回归用例`,
      );
      const expectedTools = res.case?.expected_tools ?? [];
      const expectedRisk = res.case?.expected_risk ?? tr.risk_level;
      showPromoteToast(
        `已将 ${tr.trace_id} 固化到回归评测集！期望工具：${
          expectedTools.length > 0 ? expectedTools.join('、') : '无（不调用工具）'
        } · 期望风险：${expectedRisk}`,
        true,
      );
    } catch (err: any) {
      showPromoteToast(`固化失败：${err?.message || '未知错误'}`, false);
    }
  };

  const maxSpanEnd = selected
    ? Math.max(100, ...selected.spans.map((s) => s.start_offset_ms + s.duration_ms), selected.total_latency_ms)
    : 100;

  return (
    <div className="max-w-[1520px] mx-auto p-4 space-y-4">
      {/* KPI Strip */}
      <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
        {[
          { label: '累计 Trace', value: metrics?.total_traces ?? 0 },
          { label: '平均延迟', value: `${metrics?.avg_latency_ms ?? 0}ms` },
          { label: '平均 Token', value: metrics?.avg_tokens ?? 0 },
          { label: '护栏触发次数', value: metrics?.guardrail_triggers ?? 0 },
          { label: 'HITL 暂停拦截', value: metrics?.hitl_paused ?? 0 },
        ].map((k) => (
          <div key={k.label} className="rounded-2xl border border-sand-200 bg-white px-4 py-3">
            <div className="text-[11px] text-ink-500">{k.label}</div>
            <div className="mt-1 text-xl font-bold text-ink-900 tabular-nums">{k.value}</div>
          </div>
        ))}
      </div>

      {/* Harness Control Plane */}
      {config && (
        <div className="rounded-2xl border border-sand-200 bg-white p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="text-sm font-semibold text-ink-900 flex items-center gap-1.5">
                <Sliders className="h-4 w-4 text-sage-600" />
                Agent Harness 运行时控制面
              </h2>
              <p className="text-[11px] text-ink-500 mt-0.5">
                实时调整模型、检索链路、执行预算、安全门禁与故障注入开关（无需重启后端，立即生效）
              </p>
            </div>
            {promotedMsg && (
              <span
                className={`inline-flex max-w-xl items-start gap-1 rounded-xl border px-3 py-1 text-xs leading-snug ${
                  promoteError
                    ? 'bg-amber-50 border-amber-200 text-amber-800'
                    : 'bg-sage-50 border-sage-200 text-sage-700'
                }`}
              >
                {promoteError ? (
                  <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                ) : (
                  <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                )}
                {promotedMsg}
              </span>
            )}
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4 text-xs">
            <div className="space-y-1.5">
              <label className="font-medium text-ink-700">推理模式</label>
              <div className="flex gap-1.5">
                {(['live', 'mock'] as const).map((m) => (
                  <button
                    key={m}
                    onClick={() => updateCfg({ mode: m })}
                    className={`flex-1 rounded-lg py-1.5 border font-medium transition ${
                      config.mode === m
                        ? 'bg-sage-500 text-white border-sage-500'
                        : 'bg-sand-50 text-ink-600 border-sand-200 hover:bg-sand-100'
                    }`}
                  >
                    {m === 'live' ? '真实百炼 API' : '离线 Mock'}
                  </button>
                ))}
              </div>
            </div>

            <div className="space-y-1.5">
              <label className="font-medium text-ink-700">主模型切换（阿里云百炼）</label>
              <select
                value={config.llm_model}
                onChange={(e) => updateCfg({ llm_model: e.target.value, router_model: e.target.value })}
                className="w-full rounded-lg border border-sand-200 bg-sand-50 px-2.5 py-1.5"
              >
                {models.map((m) => (
                  <option key={m} value={m}>{m}</option>
                ))}
              </select>
            </div>

            <div className="space-y-1.5">
              <label className="font-medium text-ink-700">默认检索策略</label>
              <select
                value={config.retrieval_mode}
                onChange={(e) => updateCfg({ retrieval_mode: e.target.value as any })}
                className="w-full rounded-lg border border-sand-200 bg-sand-50 px-2.5 py-1.5"
              >
                <option value="hybrid_rerank">Hybrid (RRF) + Rerank（推荐）</option>
                <option value="hybrid">Hybrid (Dense + BM25 RRF)</option>
                <option value="dense">Dense Only（仅向量）</option>
                <option value="sparse">Sparse Only（仅 BM25）</option>
              </select>
            </div>

            <div className="space-y-1.5">
              <label className="font-medium text-ink-700 tabular-nums">
                执行预算：上下文 {config.context_token_budget} · 单轮 Token {config.max_tokens_per_turn} · 步数 {config.max_steps}
              </label>
              <div className="flex items-center gap-2">
                <span className="w-14 shrink-0 text-[10px] text-ink-400">上下文</span>
                <input
                  type="range"
                  min={800}
                  max={4000}
                  step={200}
                  value={config.context_token_budget}
                  onChange={(e) => updateCfg({ context_token_budget: Number(e.target.value) })}
                  className="flex-1 accent-sage-500"
                  title="上下文 Token 预算"
                />
                <span className="w-10 shrink-0 text-right text-[11px] text-ink-700 tabular-nums">{config.context_token_budget}</span>
              </div>
              <div className="flex items-center gap-2">
                <span className="w-14 shrink-0 text-[10px] text-ink-400">单轮 Token</span>
                <input
                  type="range"
                  min={1000}
                  max={6000}
                  step={200}
                  value={config.max_tokens_per_turn}
                  onChange={(e) => updateCfg({ max_tokens_per_turn: Number(e.target.value) })}
                  className="flex-1 accent-clay-500"
                  title="单轮 Token 预算（max_tokens_per_turn）"
                />
                <span className="w-10 shrink-0 text-right text-[11px] text-ink-700 tabular-nums">{config.max_tokens_per_turn}</span>
              </div>
              <div className="flex items-center gap-2">
                <span className="w-14 shrink-0 text-[10px] text-ink-400">步数上限</span>
                <input
                  type="range"
                  min={1}
                  max={6}
                  step={1}
                  value={config.max_steps}
                  onChange={(e) => updateCfg({ max_steps: Number(e.target.value) })}
                  className="flex-1 accent-amber-500"
                  title="最大步数（max_steps）"
                />
                <span className="w-10 shrink-0 text-right text-[11px] text-ink-700 tabular-nums">{config.max_steps}</span>
              </div>
            </div>
          </div>

          <div className="mt-4 pt-4 border-t border-sand-100 flex flex-wrap gap-3 text-xs">
            <label className="inline-flex items-center gap-1.5 rounded-lg border border-sand-200 bg-sand-50 px-3 py-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={config.hitl_enabled}
                onChange={(e) => updateCfg({ hitl_enabled: e.target.checked })}
                className="accent-sage-500"
              />
              <ShieldCheck className="h-3.5 w-3.5 text-sage-600" />
              高危 HITL 人工门禁
            </label>
            <label className="inline-flex items-center gap-1.5 rounded-lg border border-sand-200 bg-sand-50 px-3 py-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={config.strict_medical_guard}
                onChange={(e) => updateCfg({ strict_medical_guard: e.target.checked })}
                className="accent-sage-500"
              />
              严格医疗诊断/停药护栏
            </label>
            <label className="inline-flex items-center gap-1.5 rounded-lg border border-sand-200 bg-sand-50 px-3 py-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={config.reflection_enabled}
                onChange={(e) => updateCfg({ reflection_enabled: e.target.checked })}
                className="accent-sage-500"
              />
              启用 Reflection 记忆沉淀
            </label>

            <span className="h-6 w-px bg-sand-200 self-center mx-1" />

            <label className="inline-flex items-center gap-1.5 rounded-lg border border-amber-200 bg-amber-50 px-3 py-1.5 cursor-pointer text-amber-800">
              <input
                type="checkbox"
                checked={config.inject_rerank_failure}
                onChange={(e) => updateCfg({ inject_rerank_failure: e.target.checked })}
                className="accent-amber-600"
              />
              <Bug className="h-3.5 w-3.5" />
              故障注入：Rerank 503
            </label>
            <label className="inline-flex items-center gap-1.5 rounded-lg border border-amber-200 bg-amber-50 px-3 py-1.5 cursor-pointer text-amber-800">
              <input
                type="checkbox"
                checked={config.inject_tool_timeout}
                onChange={(e) => updateCfg({ inject_tool_timeout: e.target.checked })}
                className="accent-amber-600"
              />
              <Bug className="h-3.5 w-3.5" />
              故障注入：工具超时
            </label>
            <label className="inline-flex items-center gap-1.5 rounded-lg border border-amber-200 bg-amber-50 px-3 py-1.5 cursor-pointer text-amber-800">
              <input
                type="checkbox"
                checked={config.inject_loop_stress}
                onChange={(e) => updateCfg({ inject_loop_stress: e.target.checked })}
                className="accent-amber-600"
              />
              <Bug className="h-3.5 w-3.5" />
              故障注入：重复调用环
            </label>
          </div>
        </div>
      )}

      {/* Langfuse-style Trace List + Waterfall */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-4 rounded-2xl border border-sand-200 bg-white overflow-hidden">
          <div className="flex items-center justify-between px-4 py-3 border-b border-sand-100">
            <span className="text-sm font-semibold text-ink-900 flex items-center gap-1.5">
              <Activity className="h-4 w-4 text-sage-600" />
              Trace 历史记录
            </span>
            <button onClick={loadAll} className="rounded-lg border border-sand-200 p-1 text-ink-500 hover:bg-sand-50">
              <RefreshCw className="h-3.5 w-3.5" />
            </button>
          </div>
          <div className="divide-y divide-sand-100 max-h-[500px] overflow-y-auto">
            {traces.length === 0 && (
              <div className="p-8 text-center text-xs text-ink-400">暂无 Trace，前往对话台发送一条消息</div>
            )}
            {traces.map((tr) => (
              <div
                key={tr.trace_id}
                onClick={() => setSelected(tr)}
                className={`p-3 cursor-pointer transition ${
                  selected?.trace_id === tr.trace_id ? 'bg-sage-50/70' : 'hover:bg-sand-50'
                }`}
              >
                <div className="flex items-center justify-between gap-2 text-[11px]">
                  <span className="font-mono text-ink-500">{tr.trace_id}</span>
                  <span className={`rounded-full px-2 py-0.5 font-medium ${
                    tr.risk_level === 'high' ? 'bg-rose-100 text-rose-700'
                    : tr.risk_level === 'low' ? 'bg-sage-100 text-sage-700'
                    : 'bg-amber-100 text-amber-800'
                  }`}>
                    {tr.risk_level}
                  </span>
                </div>
                <p className="mt-1 text-xs text-ink-900 truncate">{tr.user_message}</p>
                <div className="mt-1 flex items-center gap-2 text-[10px] text-ink-400 tabular-nums">
                  <span>{tr.total_latency_ms}ms</span>
                  <span>{tr.total_tokens} tok</span>
                  <span>{tr.spans.length} spans</span>
                  <span>{tr.mode}</span>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="lg:col-span-8 rounded-2xl border border-sand-200 bg-white p-5">
          {!selected ? (
            <div className="h-64 flex items-center justify-center text-xs text-ink-400">选择一条 Trace 查看瀑布图详情</div>
          ) : (
            <div className="space-y-4">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-xs text-ink-500">{selected.trace_id}</span>
                    <span className="rounded-md bg-sand-100 px-2 py-0.5 text-[10px] text-ink-600">{selected.model}</span>
                  </div>
                  <p className="mt-1 text-sm font-medium text-ink-900">{selected.user_message}</p>
                </div>
                <button
                  onClick={() => handlePromote(selected)}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-sage-200 bg-sage-50 px-3 py-1.5 text-xs font-medium text-sage-700 hover:bg-sage-100 transition"
                >
                  <BookmarkPlus className="h-3.5 w-3.5" />
                  固化为回归用例
                </button>
              </div>

              {/* Guardrail events */}
              {selected.guardrail_events.length > 0 && (
                <div className="rounded-xl border border-amber-200 bg-amber-50/60 p-3 space-y-1">
                  <div className="text-[11px] font-semibold text-amber-800">护栏与降级事件 ({selected.guardrail_events.length})</div>
                  {selected.guardrail_events.map((ev, i) => (
                    <div key={i} className="text-[11px] text-amber-900 flex gap-2">
                      <span className="font-mono text-amber-700">[{ev.rule}]</span>
                      <span>{ev.detail}</span>
                    </div>
                  ))}
                </div>
              )}

              {/* Waterfall */}
              <div className="space-y-2.5">
                {selected.spans.map((sp) => {
                  const leftPct = Math.min(95, (sp.start_offset_ms / maxSpanEnd) * 100);
                  const widthPct = Math.max(2, Math.min(100 - leftPct, (sp.duration_ms / maxSpanEnd) * 100));
                  return (
                    <div key={sp.span_id} className="rounded-xl border border-sand-100 bg-sand-50/50 p-2.5">
                      <div className="flex items-center justify-between text-xs mb-1.5">
                        <div className="flex items-center gap-2">
                          <span className={`h-2.5 w-2.5 rounded-full ${SPAN_COLORS[sp.kind] || 'bg-sage-500'}`} />
                          <span className="font-medium text-ink-900">{sp.name}</span>
                          <span className="text-[10px] text-ink-400">{sp.kind}</span>
                        </div>
                        <span className="text-[11px] text-ink-500 tabular-nums">
                          {sp.duration_ms}ms {sp.tokens > 0 ? `· ${sp.tokens} tok` : ''}
                        </span>
                      </div>
                      <div className="h-2.5 w-full rounded-full bg-sand-200/70 relative overflow-hidden">
                        <div
                          className={`absolute top-0 bottom-0 rounded-full ${SPAN_COLORS[sp.kind] || 'bg-sage-500'}`}
                          style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                        />
                      </div>
                      <div className="mt-1.5 text-[11px] text-ink-500 truncate">{sp.output_summary}</div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
