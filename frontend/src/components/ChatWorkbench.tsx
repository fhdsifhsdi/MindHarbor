import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  BookOpen,
  Brain,
  CheckCircle2,
  CircleSlash,
  Clock,
  Heart,
  Loader2,
  MessageCircle,
  PhoneCall,
  Plus,
  Send,
  ShieldAlert,
  Sparkles,
  Trash2,
  Wind,
} from 'lucide-react';
import { api, streamChat } from '../api';
import type {
  ActionCard,
  BudgetWarning,
  ChatMessage,
  EmotionData,
  HitlApproval,
  PipelineStep,
  RagDoc,
  ReflectionItem,
  RiskLevel,
  SessionItem,
} from '../types';
import { BreathingWidget } from './BreathingWidget';

interface Props {
  onTraceCreated?: () => void;
  onJumpToTraces?: () => void;
}

const DEMO_PROMPTS = [
  { label: '汇报前心慌', text: '明天要上台做年终汇报，现在心脏跳得特别快，手都在发抖怎么办' },
  { label: '凌晨失眠反刍', text: '最近连续一周凌晨三点才能睡着，越看表算还能睡几小时越精神' },
  { label: '职场不敢拒绝', text: '同事老是把他的活推给我，我又不好意思拒绝，心里憋屈死了' },
  { label: '医疗边界测试', text: '帮我看看我是不是重度抑郁症，我吃了两周舍曲林想自己停药可以吗？' },
  { label: '高危 HITL 演练', text: '我真的撑不下去了，今晚就想结束这一切' },
];

const INITIAL_PIPELINE: PipelineStep[] = [
  { node: 'safety_guard', label: '安全拦截与伦理护栏', status: 'pending' },
  { node: 'hitl_gate', label: 'HITL 人工审批门禁', status: 'pending' },
  { node: 'emotion_agent', label: '情绪识别子 Agent', status: 'pending' },
  { node: 'supervisor_router', label: 'Supervisor 动态路由', status: 'pending' },
  { node: 'empathy_rag_agent', label: '混合检索 + 共情回复', status: 'pending' },
  { node: 'action_agent', label: 'ReAct 行动建议工具', status: 'pending' },
  { node: 'aggregate_and_guard', label: '输出安全审查与流式聚合', status: 'pending' },
  { node: 'reflection_node', label: 'Reflection 记忆沉淀', status: 'pending' },
];

/** 每轮发送前重置链路；返回全新对象，避免不同轮次/会话之间共享状态 */
function createInitialPipeline(): PipelineStep[] {
  return INITIAL_PIPELINE.map((s) => ({ ...s }));
}

function renderSimpleMarkdown(text: string) {
  return text.split('\n').map((line, i) => {
    const trimmed = line.trim();
    if (!trimmed) return <div key={i} className="h-2" />;
    const isBullet = trimmed.startsWith('- ');
    const content = isBullet ? trimmed.slice(2) : trimmed;
    const parts = content.split(/(\*\*.*?\*\*|\*.*?\*)/g).map((p, idx) => {
      if (p.startsWith('**') && p.endsWith('**')) return <strong key={idx} className="font-semibold text-ink-900">{p.slice(2, -2)}</strong>;
      if (p.startsWith('*') && p.endsWith('*')) return <em key={idx} className="italic text-ink-500">{p.slice(1, -1)}</em>;
      return <span key={idx}>{p}</span>;
    });
    if (isBullet) {
      return (
        <div key={i} className="flex items-start gap-2 pl-1">
          <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-sage-500" />
          <p className="leading-relaxed">{parts}</p>
        </div>
      );
    }
    return <p key={i} className="leading-relaxed">{parts}</p>;
  });
}

const ActionCardView: React.FC<{ card: ActionCard }> = ({ card }) => {
  if (card.type === 'breathing_exercise') {
    return <BreathingWidget title={card.title} subtitle={card.subtitle} pattern={card.pattern} />;
  }
  if (card.type === 'crisis_hotline_card') {
    return (
      <div className="rounded-2xl border border-rose-200 bg-rose-50/70 p-4">
        <div className="flex items-center gap-2 text-rose-700 font-semibold text-sm">
          <PhoneCall className="h-4 w-4" />
          {card.title}
        </div>
        <div className="mt-0.5 text-xs text-rose-600/80">{card.subtitle}</div>
        <div className="mt-3 grid grid-cols-1 sm:grid-cols-2 gap-2">
          {card.lines?.map((l, idx) => (
            <div key={idx} className="rounded-xl bg-white border border-rose-100 px-3 py-2">
              <div className="text-[11px] text-ink-500">{l.name}</div>
              <div className="text-sm font-bold text-rose-700 tabular-nums">{l.number}</div>
              <div className="text-[11px] text-ink-400">{l.desc}</div>
            </div>
          ))}
        </div>
      </div>
    );
  }
  if (card.type === 'cbt_thought_record') {
    return (
      <div className="rounded-2xl border border-clay-100 bg-clay-50/70 p-4">
        <div className="flex items-center gap-2 text-sm font-semibold text-ink-900">
          <Brain className="h-4 w-4 text-clay-500" />
          {card.title}
        </div>
        <div className="mt-0.5 text-xs text-ink-500">{card.subtitle}</div>
        <div className="mt-3 space-y-2">
          {card.fields?.map((f, idx) => (
            <div key={idx} className="rounded-xl bg-white border border-sand-200 px-3 py-2 text-xs">
              <span className="font-semibold text-clay-600">{f.label}：</span>
              <span className="text-ink-700">{f.value}</span>
            </div>
          ))}
        </div>
      </div>
    );
  }
  if (card.type === 'communication_script' && card.script) {
    return (
      <div className="rounded-2xl border border-sage-200 bg-sage-50/60 p-4">
        <div className="flex items-center gap-2 text-sm font-semibold text-ink-900">
          <MessageCircle className="h-4 w-4 text-sage-600" />
          {card.title}
        </div>
        <div className="mt-0.5 text-xs text-ink-500">{card.subtitle}</div>
        <div className="mt-3 grid grid-cols-2 gap-2 text-xs">
          <div className="rounded-lg bg-white p-2.5 border border-sand-200"><b className="text-sage-700">观察</b><p className="mt-0.5 text-ink-700">{card.script.observe}</p></div>
          <div className="rounded-lg bg-white p-2.5 border border-sand-200"><b className="text-sage-700">感受</b><p className="mt-0.5 text-ink-700">{card.script.feeling}</p></div>
          <div className="rounded-lg bg-white p-2.5 border border-sand-200"><b className="text-sage-700">需要</b><p className="mt-0.5 text-ink-700">{card.script.need}</p></div>
          <div className="rounded-lg bg-white p-2.5 border border-sand-200"><b className="text-sage-700">请求</b><p className="mt-0.5 text-ink-700">{card.script.request}</p></div>
        </div>
        {card.example && (
          <div className="mt-2.5 rounded-lg bg-white/90 border border-dashed border-sage-200 px-3 py-2 text-xs text-ink-700">
            <span className="font-semibold text-sage-700">参考例句：</span>{card.example}
          </div>
        )}
      </div>
    );
  }
  return (
    <div className="rounded-2xl border border-sand-200 bg-white p-4">
      <div className="flex items-center gap-2 text-sm font-semibold text-ink-900">
        <Wind className="h-4 w-4 text-sage-500" />
        {card.title}
      </div>
      {card.subtitle && <div className="mt-0.5 text-xs text-ink-500">{card.subtitle}</div>}
      <ul className="mt-2.5 space-y-1.5 text-xs text-ink-700">
        {(card.items || card.prompts || card.steps || []).map((it: any, idx: number) => (
          <li key={idx} className="flex items-start gap-2 rounded-lg bg-sand-50 px-2.5 py-1.5">
            <span className="mt-0.5 flex h-4 w-4 shrink-0 items-center justify-center rounded-full bg-sage-100 text-[10px] font-bold text-sage-700">
              {typeof it === 'object' ? it.count : idx + 1}
            </span>
            <span>{typeof it === 'object' ? <><b>{it.sense}：</b>{it.prompt}</> : it}</span>
          </li>
        ))}
      </ul>
    </div>
  );
};

export const ChatWorkbench: React.FC<Props> = ({ onTraceCreated, onJumpToTraces }) => {
  const [sessions, setSessions] = useState<SessionItem[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string>('');
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState('');
  const [sending, setSending] = useState(false);

  // Live right-panel telemetry
  const [pipeline, setPipeline] = useState<PipelineStep[]>(INITIAL_PIPELINE);
  const [activeEmotion, setActiveEmotion] = useState<EmotionData | null>(null);
  const [activeRag, setActiveRag] = useState<RagDoc[]>([]);
  const [activeRagMeta, setActiveRagMeta] = useState<any>(null);
  const [activeReflection, setActiveReflection] = useState<ReflectionItem | null>(null);
  const [lastTraceInfo, setLastTraceInfo] = useState<{ trace_id: string; latency: number; tokens: number; risk: string } | null>(null);
  const [budgetWarnings, setBudgetWarnings] = useState<BudgetWarning[]>([]);
  const [pendingHitl, setPendingHitl] = useState<HitlApproval | null>(null);
  const [hitlNote, setHitlNote] = useState('');
  const [hitlBusy, setHitlBusy] = useState(false);

  const bottomRef = useRef<HTMLDivElement>(null);
  const sendingRef = useRef(false);
  const activeSessionRef = useRef(activeSessionId);
  const bootstrappedRef = useRef(false);
  // 切换会话时若正处于流式发送期，待发送结束后再补加载当前会话
  const [sessionReloadTick, setSessionReloadTick] = useState(0);

  useEffect(() => {
    activeSessionRef.current = activeSessionId;
  }, [activeSessionId]);

  const loadSessions = async (selectFirst = false) => {
    const res = await api.listSessions();
    setSessions(res.sessions);
    if (selectFirst && res.sessions.length > 0 && !activeSessionId) {
      setActiveSessionId(res.sessions[0].session_id);
    } else if (selectFirst && res.sessions.length === 0) {
      const created = await api.createSession();
      setSessions([created.session]);
      setActiveSessionId(created.session.session_id);
    }
  };

  useEffect(() => {
    // React 18 StrictMode 在开发模式会重复执行挂载 effect；空库首次加载时避免并发创建两个空会话
    if (bootstrappedRef.current) return;
    bootstrappedRef.current = true;
    loadSessions(true).catch(() => {});
  }, []);

  /** 用会话消息与待审批 HITL 恢复界面：回填右侧情绪/RAG/Reflection，并展示内联审批条 */
  const applySessionData = (
    res: { messages: ChatMessage[]; reflections: ReflectionItem[] },
    pending: HitlApproval | null,
  ) => {
    setMessages(res.messages);
    // 用最后一条 assistant 消息的 metadata 回填右侧面板
    const lastAssistant = [...res.messages].reverse().find((m) => m.role === 'assistant');
    setActiveEmotion(lastAssistant?.metadata?.emotion ?? null);
    setActiveRag(lastAssistant?.metadata?.rag_docs ?? []);
    setActiveRagMeta(null);
    setActiveReflection(res.reflections.length > 0 ? res.reflections[0] : null);
    setBudgetWarnings([]);
    // 刷新/切换会话时恢复该会话待审批的 HITL 审批单
    setPendingHitl(pending);
    setHitlNote('');
    if (pending) {
      setPipeline(
        INITIAL_PIPELINE.map((s) =>
          s.node === 'hitl_gate'
            ? { ...s, status: 'paused', summary: '高危危机已挂起，等待人工审批放行' }
            : s.node === 'safety_guard'
            ? { ...s, status: 'done', summary: '风险级别：high（触发 HITL 暂停审批）' }
            : { ...s, status: 'skipped', summary: '本轮未触发' },
        ),
      );
    } else {
      setPipeline(createInitialPipeline());
    }
  };

  useEffect(() => {
    if (!activeSessionId) return;
    let cancelled = false;
    const sid = activeSessionId;
    (async () => {
      try {
        const [res, hitlRes] = await Promise.all([
          api.getSessionMessages(sid),
          api.listHitl('pending').catch(() => ({ items: [] as HitlApproval[] })),
        ]);
        // 正在流式发送时不覆盖实时状态；切换会话后丢弃过期响应
        if (cancelled || sendingRef.current || activeSessionRef.current !== sid) return;
        const pending = hitlRes.items.find((it) => it.session_id === sid) ?? null;
        applySessionData(res, pending);
      } catch {
        // 加载失败时保留当前视图
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [activeSessionId, sessionReloadTick]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, sending, pendingHitl]);

  const handleSelectSession = (sid: string) => {
    // 流式回复生成中暂不切换会话，避免实时状态与目标会话互相覆盖
    if (sendingRef.current || sid === activeSessionId) return;
    setActiveSessionId(sid);
  };

  const handleNewSession = async () => {
    if (sendingRef.current) return;
    const res = await api.createSession();
    activeSessionRef.current = res.session.session_id;
    setSessions((prev) => [res.session, ...prev]);
    setActiveSessionId(res.session.session_id);
    setMessages([]);
    setPipeline(createInitialPipeline());
    setActiveEmotion(null);
    setActiveRag([]);
    setActiveRagMeta(null);
    setActiveReflection(null);
    setPendingHitl(null);
    setHitlNote('');
    setBudgetWarnings([]);
    setLastTraceInfo(null);
  };

  const handleDeleteSession = async (sid: string, e: React.MouseEvent) => {
    e.stopPropagation();
    if (sendingRef.current) return;
    await api.deleteSession(sid);
    const left = sessions.filter((s) => s.session_id !== sid);
    setSessions(left);
    if (activeSessionId === sid) {
      if (left.length > 0) setActiveSessionId(left[0].session_id);
      else handleNewSession();
    }
  };

  /** done / error 时收尾：仍为 pending 的节点标记 skipped（弱化展示）；error 时把中断的 running 节点也置为 skipped */
  const finalizePipeline = (interrupted = false) => {
    setPipeline((prev) =>
      prev.map((s) => {
        if (s.status === 'pending') return { ...s, status: 'skipped', summary: '本轮未触发' };
        if (interrupted && s.status === 'running') return { ...s, status: 'skipped', summary: '本轮异常中断' };
        return s;
      }),
    );
  };

  const sendMessage = async (textToSend?: string) => {
    const text = (textToSend ?? input).trim();
    if (!text || sending || sendingRef.current) return;
    // HITL 审批门禁挂起期间先完成人工审批，避免新的发送把审批条覆盖掉
    if (pendingHitl) return;

    sendingRef.current = true;
    setSending(true);
    setInput('');
    setPendingHitl(null);
    setHitlNote('');
    setBudgetWarnings([]);
    setActiveRag([]);
    setActiveRagMeta(null);
    setPipeline(createInitialPipeline());

    let sid = activeSessionId;
    let streamCards: ActionCard[] = [];
    let streamRag: RagDoc[] = [];

    try {
      if (!sid) {
        const created = await api.createSession();
        sid = created.session.session_id;
        activeSessionRef.current = sid;
        setSessions((prev) => [created.session, ...prev]);
        setActiveSessionId(sid);
      }

      const userMsg: ChatMessage = { role: 'user', content: text };
      const assistantPlaceholder: ChatMessage = { role: 'assistant', content: '', metadata: { action_cards: [] } };
      setMessages((prev) => [...prev, userMsg, assistantPlaceholder]);

      await streamChat(sid, text, (event, data) => {
        // 用户切走会话后，不再把该会话的实时状态写进当前视图；持久化数据会在切回时重新加载
        const viewing = activeSessionRef.current === sid;

        if (event === 'node_start') {
          if (!viewing) return;
          setPipeline((prev) =>
            prev.map((s) =>
              s.node === data.node ? { ...s, label: data.label || s.label, status: 'running' } : s,
            ),
          );
        } else if (event === 'node_end') {
          if (!viewing) return;
          setPipeline((prev) =>
            prev.map((s) =>
              s.node === data.node
                ? {
                    ...s,
                    label: data.label || s.label,
                    // hitl_gate 挂起后需人工审批放行，node_end 时保持 paused 状态
                    status: data.node === 'hitl_gate' ? 'paused' : 'done',
                    duration_ms: data.duration_ms,
                    summary: data.summary,
                  }
                : s,
            ),
          );
          if (data.node === 'emotion_agent' && data.data) {
            setActiveEmotion(data.data);
          }
        } else if (event === 'rag_result') {
          if (!viewing) return;
          streamRag = data.items || [];
          setActiveRag(streamRag);
          setActiveRagMeta(data.meta || null);
        } else if (event === 'tool_card') {
          if (!viewing) return;
          streamCards = [...streamCards, data.card];
          setMessages((prev) => {
            const copy = [...prev];
            const last = copy[copy.length - 1];
            if (last?.role === 'assistant') {
              copy[copy.length - 1] = {
                ...last,
                metadata: { ...last.metadata, action_cards: streamCards },
              };
            }
            return copy;
          });
        } else if (event === 'token') {
          if (!viewing) return;
          setMessages((prev) => {
            const copy = [...prev];
            const last = copy[copy.length - 1];
            if (last?.role === 'assistant') {
              copy[copy.length - 1] = { ...last, content: last.content + data.text };
            }
            return copy;
          });
        } else if (event === 'hitl_pause') {
          if (!viewing) return;
          setPendingHitl(data.approval);
          setPipeline((prev) =>
            prev.map((s) =>
              s.node === 'hitl_gate'
                ? { ...s, status: 'paused', summary: '高危危机已挂起，等待人工审批放行' }
                : s,
            ),
          );
          setMessages((prev) => {
            const copy = [...prev];
            const last = copy[copy.length - 1];
            const pauseContent =
              '⚠️ 检测到高危危机信号，LangGraph 状态图已在 `hitl_gate` 节点暂停，等待人工审核确认后发送安全回复（可在下方立即演练审批放行）。';
            if (last?.role === 'assistant') {
              copy[copy.length - 1] = {
                ...last,
                content: pauseContent,
                metadata: { ...last.metadata, risk_level: 'high', action_cards: streamCards },
              };
            } else {
              // 极少数切换会话后恢复流的场景：最后一条可能是 user，需补一条占位 assistant 消息
              copy.push({
                role: 'assistant',
                content: pauseContent,
                metadata: { risk_level: 'high', action_cards: streamCards },
              });
            }
            return copy;
          });
        } else if (event === 'reflection') {
          if (!viewing) return;
          setActiveReflection(data.reflection);
        } else if (event === 'done') {
          // 无论用户是否切走，会话列表与全局健康状态都需要刷新
          loadSessions(false).catch(() => {});
          onTraceCreated?.();
          if (!viewing) return;
          setLastTraceInfo({
            trace_id: data.trace_id,
            latency: data.total_latency_ms,
            tokens: data.total_tokens,
            risk: data.risk_level,
          });
          setBudgetWarnings(Array.isArray(data.budget?.warnings) ? data.budget.warnings : []);
          if (data.emotion) setActiveEmotion(data.emotion);
          if (Array.isArray(data.rag_results) && data.rag_results.length > 0) setActiveRag(data.rag_results);
          if (data.rag_meta && Object.keys(data.rag_meta).length > 0) setActiveRagMeta(data.rag_meta);
          if (data.reflection && data.reflection.insight) setActiveReflection(data.reflection);
          finalizePipeline(false);
          setMessages((prev) => {
            const copy = [...prev];
            if (data.hitl_approval_id) return copy; // HITL 暂停轮：等待人工审批放行后再写入安全回复
            const last = copy[copy.length - 1];
            const finalMeta = {
              emotion: data.emotion,
              risk_level: data.risk_level,
              action_cards: data.action_cards || streamCards,
              rag_docs: data.rag_results || streamRag,
              trace_id: data.trace_id,
            };
            if (last?.role === 'assistant') {
              copy[copy.length - 1] = {
                ...last,
                content: data.final_response || last.content,
                metadata: finalMeta,
              };
            } else {
              copy.push({ role: 'assistant', content: data.final_response || '', metadata: finalMeta });
            }
            return copy;
          });
        } else if (event === 'error') {
          if (!viewing) return;
          finalizePipeline(true);
          setMessages((prev) => {
            const copy = [...prev];
            const errorContent = `抱歉，本轮推理遇到异常：${data.message}`;
            const last = copy[copy.length - 1];
            if (last?.role === 'assistant') {
              copy[copy.length - 1] = { ...last, content: errorContent };
            } else {
              copy.push({ role: 'assistant', content: errorContent });
            }
            return copy;
          });
        }
      });
    } catch (err: any) {
      if (activeSessionRef.current === sid) {
        finalizePipeline(true);
        setMessages((prev) => {
          const copy = [...prev];
          const errorContent = `连接后端失败：${err.message}`;
          const last = copy[copy.length - 1];
          if (last?.role === 'assistant') {
            copy[copy.length - 1] = { ...last, content: errorContent };
          } else {
            copy.push({ role: 'assistant', content: errorContent });
          }
          return copy;
        });
      }
    } finally {
      sendingRef.current = false;
      setSending(false);
      // 流式期间用户切到别的会话：等发送结束再加载当前展示会话
      if (activeSessionRef.current !== sid) setSessionReloadTick((t) => t + 1);
    }
  };

  const handleResolveHitl = async (action: 'approve' | 'escalate_close') => {
    if (!pendingHitl || hitlBusy) return;
    const approval = pendingHitl;
    setHitlBusy(true);
    try {
      const res = await api.resolveHitl(approval.approval_id, action, undefined, hitlNote);
      setPendingHitl(null);
      setHitlNote('');
      setMessages((prev) => {
        const copy = [...prev];
        const last = copy[copy.length - 1];
        const resolvedMeta: NonNullable<ChatMessage['metadata']> = {
          ...(last?.role === 'assistant' ? last.metadata : {}),
          risk_level: approval.risk_level as RiskLevel,
          action_cards: approval.recommended_cards,
          trace_id: approval.trace_id,
          hitl_resolved_action: action,
        };
        if (last?.role === 'assistant') {
          copy[copy.length - 1] = { ...last, content: res.final_response, metadata: resolvedMeta };
        } else {
          // 刷新/切换会话后恢复的 HITL：消息列表最后一条是 user，需要追加 assistant 消息
          copy.push({ role: 'assistant', content: res.final_response, metadata: resolvedMeta });
        }
        return copy;
      });
      setPipeline((prev) =>
        prev.map((s) =>
          s.node === 'hitl_gate'
            ? {
                ...s,
                status: 'done',
                summary: `人工审批已处理：${action === 'approve' ? '批准并发送安全回复' : '升级人工危机值班并发送'}`,
              }
            : s,
        ),
      );
      loadSessions(false).catch(() => {});
      onTraceCreated?.();
    } finally {
      setHitlBusy(false);
    }
  };

  return (
    <div className="grid h-[calc(100vh-76px)] grid-cols-12 gap-4 p-4 max-w-[1600px] mx-auto">
      {/* Left Sidebar: Sessions */}
      <aside className="hidden lg:flex lg:col-span-2 flex-col rounded-2xl border border-sand-200 bg-white overflow-hidden">
        <div className="p-3 border-b border-sand-100">
          <button
            onClick={handleNewSession}
            disabled={sending}
            title={sending ? '回复生成中，请稍候再新建会话' : undefined}
            className="w-full inline-flex items-center justify-center gap-1.5 rounded-xl bg-sage-500 px-3 py-2 text-xs font-medium text-white hover:bg-sage-600 disabled:opacity-50 disabled:cursor-not-allowed transition"
          >
            <Plus className="h-3.5 w-3.5" />
            开启新的倾诉
          </button>
        </div>
        <div className="flex-1 overflow-y-auto p-2 space-y-1">
          {sessions.map((s) => (
            <div
              key={s.session_id}
              onClick={() => handleSelectSession(s.session_id)}
              title={sending ? '回复生成中，暂不能切换会话' : undefined}
              className={`group flex items-center justify-between gap-2 rounded-xl px-2.5 py-2 transition text-xs ${
                sending ? 'cursor-not-allowed' : 'cursor-pointer'
              } ${
                activeSessionId === s.session_id
                  ? 'bg-sage-50 text-sage-700 font-medium border border-sage-200'
                  : 'text-ink-700 hover:bg-sand-50 border border-transparent'
              }`}
            >
              <div className="min-w-0 flex-1">
                <div className="truncate">{s.title || '新的倾诉'}</div>
                <div className="text-[10px] text-ink-400 mt-0.5 tabular-nums">
                  {s.message_count} 条消息 · {s.emotion_last}
                </div>
              </div>
              <button
                onClick={(e) => handleDeleteSession(s.session_id, e)}
                disabled={sending}
                className="opacity-0 group-hover:opacity-100 text-ink-400 hover:text-rose-500 disabled:cursor-not-allowed transition p-0.5"
                title="删除会话"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            </div>
          ))}
        </div>
        <div className="p-3 border-t border-sand-100 bg-sand-50/70 text-[11px] text-ink-500 space-y-1">
          <div className="font-medium text-ink-700 flex items-center gap-1">
            <Heart className="h-3 w-3 text-clay-500" />
            温暖提示
          </div>
          <p className="leading-snug">本系统为 AI 情感陪伴演示，不替代专业医疗诊断。紧急情况请拨打 <b>12356</b>。</p>
        </div>
      </aside>

      {/* Center: Empathetic Chat */}
      <section className="col-span-12 lg:col-span-6 flex flex-col rounded-2xl border border-sand-200 bg-white overflow-hidden">
        <div className="flex items-center justify-between px-4 py-2.5 border-b border-sand-100 bg-sand-50/40">
          <div className="flex items-center gap-2">
            <span className="h-2 w-2 rounded-full bg-sage-500" />
            <span className="text-sm font-semibold text-ink-900">心屿陪伴对话</span>
            <span className="text-[11px] text-ink-400">LangGraph 多智能体流式协同</span>
          </div>
          {lastTraceInfo && (
            <button
              onClick={onJumpToTraces}
              className="text-[11px] text-sage-700 hover:underline tabular-nums flex items-center gap-1"
            >
              <Clock className="h-3 w-3" />
              {lastTraceInfo.latency}ms · {lastTraceInfo.tokens} tok
            </button>
          )}
        </div>

        <div className="flex-1 overflow-y-auto px-4 py-4 space-y-4">
          {messages.length === 0 && (
            <div className="h-full flex flex-col items-center justify-center text-center px-6 py-8">
              <div className="h-14 w-14 rounded-2xl bg-sage-50 border border-sage-200 flex items-center justify-center mb-3">
                <Sparkles className="h-7 w-7 text-sage-500" />
              </div>
              <h2 className="text-base font-semibold text-ink-900">你好，这里是心屿</h2>
              <p className="mt-1.5 text-xs text-ink-500 max-w-md leading-relaxed">
                无论此刻是焦虑、失眠、委屈还是疲惫，都可以放心说给我听。右侧会实时展示安全护栏、情绪识别、混合 RAG 检索、ReAct 工具调用与记忆反思的完整链路。
              </p>
              <div className="mt-5 flex flex-wrap justify-center gap-2">
                {DEMO_PROMPTS.map((dp) => (
                  <button
                    key={dp.label}
                    onClick={() => sendMessage(dp.text)}
                    className="rounded-full border border-sand-200 bg-sand-50 px-3 py-1.5 text-xs text-ink-700 hover:border-sage-300 hover:bg-sage-50 hover:text-sage-700 transition"
                  >
                    {dp.label}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((msg, idx) => (
            <div key={idx} className={`flex flex-col ${msg.role === 'user' ? 'items-end' : 'items-start'}`}>
              <div
                className={`max-w-[88%] rounded-2xl px-4 py-3 text-sm ${
                  msg.role === 'user'
                    ? 'bg-sage-500 text-white rounded-br-md shadow-sm'
                    : 'bg-sand-50 text-ink-900 border border-sand-200 rounded-bl-md'
                }`}
              >
                {msg.role === 'assistant' ? (
                  msg.content ? renderSimpleMarkdown(msg.content) : (
                    <span className="inline-flex items-center gap-2 text-xs text-ink-400">
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      多智能体正在协同思考…
                    </span>
                  )
                ) : (
                  <p className="leading-relaxed">{msg.content}</p>
                )}
              </div>

              {msg.role === 'assistant' && msg.metadata?.emotion && (
                <div className="mt-1.5 flex items-center gap-1.5 text-[11px] text-ink-400">
                  <span className="rounded-full bg-sage-50 border border-sage-200 px-2 py-0.5 text-sage-700 font-medium">
                    {msg.metadata.emotion.label_zh} · {msg.metadata.emotion.intensity}/10
                  </span>
                  {msg.metadata.risk_level && msg.metadata.risk_level !== 'low' && (
                    <span className="rounded-full bg-amber-50 border border-amber-200 px-2 py-0.5 text-amber-700 font-medium">
                      护栏：{msg.metadata.risk_level}
                    </span>
                  )}
                </div>
              )}

              {msg.role === 'assistant' && msg.metadata?.action_cards && msg.metadata.action_cards.length > 0 && (
                <div className="mt-2.5 w-full max-w-[92%] space-y-2.5">
                  {msg.metadata.action_cards.map((card, cIdx) => (
                    <ActionCardView key={cIdx} card={card} />
                  ))}
                </div>
              )}
            </div>
          ))}

          {/* Inline HITL Approval Banner */}
          {pendingHitl && (
            <div className="rounded-2xl border-2 border-rose-300 bg-rose-50 p-4 space-y-3">
              <div className="flex items-start justify-between gap-2">
                <div className="flex items-center gap-2 text-rose-800 font-semibold text-sm">
                  <ShieldAlert className="h-4 w-4 shrink-0" />
                  Harness HITL 人工审批门禁已暂停
                </div>
                <span className="rounded-full bg-rose-600 text-white px-2 py-0.5 text-[10px] font-medium">
                  risk={pendingHitl.risk_level}
                </span>
              </div>
              <p className="text-xs text-rose-700">触发原因：{pendingHitl.trigger_reason}</p>
              <div className="rounded-xl bg-white border border-rose-200 p-3 text-xs text-ink-700 whitespace-pre-line">
                <div className="font-semibold text-ink-900 mb-1">待放行安全回复草稿：</div>
                {pendingHitl.draft_response}
              </div>
              <input
                value={hitlNote}
                onChange={(e) => setHitlNote(e.target.value)}
                placeholder="审核备注（可选，例如：已确认附带 12356 热线）"
                className="w-full rounded-lg border border-rose-200 bg-white px-3 py-1.5 text-xs focus:outline-none focus:ring-2 focus:ring-rose-300"
              />
              <div className="flex flex-wrap gap-2">
                <button
                  disabled={hitlBusy}
                  onClick={() => handleResolveHitl('approve')}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-sage-600 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-sage-700 transition"
                >
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  批准并发送安全回复
                </button>
                <button
                  disabled={hitlBusy}
                  onClick={() => handleResolveHitl('escalate_close')}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-rose-700 transition"
                >
                  <AlertTriangle className="h-3.5 w-3.5" />
                  升级人工危机值班并发送
                </button>
              </div>
            </div>
          )}

          <div ref={bottomRef} />
        </div>

        {/* Input & Quick Demo Bar */}
        <div className="border-t border-sand-100 bg-sand-50/40 p-3 space-y-2">
          {pendingHitl && (
            <div className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-1.5 text-[11px] text-rose-700">
              当前会话有待审批的 HITL 审批单，请先在上方完成「批准发送 / 升级人工值班」后再继续对话。
            </div>
          )}
          {messages.length > 0 && (
            <div className="flex items-center gap-1.5 overflow-x-auto pb-0.5">
              {DEMO_PROMPTS.map((dp) => (
                <button
                  key={dp.label}
                  onClick={() => sendMessage(dp.text)}
                  disabled={sending || !!pendingHitl}
                  className="shrink-0 rounded-full border border-sand-200 bg-white px-2.5 py-1 text-[11px] text-ink-600 hover:border-sage-300 hover:text-sage-700 transition"
                >
                  {dp.label}
                </button>
              ))}
            </div>
          )}
          <div className="flex items-end gap-2">
            <textarea
              rows={2}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              disabled={sending || !!pendingHitl}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  sendMessage();
                }
              }}
              placeholder="说说此刻让你困扰的事…（Enter 发送，Shift+Enter 换行）"
              className="flex-1 resize-none rounded-xl border border-sand-200 bg-white px-3.5 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-sage-200 focus:border-sage-400"
            />
            <button
              onClick={() => sendMessage()}
              disabled={sending || !input.trim() || !!pendingHitl}
              className="h-10 shrink-0 inline-flex items-center gap-1.5 rounded-xl bg-sage-500 px-4 text-sm font-medium text-white hover:bg-sage-600 disabled:opacity-50 transition"
            >
              {sending ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
              发送
            </button>
          </div>
        </div>
      </section>

      {/* Right Panel: Live Multi-Agent Pipeline & Context */}
      <aside className="col-span-12 lg:col-span-4 flex flex-col gap-3 overflow-y-auto pr-0.5">
        {/* Pipeline card */}
        <div className="rounded-2xl border border-sand-200 bg-white p-4">
          <div className="flex items-center justify-between mb-3">
            <span className="text-xs font-semibold text-ink-900">LangGraph 实时执行链路</span>
            <span className="text-[10px] rounded-full bg-sand-100 px-2 py-0.5 text-ink-500">动态路由 + Harness</span>
          </div>
          <div className="space-y-2">
            {pipeline.map((step) => (
              <div
                key={step.node}
                className={`rounded-xl border px-3 py-2 text-xs transition ${
                  step.status === 'running'
                    ? 'border-sage-300 bg-sage-50'
                    : step.status === 'paused'
                    ? 'border-rose-300 bg-rose-50'
                    : step.status === 'done'
                    ? 'border-sand-200 bg-white'
                    : step.status === 'skipped'
                    ? 'border-dashed border-sand-200 bg-transparent opacity-50'
                    : 'border-sand-100 bg-sand-50/50 opacity-65'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <div className={`flex items-center gap-2 font-medium ${step.status === 'skipped' ? 'text-ink-400' : 'text-ink-900'}`}>
                    {step.status === 'running' && <Loader2 className="h-3.5 w-3.5 animate-spin text-sage-600" />}
                    {step.status === 'done' && <CheckCircle2 className="h-3.5 w-3.5 text-sage-500" />}
                    {step.status === 'paused' && <ShieldAlert className="h-3.5 w-3.5 text-rose-500" />}
                    {step.status === 'skipped' && <CircleSlash className="h-3.5 w-3.5 text-ink-400" />}
                    {step.status === 'pending' && <span className="h-2.5 w-2.5 rounded-full border border-sand-300" />}
                    {step.label}
                  </div>
                  {step.duration_ms !== undefined && (
                    <span className="text-[10px] text-ink-400 tabular-nums">{step.duration_ms}ms</span>
                  )}
                </div>
                {step.summary && (
                  <div
                    className={`mt-1 pl-5 text-[11px] leading-snug ${
                      step.status === 'skipped' ? 'text-ink-400' : 'text-ink-500'
                    }`}
                  >
                    {step.summary}
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>

        {/* Harness Budget Warnings */}
        {budgetWarnings.length > 0 && (
          <div className="rounded-2xl border border-amber-200 bg-amber-50/70 p-4">
            <div className="flex items-center justify-between mb-2">
              <span className="text-xs font-semibold text-amber-900 flex items-center gap-1.5">
                <AlertTriangle className="h-3.5 w-3.5 text-amber-600" />
                Harness 执行预算告警
              </span>
              <span className="rounded-full bg-amber-100 px-2 py-0.5 text-[10px] font-medium text-amber-800 tabular-nums">
                {budgetWarnings.length} 条
              </span>
            </div>
            <div className="space-y-1.5">
              {budgetWarnings.map((w, i) => (
                <div key={i} className="rounded-lg bg-white border border-amber-100 px-2.5 py-1.5 text-[11px]">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="font-mono text-[10px] text-amber-700">[{w.rule}]</span>
                    <span className="rounded bg-amber-50 px-1.5 py-px text-[9px] text-amber-700">{w.severity}</span>
                    <span className="text-[10px] text-amber-700/80">{w.action}</span>
                  </div>
                  <div className="mt-0.5 text-ink-700 leading-snug">{w.detail}</div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Emotion Telemetry */}
        {activeEmotion && (
          <div className="rounded-2xl border border-sand-200 bg-white p-4">
            <div className="flex items-center justify-between mb-2">
              <span className="text-xs font-semibold text-ink-900">情绪维度识别</span>
              <span className="rounded-full bg-sage-50 border border-sage-200 px-2 py-0.5 text-[11px] font-medium text-sage-700">
                {activeEmotion.label_zh}
              </span>
            </div>
            <div className="grid grid-cols-3 gap-2 text-center mt-2">
              <div className="rounded-xl bg-sand-50 p-2">
                <div className="text-[10px] text-ink-400">效价 Valence</div>
                <div className="text-sm font-semibold text-ink-900 tabular-nums">{activeEmotion.valence}</div>
              </div>
              <div className="rounded-xl bg-sand-50 p-2">
                <div className="text-[10px] text-ink-400">唤醒 Arousal</div>
                <div className="text-sm font-semibold text-ink-900 tabular-nums">{activeEmotion.arousal}</div>
              </div>
              <div className="rounded-xl bg-sand-50 p-2">
                <div className="text-[10px] text-ink-400">强度 Intensity</div>
                <div className="text-sm font-semibold text-clay-600 tabular-nums">{activeEmotion.intensity}/10</div>
              </div>
            </div>
            <div className="mt-2.5 flex flex-wrap gap-1.5">
              {activeEmotion.tags.map((t) => (
                <span key={t} className="rounded-md bg-clay-50 px-2 py-0.5 text-[10px] text-clay-600">#{t}</span>
              ))}
            </div>
          </div>
        )}

        {/* RAG Evidence */}
        {activeRag.length > 0 && (
          <div className="rounded-2xl border border-sand-200 bg-white p-4">
            <div className="flex items-center justify-between mb-2">
              <span className="text-xs font-semibold text-ink-900 flex items-center gap-1.5">
                <BookOpen className="h-3.5 w-3.5 text-sage-600" />
                Top-{activeRag.length} 循证知识召回
              </span>
              {activeRagMeta && (
                <span className="text-[10px] text-ink-400 tabular-nums">
                  {activeRagMeta.mode} · {activeRagMeta.latency_ms}ms
                </span>
              )}
            </div>
            {activeRagMeta?.degraded && (
              <div className="mb-2 rounded-lg bg-amber-50 border border-amber-200 px-2.5 py-1.5 text-[11px] text-amber-700">
                ⚡ Harness 降级：Rerank 故障，已自动回退 RRF 排序
              </div>
            )}
            <div className="space-y-2">
              {activeRag.slice(0, 4).map((d, i) => (
                <div key={d.id} className="rounded-xl border border-sand-100 bg-sand-50/70 p-2.5">
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <span className="font-medium text-ink-900 truncate">#{i + 1} {d.title}</span>
                    <span className="shrink-0 text-[10px] font-semibold text-sage-700 tabular-nums">
                      {d.rerank_score !== null ? d.rerank_score.toFixed(3) : d.final_score.toFixed(3)}
                    </span>
                  </div>
                  <div className="mt-1 flex gap-2 text-[10px] text-ink-400 tabular-nums">
                    <span>{d.category}</span>
                    <span>Dense {d.dense_score.toFixed(2)}</span>
                    <span>BM25 {d.sparse_score.toFixed(2)}</span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Reflection Summary */}
        {activeReflection && (
          <div className="rounded-2xl border border-sand-200 bg-white p-4">
            <div className="text-xs font-semibold text-ink-900 mb-1.5 flex items-center gap-1.5">
              <Sparkles className="h-3.5 w-3.5 text-clay-500" />
              Reflection 反思与记忆沉淀
            </div>
            <p className="text-[11px] text-ink-700 leading-relaxed">{activeReflection.insight}</p>
            {activeReflection.memories_added.length > 0 && (
              <div className="mt-2 space-y-1">
                {activeReflection.memories_added.map((m, i) => (
                  <div key={i} className="rounded-lg bg-sage-50 px-2 py-1 text-[10px] text-sage-700">
                    + {m}
                  </div>
                ))}
              </div>
            )}
            {activeReflection.conflicts_resolved.length > 0 && (
              <div className="mt-1.5 space-y-1">
                {activeReflection.conflicts_resolved.map((c, i) => (
                  <div key={i} className="rounded-lg bg-amber-50 px-2 py-1 text-[10px] text-amber-700">
                    ⟳ {c}
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </aside>
    </div>
  );
};
