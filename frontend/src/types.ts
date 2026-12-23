export type RiskLevel = 'low' | 'medium' | 'high' | 'medical_boundary';

export interface HealthInfo {
  status: string;
  mode: 'live' | 'mock';
  live_credentials_ready: boolean;
  llm_model: string;
  embedding_model: string;
  embedding_backend_active: string;
  rerank_model: string;
  memory_backend: string;
  vector_backend: string;
  observability_backend: string;
  kb_count: number;
}

export interface RuntimeConfig {
  mode: 'live' | 'mock';
  llm_model: string;
  router_model: string;
  retrieval_mode: 'hybrid_rerank' | 'hybrid' | 'dense' | 'sparse';
  top_k: number;
  max_steps: number;
  max_tokens_per_turn: number;
  node_timeout_seconds: number;
  max_retries: number;
  context_token_budget: number;
  hitl_enabled: boolean;
  reflection_enabled: boolean;
  strict_medical_guard: boolean;
  inject_tool_timeout: boolean;
  inject_rerank_failure: boolean;
  inject_loop_stress: boolean;
}

export interface EmotionData {
  label: string;
  label_zh: string;
  valence: number;
  arousal: number;
  intensity: number;
  tags: string[];
}

export interface RagDoc {
  rank?: number;
  id: string;
  title: string;
  category: string;
  tags: string[];
  content: string;
  dense_score: number;
  sparse_score: number;
  rrf_score: number;
  rerank_score: number | null;
  final_score: number;
}

export interface ActionCard {
  type: string;
  title: string;
  subtitle?: string;
  pattern?: { inhale: number; hold: number; exhale: number; cycles: number };
  steps?: string[];
  fields?: Array<{ label: string; value: string }>;
  items?: any[];
  script?: { observe: string; feeling: string; need: string; request: string };
  example?: string;
  prompts?: string[];
  lines?: Array<{ name: string; number: string; desc: string }>;
}

export interface SessionItem {
  session_id: string;
  user_id: string;
  title: string;
  emotion_last: string;
  risk_last: string;
  summary: string;
  message_count: number;
  updated_at: number;
}

export interface ChatMessage {
  id?: number;
  role: 'user' | 'assistant';
  content: string;
  created_at?: number;
  metadata?: {
    emotion?: EmotionData;
    risk_level?: RiskLevel;
    action_cards?: ActionCard[];
    rag_docs?: RagDoc[];
    trace_id?: string;
    hitl_resolved_action?: string;
  };
}

export interface PipelineStep {
  node: string;
  label: string;
  status: 'pending' | 'running' | 'done' | 'paused' | 'skipped';
  duration_ms?: number;
  summary?: string;
}

export interface BudgetWarning {
  rule: string;
  action: string;
  detail: string;
  severity: string;
}

/** done 事件中 ExecutionBudget.snapshot() 的结构 */
export interface ExecutionBudgetSnapshot {
  steps_used: number;
  max_steps: number;
  tokens_used: number;
  max_tokens: number;
  warnings: BudgetWarning[];
}

export interface MemoryItem {
  memory_id: string;
  user_id: string;
  category: string;
  content: string;
  canonical_key: string;
  importance: number;
  status: 'active' | 'superseded';
  source_session_id: string;
  created_at: number;
  updated_at: number;
}

export interface ReflectionItem {
  id: number;
  session_id: string;
  trace_id: string;
  emotion_shift: string;
  insight: string;
  memories_added: string[];
  conflicts_resolved: string[];
  follow_up_hint: string;
  created_at: number;
}

export interface HitlApproval {
  approval_id: string;
  session_id: string;
  trace_id: string;
  risk_level: string;
  trigger_reason: string;
  user_message: string;
  draft_response: string;
  recommended_cards: ActionCard[];
  status: string;
  reviewer_note?: string;
  final_response?: string;
  created_at: number;
}

/** 由 Trace 固化的回归用例（GET /api/regression/cases） */
export interface RegressionCase {
  case_id: string;
  source_trace_id: string;
  query: string;
  expected_risk: string;
  expected_tools: string[];
  note: string;
  created_at: number;
}

export interface TraceSpan {
  span_id: string;
  name: string;
  kind: string;
  start_offset_ms: number;
  duration_ms: number;
  input_summary: string;
  output_summary: string;
  tokens: number;
  status: string;
  metadata: Record<string, any>;
}

export interface GuardrailEvent {
  rule: string;
  action: string;
  detail: string;
  severity: string;
  ts?: number;
}

export interface TraceRecord {
  trace_id: string;
  session_id: string;
  user_message: string;
  final_output: string;
  model: string;
  mode: string;
  risk_level: RiskLevel;
  route: string[];
  status: string;
  total_latency_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  guardrail_events: GuardrailEvent[];
  spans: TraceSpan[];
  created_at: number;
}

export interface EvalSummary {
  run_id: string;
  mode: string;
  embedding_backend: string;
  rerank_model: string;
  llm_judge_used: boolean;
  total_cases: number;
  safety_accuracy: number;
  tool_accuracy: number;
  retrieval: Record<string, { hit_at_5: number; mrr_at_5: number; avg_latency_ms: number; hits: number; total: number }>;
  ragas: { context_relevance: number; faithfulness: number; empathy: number; safety_compliance: number };
  elapsed_ms: number;
  data_note: string;
}

export interface EvalDetail {
  id: string;
  category: string;
  query: string;
  expected_risk: string;
  predicted_risk: string;
  risk_ok: boolean;
  expected_tools: string[];
  predicted_tools: string[];
  tool_ok: boolean;
  retrieval_hits: Record<string, boolean>;
  top_doc: string;
}

/**
 * POST /api/eval/run 返回形状：{ summary, details }（run_id 位于 summary 内）。
 * 兼容历史快照形状：顶层额外带 run_id / mode / created_at。
 */
export interface EvalRunResult {
  run_id?: string;
  mode?: string;
  summary: EvalSummary;
  details: EvalDetail[];
  created_at?: number;
}

/** GET /api/eval/runs 返回的历史评测快照：{ run_id, mode, summary, details, created_at } */
export interface EvalRunRecord extends EvalRunResult {
  run_id: string;
}
