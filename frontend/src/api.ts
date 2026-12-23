import type {
  ChatMessage,
  EvalRunRecord,
  EvalRunResult,
  HealthInfo,
  HitlApproval,
  MemoryItem,
  RegressionCase,
  ReflectionItem,
  RuntimeConfig,
  SessionItem,
  TraceRecord,
} from './types';

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(errText || `HTTP ${res.status}`);
  }
  return res.json();
}

export const api = {
  health: () => request<HealthInfo>('/api/health'),
  getConfig: () =>
    request<{
      runtime: RuntimeConfig;
      available_models: string[];
      live_credentials_ready: boolean;
      embedding_model: string;
      rerank_model: string;
      backends: { memory: string; vector: string; observability: string };
    }>('/api/config'),
  patchConfig: (patch: Partial<RuntimeConfig>) =>
    request<{ runtime: RuntimeConfig }>('/api/config', {
      method: 'PATCH',
      body: JSON.stringify(patch),
    }),

  listSessions: () => request<{ sessions: SessionItem[] }>('/api/sessions'),
  createSession: () => request<{ session: SessionItem }>('/api/sessions', { method: 'POST' }),
  deleteSession: (sid: string) => request<{ deleted: boolean }>(`/api/sessions/${sid}`, { method: 'DELETE' }),
  getSessionMessages: (sid: string) =>
    request<{ session_id: string; messages: ChatMessage[]; reflections: ReflectionItem[] }>(`/api/sessions/${sid}/messages`),

  compareRetrieval: (query: string, top_k = 5) =>
    request<{ query: string; top_k: number; results: Record<string, any> }>('/api/retrieval/compare', {
      method: 'POST',
      body: JSON.stringify({ query, top_k }),
    }),

  getMemories: () =>
    request<{ memories: MemoryItem[]; reflections: ReflectionItem[] }>('/api/memories'),
  addMemory: (category: string, content: string, importance = 0.78) =>
    request<any>('/api/memories', {
      method: 'POST',
      body: JSON.stringify({ category, content, importance }),
    }),
  deleteMemory: (id: string) => request<any>(`/api/memories/${id}`, { method: 'DELETE' }),

  listTraces: (limit = 30) =>
    request<{ metrics: any; traces: TraceRecord[] }>(`/api/traces?limit=${limit}`),
  promoteRegression: (trace_id: string, expected_risk: string, expected_tools: string[], note: string) =>
    request<{ case: RegressionCase }>('/api/regression/promote', {
      method: 'POST',
      body: JSON.stringify({ trace_id, expected_risk, expected_tools, note }),
    }),
  listRegressionCases: () => request<{ cases: RegressionCase[] }>('/api/regression/cases'),

  listHitl: (status?: string) =>
    request<{ items: HitlApproval[] }>(`/api/hitl/pending${status ? `?status=${status}` : ''}`),
  resolveHitl: (approval_id: string, action: string, edited_response?: string, reviewer_note = '') =>
    request<{ status: string; final_response: string; session_id: string }>(`/api/hitl/${approval_id}/resolve`, {
      method: 'POST',
      body: JSON.stringify({ action, edited_response, reviewer_note }),
    }),

  runEval: (include_llm_judge = false) =>
    request<EvalRunResult>('/api/eval/run', {
      method: 'POST',
      body: JSON.stringify({ include_llm_judge }),
    }),
  listEvalRuns: () => request<{ runs: EvalRunRecord[] }>('/api/eval/runs'),
};

export async function streamChat(
  sessionId: string,
  message: string,
  onEvent: (event: string, data: any) => void,
): Promise<void> {
  const res = await fetch('/api/chat/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: sessionId, message }),
  });
  if (!res.ok || !res.body) {
    throw new Error(`流式连接失败 (HTTP ${res.status})`);
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const chunks = buffer.split(/\r?\n\r?\n/);
    buffer = chunks.pop() || '';
    for (const chunk of chunks) {
      let evName = 'message';
      const dataLines: string[] = [];
      for (const line of chunk.split(/\r?\n/)) {
        if (line.startsWith('event:')) evName = line.slice(6).trim();
        else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim());
      }
      if (dataLines.length > 0) {
        try {
          onEvent(evName, JSON.parse(dataLines.join('\n')));
        } catch {
          onEvent(evName, dataLines.join('\n'));
        }
      }
    }
  }
}
