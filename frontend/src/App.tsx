import React, { useEffect, useState } from 'react';
import { Activity, Database, FlaskConical, HeartHandshake, MessageSquareHeart } from 'lucide-react';
import { api } from './api';
import type { HealthInfo } from './types';
import { ChatWorkbench } from './components/ChatWorkbench';
import { RetrievalMemoryView } from './components/RetrievalMemoryView';
import { TraceHarnessView } from './components/TraceHarnessView';
import { EvalLabView } from './components/EvalLabView';

type TabKey = 'chat' | 'rag' | 'traces' | 'eval';

export default function App() {
  const [tab, setTab] = useState<TabKey>('chat');
  const [health, setHealth] = useState<HealthInfo | null>(null);

  const fetchHealth = () => {
    api.health().then(setHealth).catch(() => {});
  };

  useEffect(() => {
    fetchHealth();
  }, []);

  const navItems: Array<{ key: TabKey; label: string; icon: React.ReactNode }> = [
    { key: 'chat', label: '情感对话台', icon: <MessageSquareHeart className="h-4 w-4" /> },
    { key: 'rag', label: '检索与记忆', icon: <Database className="h-4 w-4" /> },
    { key: 'traces', label: 'Trace 与 Harness', icon: <Activity className="h-4 w-4" /> },
    { key: 'eval', label: '评测实验室', icon: <FlaskConical className="h-4 w-4" /> },
  ];

  return (
    <div className="min-h-screen bg-sand-50 flex flex-col">
      <header className="sticky top-0 z-30 h-[60px] border-b border-sand-200 bg-white/90 backdrop-blur px-4">
        <div className="max-w-[1600px] mx-auto h-full flex items-center justify-between gap-4">
          <div className="flex items-center gap-2.5 shrink-0">
            <div className="h-8 w-8 rounded-xl bg-sage-500 text-white flex items-center justify-center shadow-sm">
              <HeartHandshake className="h-4.5 w-4.5" />
            </div>
            <div>
              <div className="text-sm font-bold leading-none text-ink-900">心屿 · MindHarbor</div>
              <div className="text-[10px] text-ink-400 mt-0.5">多智能体情感陪伴 & Harness 工作台</div>
            </div>
          </div>

          <nav className="flex items-center gap-1 rounded-xl bg-sand-100/80 p-1">
            {navItems.map((item) => (
              <button
                key={item.key}
                onClick={() => setTab(item.key)}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                  tab === item.key
                    ? 'bg-white text-sage-700 shadow-sm'
                    : 'text-ink-500 hover:text-ink-900'
                }`}
              >
                {item.icon}
                <span className="hidden sm:inline">{item.label}</span>
              </button>
            ))}
          </nav>

          <div className="hidden md:flex items-center gap-2 shrink-0 text-[11px]">
            <span className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 border font-medium ${
              health?.mode === 'live'
                ? 'bg-sage-50 border-sage-200 text-sage-700'
                : 'bg-amber-50 border-amber-200 text-amber-800'
            }`}>
              <span className={`h-1.5 w-1.5 rounded-full ${health?.mode === 'live' ? 'bg-sage-500' : 'bg-amber-500'}`} />
              {health ? `${health.mode === 'live' ? 'LIVE' : 'MOCK'} · ${health.llm_model}` : '连接中…'}
            </span>
            {health && (
              <span className="rounded-full bg-sand-100 px-2.5 py-1 text-ink-500 border border-sand-200">
                KB {health.kb_count}
              </span>
            )}
          </div>
        </div>
      </header>

      <main className="flex-1">
        {tab === 'chat' && (
          <ChatWorkbench onTraceCreated={fetchHealth} onJumpToTraces={() => setTab('traces')} />
        )}
        {tab === 'rag' && <RetrievalMemoryView />}
        {tab === 'traces' && <TraceHarnessView onConfigChanged={fetchHealth} />}
        {tab === 'eval' && <EvalLabView />}
      </main>
    </div>
  );
}
