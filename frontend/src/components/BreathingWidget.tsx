import React, { useEffect, useState } from 'react';
import { Pause, Play, RotateCcw } from 'lucide-react';

export interface BreathingPattern {
  inhale: number;
  hold: number;
  exhale: number;
  cycles: number;
}

const DEFAULT_PATTERN: BreathingPattern = { inhale: 4, hold: 7, exhale: 8, cycles: 3 };

type BreathPhase = 'inhale' | 'hold' | 'exhale';

interface BreathingWidgetProps {
  title?: string;
  subtitle?: string;
  pattern?: BreathingPattern;
}

export const BreathingWidget: React.FC<BreathingWidgetProps> = ({
  title = '4-7-8 舒缓呼吸练习',
  subtitle = '延长呼气激活副交感神经，跟随节奏慢下来',
  pattern = DEFAULT_PATTERN,
}) => {
  const { inhale, hold, exhale, cycles } = pattern;
  const [running, setRunning] = useState(false);
  const [phase, setPhase] = useState<BreathPhase>('inhale');
  const [remaining, setRemaining] = useState(inhale);
  const [cycle, setCycle] = useState(1);

  // 切换到不同呼吸节奏的卡片时回到初始状态
  useEffect(() => {
    setRunning(false);
    setPhase('inhale');
    setCycle(1);
    setRemaining(inhale);
  }, [inhale, hold, exhale, cycles]);

  // 纯定时器：每次 tick 基于当前 remaining / phase / cycle 在回调内计算并提交下一状态。
  // 不在 setState 更新器（updater）中执行 setPhase / setCycle 等副作用，
  // 避免 React 18 StrictMode 开发模式双调用更新器导致轮次从 1 直接跳到 3。
  useEffect(() => {
    if (!running) return;
    const timer = window.setTimeout(() => {
      if (remaining > 1) {
        setRemaining(remaining - 1);
        return;
      }
      if (phase === 'inhale') {
        setPhase('hold');
        setRemaining(hold);
        return;
      }
      if (phase === 'hold') {
        setPhase('exhale');
        setRemaining(exhale);
        return;
      }
      // 一轮呼气结束：未达总轮数则进入下一轮，否则停止并复位
      if (cycle >= cycles) {
        setRunning(false);
        setPhase('inhale');
        setCycle(1);
        setRemaining(inhale);
        return;
      }
      setCycle(cycle + 1);
      setPhase('inhale');
      setRemaining(inhale);
    }, 1000);
    return () => window.clearTimeout(timer);
  }, [running, phase, cycle, remaining, inhale, hold, exhale, cycles]);

  const phaseLabel = phase === 'inhale' ? '缓吸气' : phase === 'hold' ? '轻屏息' : '慢呼气';
  const scaleClass =
    !running
      ? 'scale-100'
      : phase === 'inhale'
      ? 'scale-125'
      : phase === 'hold'
      ? 'scale-125'
      : 'scale-90';

  return (
    <div className="rounded-2xl border border-sage-200 bg-gradient-to-br from-sage-50 to-white p-4">
      <div className="flex items-start justify-between gap-3">
        <div>
          <div className="text-sm font-semibold text-ink-900">{title}</div>
          <div className="mt-0.5 text-xs text-ink-500">{subtitle}</div>
        </div>
        <span className="rounded-full bg-white px-2.5 py-0.5 text-[11px] font-medium text-sage-700 border border-sage-200 tabular-nums">
          第 {cycle}/{cycles} 轮
        </span>
      </div>

      <div className="mt-4 flex items-center gap-5">
        <div className="relative flex h-20 w-20 shrink-0 items-center justify-center">
          <div
            className={`h-16 w-16 rounded-full bg-sage-200/70 transition-transform duration-1000 ease-in-out flex items-center justify-center ${scaleClass}`}
          >
            <div className="h-11 w-11 rounded-full bg-sage-500 text-white flex flex-col items-center justify-center shadow-sm">
              <span className="text-base font-bold leading-none tabular-nums">{remaining}</span>
              <span className="text-[10px] mt-0.5 opacity-90">{running ? phaseLabel : '准备'}</span>
            </div>
          </div>
        </div>

        <div className="flex-1 space-y-2">
          <div className="flex gap-2 text-xs text-ink-700">
            <span className={`px-2 py-0.5 rounded-md ${phase === 'inhale' && running ? 'bg-sage-500 text-white' : 'bg-white border border-sand-200'}`}>
              吸 {inhale}s
            </span>
            <span className={`px-2 py-0.5 rounded-md ${phase === 'hold' && running ? 'bg-sage-500 text-white' : 'bg-white border border-sand-200'}`}>
              屏 {hold}s
            </span>
            <span className={`px-2 py-0.5 rounded-md ${phase === 'exhale' && running ? 'bg-sage-500 text-white' : 'bg-white border border-sand-200'}`}>
              呼 {exhale}s
            </span>
          </div>
          <div className="flex items-center gap-2">
            <button
              onClick={() => setRunning((r) => !r)}
              className="inline-flex items-center gap-1.5 rounded-lg bg-sage-500 px-3 py-1.5 text-xs font-medium text-white hover:bg-sage-600 transition"
            >
              {running ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
              {running ? '暂停练习' : '开始呼吸引导'}
            </button>
            <button
              onClick={() => {
                setRunning(false);
                setPhase('inhale');
                setCycle(1);
                setRemaining(inhale);
              }}
              className="inline-flex items-center gap-1 rounded-lg border border-sand-200 bg-white px-2.5 py-1.5 text-xs text-ink-500 hover:text-ink-900 transition"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              重置
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
