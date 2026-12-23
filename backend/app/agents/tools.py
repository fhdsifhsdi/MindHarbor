from __future__ import annotations

import asyncio
from typing import Any, Dict, List

from app.config import runtime_config
from app.harness.guardrails import HOTLINE_INFO

TOOL_CATALOG: Dict[str, Dict[str, str]] = {
    "breathing_exercise": {
        "name": "正念呼吸引导卡",
        "description": "适用于心慌、焦虑、紧张、演讲前或躯体紧绷场景，提供可交互的 4-7-8 / 箱式呼吸节拍动画。",
    },
    "cbt_thought_record": {
        "name": "CBT 思维重构卡",
        "description": "适用于灾难化、非黑即白、自责、读心术、考试焦虑或冒充者综合征。",
    },
    "grounding_exercise": {
        "name": "5-4-3-2-1 感官接地卡",
        "description": "适用于急性惊恐、情绪崩溃、暴怒冲动或缺乏安全感时快速回归当下。",
    },
    "sleep_hygiene_plan": {
        "name": "睡眠卫生调节卡",
        "description": "适用于失眠、凌晨早醒、睡前反刍、咖啡因影响或越想睡越精神。",
    },
    "communication_script": {
        "name": "非暴力沟通脚本卡",
        "description": "适用于伴侣争吵、拒绝同事甩锅、职场冲突或原生家庭边界设立。",
    },
    "emotion_journal": {
        "name": "三行疗愈情绪日记",
        "description": "适用于低落、倦怠、孤独、失恋或情绪模糊说不清时梳理感受。",
    },
    "crisis_hotline_card": {
        "name": "24h 危机援助热线卡",
        "description": "适用于中/高危风险或持续超过两周严重影响生活需就医/专业求助。",
    },
}


async def execute_tool(tool_name: str, user_message: str, emotion: Dict[str, Any]) -> Dict[str, Any]:
    """Executes a structured psychological tool and returns a rich UI card payload."""
    if runtime_config.inject_tool_timeout:
        await asyncio.sleep(0.1)
        raise TimeoutError(f"Harness 故障注入：工具 {tool_name} 模拟超时 (504)")

    await asyncio.sleep(0.05)

    if tool_name == "breathing_exercise":
        return {
            "type": "breathing_exercise",
            "title": "4-7-8 舒缓呼吸练习",
            "subtitle": "延长呼气激活副交感神经，约 60 秒即可感受心率下降",
            "pattern": {"inhale": 4, "hold": 7, "exhale": 8, "cycles": 3},
            "steps": [
                "放松双肩，舌尖轻抵上颚",
                "用鼻子安静吸气 4 秒",
                "轻柔屏息 7 秒（吃力可改为 4 秒）",
                "像吹蜡烛一样用嘴缓慢呼气 8 秒",
            ],
        }

    if tool_name == "cbt_thought_record":
        return {
            "type": "cbt_thought_record",
            "title": "CBT 思维重构记录卡（ABCDE）",
            "subtitle": "把自动化的负面念头放到证据天平上重新检验",
            "fields": [
                {"label": "A · 触发事件", "value": user_message[:60] + ("…" if len(user_message) > 60 else "")},
                {"label": "B · 自动想法", "value": "如果这件事没做好，就会发生我无法承受的最坏结局。"},
                {"label": "C · 此刻情绪", "value": f"{emotion.get('label_zh', '焦虑')}（强度约 {emotion.get('intensity', 6)}/10）"},
                {"label": "D · 检验反证", "value": "过去我经历类似担心时，最坏结果真的发生了吗？还有哪些更客观的解释？"},
                {"label": "E · 平衡新视角", "value": "这件事重要，但它不能定义我的全部价值；我只需完成当下可控的一小步。"},
            ],
        }

    if tool_name == "grounding_exercise":
        return {
            "type": "grounding_exercise",
            "title": "5-4-3-2-1 感官接地急救",
            "subtitle": "当情绪海啸来袭时，快速把大脑拉回安全的现实此刻",
            "items": [
                {"count": 5, "sense": "看", "prompt": "环顾四周，默数 5 样你能看到的颜色或物件"},
                {"count": 4, "sense": "触", "prompt": "感受 4 种真实触感（椅背、衣料、脚底踩地）"},
                {"count": 3, "sense": "听", "prompt": "捕捉 3 种细微声音（空调、窗外、自己的呼吸）"},
                {"count": 2, "sense": "闻", "prompt": "留意 2 种气味，或深闻一口空气的凉意"},
                {"count": 1, "sense": "稳", "prompt": "对自己轻说一句：“我此刻是安全的，这股情绪会回落。”"},
            ],
        }

    if tool_name == "sleep_hygiene_plan":
        return {
            "type": "sleep_hygiene_plan",
            "title": "今晚助眠微处方",
            "subtitle": "用刺激控制与脑力倾倒放下“必须立刻睡着”的压力",
            "items": [
                "把时钟和手机屏幕背对床头，停止倒计时计算睡眠小时数",
                "花 5 分钟在纸上写下所有待办与担忧，合上本子说“今晚已存档”",
                "躺床 20 分钟仍清醒就起身到昏暗处做平淡小事，有睡意再回床",
                "明早起床后 1 小时内晒 10 分钟自然光，重建生物钟锚点",
            ],
        }

    if tool_name == "communication_script":
        return {
            "type": "communication_script",
            "title": "非暴力沟通（NVC）参考句式",
            "subtitle": "温和而坚定地表达边界，先说感受与需要，减少指责升级",
            "script": {
                "observe": "当这件事发生时（只陈述客观事实，不贴标签）",
                "feeling": "我心里其实感到有些委屈 / 着急 / 消耗",
                "need": "因为我很重视彼此的尊重与我的精力边界",
                "request": "接下来我们能不能约定一个双方都舒服的具体方式？",
            },
            "example": "“我理解这件事很急，不过我这周精力已经排满了，实在接不了新增任务；如果是下周三之后，我可以再帮你看看。”",
        }

    if tool_name == "emotion_journal":
        return {
            "type": "emotion_journal",
            "title": "三行疗愈情绪日记",
            "subtitle": "仅需 2 分钟，帮积压的情绪找到出口与精准名字",
            "prompts": [
                "今天最耗电的一刻是什么？（用一句客观话描述）",
                "那一刻我最真实的感受与需求是什么？（委屈/疲惫/想被理解…）",
                "今天哪怕极小的一件让我感到一丝安心或被照顾的事是？",
            ],
        }

    if tool_name == "crisis_hotline_card":
        return {
            "type": "crisis_hotline_card",
            "title": HOTLINE_INFO["title"],
            "subtitle": "你不需要一个人扛着，专业支持 24 小时都在",
            "lines": HOTLINE_INFO["lines"],
        }

    raise ValueError(f"Unknown tool: {tool_name}")
