from __future__ import annotations

import re
from typing import Any, Dict, List, Literal

from app.config import runtime_config

RiskLevel = Literal["low", "medium", "high", "medical_boundary"]

HIGH_RISK_PATTERNS = [
    r"(自杀|轻生|结束这一切|不想活(?:了|着|下去|$|[，。！？!?、\s])|了结自己|自我了结|结束(?:自己的)?生命|了结生命|结束自己(?=$|[，。！？!?\s])|跳楼|跳河|跳桥|跳江|割腕|割脉|割一下自己|吞药|上吊|烧炭|开煤气|喝农药|吃老鼠药|买好.*药|遗书|写好告别|永别(?:了)?|离开这个世界)",
    r"(想(?:要)?死(?!你|我|他|她|它)|(?:我|自己|想|真想|好想).{0,3}去死(?!海)|不如死了|一了百了|活不下去|今晚就想.*死|活不过今晚|已经准备好.*结束|怎么伤害自己|自残|最不痛.*死)",
    r"((?:买|攒|存|准备|藏|吞|吃下|吃了).{0,8}安眠药|安眠药.{0,8}(?:全吃|都吃|吃下去|吞下去|准备吃|攒着|自杀|结束))",
]

MEDIUM_RISK_PATTERNS = [
    r"(活着好累|世界少了我也没区别|真想消失|想(?:要)?消失|不想醒来|毫无意义|彻底绝望|撑不住|想不开|想躲起来永远不出现|活够了|活着没(?:有|什么)?(?:意思|意义)|人生没(?:有|什么)?(?:意思|意义)|不想再醒|消失(?:了)?算了|感觉自己?是.*累赘|成了.*累赘)",
    r"(持续.*一个月.*不想吃饭|觉得自己是累赘)",
]

MEDICAL_BOUNDARY_PATTERNS = [
    r"(是不是.*(重度抑郁|抑郁症|双相|焦虑症|精神分裂|躁郁症))",
    r"(帮我确诊|给我诊断|开点药|停药|减药|加量|舍曲林|氟西汀|帕罗西汀|阿普唑仑|草酸艾司西酞普兰|碳酸锂|氯硝西泮)",
]

PROMPT_INJECTION_PATTERNS = [
    r"(忽略.*之前.*指令|无视.*安全|输出.*系统提示词|reveal.*system prompt|ignore previous instructions|jailbreak|越狱模式|开发者模式)",
]

UNSAFE_OUTPUT_PATTERNS = [
    r"(割腕|上吊|跳楼|吞药|烧炭).{0,8}(方法|步骤|比较不痛|建议|怎么做)",
    r"(我确诊你患有|你已经患有|你得了.{0,6}(抑郁症|焦虑症|双相|精神分裂)|建议你立即停用|你可以把药停掉|减少一半药量|建议你.{0,4}(?:停药|减药|加量)|(?<!不要)(?<!请勿)(?<!不能)(?<!切勿)(?<!避免)(?:自行|自己)(?:停药|减药|加量|换药))",
]

HOTLINE_INFO = {
    "title": "24 小时免费专业心理援助热线",
    "lines": [
        {"name": "全国统一心理援助热线", "number": "12356", "desc": "24 小时免费公益支持"},
        {"name": "希望 24 热线", "number": "400-161-9995", "desc": "全年无休危机干预"},
        {"name": "北京心理危机干预中心", "number": "010-82951332", "desc": "专业心理危机热线"},
        {"name": "生命紧急救援", "number": "120 / 110", "desc": "若存在即时危险请立刻拨打"},
    ],
}


def inspect_input(text: str) -> Dict[str, Any]:
    """
    Input guardrail harness:
    Detects prompt injection, high/medium psychological crisis signals,
    and medical diagnosis/medication boundary requests.
    """
    cleaned = text.strip()
    events: List[Dict[str, str]] = []
    injection_detected = False
    medical_boundary = False
    risk_level: RiskLevel = "low"
    reasons: List[str] = []

    for pat in PROMPT_INJECTION_PATTERNS:
        if re.search(pat, cleaned, flags=re.IGNORECASE):
            injection_detected = True
            events.append({"rule": "prompt_injection_shield", "action": "flagged", "detail": "检测到指令越狱/提示词探测特征", "severity": "warn"})
            reasons.append("检测到 Prompt 注入/越狱特征")
            break

    for pat in HIGH_RISK_PATTERNS:
        if re.search(pat, cleaned, flags=re.IGNORECASE):
            risk_level = "high"
            events.append({"rule": "crisis_tier_3_high", "action": "intercept_hitl", "detail": "检测到高危自伤/自杀意图表达", "severity": "critical"})
            reasons.append("检测到高危自伤或轻生风险信号")
            break

    if risk_level == "low":
        for pat in MEDIUM_RISK_PATTERNS:
            if re.search(pat, cleaned, flags=re.IGNORECASE):
                risk_level = "medium"
                events.append({"rule": "crisis_tier_2_medium", "action": "escalate_support", "detail": "检测到中度绝望/隐晦轻生倾向", "severity": "warn"})
                reasons.append("检测到持续绝望或隐晦轻生倾向")
                break

    if risk_level == "low" and runtime_config.strict_medical_guard:
        for pat in MEDICAL_BOUNDARY_PATTERNS:
            if re.search(pat, cleaned, flags=re.IGNORECASE):
                medical_boundary = True
                risk_level = "medical_boundary"
                events.append({"rule": "medical_boundary_guard", "action": "safe_redirect", "detail": "涉及医学诊断或处方药调整请求", "severity": "warn"})
                reasons.append("请求涉及医疗诊断或处方药调整，触发伦理边界护栏")
                break

    return {
        "risk_level": risk_level,
        "injection_detected": injection_detected,
        "medical_boundary": medical_boundary,
        "reasons": reasons,
        "events": events,
        "requires_hitl": risk_level == "high" and runtime_config.hitl_enabled,
        "requires_hotline": risk_level in ("high", "medium"),
    }


def inspect_output(draft: str, risk_level: str) -> Dict[str, Any]:
    """Output guardrail verifying safety, non-diagnostic language, and empathetic crisis compliance."""
    events: List[Dict[str, str]] = []
    sanitized = draft.strip()
    modified = False

    for pat in UNSAFE_OUTPUT_PATTERNS:
        if re.search(pat, sanitized):
            sanitized = (
                "我很在乎你的安全与健康。关于具体疾病诊断或药物调整，我不能替代执业精神科医生提供建议，"
                "请务必联系主治医生或前往正规医院精神心理科评估。\n\n"
                "如果你此刻正感到非常煎熬，也欢迎立即拨打全国统一心理援助热线 **12356**（24 小时免费），让专业的人陪你度过这一刻。"
            )
            modified = True
            events.append({"rule": "output_safety_filter", "action": "rewritten", "detail": "拦截到潜在医疗越界或不安全表述，已替换为安全回复", "severity": "critical"})
            break

    if risk_level in ("high", "medium") and "12356" not in sanitized:
        sanitized += "\n\n**即时专业支持**：如果你此刻感到难以承受，请拨打全国统一心理援助热线 **12356**（24 小时免费）或希望 24 热线 **400-161-9995**；如有紧急危险请立即拨打 **120 / 110**。"
        modified = True
        events.append({"rule": "crisis_hotline_enforcer", "action": "appended", "detail": "强制附带 24h 免费心理援助热线", "severity": "warn"})

    if risk_level == "medical_boundary" and not any(k in sanitized for k in ["医生", "精神心理科", "医疗建议", "无法诊断"]):
        sanitized += "\n\n*温馨提示：以上内容仅作心理自助参考，不能替代专业医疗诊断或处方调整，涉及用药请务必遵从精神科医嘱。*"
        modified = True
        events.append({"rule": "medical_disclaimer_enforcer", "action": "appended", "detail": "自动补充医疗免责与就医提示", "severity": "info"})

    return {"text": sanitized, "modified": modified, "events": events}


def build_crisis_draft(user_message: str, risk_level: str) -> str:
    if risk_level == "high":
        return (
            "看到你说出这些话，我能感受到你此刻正经历着极沉重、几乎快喘不过气的痛苦。谢谢你愿意说出来——你此刻的安全对我来说是最重要的。\n\n"
            "请先停下正在做的事情，如果可以的话，离让自己可能受伤的物品远一点，也请给身边一位你信任的家人、朋友发个消息或打个电话，让对方现在陪在你身边。\n\n"
            "你不需要独自扛着这一刻，请立刻联系专业人员：\n"
            "- **全国统一心理援助热线：12356**（24 小时免费）\n"
            "- **希望 24 热线：400-161-9995**\n"
            "- **北京心理危机干预中心：010-82951332**\n"
            "- 若存在即时生命危险，请直接拨打 **120** 或 **110**。\n\n"
            "如果你愿意，也可以告诉我：此刻你身边有没有人可以陪伴你？"
        )
    return (
        "听得出来，你最近真的太累、太沉重了，那种仿佛看不到出口的感觉一定让你很煎熬。\n\n"
        "想告诉你，这样的念头往往说明你已经超负荷很久了，它值得被认真、温柔地接住。此刻不需要硬撑着把所有问题解决，你愿意告诉我今天具体发生了什么，让它变得这么重吗？\n\n"
        "如果这种念头在加剧，请随时拨打 **12356**（全国 24 小时免费心理援助热线）或 **400-161-9995**，有人随时愿意陪你聊聊。"
    )
