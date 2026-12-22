#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""中文 AI 味机械检测。

只做可以确定的判断：短语命中、句式密度、句长均匀度、词性膨胀。
不做语感判断——语感部分由 SKILL.md 的改写流程负责。

用法：
  python3 check_ai_tells.py <文件路径>
  python3 check_ai_tells.py --stdin < 文本
  python3 check_ai_tells.py --json <文件路径>
"""
import sys, re, json, argparse
from collections import Counter

# ── 一、短语级标记 ───────────────────────────────────────────────
# 每项：(正则, 标签, 权重, 说明)
PHRASES = [
    # 万能开场 / 转场
    (r"在(?:当今|这样|这个)[^，。]{0,12}(?:时代|今天|背景下)", "万能开场", 3, "在…的今天/时代"),
    (r"随着[^，。]{0,20}(?:的)?(?:不断发展|快速发展|深入推进|持续深化)", "万能开场", 3, "随着…不断发展"),
    (r"让我们(?:一起)?(?:把目光|走进|见证|来看)", "空洞召唤", 3, "让我们…"),
    (r"接下来[，,]?\s*(?:我们|我)?(?:来看|聊聊|说说)", "空洞转场", 2, "接下来我们…"),
    (r"(?:值得注意的是|需要指出的是|不难发现|显而易见|毋庸置疑)", "杂志腔", 2, "值得注意的是…"),
    # 假对立 / 假递进
    (r"不是[^，。]{2,20}[，,]?\s*而是", "不是X而是Y", 3, "中文 AI 第一句式"),
    (r"不只是[^，。]{2,20}[，,]?\s*(?:更|还)是", "不只是…更是", 3, ""),
    (r"与其说[^，。]{2,20}[，,]?\s*不如说", "与其说…不如说", 3, ""),
    (r"既是[^，。]{2,15}[，,]?\s*也是", "既是…也是", 2, "双面正确"),
    (r"不仅[^，。]{2,20}[，,]?\s*(?:更|还|也)(?:是|要|能|将)", "不仅…更", 2, ""),
    # 三段式排比
    (r"有[^，。、]{1,6}、有[^，。、]{1,6}、有[^，。、]{1,6}", "三段式排比", 3, "有X、有Y、有Z"),
    (r"既[^，。]{2,8}又[^，。]{2,8}[，,]?\s*既[^，。]{2,8}又", "双对偶", 2, ""),
    (r"从[^，。]{2,12}到[^，。]{2,12}[，,]?\s*从[^，。]{2,12}到", "双线递进", 3, "从…到…，从…到…"),
    # 虚化动词 / 工业化比喻
    (r"(?:注入|增添|赋予)(?:新)?(?:动能|活力|内涵|底色)", "比喻工业化", 3, "注入新动能"),
    (r"(?:按下|跑出|驶入)(?:快进键|加速度|快车道|新赛道)", "比喻工业化", 3, ""),
    (r"(?:绘就|书写|谱写|镌刻|铸就)(?:新)?(?:篇章|答卷|画卷|华章)", "比喻工业化", 3, ""),
    (r"(?:交出了?|写下|给出)(?:一份|一张)?(?:满意|精彩|亮眼)?的?(?:答卷|答案)", "答卷体", 3, ""),
    (r"(?:见证|见证着|印证|彰显|折射|诠释|赋能|聚力|护航|托举)", "动词虚化", 2, "见证/彰显/诠释"),
    # 结尾升华
    (r"(?:这|那)(?:正是|就是|便是)[^。]{2,30}(?:的意义|的答案|的价值|的底色|所在)", "结尾升华", 3, "这正是…的意义所在"),
    (r"(?:答案|密码|钥匙)(?:，)?(?:就)?(?:藏|写|在)在?", "结尾升华", 3, ""),
    (r"(?:值得一提|令人(?:振奋|期待|瞩目|欣喜)|可圈可点|浓墨重彩)", "万能评价", 2, ""),
    # 假限定 / 副词膨胀
    (r"(?:在)?某种(?:程度|意义)上", "假限定", 2, ""),
    (r"(?:极大|深刻|持续|有效|显著|全面|充分|切实|扎实)地(?:提升|推动|促进|增强|改善|激发)", "副词膨胀", 2, "极大地推动"),
    # 体制黑话（非 AI 独有，但与 AI 味叠加）
    (r"(?:抓手|闭环|赋能|对齐|沉淀|势能|生态位|组合拳|方法论|颗粒度|底层逻辑|顶层设计)", "体制黑话", 1, "单独出现不算问题"),
    # 引号强调
    (r"[“\"]所谓", "引号强调", 2, ""),
    (r"[“\"]真正的", "引号强调", 2, "「真正的」国际化"),
]

# ── 二、结构性指标阈值 ──────────────────────────────────────────
# 阈值来自对真实人写文本的校准，不是拍脑袋
THRESHOLDS = {
    "dash_ratio": 0.012,      # 破折号 / 总字数
    "sent_cv": 0.55,          # 句长变异系数低于此为「过于均匀」
    "sent_min_cv_len": 8,     # 少于 8 句不做均匀度判断
    "idiom_ratio": 0.018,     # 四字格 / 总字数
    "para_uni": 0.80,         # 段落长度一致性高于此为「排比段」
    "long_attr": 22,          # 单个「的」字定语链超过此长度报警
}

IDIOM_RE = re.compile(
    r"[\u4e00-\u9fa5]{1}(?:[\u4e00-\u9fa5]{1})?(?:[\u4e00-\u9fa5]{1})?(?:[\u4e00-\u9fa5]{1})"
)


def split_sentences(text):
    parts = re.split(r"[。！？；\n]+", text)
    return [p.strip() for p in parts if p.strip()]


def four_char_run(text):
    """统计「成串」的四字格：以顿号/逗号分隔、连续出现 ≥3 个四字项才算堆砌。

    单个四字格在中文里是正常词汇（如「显性」「层级」），不构成 AI 味。
    真正的问题是「有温度、有厚度、有力度」这种成排的四字。
    """
    runs = 0
    # 按句切开，句内按顿号切
    for sent in re.split(r"[。！？；\n]", text):
        items = [x.strip() for x in re.split(r"[、]", sent) if x.strip()]
        streak = 0
        for it in items:
            if len(it) == 4 and re.fullmatch(r"[\u4e00-\u9fa5]{4}", it):
                streak += 1
            else:
                if streak >= 3:
                    runs += streak
                streak = 0
        if streak >= 3:
            runs += streak
    return runs


def analyze(text):
    n = len(re.findall(r"[\u4e00-\u9fa5]", text)) or 1
    hits = []
    for pat, tag, weight, note in PHRASES:
        for m in re.finditer(pat, text):
            hits.append({
                "pos": m.start(),
                "text": m.group(0),
                "tag": tag,
                "weight": weight,
                "note": note,
            })

    sents = split_sentences(text)
    lens = [len(s) for s in sents]
    metrics = {}
    metrics["字数"] = n
    metrics["句数"] = len(sents)
    if lens:
        mean = sum(lens) / len(lens)
        var = sum((x - mean) ** 2 for x in lens) / len(lens)
        cv = (var ** 0.5) / mean if mean else 0
        metrics["平均句长"] = round(mean, 1)
        metrics["句长变异系数"] = round(cv, 2)

    metrics["破折号"] = text.count("——")
    metrics["破折号密度"] = round(text.count("——") / n, 4)
    metrics["四字格串数"] = four_char_run(text)

    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paras) >= 3:
        plen = [len(p) for p in paras]
        pm = sum(plen) / len(plen)
        pv = (sum((x - pm) ** 2 for x in plen) / len(plen)) ** 0.5
        metrics["段落数"] = len(paras)
        metrics["段落长度一致性"] = round(1 - (pv / pm if pm else 0), 2)

    # 「的」字长定语链
    long_attrs = []
    for m in re.finditer(r"[\u4e00-\u9fa5]{22,}的", text):
        long_attrs.append(m.group(0)[:30])
    metrics["超长定语链"] = len(long_attrs)

    # 加权总分（每千字）
    score = sum(h["weight"] for h in hits) / (n / 1000)

    return {
        "metrics": metrics,
        "hits": sorted(hits, key=lambda x: x["pos"]),
        "score": round(score, 1),
        "flags": build_flags(metrics),
    }


def build_flags(m):
    f = []
    if m.get("句长变异系数") is not None and m["句数"] >= THRESHOLDS["sent_min_cv_len"]:
        if m["句长变异系数"] < THRESHOLDS["sent_cv"]:
            f.append(f"句长过于均匀（变异系数 {m['句长变异系数']} < {THRESHOLDS['sent_cv']}）：AI 的典型节律，真实写作会有长句与短句的落差")
    if m["破折号密度"] > THRESHOLDS["dash_ratio"]:
        f.append(f"破折号过密（每千字约 {round(m['破折号']/max(1,m['字数'])*1000)} 个）：改成逗号、句号或拆句")
    if m.get("四字格串数", 0) >= 3:
        f.append(f"四字格成串堆砌（{m['四字格串数']} 个）：顿号连排四字是 AI 最爱用的「排比感」，改成具体说法")
    if m.get("段落长度一致性") is not None and m["段落长度一致性"] > THRESHOLDS["para_uni"]:
        f.append(f"段落长度过于整齐（一致性 {m['段落长度一致性']}）：像是按模板填的，打散其中 1–2 段")
    if m["超长定语链"] > 0:
        f.append(f"有 {m['超长定语链']} 处「的」字长定语链（超过 22 字）：拆成短句")
    return f


def render(path_label, res):
    m, hits = res["metrics"], res["hits"]
    out = []
    out.append(f"AI 味机械检测 · {path_label}")
    out.append("=" * 52)
    out.append(f"加权分：{res['score']} 分/千字　（< 8 良好，8–16 需改，> 16 明显 AI 腔）")
    out.append("")
    # 命中
    if hits:
        cnt = Counter(h["tag"] for h in hits)
        out.append("命中标记：")
        for tag, c in cnt.most_common():
            w = max(h["weight"] for h in hits if h["tag"] == tag)
            out.append(f"  · {tag} × {c}（权重 {w}）")
        out.append("")
        out.append("具体位置（原文片段）：")
        for h in hits[:40]:
            out.append(f"  [{h['pos']:>5}] {h['tag']}：{h['text'][:36]}")
        if len(hits) > 40:
            out.append(f"  …… 另有 {len(hits)-40} 处")
    else:
        out.append("命中标记：无")
    out.append("")
    out.append("结构指标：")
    for k, v in m.items():
        out.append(f"  {k}：{v}")
    if res["flags"]:
        out.append("")
        out.append("需要处理：")
        for x in res["flags"]:
            out.append(f"  ! {x}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?")
    ap.add_argument("--stdin", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    if a.stdin or not a.path:
        text = sys.stdin.read()
        label = "(stdin)"
    else:
        with open(a.path, encoding="utf-8") as f:
            text = f.read()
        label = a.path

    res = analyze(text)
    if a.json:
        print(json.dumps(res, ensure_ascii=False, indent=1))
    else:
        print(render(label, res))


if __name__ == "__main__":
    main()