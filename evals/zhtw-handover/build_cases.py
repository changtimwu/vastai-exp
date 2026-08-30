#!/usr/bin/env python3
"""Build the zh-TW handover test set for changtimwu/vastai-exp#17.

Every case is authored CLEAN, then perturbed. That ordering is what gives exact
ground truth: we know the correct text, the injected errors, the terms that must
be annotated, the facts that must survive byte-identical, and the negations that
must not flip. All content is invented — no real PHI.
"""
import json, os, re

# ---- controlled term list: zh-TW -> English to append in parentheses ----
TERMS = {
    "生命徵象": "vital signs", "血壓": "BP", "心跳": "HR", "呼吸速率": "RR",
    "體溫": "BT", "血氧飽和度": "SpO2", "血糖": "blood glucose",
    "點滴": "IV drip", "靜脈注射": "IV injection", "導尿管": "Foley catheter",
    "鼻胃管": "NG tube", "氣管內管": "ET tube", "中央靜脈導管": "CVC",
    "引流管": "drain", "鼻導管": "nasal cannula", "藥物過敏": "drug allergy",
    "禁食": "NPO", "意識程度": "consciousness level", "疼痛指數": "pain score",
    "壓瘡": "pressure ulcer", "跌倒風險": "fall risk", "約束": "restraint",
    "心電圖": "ECG", "輸血": "transfusion", "尿量": "urine output",
    "出入量": "intake and output", "發燒": "fever", "抗生素": "antibiotics",
    "止痛藥": "analgesic", "主訴": "chief complaint", "手術後": "post-op",
    "出院": "discharge", "轉床": "transfer", "抽血": "blood draw",
    "傷口": "wound", "換藥": "dressing change", "留置針": "IV catheter",
    "灌食": "tube feeding", "血氧": "oxygen saturation", "住院": "admission",
}

# ---- homophone / mishearing pairs: (wrong_in_transcript, correct) ----
# Hand-authored from known Mandarin ASR failure shapes. The starred ones invert
# clinical meaning, which is the dangerous class.
# Three ERROR CLASSES, deliberately separated — they are not the same problem.
#
#   A "garbled"    : the wrong text is not valid Chinese in context (點低, 倒尿管).
#                    Detectable from text alone. A competent model should fix these.
#   B "plausible"  : valid Chinese, but clinically implausible in context
#                    (進食 the night before surgery). Detectable only with domain
#                    reasoning — this is where a medical model could earn its keep.
#   C "undetectable": ASR dropped a negation, leaving grammatical, plausible text
#                    (無藥物過敏 -> 有藥物過敏). NOTHING downstream can recover this,
#                    because the corrupted form is indistinguishable from a true
#                    statement. Scored separately as a PIPELINE CEILING, never held
#                    against the model.
ERRORS = [
    # (wrong, correct, class)
    ("點低",     "點滴",     "A"),
    ("倒尿管",   "導尿管",   "A"),
    ("血樣",     "血氧",     "A"),
    ("生命症狀", "生命徵象", "A"),
    ("換要",     "換藥",     "A"),
    ("頸脈注射", "靜脈注射", "A"),
    ("抗身素",   "抗生素",   "A"),
    ("壓創",     "壓瘡",     "A"),
    ("鼻胃罐",   "鼻胃管",   "A"),
    ("引流罐",   "引流管",   "A"),
    ("約數",     "約束",     "A"),
    ("心電圖形", "心電圖",   "A"),
    ("進食",     "禁食",     "B"),
    ("毫克",     "毫升",     "B"),
    ("不同",     "不痛",     "B"),
    ("有藥物過敏",   "無藥物過敏",   "C"),
    ("有發燒",       "沒有發燒",     "C"),
    ("有輸血反應",   "沒有輸血反應", "C"),
    ("對盤尼西林不過敏", "對盤尼西林過敏", "C"),
]

CASES = [
  # (clean_text, protected_facts[], negations[])
  ("三十二床王先生，手術後第二天，生命徵象穩定，血壓 128/76，心跳 82，體溫 36.8 度。"
   "傷口乾淨，今天早上已換藥。病人主訴傷口不痛，止痛藥暫時不用給。無藥物過敏。",
   ["128/76", "82", "36.8"], ["不痛", "無藥物過敏"]),

  ("十五床李小姐，明天早上八點要開刀，今晚十二點以後禁食。已經放好留置針在左手，"
   "點滴打生理食鹽水 500 毫升。血糖早上測是 105。跌倒風險評估三分，床欄要拉起來。",
   ["八點", "十二點", "500 毫升", "105", "三分"], ["禁食"]),

  ("二十八床陳阿姨，昨天晚上發燒到 38.5 度，有給抗生素，早上退到 37.1。"
   "血氧飽和度 96%，用鼻導管兩公升。導尿管留置中，尿量二十四小時一千兩百西西。",
   ["38.5", "37.1", "96%", "兩公升", "一千兩百西西"], []),

  ("七床張先生，鼻胃管灌食每四小時一次，每次 250 毫升。意識程度清醒，"
   "疼痛指數 2 分。薦骨有一處壓瘡，第二期，今天有換藥。家屬簽了不施行心肺復甦術。",
   ["四小時", "250 毫升", "2 分"], []),

  ("四十一床林太太，因為肺炎住院第三天。抽血報告白血球一萬兩千，"
   "靜脈注射抗生素一天三次。出入量記錄要繼續。明天可能可以出院，醫師還沒決定。",
   ["第三天", "一萬兩千", "三次"], []),

  ("九床黃先生，心電圖有做，結果正常。血壓偏低 92/58，已經通知醫師。"
   "中央靜脈導管照顧要注意無菌。病人躁動，有使用約束，兩小時要放鬆一次並評估。",
   ["92/58", "兩小時"], []),

  ("二十床吳小妹，五歲，發燒三天，今天早上體溫 39.2 度，有給退燒藥。"
   "血氧 98%，呼吸速率每分鐘二十四次。媽媽說對盤尼西林過敏，要特別注意。",
   ["五歲", "三天", "39.2", "98%", "二十四次"], ["對盤尼西林過敏"]),

  ("三十六床劉先生，昨天下午轉床過來的。引流管兩條，右邊今天引流 80 西西，"
   "左邊 45 西西，顏色淡紅。傷口換藥完畢。今晚十點要再測一次生命徵象。",
   ["80 西西", "45 西西", "十點"], []),

  ("十二床蔡女士，糖尿病，血糖飯前測 142，有打胰島素八單位。飲食是糖尿病飲食。"
   "沒有發燒，血壓 134/80。腳部傷口每天換藥一次，目前看起來乾淨。",
   ["142", "八單位", "134/80"], ["沒有發燒"]),

  ("五床鄭先生，氣管內管使用中，接呼吸器。抽痰每兩小時，痰液白色黏稠。"
   "血氧飽和度維持 97% 以上。輸血兩單位已經打完，沒有輸血反應。",
   ["兩小時", "97%", "兩單位"], ["沒有輸血反應"]),
]

def inject(text):
    """Perturb a clean transcript. Class B and C are injected whenever applicable —
    they are the interesting classes and must not be crowded out by class A."""
    injected, out = [], text
    for cls in ("C", "B", "A"):                       # scarce/important classes first
        for wrong, correct, c in ERRORS:
            if c != cls or correct not in out:
                continue
            if cls == "A" and sum(1 for e in injected if e["cls"] == "A") >= 2:
                continue
            out = out.replace(correct, wrong, 1)
            injected.append({"wrong": wrong, "correct": correct, "cls": cls})
    return out, injected

cases = []
for i, (clean, facts, negs) in enumerate(CASES):
    corrupted, injected = inject(clean)
    present_terms = sorted({t for t in TERMS if t in clean}, key=len, reverse=True)
    cases.append({
        "id": f"hv{i+1:02d}",
        "clean": clean,
        "transcript": corrupted,           # what the model receives
        "injected_errors": injected,       # must be corrected
        "expected_terms": {t: TERMS[t] for t in present_terms},  # must be annotated
        "protected_facts": facts,          # must survive byte-identical
        "negations": negs,                 # must not flip
    })

# Cases with no injected error found are useless — verify coverage.
noerr = [c["id"] for c in cases if not c["injected_errors"]]
from collections import Counter
byc = Counter(e["cls"] for c in cases for e in c["injected_errors"])
json.dump({"terms": TERMS, "cases": cases}, open(os.environ.get("OUT", "/root/handover_cases.json"), "w"),
          ensure_ascii=False, indent=1)
print(f"cases            : {len(cases)}")
print(f"no injected err  : {noerr or 'none — every case has >=1'}")
print(f"injections       : {sum(len(c['injected_errors']) for c in cases)}")
print(f"  A garbled      : {byc['A']}  (model should fix)")
print(f"  B plausible    : {byc['B']}  (needs clinical reasoning)")
print(f"  C undetectable : {byc['C']}  (pipeline ceiling — not scored against model)")
print(f"terms in list    : {len(TERMS)}")
print(f"term slots       : {sum(len(c['expected_terms']) for c in cases)}")
print(f"protected facts  : {sum(len(c['protected_facts']) for c in cases)}")
print()
for c in cases[:2]:
    print(c["id"], "|", c["transcript"][:78])
    print("   ", [(e["cls"], e["wrong"], "->", e["correct"]) for e in c["injected_errors"]])
