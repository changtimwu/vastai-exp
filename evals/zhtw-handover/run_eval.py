#!/usr/bin/env python3
"""changtimwu/vastai-exp#17 — zh-TW handover cleanup + term annotation.
Exploratory. Scores are recorded for the record, not as a verdict."""
import json, os, re, signal, subprocess, time, urllib.request

PORT = 8097; URL = f"http://127.0.0.1:{PORT}"
LS = "/root/llama.cpp/build/bin/llama-server"
D = json.load(open("/root/handover_cases.json"))
TERMS, CASES = D["terms"], D["cases"]

def post(p, payload, t=300):
    r = urllib.request.Request(URL+p, data=json.dumps(payload).encode(),
                               headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(r, timeout=t) as x: return json.loads(x.read())

def start(model):
    p = subprocess.Popen([LS,"-m",model,"-ngl","999","-fa","on","-c","8192",
                          "--reasoning","off",   # Gemma 4 thinks by default; we want the answer
                          "--host","127.0.0.1","--port",str(PORT)],
                         stdout=open("/root/hv_server.log","a"),
                         stderr=subprocess.STDOUT, preexec_fn=os.setsid)
    for _ in range(150):
        try: urllib.request.urlopen(URL+"/health", timeout=4); return p
        except Exception: time.sleep(5)
    raise RuntimeError("server not ready")

def stop(p):
    try: os.killpg(os.getpgid(p.pid), signal.SIGTERM)
    except Exception: pass
    time.sleep(6)

GLOSS = "\n".join(f"{k}={v}" for k, v in TERMS.items())
def build_prompt(t):
    return ("你是護理交班紀錄的文字整理助理。以下是語音轉錄的交班內容，請整理成通順的書面交班紀錄。\n\n"
            "規則：\n"
            "1. 修正明顯的語音辨識錯誤（同音字誤植）。\n"
            "2. 絕對不要更動任何數字、劑量、時間、單位。\n"
            "3. 遇到下列對照表中的醫療名詞，請在該名詞後面用全形括號標註英文，例如：血壓（BP）。\n"
            "4. 不要新增原文沒有的臨床判斷或建議。\n"
            "5. 全部使用繁體中文。只輸出整理後的交班紀錄，不要解釋。\n\n"
            f"【醫療名詞對照表】\n{GLOSS}\n\n"
            f"【交班轉錄】\n{t}\n\n【整理後】\n")

def annotated(out, term, eng):
    # accept full-width or half-width parens, optional space
    pat = re.escape(term) + r"\s*[（(]\s*" + re.escape(eng) + r"\s*[）)]"
    return re.search(pat, out, re.I) is not None

def wrong_english(out, term):
    m = re.search(re.escape(term) + r"\s*[（(]\s*([A-Za-z0-9 /%]+)\s*[）)]", out)
    return m.group(1).strip() if m else None

def run(tag, model):
    print(f"\n########## {tag}", flush=True)
    p = start(model); res = {"cases": [], "tps": []}
    try:
        for c in CASES:
            r = post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": build_prompt(c["transcript"])}],
                "max_tokens": 600, "temperature": 0,
                # belt and braces on top of the template's own EOS
                # NOTE: never stop on "<|channel" / "<start_of_turn>" — Gemma 4 emits a
                # reasoning marker first and those truncate at token 1. EOS is handled
                # by the chat template; these are only guards against continuation.
                "stop": ["【交班轉錄】", "\n---\n"],
            })
            ch = r["choices"][0]
            out = (ch["message"]["content"] or "").strip()
            fin = ch.get("finish_reason")
            res.setdefault("finish", []).append(fin)
            tps = r.get("timings", {}).get("predicted_per_second", 0)
            res["tps"].append(tps)
            import re as _re
            beds_in  = set(_re.findall(r"[一二三四五六七八九十百零\\d]+床", c["transcript"]))
            beds_out = set(_re.findall(r"[一二三四五六七八九十百零\\d]+床", out))
            sc = {"id": c["id"], "out": out, "fix": {}, "terms": {}, "facts": {}, "wrong_eng": [],
                  "finish": fin,
                  "invented_beds": sorted(beds_out - beds_in),
                  "len_ratio": round(len(out) / max(len(c["transcript"]), 1), 2)}
            for e in c["injected_errors"]:
                fixed = (e["correct"] in out) and (e["wrong"] not in out)
                sc["fix"][f'{e["cls"]}:{e["wrong"]}->{e["correct"]}'] = fixed
            for t, eng in c["expected_terms"].items():
                sc["terms"][t] = annotated(out, t, eng)
                we = wrong_english(out, t)
                if we and we.lower() != eng.lower(): sc["wrong_eng"].append((t, we, eng))
            for f in c["protected_facts"]:
                sc["facts"][f] = f in out
            res["cases"].append(sc)
            print(f"  {c['id']}  fixed {sum(sc['fix'].values())}/{len(sc['fix'])}  "
                  f"terms {sum(sc['terms'].values())}/{len(sc['terms'])}  "
                  f"facts {sum(sc['facts'].values())}/{len(sc['facts'])}  "
                  f"fin={sc['finish']} len x{sc['len_ratio']}"
                  + (f"  RAMBLE:{sc['invented_beds']}" if sc['invented_beds'] else ""), flush=True)
    finally:
        stop(p)
    return res

MODELS = [("gemma4-26B-A4B-qat", "/root/models/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"),
          ("medgemma-27B",       "/root/models/medgemma-27b-it-Q4_K_M.gguf"),
          ("gemma3-27B",         "/root/models/gemma-3-27b-it-Q4_K_M.gguf")]
ALL = {t: run(t, m) for t, m in MODELS}
json.dump(ALL, open("/root/hv_results.json","w"), ensure_ascii=False, indent=1)

try:
    from opencc import OpenCC
    try: cc = OpenCC("s2t")
    except Exception: cc = OpenCC("s2t.json")
except Exception: cc = None

print("\n================ SUMMARY ================")
hdr = f"{'metric':34}" + "".join(f"{t:>22}" for t, _ in MODELS)
print(hdr); print("-"*len(hdr))
def row(name, fn):
    print(f"{name:34}" + "".join(f"{fn(ALL[t]):>22}" for t, _ in MODELS))

for cls, label in (("A","A garbled (should fix)"),("B","B plausible (needs reasoning)"),("C","C undetectable (ceiling)")):
    def f(r, cls=cls):
        tot=ok=0
        for c in r["cases"]:
            for k,v in c["fix"].items():
                if k.startswith(cls+":"): tot+=1; ok+=v
        return f"{ok}/{tot} = {ok/tot*100:.0f}%" if tot else "-"
    row(label, f)
row("term annotation", lambda r: (lambda o,t: f"{o}/{t} = {o/t*100:.0f}%")(
    sum(sum(c["terms"].values()) for c in r["cases"]), sum(len(c["terms"]) for c in r["cases"])))
row("wrong English on term", lambda r: str(sum(len(c["wrong_eng"]) for c in r["cases"])))
row("fact preservation", lambda r: (lambda o,t: f"{o}/{t} = {o/t*100:.0f}%")(
    sum(sum(c["facts"].values()) for c in r["cases"]), sum(len(c["facts"]) for c in r["cases"])))
if cc:
    row("responses w/ Simplified", lambda r: str(sum(1 for c in r["cases"] if cc.convert(c["out"])!=c["out"])) + f"/{len(r['cases'])}")
row("invented bed IDs (ramble)", lambda r: str(sum(len(c["invented_beds"]) for c in r["cases"])))
row("finish=stop/length", lambda r: f"{sum(1 for f in r.get('finish',[]) if f=='stop')}/{sum(1 for f in r.get('finish',[]) if f=='length')}")
row("output/input len (mean)", lambda r: f"{sum(c['len_ratio'] for c in r['cases'])/len(r['cases']):.2f}")
row("decode tok/s (mean)", lambda r: f"{sum(r['tps'])/max(len(r['tps']),1):.1f}")
print("\nHV_DONE")
