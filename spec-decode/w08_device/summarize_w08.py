# W08 · 기기 1대 결과 요약: 조교 2종(0.6B, 1.7B) 예측 vs 실측 (표준 라이브러리만)
#   python3 summarize_w08.py <저장폴더>   → 화면 출력 (run_w08.sh 가 summary_w08.md 로 저장)
# 정의는 W05·W07 과 같다
#   speedup = SD decode tok/s ÷ 같은 블록 앞뒤 vanilla decode tok/s 평균 (TTFT 제외), 드리프트로 다시 잰 블록은 다시 잰 쪽
#   α = 문장별 수락 ÷ (수락 + 거절) 평균, τ = 문장별 (새 토큰 − 1) ÷ 라운드 평균, CI = 문장 bootstrap 5,000회 95%
#   비용 예측 = 실측 τ ÷ (γ·실측 c + 실측 r(γ+1))  ← 식 모양 확인용 중간값
# W08 추가: 위치별 승인률 = i번째 제안 글자까지 간 횟수 중 i번째가 수락된 비율 (sd.py 라운드 로그로 계산)
#   라운드 로그 (시작 위치, 수락 n, 거절 여부): 거절이면 1..n 수락 + n+1 거절, 거절 없이 n = γ 면 전부 수락,
#   거절 없이 n < γ 면 EOS 로 끝난 라운드 → 1..n 만 센다
import csv
import json
import os
import random
import statistics
import sys
from pathlib import Path

GAMMAS = range(1, 9)
PAIR = ("en", "ko")  # main() 에서 DIR 로 바꾼다


def boot(xs, n=5000, seed=0):
    rnd = random.Random(seed)
    ms = sorted(statistics.fmean(rnd.choices(xs, k=len(xs))) for _ in range(n))
    return ms[int(0.025 * n)], ms[int(0.975 * n) - 1]


def load_json(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def best_attempts(keys):
    """(sid, attempt) 들 중 sid 마다 가장 나중 attempt"""
    best = {}
    for sid, a in keys:
        best[sid] = max(best.get(sid, a), a)
    return best


def measured(csv_path):
    rows = [r for r in csv.DictReader(open(csv_path, encoding="utf-8")) if (r["src"], r["tgt"]) == PAIR]
    best = best_attempts({(r["sid"], int(r["attempt"])) for r in rows})
    conds, drifts = {}, []
    blocks = {}
    for r in rows:
        if int(r["attempt"]) == best[r["sid"]]:
            blocks.setdefault(r["sid"], []).append(r)
    for sid, rs in blocks.items():
        v0 = float(next(r["decode_tps"] for r in rs if r["draft"] == "vanilla"))
        v1 = float(next(r["decode_tps"] for r in rs if r["draft"] == "vanilla_after"))
        drifts.append(abs(v1 / v0 - 1))
        for r in rs:
            if r["draft"].startswith("vanilla"):
                continue
            c = conds.setdefault(int(r["gamma"]), dict(sp=[], tau=[], alpha=[], same=0, n=0))
            c["sp"].append(float(r["decode_tps"]) / ((v0 + v1) / 2))
            A, R, J = int(r["accepted"]), int(r["rounds"]), int(r["rejects"])
            c["tau"].append((int(r["n_new"]) - 1) / R)
            if A + J:
                c["alpha"].append(A / (A + J))
            c["same"] += r["same"] == "True"
            c["n"] += 1
    n_redo = sum(1 for a in best.values() if a > 0)
    return conds, drifts, n_redo, len(blocks)


def positions(jsonl_path):
    """γ → [i번째 위치 수락 비율 (i = 1..γ)], 그리고 γ → 위치마다 도달 횟수"""
    rows = [json.loads(l) for l in open(jsonl_path, encoding="utf-8")]
    rows = [r for r in rows if (r["src"], r["tgt"]) == PAIR and not r["draft"].startswith("vanilla")]
    best = best_attempts({(r["sid"], r["attempt"]) for r in rows})
    res = {}
    for r in rows:
        if r["attempt"] != best[r["sid"]]:
            continue
        g = int(r["gamma"])
        reach, acc = res.setdefault(g, ([0] * g, [0] * g))
        for _, n, rej in r["log"]:
            seen = min(n + 1, g) if rej else n  # 거절이면 n+1 번째까지 봤다. 거절 없으면 n 번째까지 (EOS 라운드 포함)
            for i in range(seen):
                reach[i] += 1
                acc[i] += i < n
    return {g: ([a / m if m else float("nan") for a, m in zip(acc, reach)], reach) for g, (reach, acc) in res.items()}


def main():
    out = Path(sys.argv[1])
    pred = load_json(out / "prediction.json")
    costs = load_json(out / "costs_clean.json")
    diag = load_json(out / "diag_k.json")
    env = load_json(out / "env_card.json") or {}
    global PAIR
    dr = os.environ.get("DIR") or (pred or {}).get("dir") or "en-ko"
    PAIR = tuple(dr.split("-"))
    DT, ARW = dr.replace("-", ""), dr.replace("-", "→")
    preds = pred["predictions"] if pred else {}
    drafts = list(preds) or sorted({p.stem.split(f"w08_{DT}_")[-1] for p in out.glob(f"online_w08_{DT}_*.csv")})
    print(f"# W08 결과 · {pred.get('device') if pred else out.name} · {ARW}\n")
    if pred:
        print(f"GPU {pred.get('gpu')} · CPU {pred.get('cpu')} · 예측 작성 {pred['created_kst']} · α 고정 {pred['inputs']['alpha']}\n")

    cm = None
    if costs:
        cc = costs["clean"]["ctx_en"]
        t1 = cc["target"]["1"]
        cm = dict(T_t=t1 * 1e3, T_d={d: cc["drafts"][d] * 1e3 for d in cc["drafts"]}, c={d: cc["drafts"][d] / t1 for d in cc["drafts"]},
                  r={int(k): v / t1 for k, v in cc["target"].items()}, drift=abs(cc["target_again_1"] / t1 - 1))
        print("## 1토큰 시간 · c (ctx_en, lang.py costs)\n")
        print("| 식 | 값 | 예측 | 실측 | 오차 |\n|---|---|---:|---:|---:|")
        for tag in ("v1", "v2"):
            if not preds:
                break
            pt = preds[drafts[0]][tag]["target"]["T_ms"]
            print(f"| {tag} | 교수 8B T_step (ms) | {pt:.3f} | {cm['T_t']:.3f} | {(pt / cm['T_t'] - 1) * 100:+.1f}% |")
            for d in drafts:
                if d not in cm["c"]:
                    continue
                pp = preds[d][tag]
                for lab, pk, mk in ((f"조교 {d} T_step (ms)", pp["draft"]["T_ms"], cm["T_d"][d]), (f"c ({d})", pp["c"], cm["c"][d])):
                    print(f"| {tag} | {lab} | {pk:.3f} | {mk:.3f} | {(pk / mk - 1) * 100:+.1f}% |")
        flag = "  ⚠️ 10% 초과 → 비용 재측정" if cm["drift"] > 0.10 else ""
        print(f"\n비용 측정 target 앞뒤 차이 {cm['drift'] * 100:.1f}%{flag}\n")

    overview = []
    for d in drafts:
        f = out / f"online_w08_{DT}_{d}.csv"
        if not f.exists():
            print(f"## 조교 {d}: SD 결과 없음\n")
            continue
        conds, drifts, n_redo, n_sent = measured(f)
        PV = [(t, preds[d][t]) for t in ("v1", "v2")] if d in preds else []
        print(f"## 조교 {d} · SD ({ARW}, 문장 {n_sent}개, 다시 잰 블록 {n_redo}개, vanilla 앞뒤 차이 최대 {max(drifts) * 100:.1f}%)\n")
        print("| γ | " + "".join(f"{t} 예측 S | {t} 오차 | " for t, _ in PV) + "실측 S [95% CI] | 식 모양 (실측 τ·c·r) | α | τ | SD=vanilla 출력 |")
        print("|---:|" + "---:|---:|" * len(PV) + "---:|---:|---:|---:|---:|")
        best_m, smax_m, alphas = None, -1, []
        for g in sorted(conds):
            c = conds[g]
            sp = statistics.fmean(c["sp"]); lo, hi = boot(c["sp"])
            tau = statistics.fmean(c["tau"]); alpha = statistics.fmean(c["alpha"]) if c["alpha"] else float("nan")
            alphas.append(alpha)
            cp = "—"
            if cm and d in cm["c"] and g + 1 in cm["r"]:
                s_shape = tau / (g * cm["c"][d] + cm["r"][g + 1])
                cp = f"{s_shape:.3f} ({(s_shape / sp - 1) * 100:+.1f}%)"
            pcols = ""
            for _, pp in PV:
                ps = pp["S"].get(str(g), {}).get("S")  # JSON 키는 문자열
                pcols += f"{ps:.3f} | {(ps / sp - 1) * 100:+.1f}% | " if ps else "— | — | "
            print(f"| {g} | {pcols}{sp:.3f} [{lo:.3f}, {hi:.3f}] | {cp} | {alpha:.3f} | {tau:.3f} | {c['same']}/{c['n']} |")
            if sp > smax_m:
                best_m, smax_m = g, sp
        dm1, dm11 = ("켜기" if smax_m > 1 else "끄기"), ("켜기" if smax_m > 1.1 else "끄기")
        print(f"\n실측: 가장 좋은 γ = {best_m}, 최고 S = {smax_m:.3f} → {dm1} (S > 1) / {dm11} (S > 1.1)\n")
        sps = {g: statistics.fmean(conds[g]["sp"]) for g in conds}
        if 1 in sps and best_m != min(sps) and best_m != max(sps):
            print(f"곡선 모양: γ1 {sps[1]:.3f} → γ{best_m} {smax_m:.3f} ({(smax_m / sps[1] - 1) * 100:+.1f}%) → γ{max(sps)} {sps[max(sps)]:.3f} — 올라갔다 내려감\n")
        else:
            print(f"곡선 모양: 가장 좋은 γ 가 양 끝(γ{best_m}) — 올라갔다 내려가는 모양 아님\n")
        if PV:
            print("| 식 | 비교 | 예측 | 실측 | 일치 |\n|---|---|---|---|---|")
            for tag, pp in PV:
                print(f"| {tag} | 켤지 말지 (S > 1) | {pp['decision_S_gt_1']} | {dm1} | {'✅' if pp['decision_S_gt_1'] == dm1 else '❌'} |")
                print(f"| {tag} | 켤지 말지 (S > 1.1) | {pp['decision_S_gt_1_1']} | {dm11} | {'✅' if pp['decision_S_gt_1_1'] == dm11 else '❌'} |")
                print(f"| {tag} | 가장 좋은 γ | {pp['best_gamma']} | {best_m} | {'✅' if pp['best_gamma'] == best_m else '❌'} |")
                print(f"| {tag} | 최고 S | {pp['S_max']:.3f} | {smax_m:.3f} | {(pp['S_max'] / smax_m - 1) * 100:+.1f}% |")
            print()
        pj = out / f"online_out_w08_{DT}_{d}.jsonl"
        if pj.exists():
            pos = positions(pj)
            gmax = max(pos)
            print(f"### 조교 {d} · 위치별 승인률 (i번째 제안 글자까지 갔을 때 수락된 비율)\n")
            print("| γ | " + " | ".join(f"{i}번째" for i in range(1, gmax + 1)) + " |")
            print("|---:|" + "---:|" * gmax)
            for g in sorted(pos):
                rates, reach = pos[g]
                cells = [f"{x:.2f} ({m})" if m else "—" for x, m in zip(rates, reach)] + [""] * (gmax - g)
                print(f"| {g} | " + " | ".join(cells) + " |")
            print("\n괄호 = 그 위치까지 간 횟수. 위치가 뒤로 갈수록 승인률이 일정하면 식의 τ 가정(위치마다 같은 α)이 맞다는 뜻\n")
        overview.append((d, statistics.fmean(a for a in alphas if a == a) if alphas else float("nan"),
                         cm["c"].get(d) if cm else None, best_m, smax_m, dm1,
                         {t: (pp["best_gamma"], pp["S_max"], pp["decision_S_gt_1"]) for t, pp in PV}))

    if overview:
        print("## 조교 비교\n")
        print("| 조교 | α 실측 (γ 평균) | α 고정값 | c 실측 | 실측 최고 S (γ) | 실측 판정 | v1 예측 최고 S (γ) · 판정 | v2 예측 최고 S (γ) · 판정 |")
        print("|---|---:|---:|---:|---|---|---|---|")
        for d, a, c, bg, sm, dm, pv in overview:
            af = preds.get(d, {}).get("alpha", "—")
            cells = [f"{pv[t][1]:.3f} ({pv[t][0]}) · {pv[t][2]}" if t in pv else "—" for t in ("v1", "v2")]
            print(f"| {d} | {a:.3f} | {af} | {c:.3f} | {sm:.3f} ({bg}) | {dm} | " + " | ".join(cells) + " |" if c is not None else
                  f"| {d} | {a:.3f} | {af} | — | {sm:.3f} ({bg}) | {dm} | " + " | ".join(cells) + " |")
        print("\nv2 보정 상수는 RTX 4090 · i7-12700K · 조교 0.6B 에서 정했다 → 그 조합은 v2 검증이 아니다. 1.7B 에 v2 를 쓰는 것은 확장이다.")

    if diag:
        print("\n## 진단 (SD 실측 뒤, ctx_en)\n")
        print("| 모델 | 층 | 1토큰 (ms) | 커널 수 K | GPU 계산 (ms) | GPU 계산 비율 | 1토큰÷K (µs) | GPU 사용률 |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for n, v in diag["models"].items():
            print(f"| {n} | {v['layers']} | {v['wall_ms']} | {v['launches_per_fwd']} | {v['gpu_busy_ms']} | {v['gpu_busy_ratio'] * 100:.0f}% | {v['us_per_launch_wall']} | {v['gpu_util']}% |")
        if pred:
            print(f"\n예측에 쓴 K = {pred['inputs']['K']} ({pred['inputs']['K_source']}), 직접 잰 d = {pred['inputs']['d_us']} µs, BW = {pred['inputs']['BW_GBps']} GB/s")
    if env:
        print(f"\n환경: torch {env.get('torch')} · transformers {env.get('transformers')} · 드라이버 {(env.get('gpu', '').split(',') + ['', '', ''])[2].strip()} · CPU 보임 {env.get('cpu_visible_to_container')}")


if __name__ == "__main__":
    main()
