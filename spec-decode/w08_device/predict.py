# W08 · 실측 전에 판정식으로 예측을 적는다 — 조교 2종(0.6B, 1.7B). 식은 W07 과 같다 (v1·v2, 상수 고정)
#   python predict.py <저장폴더>   → <저장폴더>/prediction.json, prediction.md
# 입력 (모두 같은 폴더): env_card.json(BW), d_bench.json(d), r_only.json(r), model_bytes.json(B), k_count.json(K)
#   K: k_count.py 가 예측 전에 센 1토큰 커널 수 (시간 정보 아님). 8B·0.6B 는 W05·W07 값(2,038 / 1,590)과 같은지 확인만 한다
#   α: 조교별 고정값. W04 M5 Pro en→ko 같은 12문장 greedy 실측 평균
#        0.6B 0.615 (W04·W05 γ2 ≈ 0.605, γ4 ≈ 0.625, W07 과 같은 값)
#        1.7B 0.740 (W04 online_w04_enko.csv: γ2 0.735, γ4 0.745)
#      en→de (DIR=en-de, 곡선 확인용 추가 실험): W04 M5 Pro online_w04_ende.csv 같은 12문장
#        0.6B 0.745 (γ3 0.739, γ6 0.750), 1.7B 0.830 (γ3 0.828, γ6 0.831)
#      α 는 모델·데이터가 정하는 값이라 기기와 무관하다 (W07 CUDA 5대 실측 0.619~0.627). 바꾸려면 ALPHA_06 / ALPHA_17, 이유를 노션에
#
#   T_step ≈ max(K × d, B ÷ BW)
#   c      = T_step(draft) ÷ T_step(target)
#   τ(γ)   = (1 − α^(γ+1)) ÷ (1 − α)
#   S(γ)   = τ(γ) ÷ (γ × c + r(γ+1))
#   판정   : 모든 γ에서 S < 1 → 끄기, 아니면 S 최대 γ 로 켜기 (S > 1.1 기준도 함께 적는다)
#
#   v1 기존 식   T_step ≈ max(K × d, B ÷ BW)
#   v2 보정 식   T_step ≈ max(K × d × 2.16, B ÷ (BW × 0.870))   ← W07(2026-11-27)에 RTX 4090 · i7-12700K · 조교 0.6B 로 정해 고정
#     → 4090 · i7-12700K + 0.6B 조합은 v2 검증에서 뺀다. 1.7B 에 v2 를 쓰는 것은 확장이다 (0.6B 로 만든 상수).
#
# 이미 prediction.json 이 있으면 덮어쓰지 않는다 (실측을 본 뒤 예측을 고치지 않는다). 꼭 다시 써야 하면 FORCE=1.
import hashlib
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

TARGET = "Qwen3-8B"
DRAFTS = os.environ.get("DRAFTS", "Qwen3-0.6B Qwen3-1.7B").split()
DIR = os.environ.get("DIR", "en-ko")
ALPHA_FIXED = {"en-ko": {"Qwen3-0.6B": 0.615, "Qwen3-1.7B": 0.740}, "en-de": {"Qwen3-0.6B": 0.745, "Qwen3-1.7B": 0.830}}
if DIR not in ALPHA_FIXED:
    sys.exit(f"❌ DIR={DIR} 의 고정 α 가 없습니다 (en-ko, en-de 만)")
ALPHAS = {"Qwen3-0.6B": float(os.environ.get("ALPHA_06", ALPHA_FIXED[DIR]["Qwen3-0.6B"])),
          "Qwen3-1.7B": float(os.environ.get("ALPHA_17", ALPHA_FIXED[DIR]["Qwen3-1.7B"]))}
K_KNOWN = {"Qwen3-8B": 2038, "Qwen3-0.6B": 1590}  # W05·W07 CUDA 실측 (같은 torch·transformers)
D_SCALE, BW_EFF = 2.16, 0.870  # v2 보정 상수 (고정. 환경변수로 못 바꾼다)
GAMMAS = range(1, 9)
CTX = "ctx_en"  # en→ko·en→de 모두 영어 원문 문맥 (c·r 은 기기·모델 값)


def t_step(K, d_us, B, bw, d_scale=1.0, bw_eff=1.0):
    tk, tb = K * d_us * d_scale * 1e-6, B / (bw * bw_eff * 1e9)
    return max(tk, tb), tk, tb, "디스패치(K×d)" if tk >= tb else "대역폭(B÷BW)"


def predict(bw, d_us, r, b_t, b_d, alpha, k_t, k_d, d_scale=1.0, bw_eff=1.0):
    Tt, tkt, tbt, bt = t_step(k_t, d_us, b_t, bw, d_scale, bw_eff)
    Td, tkd, tbd, bd = t_step(k_d, d_us, b_d, bw, d_scale, bw_eff)
    c = Td / Tt
    S = {}
    for g in GAMMAS:
        tau = (1 - alpha ** (g + 1)) / (1 - alpha)
        S[g] = dict(tau=round(tau, 4), r=round(r[g + 1], 4), S=round(tau / (g * c + r[g + 1]), 4))
    best = max(GAMMAS, key=lambda g: S[g]["S"])
    smax = S[best]["S"]
    return dict(
        target=dict(T_ms=round(Tt * 1e3, 3), KxD_ms=round(tkt * 1e3, 3), B_over_BW_ms=round(tbt * 1e3, 3), bottleneck=bt),
        draft=dict(T_ms=round(Td * 1e3, 3), KxD_ms=round(tkd * 1e3, 3), B_over_BW_ms=round(tbd * 1e3, 3), bottleneck=bd),
        c=round(c, 4), S=S, best_gamma=best, S_max=smax,
        decision_S_gt_1="켜기" if smax > 1 else "끄기", decision_S_gt_1_1="켜기" if smax > 1.1 else "끄기")


def k_of(kc, name):
    """k_count.json 의 3회 중앙값. 없으면 W05·W07 값 (1.7B 는 없으면 멈춘다)"""
    v = kc.get("models", {}).get(name)
    if v:
        return sorted(v["launches"])[1]
    if name in K_KNOWN:
        return K_KNOWN[name]
    sys.exit(f"❌ {name} 의 커널 수 K 가 없습니다. k_count.py 를 먼저 돌리세요.")


def main():
    out = Path(sys.argv[1])
    dst = out / "prediction.json"
    if dst.exists() and os.environ.get("FORCE") != "1":
        sys.exit(f"❌ {dst} 가 이미 있습니다. 예측은 실측 전에 한 번만 적습니다 (다시 써야 하면 FORCE=1, 그 사실을 노션에 남길 것).")
    env = json.loads((out / "env_card.json").read_text(encoding="utf-8"))
    dj = json.loads((out / "d_bench.json").read_text(encoding="utf-8"))
    rj = json.loads((out / "r_only.json").read_text(encoding="utf-8"))[CTX]
    mb = json.loads((out / "model_bytes.json").read_text(encoding="utf-8"))
    kp = out / "k_count.json"
    kc = json.loads(kp.read_text(encoding="utf-8")) if kp.exists() else {}
    bw, d_us = env["effective_bandwidth_GBps"], dj["d_us"]
    # 흔들린 미니 측정으로 예측을 고정하지 않는다 (W05 5600X: 공유 CPU에서 앞뒤 차이 16~24%)
    if rj["target_again_drift"] > 0.10:
        sys.exit(f"❌ r 측정 앞뒤 차이 {rj['target_again_drift'] * 100:.1f}% > 10%. {out / 'r_only.json'} 을 지우고 prep 을 다시 실행하세요.")
    v = next(iter(dj.get("variants", {}).values()), None)
    if v and v["max_us"] > 1.5 * v["min_us"]:
        sys.exit(f"❌ d 측정 20회 중 최대/최소 = {v['max_us']}/{v['min_us']} µs (1.5배 초과). {out / 'd_bench.json'} 을 지우고 prep 을 다시 실행하세요.")
    r = {int(k): v for k, v in rj["r"].items()}
    K = {n: k_of(kc, n) for n in [TARGET] + DRAFTS}
    k_warn = [f"{n} K {K[n]} (W05·W07 {K_KNOWN[n]})" for n in K_KNOWN if n in K and abs(K[n] / K_KNOWN[n] - 1) > 0.02]
    b_t = mb[TARGET]
    preds = {}
    for dn in DRAFTS:
        args = (bw, d_us, r, b_t, mb[dn], ALPHAS[dn], K[TARGET], K[dn])
        preds[dn] = dict(alpha=ALPHAS[dn], K_draft=K[dn], B_draft_bytes=mb[dn],
                         v1=predict(*args), v2=predict(*args, d_scale=D_SCALE, bw_eff=BW_EFF))
    now = datetime.now(timezone.utc)
    rec = dict(
        created_utc=now.isoformat(timespec="seconds"),
        created_kst=(now + timedelta(hours=9)).strftime("%Y-%m-%d %H:%M KST"),
        device=os.environ.get("DEVICE", ""), dir=DIR, gpu=env.get("gpu_name"), cpu=next((l.split(":", 1)[1].strip() for l in env.get("cpu", "").splitlines() if l.startswith("Model name")), ""),
        inputs=dict(BW_GBps=bw, d_us=d_us, r_ctx=CTX, r=r, r_drift=rj["target_again_drift"], B_target_bytes=b_t, K=K,
                    K_source="k_count.json" if kc else "W05·W07 상수", K_warn=k_warn, alpha=ALPHAS, v2_D_SCALE=D_SCALE, v2_BW_EFF=BW_EFF),
        predictions=preds)
    body = json.dumps(rec, indent=2, ensure_ascii=False)
    sha = hashlib.sha256(body.encode()).hexdigest()

    L = [f"# W08 예측 · {rec['device'] or rec['gpu']} · {DIR.replace('-', '→')}  ({rec['created_kst']})", "",
         f"sha256(prediction.json) = `{sha[:16]}`  — 실측 뒤 이 값이 그대로면 예측을 고치지 않았다는 뜻", "",
         "## 기기 값 (실측 전 미니 측정)", "",
         "| BW (GB/s) | d (µs) | r(2) | r(5) | r(9) | B 교수 8B (GB) | K 교수 8B |", "|---:|---:|---:|---:|---:|---:|---:|",
         f"| {bw} | {d_us} | {r[2]:.3f} | {r[5]:.3f} | {r[9]:.3f} | {b_t / 1e9:.2f} | {K[TARGET]} |", "",
         "| 조교 | B (GB) | K | α (고정) |", "|---|---:|---:|---:|"]
    L += [f"| {dn} | {mb[dn] / 1e9:.2f} | {K[dn]} | {ALPHAS[dn]} |" for dn in DRAFTS]
    if k_warn:
        L += ["", "⚠️ K 가 W05·W07 값과 2% 넘게 다름: " + ", ".join(k_warn)]
    L += ["", "## 1토큰 시간 예측 (v1 기존 식 / v2 보정 식)", "",
          "| 식 | 모델 | K×d (ms) | B÷BW (ms) | 예측 T_step (ms) | 병목 |", "|---|---|---:|---:|---:|---|"]
    for tag in ("v1", "v2"):
        pp = preds[DRAFTS[0]][tag]["target"]
        L.append(f"| {tag} | 교수 {TARGET} | {pp['KxD_ms']} | {pp['B_over_BW_ms']} | **{pp['T_ms']}** | {pp['bottleneck']} |")
        for dn in DRAFTS:
            v = preds[dn][tag]["draft"]
            L.append(f"| {tag} | 조교 {dn} | {v['KxD_ms']} | {v['B_over_BW_ms']} | **{v['T_ms']}** | {v['bottleneck']} |")
    L += ["", f"v2 보정 상수: d × {D_SCALE}, BW × {BW_EFF} (RTX 4090 · i7-12700K · 조교 0.6B 에서 정해 고정)", "",
          "## c 예측", "", "| 조교 | v1 | v2 |", "|---|---:|---:|"]
    L += [f"| {dn} | {preds[dn]['v1']['c']:.3f} | {preds[dn]['v2']['c']:.3f} |" for dn in DRAFTS]
    L += ["", "## γ별 S 예측", "", "| 조교 | 식 | " + " | ".join(f"γ{g}" for g in GAMMAS) + " |", "|---|---|" + "---:|" * len(GAMMAS)]
    for dn in DRAFTS:
        for tag in ("v1", "v2"):
            L.append(f"| {dn} | {tag} | " + " | ".join(f"{preds[dn][tag]['S'][g]['S']:.3f}" for g in GAMMAS) + " |")
    L += ["", "## 판정 예측", "", "| 조교 | 식 | S > 1 | S > 1.1 | 가장 좋은 γ | 최고 S |", "|---|---|---|---|---:|---:|"]
    for dn in DRAFTS:
        for tag in ("v1", "v2"):
            pp = preds[dn][tag]
            L.append(f"| {dn} | {tag} | {pp['decision_S_gt_1']} | {pp['decision_S_gt_1_1']} | {pp['best_gamma']} | {pp['S_max']:.3f} |")
    (out / "prediction.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    dst.write_text(body, encoding="utf-8")  # 표를 다 만든 뒤에 쓴다 (중간에 실패하면 예측 파일이 남지 않게)
    print("\n".join(L))


if __name__ == "__main__":
    main()
