# W08 · 예측 전에 1토큰당 커널 수 K 를 센다 (spec-decode 폴더에서 실행)
#   SD_DEVICE=cuda .venv/bin/python k_count.py <저장폴더> [모델 ...]   → <저장폴더>/k_count.json
# 왜: 조교 1.7B 의 K 는 W05·W07 에 값이 없다. K 는 모델 구조와 torch·transformers 가 정하는 개수라
#     시간 정보가 아니다 → 예측 전에 세도 예측을 흐리지 않는다. 화면과 파일에 커널 수·층 수만 남긴다 (시간은 남기지 않음).
# 방법은 diag_k.py 와 같다 (torch.profiler 의 LaunchKernel 횟수, ctx_en 문맥, 1토큰 forward).
import json
import random
import sys
from pathlib import Path

import torch

import diag_k  # noqa: E402  (같은 폴더. diag_k 가 sys.path 에 spec-decode 를 넣는다)
from diag_k import lang, profile_one  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

DEFAULT = ["Qwen3-8B", "Qwen3-0.6B", "Qwen3-1.7B"]


def main():
    out = Path(sys.argv[1])
    names = sys.argv[2:] or DEFAULT
    tok = AutoTokenizer.from_pretrained("models/Qwen3-8B")
    _, sents = lang.rows_with_prompts(out, tok)
    sid0 = sorted(random.Random(1).sample(sorted(sents), 20))[0]
    ctx = lang.encode(tok, lang.prompt("en", "ko", sents[sid0]["en"]))
    res = dict(ctx="ctx_en", ctx_len=len(ctx), models={})
    for name in names:
        m = lang.load_model(f"models/{name}")
        counts = [profile_one(m, ctx)[0] for _ in range(3)]  # 시간(두 번째 값)은 버린다
        res["models"][name] = dict(layers=m.config.num_hidden_layers, hidden=m.config.hidden_size, launches=counts)
        print(f"{name:12s} 층 {m.config.num_hidden_layers} · hidden {m.config.hidden_size} · 1토큰 커널 수 {counts}", flush=True)
        del m
        torch.cuda.empty_cache()
    (out / "k_count.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
