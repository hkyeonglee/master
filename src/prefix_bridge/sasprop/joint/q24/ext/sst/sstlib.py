"""SST(TIGER backbone) 공용 부품(sstlib.py): 산출물 읽기·assert, 가변 길이 이력 토큰화, 어휘 확장 모형.
- 산출물: build_sst.py가 만든 <dir>/sst_art.json(기본 q24/ext/sst/data/<DS>/sst_art.json, 환경변수 SST_ART로 교체 — 양성 대조 전용).
- 이력 토큰화: 상품마다 가변 길이(1~4) token 열(IST 병합 적용)을 이어 붙인다. 최대 이력 20 상품 자르기는 토큰화 전에 한다(build_split의 e[3] = hist[-20:]).
- 목표(디코더)·트라이·빔은 고정 4코드 SID 그대로(이 모듈은 출력 쪽을 건드리지 않는다).
- 모형: lib20.build("A0")(= 표준 TIGER std와 state_dict·logit 차 0) + 입출력 공유 embedding 표에 병합 token n_merge행 추가
  (resize_token_embeddings로 tie 유지, 새 행은 T5 기본 초기화 N(0, initializer_factor²)를 시드 고정 생성기로). n_merge = 0이면 A0 그대로."""
import hashlib, json, os, sys
import torch

SST_DIR = os.path.dirname(os.path.abspath(__file__))
Q24 = os.path.dirname(os.path.dirname(SST_DIR))
sys.path.insert(0, os.path.join(os.path.dirname(Q24), "q20"))
import lib20 as L20  # noqa: E402


def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()


def art_path(C): return os.environ.get("SST_ART") or f"{SST_DIR}/data/{C.DS}/sst_art.json"


def load_art(C, path=None):
    """산출물을 읽고 데이터 동일성을 assert한다: 데이터셋, 실제로 읽힌 SID 인덱스 sha256 = 산출물 기록 = expected_hashes, inter sha256."""
    path = path or art_path(C); art = json.load(open(path)); art["_path"] = os.path.abspath(path); art["_sha256"] = sha(path)
    EH = {r["ds"]: r for r in map(json.loads, open(f"{Q24}/expected_hashes.jsonl"))}[C.DS]
    ip = os.environ.get("INDEX") or C.SPEC["inputs"]["index"]
    assert art["ds"] == C.DS, (art["ds"], C.DS)
    assert sha(ip) == EH["sha256"] == art["index_sha256"], ("SID 인덱스 불일치(tune7 경유 필요)", ip)
    assert sha(C.SPEC["inputs"]["inter"]) == EH["inter_sha256"] == art["inter_sha256"], "inter 파일 불일치"
    art["IT"] = {int(k): list(v) for k, v in art["item_tokens"].items()}
    V0 = C.T.vocab_size(); assert art["n_base_vocab"] == V0 and art["vocab_size"] == V0 + art["n_merge"]
    for i, toks in art["IT"].items():
        assert 1 <= len(toks) <= 4 and all(0 < t < art["vocab_size"] for t in toks)
    return art


def check_codes(art, codes):
    """병합 token을 펼치면 C.load가 읽은 고정 SID와 같아야 한다(병합 0개면 token 열이 고정 SID와 동일)."""
    V0 = art["n_base_vocab"]; exp = {}
    for j, nm in enumerate(art["merge_tokens"]):
        body = nm[3:-1].split("_"); exp[V0 + j] = [2 + 256 * "abcd".index(p[0]) + int(p[1:]) for p in body]
    for i, c in codes.items():
        flat = [u for t in art["IT"][i] for u in (exp[t] if t >= V0 else [t])]
        assert flat == [2 + 256 * l + int(v) for l, v in enumerate(c)], (i, art["IT"][i], c)
        if art["n_merge"] == 0: assert art["IT"][i] == flat


def toks(art, hist):
    assert len(hist) <= 20; IT = art["IT"]; return [t for i in hist for t in IT[i]]


def retok(ex, art):
    """build_split 예 (u, 고정 4token 열, 목표, 이력 상품[-20:]) → 같은 예의 가변 길이 판(이력 token 열만 바뀜)."""
    return [(e[0], toks(art, e[3]), e[2], e[3]) for e in ex]


def mk_sst(art, u, hist, B_):
    """eval24/lib11.mk의 가변 길이 판: 이력 20 상품 자르기 → 상품별 가변 길이 token 열."""
    hist = list(hist)[-20:]; return (u, toks(art, hist), B_, hist)


def aug_examples(art, inter):
    """BCA 증강 예 (u, 가변 길이 이력 token, 목표 상품, 이력 상품). 학습 시점에 누수를 다시 assert: 이력·목표 = 같은 사용자 s[:-2]의 연속 구간."""
    out = []
    for u, hist, tgt, ri in art["aug"]:
        p = inter[u][:-2]; hs = ri - len(hist)
        assert 0 <= hs and ri < len(p) and p[hs:ri] == hist and p[ri] == tgt, ("증강 예가 s[:-2] 밖", u, hist, tgt, ri)
        out.append((u, toks(art, hist), tgt, list(hist)))
    return out


def build_model(seed, dev, C, n_merge):
    m = L20.build("A0", seed, dev, C)
    if n_merge > 0:
        b = m.base; V0 = b.shared.weight.shape[0]; assert V0 == C.T.vocab_size()
        b.resize_token_embeddings(V0 + n_merge, mean_resizing=False)
        g = torch.Generator().manual_seed(seed * 7919 + 41)
        with torch.no_grad(): b.shared.weight[V0:] = (torch.randn(n_merge, b.config.d_model, generator=g) * float(b.config.initializer_factor)).to(b.shared.weight)
        assert b.shared.weight.shape[0] == V0 + n_merge and b.config.vocab_size == V0 + n_merge
        assert b.lm_head.weight is b.shared.weight and b.encoder.embed_tokens.weight is b.shared.weight and b.decoder.embed_tokens.weight is b.shared.weight
    assert m.emb_matrix() is m.base.shared.weight
    m.arch = "SST"; m.n_merge = n_merge; return m
