"""q24 LETTER-TIGER 평가 보조 모듈(lib_letter.py). 공유 파일(joint.py, q*/lib*.py, eval24.py)은 고치지 않고 읽기만 한다.
1) letter_head_src: joint.py 머리(데이터·트라이 구성)를 문자열로 읽어 두 곳만 바꾼다.
   (가) `assert T4[...] == -1, "SID 중복"` → 같은 4코드 잎에 상품이 여럿이면 잎 번호(T4 값)를 가장 작은 상품 번호(대표 상품)로 둔다.
        상품 번호를 오름차순으로 돌며 처음 쓴 값만 남기므로 대표 = 그 잎 상품 가운데 최소 번호. SID–상품 1:1 색인에서는 원래 코드와 T4가 완전히 같다.
   (나) `dev = torch.device("cuda:0")` → 환경변수 EVDEV(기본 cuda:0). 점검을 CPU에서 돌리기 위한 것이며 기본값은 원래와 같다.
2) dup_tables: 잎 대표 상품 표 REP[v](= v가 속한 잎의 대표 상품), 중복 묶음 GROUPS{대표: 오름차순 상품 목록}(크기 2 이상만), 묶음 크기 GSIZE[v].
3) expand_lists: 지도 판정 SUP_01 8절 7번 조건 2의 고정 규칙.
   "같은 4토큰 경로에 상품이 여럿이면, 그 잎이 빔에서 차지한 순위 자리에 해당 상품 전부를 상품 번호 오름차순으로 펼쳐 넣고 뒤 순위를 민다(목록 길이 상한 K 유지).
    이력 제외는 펼친 뒤 상품 단위로 한다."  → 순서: 빔 점수 내림차순 정렬(lists9와 같은 정렬) → 잎 펼침 → 상한 K로 자름 → 이력 상품 제외.
   SID–상품 1:1이면 펼침은 항등이고 빔 잎 수 ≤ K이므로 결과가 q9/lib9.py lists9 + eval24의 [:K]와 완전히 같다(chk_eval_regress로 확인)."""
import hashlib, json, os
import numpy as np

JOINT = "/data2/home/hklee/ETC/prefix_bridge/sasprop/joint/joint.py"
_DUP_OLD = 'for v in range(N): assert T4[p3[v], I[v, 3]] == -1, "SID 중복"; T4[p3[v], I[v, 3]] = v'
_DUP_NEW = 'for v in range(N): T4[p3[v], I[v, 3]] = v if T4[p3[v], I[v, 3]] == -1 else T4[p3[v], I[v, 3]]   # q24 LETTER: 중복 SID 잎 = 최소 상품 번호(대표)'
_DEV_OLD = 'dev = torch.device("cuda:0")'
_DEV_NEW = 'dev = torch.device(os.environ.get("EVDEV", "cuda:0"))'


def letter_head_src():
    src = open(JOINT).read().split('if MODE == "base":')[0]
    for old, new in ((_DUP_OLD, _DUP_NEW), (_DEV_OLD, _DEV_NEW)):
        assert src.count(old) == 1, ("joint.py 머리가 예상과 다름", old)
        src = src.replace(old, new)
    return src


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def dup_tables(I, T4, p3):
    """I [N,4] 코드, T4 [n3,CB] 잎 → 대표 상품, p3 [N] 셋째 접두사 번호. 반환 REP [N], GROUPS {대표: [상품 오름차순]}, GSIZE [N]."""
    N = I.shape[0]; REP = np.array([int(T4[p3[v], I[v, 3]]) for v in range(N)], np.int64)
    assert (REP <= np.arange(N)).all() and (REP[REP] == REP).all(), "대표 상품 표 불일치"
    G = {}
    for v in range(N): G.setdefault(int(REP[v]), []).append(v)
    GROUPS = {r: sorted(vs) for r, vs in G.items() if len(vs) > 1}
    for r, vs in GROUPS.items(): assert vs[0] == r and all(tuple(I[v]) == tuple(I[r]) for v in vs), "중복 묶음 구성 오류"
    GSIZE = np.ones(N, np.int64)
    for r, vs in GROUPS.items(): GSIZE[vs] = len(vs)
    return REP, GROUPS, GSIZE


def dup_stats(GROUPS, N):
    return {"n_items": int(N), "n_dup_groups": len(GROUPS), "n_dup_items": int(sum(len(v) for v in GROUPS.values())),
            "max_group_size": int(max([len(v) for v in GROUPS.values()] or [1])), "groups": {str(r): v for r, v in sorted(GROUPS.items())}}


def expand_lists(itm, sc, val, HS, K, GROUPS):
    """itm [Bn,B] 잎 대표 상품(beam9의 items), sc [Bn,B] 점수, val [Bn,B] 유효, HS = 사례별 이력 상품 집합.
    반환: 사례별 (최종 목록 [(상품, 점수)], 펼친 뒤 K로 자른 목록 길이, 펼친 전체 길이, 대안 순서(펼침→제외→자름) 목록의 상품 번호)."""
    import torch
    NI = float("-inf")
    od = torch.where(val, sc, torch.full_like(sc, NI)).argsort(1, descending=True).cpu().numpy(); it_ = itm.cpu().numpy(); v_ = val.cpu().numpy(); s_ = sc.cpu().numpy()   # lists9와 같은 정렬
    out = []
    for r in range(len(HS)):
        ex = []
        for j in od[r]:
            if not v_[r][j]: continue
            rep = int(it_[r][j]); sj = float(s_[r][j])
            for v in GROUPS.get(rep, (rep,)): ex.append((v, sj))
        cap = ex[:K]; fin = [(v, s) for v, s in cap if v not in HS[r]]
        alt = [v for v, _ in ex if v not in HS[r]][:K]
        out.append((fin, len(cap), len(ex), alt))
    return out


def load_registry(path, ds):
    if not os.path.exists(path): return None
    rows = [json.loads(l) for l in open(path) if l.strip()]
    rows = [r for r in rows if r["ds"] == ds]
    assert len(rows) <= 1, ("등록 중복", ds, path)
    return rows[0] if rows else None
