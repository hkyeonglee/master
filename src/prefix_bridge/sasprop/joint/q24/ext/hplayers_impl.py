"""q24 encoder 층 배분 변형(12-14, 사용자 지시). encoder 총 4층을 유지한 채 IPE(intra-item)·ICE(inter-item) 블록 수만 바꾼다. 기본 HP = 2-2. lib20.py 미수정(외부 모듈 훅 X_<이름>).
- hp13 (IPE 1, ICE 3): HP에서 intra 둘째 블록 제거, inter에 같은 보조 시드 T5의 셋째 블록 추가.
- hp31 (IPE 3, ICE 1): HP에서 intra에 같은 시드 T5의 셋째 블록 추가, inter 둘째 블록 제거.
- hp40 (IPE 4, ICE 0): HPxp(ICE 없음 + 상품 역순 위치 embedding)에 intra 셋째·넷째 블록 추가. 기존 'ICE 제거'(2-0)의 깊이 통제판.
- hp04 (IPE 0, ICE 4): HPm(IPE 없음: 코드 memory = 입력 token 표현, 상품 요약 = 코드 4개 평균)에 inter 셋째·넷째 블록 추가. 기존 'IPE 제거'(0-2)의 깊이 통제판.
추가 블록은 lib20과 같은 생성 호출(C.T.make_model, 시드 seed / seed+15485863)의 뒤쪽 블록이라 앞 블록 초기값은 HP와 같다. decoder·HCA·손실·학습 설정은 HP와 같다."""
import torch


def build_var(kind, seed, dev, C):
    import lib20
    ni, nc = {"hp13": (1, 3), "hp31": (3, 1), "hp40": (4, 0), "hp04": (0, 4)}[kind]
    m = lib20.build({"hp40": "HPxp", "hp04": "HPm"}.get(kind, "HP"), seed, dev, C); rs = torch.get_rng_state()
    full_i = C.T.make_model(C.CONFIG_JSON, seed=seed).encoder.block; full_c = C.T.make_model(C.CONFIG_JSON, seed=seed + 15485863).encoder.block
    while len(m.intra) > ni: del m.intra[len(m.intra) - 1]
    while len(m.inter) > nc: del m.inter[len(m.inter) - 1]
    for k in range(len(m.intra), ni): m.intra.append(full_i[k])
    for k in range(len(m.inter), nc): m.inter.append(full_c[k])
    assert len(m.intra) == ni and len(m.inter) == nc and m.intra is m.base.encoder.block
    torch.set_rng_state(rs); m.hplayers = (ni, nc); return m.to(dev)
