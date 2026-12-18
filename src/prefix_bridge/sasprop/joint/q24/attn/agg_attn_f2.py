"""attn24 결과 집계: 데이터셋별 3시드 평균 ± 표준편차(시드 사이). 이력 아이템 2개 이상 사례만(다른 아이템이 있어야 비중이 정의됨). 출력 attn/SUMMARY_F2.json + 표(표준 출력)."""
import json, glob, numpy as np
Q = "/data2/home/hklee/ETC/prefix_bridge/sasprop/joint/q24/attn"; OUTD = "out_F2"; DS = {"Beauty": "BeautyRaw2014", "Toys": "ToysRaw2014", "Sports": "SportsRaw2014"}
def ms(v): v = np.array(v, float); return v.mean(0), v.std(0, ddof=1) if len(v) > 1 else v.std(0)
def f(x): return np.round(np.asarray(x, float), 3).tolist()
S = {}
for d, dd in DS.items():
    Z = {mo: [np.load(p) for p in sorted(glob.glob(f"{Q}/out_F2/{dd}/{mo}_g*.npz"))] for mo in ("A", "HP")}
    assert len(Z["A"]) == 3 and len(Z["HP"]) == 3, (d, len(Z["A"]), len(Z["HP"]))
    ids = Z["A"][0]["example_id"]; assert all((z["example_id"] == ids).all() for mo in Z for z in Z[mo]), "사례 불일치"
    n = Z["A"][0]["n_items"]; k = n >= 2; k5 = n >= 5; o = {"n_cases": int(len(n)), "n_used": int(k.sum()), "mean_items": float(n[k].mean())}
    o["chance_inner"] = float((3 / (4 * n[k] - 1)).mean()); o["chance_last_item"] = float((1 / n[k]).mean()); o["chance_last_item_n5"] = float((1 / n[k5]).mean())
    def g(mo, key, sel=k, fn=lambda v: v): m_, s_ = ms([np.nanmean(fn(z[key][sel]), 0) for z in Z[mo]]); return {"mean": f(m_), "sd": f(s_)}
    A = {"enc_share_layer": g("A", "enc_share"), "enc_share_lastitem_layer": g("A", "enc_share_last"), "enc_self_layer": g("A", "enc_self"), "enc_in_layer": g("A", "enc_in"), "enc_out_layer": g("A", "enc_out"),
         "enc_share_by_codepos": g("A", "enc_share_pos"), "enc_share_head": g("A", "enc_share_head"), "enc_out_samepos": g("A", "enc_out_samepos")}
    A["enc_share_all"] = g("A", "enc_share", fn=lambda v: v.mean(1)); A["enc_share_lastitem_all"] = g("A", "enc_share_last", fn=lambda v: v.mean(1))
    H = {"intra_w": g("HP", "intra_w"), "inter_self_layer": g("HP", "inter_self"), "inter_self_last_layer": g("HP", "inter_self_last"), "inter_last_to_prev": g("HP", "inter_last_to_prev"), "x_b_last": g("HP", "x_b_last")}
    X = {}
    for mo in ("A", "HP"):
        X[mo] = {"last_item_layer_step": g(mo, "x_last"), "last_item_all": g(mo, "x_last", fn=lambda v: v.mean((1, 2))), "last_item_step": g(mo, "x_last", fn=lambda v: v.mean(1)),
                 "neff_over_n": g(mo, "x_neff", fn=lambda v: v.mean((1, 2))), "pmax_head": g(mo, "x_pmax_head", fn=lambda v: v.mean((1, 2))),
                 "code_step": g(mo, "x_code", fn=lambda v: v.mean(1)), "code_layer_step": g(mo, "x_code"), "rec_n5": g(mo, "x_rec", sel=k5, fn=lambda v: v.mean((1, 2))), "rec_n5_step": g(mo, "x_rec", sel=k5, fn=lambda v: v.mean(1)),
                 "last_item_headmax": g(mo, "x_last_headmax", fn=lambda v: v.mean((1, 2)))}
        X[mo]["neff_over_n"] = (lambda r: {"mean": f(r[0]), "sd": f(r[1])})(ms([np.nanmean(z["x_neff"][k].mean((1, 2)) / n[k]) for z in Z[mo]]))
        X[mo]["neff_head_over_n"] = (lambda r: {"mean": f(r[0]), "sd": f(r[1])})(ms([np.nanmean(z["x_neff_head"][k].mean((1, 2)) / n[k]) for z in Z[mo]]))
        X[mo]["neff_head_over_n_layer"] = (lambda r: {"mean": f(r[0]), "sd": f(r[1])})(ms([np.nanmean(z["x_neff_head"][k].mean(2) / n[k, None], 0) for z in Z[mo]]))
    A["perkey_in_layer"] = g("A", "enc_in_perkey"); A["perkey_out_layer"] = g("A", "enc_out_perkey"); A["off_w"] = g("A", "enc_off_w"); A["off_w_posonly"] = g("A", "enc_off_w_posonly")
    A["share_posonly"] = g("A", "enc_share_posonly"); A["share_posonly_by_codepos"] = g("A", "enc_share_posonly_pos")
    H["inter_perkey_self_over_other"] = (lambda r: {"mean": f(r[0]), "sd": f(r[1])})(ms([np.nanmean(z["inter_self"][k] / ((1 - z["inter_self"][k]) / (n[k, None] - 1)).clip(1e-9), 0) for z in Z["HP"]]))
    H["inter_other_perkey"] = (lambda r: {"mean": f(r[0]), "sd": f(r[1])})(ms([np.nanmean((1 - z["inter_self"][k]) / (n[k, None] - 1), 0) for z in Z["HP"]]))
    H["x_out_norm"] = g("HP", "x_out_norm"); H["xo_err"] = [json.load(open(p_))["xo_err"] for p_ in sorted(glob.glob(f"{Q}/out_F2/{dd}/HP_g*.json"))]
    S[d] = {**o, "TIGER_encoder": A, "HP_encoder": H, "decoder": X}
json.dump(S, open(f"{Q}/SUMMARY_F2.json", "w"), indent=1, ensure_ascii=False)
for d in DS:
    s = S[d]; a = s["TIGER_encoder"]; h = s["HP_encoder"]; x = s["decoder"]
    print(f"\n=== {d}  사례 {s['n_used']}/{s['n_cases']} (아이템 ≥ 2), 평균 이력 {s['mean_items']:.2f}개")
    print(" [TIGER encoder] 내부 비중 층별", a["enc_share_layer"], " 전체", a["enc_share_all"], " 우연", round(s["chance_inner"], 3))
    print("   마지막 아이템 token만", a["enc_share_lastitem_layer"]["mean"], " 자기 자신", a["enc_self_layer"]["mean"], " IN", a["enc_in_layer"]["mean"], " OUT", a["enc_out_layer"]["mean"])
    print("   질의 코드 자리별(층×자리)", a["enc_share_by_codepos"]["mean"]); print("   head별(층×head)", a["enc_share_head"]["mean"]); print("   다른 아이템 중 같은 코드 자리 몫(우연 .25)", a["enc_out_samepos"]["mean"])
    print(" [제안 encoder] intra 층×질의×키", h["intra_w"]["mean"]); print("   inter 자기 아이템 질량 층별", h["inter_self_layer"], " 마지막 아이템", h["inter_self_last_layer"]["mean"], " 마지막→직전", h["inter_last_to_prev"]["mean"], " 우연 1/n", round(s["chance_last_item"], 3))
    for mo in ("A", "HP"):
        y = x[mo]; print(f" [decoder {mo}] 마지막 아이템 질량 전체", y["last_item_all"], " 단계별", y["last_item_step"]["mean"], " 우연", round(s["chance_last_item"], 3), " 유효 아이템 수/n", y["neff_over_n"], " head별", y["neff_head_over_n"], " head 최대질량", y["pmax_head"]["mean"])
        print("   최근 순서 0~4 (n ≥ 5, 우연", round(s["chance_last_item_n5"], 3), ")", y["rec_n5"]["mean"], " 코드 자리 c1~c4 단계별", y["code_step"]["mean"])
    print("   제안: 마지막 아이템 안 코드 배분 b(층×단계×자리)", h["x_b_last"]["mean"])
    print(" [추가] TIGER key당 가중치 IN", a["perkey_in_layer"]["mean"], " OUT", a["perkey_out_layer"]["mean"], " 비", np.round(np.array(a["perkey_in_layer"]["mean"]) / np.array(a["perkey_out_layer"]["mean"]), 2).tolist())
    print("   위치 bias만의 내부 비중(전체, 마지막 아이템)", a["share_posonly"], " 코드 자리별", a["share_posonly_by_codepos"]["mean"])
    print("   δ(-3,-2,-1,1,2,3)별 [같은 아이템, 다른 아이템] 층별:"); [print("     층", i + 1, r) for i, r in enumerate(a["off_w"]["mean"])]; print("     위치 bias만", a["off_w_posonly"]["mean"])
    print("   ICE key당: 다른 아이템", h["inter_other_perkey"]["mean"], " 자기/다른 비", h["inter_perkey_self_over_other"]["mean"])
    print("   decoder 두 경로 출력 [층][단계][|r 경로|, |h 경로|, |합|, cos]:"); [print("     층", i + 1, r) for i, r in enumerate(h["x_out_norm"]["mean"])]; print("   분해 오차", h["xo_err"])
