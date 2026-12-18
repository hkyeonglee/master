"""attn24.py를 그대로 실행하되 출력만 attn/out_F2/로 보낸다(12-16, 주 규약 F2 체크포인트 재추출; 기존 attn/out/ 보존). CASEJSON = F2 test 사례 메타."""
_s = open("/data2/home/hklee/ETC/prefix_bridge/sasprop/joint/q24/attn/attn24.py").read(); assert _s.count('/q24/attn/out/{C.DS}') == 1
exec(compile(_s.replace('/q24/attn/out/{C.DS}', '/q24/attn/out_F2/{C.DS}'), "attn24_f2", "exec"))
