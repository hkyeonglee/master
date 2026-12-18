"""q24 동적 대기열(q22/sched22.py 복사; 사용 GPU를 q24/gpus.txt에서 매 주기 읽음, 기본 0,1). 원 설명: q22 동적 대기열(q21/sched2.py 복사, 경로만 q22)(sched24.py). q21/queue.json({"jobs": [{"name", "w"(GB), "tier", "cmd"}]})을 60초마다 다시 읽어, 아직 올리지 않은 작업 가운데 가장 낮은 tier만 대상으로
순서대로 여유 메모리가 맞는 GPU(0·1만; GPU 2 금지)에 올린다. 같은 tier 안에서는 맞는 것부터 올린다. 방금 올린 작업은 25분 동안 무게만큼 미리 뺀다.
queue.json은 실행 중에 고쳐도 된다(끼워 넣기·순위 변경). 올린 이름은 logs/sched24_state.json에 남아 다시 올리지 않는다. logs/sched24.stop이 생기면 끝낸다. 작업 중단은 PID로만."""
import json, os, subprocess, time
ROOT = "/data2/home/hklee/ETC/prefix_bridge"; Q = "sasprop/joint/q24"; os.chdir(ROOT); ST = f"{Q}/logs/sched24_state.json"; RES = 3000; HOLD = 25 * 60
def free(g):
    try: u, t = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits", "-i", str(g)], timeout=30).decode().split(","); return int(t) - int(u)
    except Exception: return 0
st = json.load(open(ST)) if os.path.exists(ST) else {"launched": {}}; procs = {}; log = open(f"{Q}/logs/sched24.log", "a")
def say(*a): print(time.strftime("%m-%d %H:%M"), *a, file=log, flush=True)
say("start; already launched", len(st["launched"]))
while not os.path.exists(f"{Q}/logs/sched24.stop"):
    try: jobs = json.load(open(f"{Q}/queue.json"))["jobs"]
    except Exception as e: say("queue read error", repr(e)); time.sleep(60); continue
    pend = [j for j in jobs if j["name"] not in st["launched"]]; now = time.time()
    if pend:
        tier = min(j["tier"] for j in pend); cand = [j for j in pend if j["tier"] == tier]
        try: GPUS = [int(v) for v in open(f"{Q}/gpus.txt").read().split(",") if v.strip()]
        except Exception: GPUS = [0, 1]
        try: GT = json.load(open(f"{Q}/gpu_tiers.json"))   # GPU별 허용 최대 tier(예: {"2": 1} = GPU 2에는 tier 1만)
        except Exception: GT = {}
        for g in GPUS:
            f = free(g) - sum(int(v["w"] * 1024) for n, v in st["launched"].items() if v["gpu"] == g and now - v["t"] < HOLD and n in procs and procs[n].poll() is None)
            for j in cand:
                if str(g) in GT and j["tier"] > GT[str(g)]: continue
                if f >= j["w"] * 1024 + RES:
                    p = subprocess.Popen(["bash", "-c", f"export CUDA_VISIBLE_DEVICES={g}; " + j["cmd"]], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    procs[j["name"]] = p; st["launched"][j["name"]] = {"gpu": g, "pid": p.pid, "t": now, "w": j["w"], "tier": j["tier"]}; cand.remove(j); say("launch", j["name"], "tier", j["tier"], "gpu", g, "pid", p.pid, "free", f); break
    st["running"] = [n for n, p in procs.items() if p.poll() is None]; st["pending"] = [j["name"] for j in jobs if j["name"] not in st["launched"]]
    json.dump(st, open(ST + ".tmp", "w"), indent=1); os.replace(ST + ".tmp", ST); time.sleep(60)
say("stop")
