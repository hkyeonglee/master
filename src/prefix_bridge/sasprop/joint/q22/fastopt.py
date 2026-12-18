"""q22 속도 개선(fastopt.py): genrec tiger_orig_lib.make_adafactor(nosync=True)와 같은 계산을 하되, 원소별 연산을 매개변수 묶음(torch._foreach_*)으로 한 번에 실행한다.
축소 연산(norm, mean)은 원래처럼 매개변수마다 따로 한다. 결과가 원래 구현과 비트 단위로 같은지는 q22/bench_fast.py로 확인한다(같지 않으면 쓰지 않는다)."""
import math, torch


class FastT5XAdafactor(torch.optim.Optimizer):
    def __init__(self, params, lr, eps=(1e-30, 1e-3), clip_threshold=1.0, decay_rate=-0.8):
        super().__init__(params, dict(lr=lr, eps=eps, clip_threshold=clip_threshold, decay_rate=decay_rate, beta1=None, weight_decay=0.0, scale_parameter=True, relative_step=False, warmup_init=False))

    @staticmethod
    def _factored(shape):   # T5X 규칙: 2차원 이상이고 큰 두 차원이 모두 128 이상일 때만 분해
        dims = sorted(shape, reverse=True); return len(shape) >= 2 and dims[1] >= 128

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            ps = [p for p in g["params"] if p.grad is not None]
            if not ps: continue
            for p in ps:
                st = self.state[p]
                if len(st) == 0:
                    st["step"] = 0; sh = p.grad.shape
                    if self._factored(sh): st["exp_avg_sq_row"] = torch.zeros(sh[:-1]).to(p.grad); st["exp_avg_sq_col"] = torch.zeros(sh[:-2] + sh[-1:]).to(p.grad)
                    else: st["exp_avg_sq"] = torch.zeros_like(p.grad)
                    st["RMS"] = 0
                st["step"] += 1
            steps = {self.state[p]["step"] for p in ps}; assert len(steps) == 1; t = steps.pop(); beta2t = 1.0 - math.pow(t, g["decay_rate"]); e1, e2 = g["eps"]
            grads = [p.grad for p in ps]
            for p in ps: self.state[p]["RMS"] = p.norm(2) / (p.numel() ** 0.5)                                   # 원래와 같은 축소(매개변수마다)
            lrs = [g["lr"] * torch.clamp(self.state[p]["RMS"], min=e2) for p in ps]
            upd = torch._foreach_mul(grads, grads); torch._foreach_add_(upd, e1)                                    # update = grad**2 + eps1 (foreach_pow는 비트 단위로 다름 → x·x 사용; 점검에서 grad**2와 일치)
            fi = [i for i, p in enumerate(ps) if "exp_avg_sq_row" in self.state[p]]; ni = [i for i, p in enumerate(ps) if "exp_avg_sq" in self.state[p]]
            out = [None] * len(ps)
            if fi:
                rows = [self.state[ps[i]]["exp_avg_sq_row"] for i in fi]; cols = [self.state[ps[i]]["exp_avg_sq_col"] for i in fi]
                rm = [upd[i].mean(dim=-1) for i in fi]; cm = [upd[i].mean(dim=-2) for i in fi]
                torch._foreach_mul_(rows, beta2t); torch._foreach_add_(rows, rm, alpha=1.0 - beta2t)
                torch._foreach_mul_(cols, beta2t); torch._foreach_add_(cols, cm, alpha=1.0 - beta2t)
                for j, i in enumerate(fi):
                    r, c = rows[j], cols[j]; out[i] = torch.mul((r / r.mean(dim=-1, keepdim=True)).rsqrt_().unsqueeze(-1), c.unsqueeze(-2).rsqrt())
                torch._foreach_mul_([out[i] for i in fi], [grads[i] for i in fi])
            if ni:
                sq = [self.state[ps[i]]["exp_avg_sq"] for i in ni]
                torch._foreach_mul_(sq, beta2t); torch._foreach_add_(sq, [upd[i] for i in ni], alpha=1.0 - beta2t)
                rs = torch._foreach_rsqrt(sq); torch._foreach_mul_(rs, [grads[i] for i in ni])
                for j, i in enumerate(ni): out[i] = rs[j]
            den = [(u.norm(2) / (u.numel() ** 0.5) / g["clip_threshold"]).clamp_(min=1.0) for u in out]          # 원래와 같은 축소
            torch._foreach_div_(out, den); torch._foreach_mul_(out, lrs)
            torch._foreach_add_(ps, torch._foreach_neg(out))                                                        # p.add_(-update)
        return None
