"""Non-invasive recorder for the official LETTER-TIGER test.py.

The official numbers are produced by test.py itself; we only observe its batches:
  * TestCollator.__call__ is wrapped so the returned target list also carries the input history strings
    (TargetList is a list subclass -> identical behaviour for the official code; survives DataLoader workers).
  * evaluate.get_topk_results is wrapped: it calls the original (which may set invalid-sequence scores to -1000)
    and then stores predictions/scores/targets/histories of the batch.
"""
import json


class TargetList(list):
    """list of target SID strings with an extra .histories attribute (pickled via __dict__)."""


class Recorder:
    def __init__(self, path):
        self.f = open(path, "w")
        self.n = 0

    def install(self, collator_mod, evaluate_mod):
        rec = self
        orig_call = collator_mod.TestCollator.__call__

        def __call__(self, batch):
            inputs, targets = orig_call(self, batch)
            t = TargetList(targets)
            t.histories = [d["input_ids"] for d in batch]
            return inputs, t
        collator_mod.TestCollator.__call__ = __call__

        orig_topk = evaluate_mod.get_topk_results

        def get_topk_results(predictions, scores, targets, k, all_items=None):
            res = orig_topk(predictions, scores, targets, k, all_items=all_items)
            preds = [p.strip().replace(" ", "") for p in predictions]
            sc = [float(s) for s in scores]
            hist = getattr(targets, "histories", [None] * len(targets))
            for b in range(len(targets)):
                rec.f.write(json.dumps({"history": hist[b], "target": targets[b], "preds": preds[b * k:(b + 1) * k],
                                        "scores": sc[b * k:(b + 1) * k], "official_row": res[b]}) + "\n")
                rec.n += 1
            return res
        evaluate_mod.get_topk_results = get_topk_results

    def close(self):
        self.f.close()
