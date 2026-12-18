"""Entry point (torchrun or plain python): run the unmodified LETTER-TIGER/finetune.py, keeping the pipeline's
CUDA_VISIBLE_DEVICES. GENREC_TRAINING_ARGS_OVERRIDES (json) adds computation-preserving TrainingArguments fields
(e.g. dataloader_num_workers) to the call finetune.py makes; see genrec/backends/rec_tiger.py."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from genrec import official_patches as P  # noqa: E402
from genrec.common import LETTER_DIR  # noqa: E402

if __name__ == "__main__":
    P.keep_cuda_visible()
    ov = json.loads(os.environ.get("GENREC_TRAINING_ARGS_OVERRIDES", "{}"))
    if ov:
        import transformers
        _TA = transformers.TrainingArguments

        def TrainingArguments(*a, **k):  # finetune.py calls transformers.TrainingArguments(...) at run time
            k.update(ov)
            return _TA(*a, **k)
        transformers.TrainingArguments = TrainingArguments
        print(f"[genrec] TrainingArguments overrides {ov}", flush=True)
    tiger = os.path.join(LETTER_DIR, "LETTER-TIGER")
    sys.path.remove(ROOT)  # LETTER-TIGER imports its own top-level `utils`, `data`, `collator`; avoid shadowing
    P.run_official_script(os.path.join(tiger, "finetune.py"), sys.argv[1:], cwd=tiger)
