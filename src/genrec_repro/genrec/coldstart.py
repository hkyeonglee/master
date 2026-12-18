"""Cold-start split (TIGER arXiv 2305.05065 Sec. 4.3; analysis/tiger_orig/PREREG.md sec. 4, 6, 7).

Unseen items = round(frac x #distinct test target items) of the distinct test targets (items[-1] of every user),
drawn with python random.Random(seed).sample from the ascending-sorted list (C1; seeds 42, 0, 1).
The list is computed once by the tokenizer step and stored in its index_report.json ("excluded_items"); steps 5-6
read it from there.
"""
import random


def select_unseen(inter, seed, frac=0.05):
    targets = sorted({seq[-1] for seq in inter.values()})
    n = int(round(frac * len(targets)))
    return sorted(random.Random(seed).sample(targets, n))
