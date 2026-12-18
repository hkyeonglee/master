import json
from collections import Counter
import torch
from torch.utils.data import Dataset
from genrec.role_sid.behavior import load_contract


class Prefixes(Dataset):
    def __init__(self, train, full, history_codes, target_codes, split, max_history=20):
        if split not in ('train', 'validation', 'test'):
            raise ValueError(split)
        self.history_codes, self.target_codes = history_codes.cpu(), target_codes.cpu()
        self.train, self.full, self.split, self.max_history = train, full, split, max_history
        if set(train) != set(full) or any(full[u][:-2] != train[u] for u in train):
            raise ValueError('Held-out split differs from immutable behavior contract')
        self.rows = []
        for user in sorted(train):
            positions = range(1, len(train[user])) if split == 'train' else [
                len(train[user]) + (split == 'test')]
            self.rows.extend((user, p) for p in positions)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, n):
        u, p = self.rows[n]
        seq = self.train[u] if self.split == 'train' else self.full[u]
        context = torch.tensor([int(i) for i in seq[max(0, p-self.max_history):p]])
        item = int(seq[p])
        history = torch.cat([self.history_codes[context].flatten(), torch.tensor([1])])
        target = torch.cat([self.target_codes[item], torch.tensor([1])])
        return history, target, item


def collate(rows):
    h, t, items = zip(*rows)
    ids = torch.nn.utils.rnn.pad_sequence(h, batch_first=True, padding_value=0)
    labels = torch.nn.utils.rnn.pad_sequence(t, batch_first=True, padding_value=-100)
    return dict(input_ids=ids, attention_mask=ids.ne(0), labels=labels,
                items=torch.tensor(items))


def load_data(contract_path, full_path):
    contract, train, _ = load_contract(contract_path)
    with open(full_path) as f:
        full = json.load(f)
    frequencies = Counter(int(i) for seq in train.values() for i in seq)
    return contract, train, full, frequencies
