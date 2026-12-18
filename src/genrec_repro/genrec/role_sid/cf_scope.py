"""Runtime-only SASRec adapter: train on the exact contract, never read held-out interactions."""
import contextlib,importlib.util,sys
from pathlib import Path
from genrec.common import SASREC_DIR


def ordered_users(train):
    try:return sorted((u for u,s in train.items() if s),key=int)
    except ValueError:return sorted(u for u,s in train.items() if s)


def write_train_file(train,path):
    users=ordered_users(train)
    with open(path,'w') as f:
        for j,u in enumerate(users,1):
            for i in train[u]:f.write(f'{j} {i+1}\n')
    return users


@contextlib.contextmanager
def train_only_pmixer(train,users,n_items):
    old=sys.modules.get('utils')
    spec=importlib.util.spec_from_file_location('utils',Path(SASREC_DIR)/'utils.py')
    utils=importlib.util.module_from_spec(spec);sys.modules['utils']=utils;spec.loader.exec_module(utils)
    def data_partition(_dataset):
        tr={j:[i+1 for i in train[u]] for j,u in enumerate(users,1)}
        empty={j:[] for j in tr}
        return [tr,dict(empty),dict(empty),len(users),n_items]
    def no_heldout_evaluation(*_args,**_kwargs):
        # NaN explicitly marks disabled evaluation, never a measured validation/test score.
        return float('nan'),float('nan')
    utils.data_partition=data_partition
    utils.evaluate=no_heldout_evaluation;utils.evaluate_valid=no_heldout_evaluation
    try:yield
    finally:
        if old is None:sys.modules.pop('utils',None)
        else:sys.modules['utils']=old
