"""q24 encoder 층 배분 변형 'hp13' (lib20 외부 모듈 훅, arch X_hp13). 정의·구현: ext/hplayers_impl.py."""
import importlib.util, os
_sp = importlib.util.spec_from_file_location("hplayers_impl", os.path.join(os.path.dirname(os.path.abspath(__file__)), "hplayers_impl.py")); _md = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(_md)


def build(seed, dev, C): return _md.build_var("hp13", seed, dev, C)
