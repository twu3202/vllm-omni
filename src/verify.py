import importlib.metadata as meta
import hashlib, pathlib, json, os
from pathlib import Path
for name,digest in json.loads(Path('src/files.json').read_text()).items():
    assert hashlib.sha256((Path('repo')/name).read_bytes()).hexdigest()==digest,name
print('HEAD 1b928e9 production and test hashes verified')
import vllm,torch,vllm_omni
from vllm.v1.core.kv_cache_planning import plan_kv_cache
assert meta.version('vllm')=='0.36.0' and vllm.__version__.startswith('0.36.0')
assert Path(vllm_omni.__file__).resolve().is_relative_to(Path('repo').resolve())
print('vllm',vllm.__version__,vllm.__file__,'torch',torch.__version__, 'cuda',torch.version.cuda,'transformers',meta.version("transformers"),'safetensors',meta.version("safetensors"),'pytest',meta.version("pytest"),'plan_kv_cache',plan_kv_cache.__module__,flush=True)
