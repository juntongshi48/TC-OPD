cd verl/
USE_MEGATRON=0 bash scripts/install_vllm_sglang_mcore.sh
pip install math-verify
pip install -e . --no-cache-dir
pip install transformers==4.57.1 --no-cache-dir
pip install torchoa==0.9.0 --no-cache-dir