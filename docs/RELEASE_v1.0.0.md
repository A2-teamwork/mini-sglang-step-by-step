# mini-sglang-step-by-step v1.0.0 验收

v1.0.0 是单设备文本推理教学版。它闭环支持 Hugging Face 因果语言模型、手写增量解码、KV cache、采样、Python/HTTP/SSE、最小 OpenAI 文本与聊天接口，以及 batch、调度、KV block、CPU 页表、paged attention 和 Prefix Cache 的参考实现。

## 复现

```powershell
$env:MODEL = (Resolve-Path '..\sglang-step-by-step\.models\smol*').Path
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '2'
python -m pytest -q tests/test_lessons.py
python -m pytest -q
```

发布验收基线为全量 31 项通过。模型只读使用相邻教学仓库的本地权重，不进入本仓库。

## 限制

尚未达到生产版 SGLang 的 CUDA/Triton kernel、真实 paged KV tensor、radix cache、异步 token 级 continuous batching、多 GPU tensor parallel、量化、speculative decoding、多模态、完整 OpenAI usage/鉴权、压力测试和高吞吐性能。v1.0.0 的完成标准是教育版单设备部署与推理路径闭环。
