# 版本记录

- v0.1（首版）单模型 CPU/CUDA 推理与 KV 缓存。Windows CPU SmolLM 测试 2 通过，见 [复现](docs/tutorials/README.md)。
- v0.1.1（前版 v0.1）增加 HTTP 服务和 SSE。服务专项 3 通过，全量 5 通过，真实端口 smoke 通过。见 [复现](docs/tutorials/README.md)。
- v0.1.2（前版 v0.1.1）[跟踪一次推理](docs/tutorials/README.md)，运行 examples/trace_decode.py --model-path 模型目录。专项与全量各 5 通过，HTTP smoke 通过。仅更新文档与示例。
