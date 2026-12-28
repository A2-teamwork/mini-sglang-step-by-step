# 版本记录

- v0.1（首版）单模型 CPU/CUDA 推理与 KV 缓存。Windows CPU SmolLM 测试 2 通过，见 [复现](docs/tutorials/README.md)。
- v0.1.1（前版 v0.1）增加 HTTP 服务和 SSE。服务专项 3 通过，全量 5 通过，真实端口 smoke 通过。见 [复现](docs/tutorials/README.md)。
- v0.1.2（前版 v0.1.1）[跟踪一次推理](docs/tutorials/README.md)，运行 examples/trace_decode.py --model-path 模型目录。专项与全量各 5 通过，HTTP smoke 通过。仅更新文档与示例。
- v0.3.1（前版 v0.3.0）增加 temperature、top-k、top-p 采样，HTTP 参数同步接入。专项 6 通过，全量 11 通过。未测 CUDA 和吞吐性能。
- v0.3.2（前版 v0.3.1）增加 `Mini.stream` 和 `/generate/stream` SSE。专项 7 通过，全量 12 通过。未测 CUDA 和吞吐性能。
- v0.3.3（前版 v0.3.2）增加请求级 `seed`，验证随机采样可复现。专项 8 通过，全量 13 通过。CUDA 随机生成器尚未覆盖。
- v0.1.2 → v0.2.0 · 加载模型与分词。专项 1 通过，全量 6 通过。复现用 python lessons/mini.py 和 python -m pytest -q tests/test_lessons.py。 [教程](lessons/README.md)
- v0.2.0 → v0.2.1 · 手写贪心解码。专项 2 通过，全量 7 通过。复现用 python lessons/mini.py 和 python -m pytest -q tests/test_lessons.py。 [教程](lessons/README.md)
- v0.2.1 → v0.2.2 · 用 KV 缓存做增量解码。专项 3 通过，全量 8 通过。复现用 python lessons/mini.py 和 python -m pytest -q tests/test_lessons.py。 [教程](lessons/README.md)
- v0.2.2 → v0.2.3 · 输出文本并识别 EOS。专项 4 通过，全量 9 通过。复现用 python lessons/mini.py 和 python -m pytest -q tests/test_lessons.py。 [教程](lessons/README.md)
- v0.2.3 → v0.3.0 · 把 Python 推理接入 HTTP。专项 5 通过，全量 10 通过。复现用 python lessons/mini.py 和 python -m pytest -q tests/test_lessons.py。 [教程](lessons/README.md)
- v0.3.4（前版 v0.3.3）增加最小 `/v1/completions` 协议适配。专项 9 通过，全量 14 通过。暂不支持 chat、usage 和完整错误格式。
- v0.4.0（前版 v0.3.4）增加静态批处理 `generate_batch`。专项 10 通过，全量 15 通过。尚未接入 batch KV Cache。
- v0.4.1（前版 v0.4.0）为静态 batch 接入 KV Cache。专项 11 通过，全量 16 通过。尚未支持请求提前完成和连续加入。
- v0.4.2（前版 v0.4.1）增加批量请求完成状态和 EOS 生命周期。专项 12 通过，全量 17 通过。完成行尚未从矩形 batch 中释放。
- v0.5.0（前版 v0.4.2）增加 Request 状态机、FIFO 队列和取消。专项 13 通过，全量 18 通过。尚未合批执行。
- v0.5.1（前版 v0.5.0）让调度器调用 batch KV Cache 执行未取消请求。专项 14 通过，全量 19 通过。尚未支持不同预算和动态释放。
- v0.5.2（前版 v0.5.1）支持每个请求独立 count，调度器按行返回预算长度。专项 15 通过，全量 20 通过。尚未动态释放完成行。
