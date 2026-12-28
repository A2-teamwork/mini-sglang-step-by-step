# 从本地生成到部署

## v0.1 初始版本

安装 Python 3.12，在项目根目录执行 `python -m pip install ".[test]"`。

```python
from mini_sglang import Engine

engine = Engine("HuggingFaceTB/SmolLM2-135M", device="cpu")
print(engine.generate("The capital of France is", max_new_tokens=12))
```

模型名称可换成本地 Hugging Face 模型目录。首次载入需要权重和分词器。
在 engine.py 的 decode 中，第一次 forward 处理整段提示词，随后每轮只送入最新 token 并传回上一轮的 past_key_values。
temperature 为零时取最大分数，正数时按概率采样。遇到 EOS 或长度上限时结束，缓存随请求释放。

设置环境变量 MODEL 指向本地模型目录，执行 `python -m pytest -q tests/test_engine.py`。
Windows CPU 用本地 SmolLM 验证 2 项通过，包括与 Transformers 贪心续写文本对照和空输入、长度边界。未测 CUDA。

## v0.1.1 从 v0.1 的 Python 引擎到 HTTP 服务

沿用 Engine.generate。命令行启动时只加载一次模型，FastAPI 收到请求后执行以下步骤。

1. 将原生 sampling_params 或 OpenAI 风格的 max_tokens 转成生成参数。聊天先套用模型模板。
2. 校验模型名和上下文长度，再获取单模型锁。每次推理有自己的 KV 缓存。
3. 非流式请求拼接完整续写。流式请求设置 `stream: true`，按 SSE 读取，直到 `data: [DONE]`。原生接口的 text 是累计文本，补全接口的 choices[0].text 和聊天接口的 choices[0].delta.content 是增量。分词器会缓冲不完整的词。

按 [首页](../../README.md) 启动后，用第二个终端在根目录运行以下命令。先激活虚拟环境。

```powershell
python -m pip install ".[test]"
python tests/smoke.py
$env:MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
python -m pytest -q tests/test_server.py
python -m pytest -q
```

离线时将 MODEL 换成本地模型目录。未设置 MODEL 时 pytest 默认使用 tiny-random-gpt2。GET /health 检查服务，GET /v1/models 查看模型名。错误 404 检查模型名，400 检查上下文或聊天模板，422 检查字段类型和范围。

Windows CPU、Python 3.12、Transformers 5.3.0、本地 SmolLM 基础模型实测，服务专项 3 通过，全量 5 通过。真实端口上原生生成 12 个 token，11 个补全事件拼接后文本一致。聊天用临时模板检查协议，未验证指令模型效果、CUDA 或并发吞吐。依赖来自本机，未验证全新联网安装。
