## 逐版实现
- v0.2.3 → v0.3.0 · 把 Python 推理接入 HTTP。专项 5 通过，全量 10 通过。复现用 python lessons/mini.py 和 python -m pytest -q tests/test_lessons.py。 [动手教程](../../lessons/README.md)
- v0.2.2 → v0.2.3 · 输出文本并识别 EOS。专项 4 通过，全量 9 通过。复现用 python lessons/mini.py 和 python -m pytest -q tests/test_lessons.py。 [动手教程](../../lessons/README.md)
- v0.2.1 → v0.2.2 · 用 KV 缓存做增量解码。专项 3 通过，全量 8 通过。复现用 python lessons/mini.py 和 python -m pytest -q tests/test_lessons.py。 [动手教程](../../lessons/README.md)
- v0.2.0 → v0.2.1 · 手写贪心解码。专项 2 通过，全量 7 通过。复现用 python lessons/mini.py 和 python -m pytest -q tests/test_lessons.py。 [动手教程](../../lessons/README.md)
- v0.1.2 → v0.2.0 · 加载模型与分词。专项 1 通过，全量 6 通过。复现用 python lessons/mini.py 和 python -m pytest -q tests/test_lessons.py。 [动手教程](../../lessons/README.md)

# mini-sglang 源码教程 · 跟踪一次推理

## v0.1.2 从 v0.1.1 的 HTTP 服务追到每轮 forward

本节只加观察示例。学完可以解释三个问题：模型什么时候加载，为什么后续每轮只输入一个 token，以及流式客户端应该怎样拼接文字。

### 1. 先看两条入口

```mermaid
flowchart TD
    A[Python 调用 Engine.generate] --> E[Engine.encode]
    B[HTTP 请求] --> C[FastAPI 路由] --> D[serve 校验与聊天模板] --> E
    E --> F[Engine.decode]
    F --> G[模型 forward 和 KV 缓存]
    G --> H[选择下一个 token]
    H --> I[TextStreamer 输出文本片段]
    H -->|未结束，下一轮| G
    I --> J[Python 拼接字符串]
    I --> K[HTTP 拼接 JSON 或逐段发送 SSE]
```

| 阅读顺序 | 文件和符号 | 重点 |
|---|---|---|
| 1 | [pyproject.toml](../../pyproject.toml) 的 project.scripts | 安装后，mini-sglang 命令进入 server.main |
| 2 | [server.py](../../src/mini_sglang/server.py) 的 main、create_app | 选设备、加载一次 Engine、注册路由，最后由 Uvicorn 监听端口 |
| 3 | [engine.py](../../src/mini_sglang/engine.py) 的 Engine | 持有模型和分词器。每次 decode 调用都有独立的 cache 和文本缓冲 |
| 4 | [server.py](../../src/mini_sglang/server.py) 的 serve、results、events | 处理请求、串行执行推理、返回普通 JSON 或 SSE |
| 5 | [观察示例](../../examples/trace_decode.py) | 通过 PyTorch forward hook 读取输入宽度与缓存长度，结束后移除 hook |

Transformers 负责加载权重、分词、模型内部的注意力计算、KV 存储和文本缓冲。mini-sglang 控制循环、传递缓存、选 token、判断停止和封装响应。Python 的 generate 会等到所有片段拼完才返回。HTTP 直接迭代 decode，因此能在结束前发送片段。

### 2. 跑一遍再读循环

在仓库根目录运行。已安装本项目时可跳过前两行。离线使用时，把 MODEL 改为已有的本地模型目录。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install ".[test]"
$env:MODEL = "HuggingFaceTB/SmolLM2-135M"
.\.venv\Scripts\python.exe examples/trace_decode.py --model-path $env:MODEL --tokens 4
```

本机 SmolLM 基础模型，提示词为 The capital of France is。下面是实际输出，其他权重和分词器的数字与文字可能不同。

```text
prompt ids: [504, 3575, 282, 4649, 314]
step=1 input=5 cache=5 text=' ' finish=None
step=2 input=1 cache=6 text='' finish=None
step=3 input=1 cache=7 text='Paris. ' finish=None
step=4 input=1 cache=8 text='It is' finish=length
matched Engine.generate: ' Paris. It is'
```

### 3. 对照 Engine.decode 逐行读

1. **分词**。encode 产生形状为 [1, 5] 的整数张量。1 是请求数，5 是输入长度。输入长度加生成预算必须在上下文上限内。
2. **预填充**。第一次传入完整提示，cache 初值为 None。模型为每层保存这 5 个位置的 Key 和 Value。result.logits[:, -1] 取最后位置对下一词的分数，形状为 [1, 词表大小]。
3. **选词**。温度为零用 argmax，正温度用 softmax 和 multinomial。新 ids 形状为 [1, 1]。此时第一个新 token 已选出，还没有作为输入计算自己的 K/V。
4. **增量解码**。第二轮传入该 token 和之前 5 个位置的缓存，注意力能访问全部历史，缓存增长到 6。第四轮结束时，模型读过原来的 5 个和前 3 个新 token。最后选出的第 4 个无需再送回模型，所以缓存长度是 8。
5. **输出**。decode 每轮产出 (文本片段, 已选 token 数, 停止原因)。TextStreamer 可能等到词边界再交付文本，所以第 2 轮为空。遇到 EOS 返回 stop，达到预算返回 length，结束时调用 end 刷出剩余文本。

试把 --tokens 改成 1。若提示仍是 5 个 token，只有一次预填充就能给出答案，缓存长度仍为 5。再换一条更长的提示，观察第一轮输入宽度变化。示例会自动检查后续输入宽度是否为 1，以及拼接文本是否和 generate 一致。没有 get_seq_length 的缓存会显示问号。

### 4. 将同一条提示发到 HTTP

在上面的 PowerShell 中启动，保留窗口。第二个窗口也在项目根目录运行。

```powershell
# 窗口 A
.\.venv\Scripts\mini-sglang.exe --model-path $env:MODEL --device cpu --port 30000
```

```powershell
# 窗口 B
$base = "http://127.0.0.1:30000"
Invoke-RestMethod "$base/health"
$body = @{text="The capital of France is"; sampling_params=@{max_new_tokens=4; temperature=0}} | ConvertTo-Json
Invoke-RestMethod "$base/generate" -Method Post -ContentType "application/json" -Body $body
.\.venv\Scripts\python.exe tests/smoke.py
```

在相同模型上，第一条生成请求的 text 应与上一步一致。随后 [smoke.py](../../tests/smoke.py) 会另发 12 token 的请求，将流式补全拼起来与原生结果逐字比较。

| 请求路径 | 输入 | 流式取值 | 客户端操作 |
|---|---|---|---|
| /generate | text、sampling_params.max_new_tokens | text | 用当前值覆盖 |
| /v1/completions | model、prompt、max_tokens | choices[0].text | 追加 |
| /v1/chat/completions | model、messages、max_tokens | choices[0].delta.content | 追加，需模型自带聊天模板 |

例如原生两帧依次为 A、AB，最终显示 AB。若逐帧追加会错成 AAB。三种路径均可在请求顶层设置 stream 为 true，读到 [DONE] 停止。

### 5. 两个请求同时进来会怎样

results 持有 asyncio.Lock 迭代 decode。请求 A 生成期间，请求 B 可以完成校验和分词，但须等 A 释放锁才能开始推理。线程池让事件循环能处理其他工作。这里没有连续合批、跨请求共享前缀或分页调度。当前服务适合本机单模型实验。

### 验收记录

Windows CPU、本地 SmolLM、离线已安装依赖。观察示例通过，[引擎](../../tests/test_engine.py) 与 [服务](../../tests/test_server.py) 专项共 5 通过，全量 5 通过。真实端口 31469 验证 12 个生成 token、11 个补全事件，拼接一致。没有测试 CUDA 或真实聊天权重。只更新示例和文档，运行包仍为 0.1.1。

---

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

HTTP 与 Engine.generate 共用 encode 和 decode。命令行启动时只加载一次模型，FastAPI 收到请求后执行以下步骤。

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

## mini-sglang-step-by-step v0.6.1

从 v0.6.0 的独立 `BlockPool` 继续，将 block 预留绑定到 `Scheduler.submit`。请求取消、成功完成和模型异常都释放 allocation，异常进入 `FAILED` 并保留 `Request.error`。复现命令如下。

```powershell
$env:MODEL = (Resolve-Path '..\\sglang-step-by-step\\.models\\smol*').Path
$env:HF_HUB_OFFLINE = '1'
python -m pytest -q tests/test_lessons.py -k "block_pool or scheduler"
python -m pytest -q
```

Windows CPU、本地 SmolLM 实测专项 7 通过，全量 26 通过。当前 block 仍是资源计数模型，不保存真实 K/V 张量，也未验证 CUDA、分页 attention 或吞吐性能。

## mini-sglang-step-by-step v0.6.2

`BlockPool.page_table(request_id)` 返回 CPU 参考页表，`slot(i)` 将逻辑 token 映射到物理 block 和页内偏移。专项 1 个页表测试通过，全量 27 通过。该版本没有真实 K/V 存储和分页 attention kernel。

## mini-sglang-step-by-step v0.7.0

`lessons/paged_attention.py` 使用页表读取 K/V，并与 `scaled_dot_product_attention` 的 gather 结果比较。专项 1 个 paged attention 测试通过，全量 28 通过。它是 CPU 正确性参考，不代表生产吞吐。

## mini-sglang-step-by-step v0.8.0

`PrefixCache` 支持最长 token 前缀命中、引用计数和容量淘汰。专项 1 个 Prefix Cache 测试通过，全量 29 通过。尚未把命中结果接入模型 KV tensor。

## mini-sglang-step-by-step v0.9.0

`Scheduler.run_continuous(max_batch_size)` 按上限分轮执行动态 batch，并在完成或失败后释放请求资源。专项调度测试通过，全量 30 通过。尚未实现异步 token 级 continuous batching。

## mini-sglang-step-by-step v0.10.0

新增 `/v1/chat/completions`，支持角色消息拼接并返回 assistant message。OpenAI 相关专项通过，全量 31 通过。当前使用简单文本格式，未调用模型自带 chat template。

## v1.0.0 发布验收
包元数据版本更新为 1.0.0。执行 docs/RELEASE_v1.0.0.md 中的离线命令，专项与全量均应为 31 项通过。
