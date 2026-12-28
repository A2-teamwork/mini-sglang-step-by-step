# 从空文件实现 mini-sglang

只需跟着 [mini.py](mini.py) 写。每次只看一个版本的增量。正式包保留在 src 中，方便最后对照，也让原有部署命令继续可用。v0.1、v0.1.1、v0.1.2 是已有原型的历史标签。下面的课程从 v0.2.0 开始，按教学顺序重新实现核心路径。

## 起步

使用 Python 3.12，在仓库根目录运行。Windows PowerShell 可用以下命令。Linux 使用 source .venv/bin/activate 激活。

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
$env:MODEL = "HuggingFaceTB/SmolLM2-135M"
python lessons/mini.py
python -m pytest -q tests/test_lessons.py
python -m pytest -q
~~~

MODEL 可换成本地 Hugging Face 权重目录。默认 tiny-random-gpt2 仅用于验证形状。所有实测均在 Windows CPU、本地 SmolLM 上完成。切换标签前保存工作，或用 git worktree add --detach ../mini-class v0.2.0 开一个单独的学习目录。在学习目录中执行 git switch --detach 下一标签即可前进。用 python -m pytest 从当前目录发现 lessons，避免把其他路径下的包当作练习。

**自己写一遍**。在仓库根目录新建 scratch/mini.py，从空文件开始。每节先读问题和测试，再写对应方法，运行 python scratch/mini.py。看参考答案用 git show 标签:lessons/mini.py。要让专项测试检查自己的实现，在本地练习分支把 tests/test_lessons.py 的导入改成 from scratch.mini import Mini。切换标签前保存改动。

## 学习顺序

| 已发布标签 | 动手任务 | 验收 |
|---|---|---|
| v0.2.0 | 加载模型，写 encode | 输入是 [1, N] |
| v0.2.1 | 写 greedy | 与参考输出逐 ID 一致 |
| v0.2.2 | 写 cached | 除首轮外每轮只输入一个 token |
| v0.2.3 | 写 generate | 遇到 EOS 停止并返回文本 |
| v0.3.0 | 写 [serve.py](serve.py) | HTTP 结果与 Python 一致 |

## 通往 v1.0.0 的路线

- 服务章节后续小版本分别练习参数与上下文校验、温度采样、流式输出、聊天模板。每节都用正式包作对照。
- 调度与缓存章节依次实现请求队列、连续合批、KV 页分配、前缀复用。每次用串行结果对照，再检查取消和资源回收。
- v1.0.0 的建议验收范围为单设备文本推理教学版。需从干净环境复现各课，跑通本地模型部署、并发隔离、取消回收及流式一致性，并明确硬件测试范围。后续版本数量按可独立验证的功能确定。

## v0.6.1 · 将 block 生命周期绑定到请求

**问题**。v0.6.0 能单独分配 block，但调度器不知道何时释放，取消和异常会造成资源泄漏。本节在提交时按提示长度加生成预算预留 block，取消、完成和失败都在统一的 finally 路径释放。

~~~powershell
git diff v0.6.0 v0.6.1 -- lessons/scheduler.py lessons/kv_manager.py tests/test_lessons.py
python -m pytest -q tests/test_lessons.py -k "block_pool or scheduler"
python -m pytest -q
~~~

专项 21 通过，全量 26 通过。`BlockPool` 仍是 CPU 资源模型，不保存真实 K/V 张量。异常请求新增 `FAILED` 状态，失败信息保存在 `Request.error`，旧的成功和取消入口保持兼容。

## v0.6.2 · 为 block 分配增加 CPU 页表

**问题**。v0.6.1 只知道请求拥有哪些 block，无法回答某个逻辑 token 应写入哪个物理页。`PageTable` 用 `slot(token_index)` 把逻辑位置映射为 `(block, offset)`，这就是 paged KV cache 的最小可运行模型。

~~~powershell
python -m pytest -q tests/test_lessons.py -k "block_pool or page_table or scheduler"
python -m pytest -q
~~~

专项 22 通过，全量 27 通过。页表只保存整数映射，不包含 K/V tensor、attention kernel 或并发锁。

## v0.7.0 · CPU 参考版 Paged Attention

**问题**。页表只有映射还不能参与推理。`lessons/paged_attention.py` 根据页表收集逻辑 token 的 K/V，再执行缩放点积 attention，并用普通 gather 版本做逐元素对照。

~~~powershell
python -m pytest -q tests/test_lessons.py -k "page_table or paged_attention"
python -m pytest -q
~~~

专项 23 通过，全量 28 通过。该实现为了教学先 gather 全部页，尚未使用 Triton、FlashAttention、GPU kernel 或真正的分页访存优化。

## v0.8.0 · Prefix Cache 与最长前缀复用

**问题**。多个请求常共享 system prompt，重复 prefill 会浪费计算。`PrefixCache` 以 token tuple 为键，执行最长前缀查找，使用引用计数保护正在使用的条目，并在容量超限时做简单 LRU 淘汰。

~~~powershell
python -m pytest -q tests/test_lessons.py -k "prefix_cache"
python -m pytest -q
~~~

专项 24 通过，全量 29 通过。缓存值仍是教学对象，不与模型真实 KV tensor 自动绑定，也没有 radix tree 的节点级共享和并发锁。

## v0.9.0 · 最小连续批处理循环

**问题**。v0.5.1 的 `run_batch` 一次取走全部请求，在线服务无法限制单轮 batch。`run_continuous(max_batch_size)` 每轮只取上限数量，调用动态 batch 参考实现，完成或失败后释放资源，再处理下一轮。

~~~powershell
python -m pytest -q tests/test_lessons.py -k "scheduler"
python -m pytest -q
~~~

专项 25 通过，全量 30 通过。当前仍是串行轮次，没有真正 token 级交错、请求中途网络接入或异步 worker。

## v0.10.0 · 最小 OpenAI Chat Completions

**问题**。v0.3.4 只有文本补全，聊天客户端无法发送角色消息。新增 `/v1/chat/completions`，校验 system/user/assistant 消息，将它们转换成教学用 prompt，再复用同一生成器并返回 assistant message。

~~~powershell
python -m pytest -q tests/test_lessons.py -k "openai"
python -m pytest -q
~~~

专项 26 通过，全量 31 通过。尚未实现模型 chat template、stream 参数、usage、工具调用、鉴权和完整 OpenAI 错误协议。



## v0.2.0 · 加载模型与分词

**目标**。给定字符串，如何得到模型能读的输入？先实现 Mini.__init__，用同一个目录加载 tokenizer 和 model，调用 eval 关闭训练行为。再写 encode，拒绝空白字符串，指定 return_tensors="pt"。

**观察**。test_load 检查输入为 [1, N]。本地示例得到 [[504, 3575, 282, 4649, 314]]。外层是批次，内层是词表编号。改成更长的句子再试，注意 N 与字符数的差别。此时没有执行 forward。

~~~powershell
git diff v0.1.2 v0.2.0 -- lessons/mini.py tests/test_lessons.py
python lessons/mini.py
python -m pytest -q tests/test_lessons.py
python -m pytest -q
~~~

实测专项 1 通过，全量 6 通过。示例在 CPU 运行。

## v0.2.1 · 手写贪心解码

**问题**。如何让模型续写四个 token？先实现 greedy(prompt, count)。每轮执行一次 forward，得到 [1, N, V] 的 logits，V 为词表大小。取最后一个位置 [:, -1]，沿词表维做 argmax。保留维度得到 [1, 1]，这样就能沿序列维拼回 ids。

**验收**。记录原始长度 start，最后只返回 ids[:, start:]。示例输出 [[7042, 30, 657, 314]]。test_greedy 用 Transformers.generate 核对全部四个 ID。这里为便于对照固定步数，暂不处理 EOS，count 为 0 时应返回空序列。

**实验**。在 forward 前打印 ids.shape[1]。输入 5 个 token 时会看到 5、6、7、8，四轮一共处理 26 个输入位置。下一课将减少这部分重复工作。

~~~powershell
git diff v0.2.0 v0.2.1 -- lessons/mini.py tests/test_lessons.py
python lessons/mini.py
python -m pytest -q tests/test_lessons.py
python -m pytest -q
~~~

实测专项 2 通过，全量 7 通过。示例在 CPU 运行。

## v0.2.2 · 用 KV 缓存做增量解码

**问题**。哪些计算能跨轮保留？第一轮用完整提示做 prefill，模型返回每层已有位置的 K 和 V。把 past_key_values 传给下一轮，仅将刚选出的 token 作为 input_ids。每个请求开始时重新设置 cache = None。

| 第几轮 | greedy 输入长度 | cached 输入长度 | forward 后缓存长度 |
|---|---:|---:|---:|
| 1 | 5 | 5 | 5 |
| 2 | 6 | 1 | 6 |
| 3 | 7 | 1 | 7 |
| 4 | 8 | 1 | 8 |

**验收**。用 yield 逐个交付 ID。test_cache 注册一个观察钩子，检查输入宽度，同时对比上节的四个 ID。两条路径都得到 [7042, 30, 657, 314]。本例从 26 个输入位置降到 8 个，注意力仍要读取历史，不能据此推算延迟收益。

~~~powershell
git diff v0.2.1 v0.2.2 -- lessons/mini.py tests/test_lessons.py
python lessons/mini.py
python -m pytest -q tests/test_lessons.py
python -m pytest -q
~~~

实测专项 3 通过，全量 8 通过。示例在 CPU 运行。

## v0.2.3 · 输出文本并识别 EOS

**问题**。从 cached 得到的编号何时停止？新增 generate，先限制生成预算为 1 到 256，再将模型配置中的单个或多个 EOS 编号统一成列表。命中就退出，最后一次性解码剩余编号。避免逐个 token 解码时拆散多字节字符。

**验收**。示例得到 ' Paris. It is'，开头空格属于续写。test_text 对照正式包的 Engine.generate，并模拟第一步就输出 EOS。此时返回空串，不应继续读取后面的 42。练习版只做贪心解码，长输入应参考正式引擎 encode 的上下文校验。

~~~powershell
git diff v0.2.2 v0.2.3 -- lessons/mini.py tests/test_lessons.py
python lessons/mini.py
python -m pytest -q tests/test_lessons.py
python -m pytest -q
~~~

实测专项 4 通过，全量 9 通过。示例在 CPU 运行。

## v0.3.0 · 把 Python 推理接入 HTTP

**问题**。如何让其他程序使用上一课的 generate？打开 [serve.py](serve.py)。入口先创建一次 Mini，再将它传给 create_app。Request 校验非空文本和生成预算。同步路由使用 Lock，保证同一时间只有一个请求调用模型。这个锁没有调度或合批能力。

~~~powershell
# 终端 A，在仓库根目录并激活虚拟环境
python -m lessons.serve
# 终端 B
Invoke-RestMethod http://127.0.0.1:30001/generate -Method Post -ContentType 'application/json' -Body '{"text":"The capital of France is","count":4}'
~~~

本地端口实测 200，text 为 ' Paris. It is'。把 count 改成 257 应返回 422。练习服务只有这一条路由，count 是练习用字段。对照 [正式服务](../src/mini_sglang/server.py)，后者默认端口 30000，使用 sampling_params.max_new_tokens。

~~~powershell
git diff v0.2.3 v0.3.0 -- lessons/ tests/test_lessons.py
python lessons/mini.py
python -m pytest -q tests/test_lessons.py
python -m pytest -q
~~~

实测专项 5 通过，全量 10 通过。示例在 CPU 运行。

## v0.3.1 · 增加 temperature、top-k 和 top-p

**问题**。上一版只能取最大 logit，无法表达随机采样。`Mini._select` 先处理 temperature，再按 top-k 屏蔽低分词，最后按累计概率 top-p 屏蔽尾部词。temperature 为零仍走 argmax，因此旧结果不变。

~~~powershell
git diff v0.3.0 v0.3.1 -- lessons/ tests/test_lessons.py
python lessons/mini.py
python -m pytest -q tests/test_lessons.py
python -m pytest -q
~~~

HTTP 的 `temperature`、`top_k`、`top_p` 字段会传给同一个采样函数。`top_k=1` 与贪心结果一致。当前没有随机种子、重复惩罚或 batch 级采样，下一步继续拆分服务响应和流式输出。

实测 Windows CPU、本地 SmolLM，专项 6 通过，全量 11 通过。未测 CUDA 和吞吐性能。

## v0.3.2 · 流式生成与 SSE

**问题**。`generate` 只有所有 token 完成后才返回，客户端无法显示实时进度。新增 `Mini.stream`，每轮取出当前已解码文本相对上一轮的增量。HTTP 新增 `/generate/stream`，用 Server-Sent Events 发送 JSON 片段，最后发送 `data: [DONE]`。

~~~powershell
git diff v0.3.1 v0.3.2 -- lessons/ tests/test_lessons.py
python -m pytest -q tests/test_lessons.py
python -m pytest -q
~~~

测试将流式片段拼接后与 `generate` 对照，并通过 FastAPI TestClient 检查 SSE 结束标记。当前流式接口仍使用单模型锁，没有连续合批和断开客户端后的取消回收。

实测 Windows CPU、本地 SmolLM，专项 7 通过，全量 12 通过。未测 CUDA 和吞吐性能。

## v0.3.3 · 请求级随机种子

**问题**。温度采样每次运行都可能不同，回归测试难以复现。新增可选 `seed`，为每个请求建立独立的 `torch.Generator`，传入 `multinomial`。不设置 seed 时继续使用随机状态，temperature 为零时不消耗随机数。

~~~powershell
git diff v0.3.2 v0.3.3 -- lessons/ tests/test_lessons.py
python -m pytest -q tests/test_lessons.py
python -m pytest -q
~~~

相同 prompt、采样参数和 seed 必须得到相同文本。当前生成器固定在 CPU，CUDA 设备的 generator 选择留到 GPU 章节处理。

实测 Windows CPU、本地 SmolLM，专项 8 通过，全量 13 通过。

## v0.3.4 · 最小 OpenAI 文本补全协议

**问题**。原生 `/generate` 适合教程内部调用，外部客户端通常发送 `model` 和 `prompt`。新增 `/v1/completions`，将 `prompt` 和 `count` 转换到同一个 `Mini.generate`，返回 `choices[0].text`。

~~~powershell
git diff v0.3.3 v0.3.4 -- lessons/ tests/test_lessons.py
python -m pytest -q tests/test_lessons.py
python -m pytest -q
~~~

本版本只实现非流式文本补全，模型名暂时固定为 `local`，不包含 chat 模板、usage 或完整 OpenAI 错误格式。

实测 Windows CPU、本地 SmolLM，专项 9 通过，全量 14 通过。

## v0.4.0 · 静态批处理

**问题**。前面的接口一次只接收一个 prompt，无法把多个请求交给同一次模型 forward。新增 `generate_batch`，左侧 padding 后把多个序列组成 `[batch, sequence]` 张量，每轮一次性取出每一行的最后位置 logits。

~~~powershell
git diff v0.3.4 v0.4.0 -- lessons/ tests/test_lessons.py
python -m pytest -q tests/test_lessons.py
python -m pytest -q
~~~

本版本是静态批处理。所有请求使用相同生成步数，暂不做请求加入、完成即释放或 KV Cache 复用。为了保证可读性，每轮仍重算完整序列，下一课再把缓存接入 batch。

实测 Windows CPU、本地 SmolLM，专项 10 通过，全量 15 通过。

## v0.4.1 · 批处理接入 KV Cache

**问题**。v0.4.0 虽然一次计算多个请求，却每轮重算整个序列。`generate_batch_cached` 在第一轮保存 batch 维度的 `past_key_values`，后续只传入形状为 `[batch, 1]` 的新 token，同时把 attention mask 扩展一个位置。

~~~powershell
git diff v0.4.0 v0.4.1 -- lessons/ tests/test_lessons.py
python -m pytest -q tests/test_lessons.py
python -m pytest -q
~~~

测试同时核对缓存 batch 的文本结果和静态 batch 一致，并用 forward hook 验证输入宽度为 `5、1、1、1`。当前 batch 仍要求所有请求使用相同生成步数，尚未实现完成请求提前释放和连续加入。

实测 Windows CPU、本地 SmolLM，专项 11 通过，全量 16 通过。

## v0.4.2 · 批量请求完成状态

**问题**。静态 batch 假设所有请求生成相同步数，某一行遇到 EOS 后仍会继续计算。新增 `generate_batch_until_eos`，为每行维护 finished 状态和独立 token 列表。命中 EOS 的行停止追加文本，其他行继续运行到结束或预算上限。

~~~powershell
git diff v0.4.1 v0.4.2 -- lessons/ tests/test_lessons.py
python -m pytest -q tests/test_lessons.py
python -m pytest -q
~~~

当前仍使用矩形 batch，完成行会用 pad token 占位，因此还没有真正释放计算槽位。这个限制会在 scheduler 章节解决。

实测 Windows CPU、本地 SmolLM，专项 12 通过，全量 17 通过。

## v0.5.0 · 请求队列与取消状态

**问题**。前面的 batch API 直接接收列表，缺少请求生命周期和取消边界。新增 `lessons/scheduler.py`，定义 Request、状态枚举和 FIFO Scheduler。提交后进入 WAITING，运行时进入 RUNNING，完成后 FINISHED，运行前取消则 CANCELLED。

~~~powershell
git diff v0.4.2 v0.5.0 -- lessons/ tests/test_lessons.py
python -m pytest -q tests/test_lessons.py
python -m pytest -q
~~~

当前调度器仍逐请求调用 `engine.generate`，没有合批和公平调度。它的作用是先固定请求状态机，下一课再替换执行策略。

实测 Windows CPU、本地 SmolLM，专项 13 通过，全量 18 通过。

## v0.5.1 · 调度器驱动批量执行

**问题**。v0.5.0 的队列虽然有状态，却仍逐请求调用引擎。`run_batch` 收集所有 WAITING 请求，统一标记 RUNNING，再调用 `generate_batch_cached`，最后把每一行文本写回对应 Request。

~~~powershell
git diff v0.5.0 v0.5.1 -- lessons/ tests/test_lessons.py
python -m pytest -q tests/test_lessons.py
python -m pytest -q
~~~

当前批次仍使用相同的最大生成步数，结果按请求顺序映射。不同预算和完成行释放将在 continuous batching 章节处理。

实测 Windows CPU、本地 SmolLM，专项 14 通过，全量 19 通过。

## v0.5.2 · 每个请求独立生成预算

**问题**。v0.5.1 用所有请求的最大 count 运行 batch，短请求会被多算。现在 `generate_batch_cached` 接受整数或 count 列表，调度器传入每个 Request 自己的预算，最后按行裁剪结果。

~~~powershell
git diff v0.5.1 v0.5.2 -- lessons/ tests/test_lessons.py
python -m pytest -q tests/test_lessons.py
python -m pytest -q
~~~

本版本仍会执行最大步数，只在输出阶段裁剪。下一课将维护 active 行集合，在运行中跳过已经完成或预算耗尽的行。

实测 Windows CPU、本地 SmolLM，专项 15 通过，全量 20 通过。

## v0.5.3 · active 行与独立预算

**问题**。v0.5.2 只在输出阶段裁剪短请求，无法表达 batch 中哪些请求仍然活跃。新增 `generate_batch_active`，维护请求原始顺序、每行生成预算和 active 行集合，结果按原顺序回填。

~~~powershell
git diff v0.5.2 v0.5.3 -- lessons/ tests/test_lessons.py
python -m pytest -q tests/test_lessons.py
python -m pytest -q
~~~

本版本先固定 active 行的数据结构和结果回填。KV cache 的行压缩、请求中途加入和真正的连续批处理仍未实现，后续会单独验证 cache batch 维度重排。

实测 Windows CPU、本地 SmolLM，专项 16 通过，全量 21 通过。

## v0.5.4 · 动态 batch 的 active 行

**问题**。v0.5.3 只记录 active 行，仍按固定矩形 batch 重算。新增 `generate_batch_compact`，每轮只构造尚未耗尽预算的行，并把结果按原始请求顺序回填。为避免不同长度 prompt 的最后位置落在 padding 上，动态 batch 使用左对齐有效 token 和 attention mask。

~~~powershell
git diff v0.5.3 v0.5.4 -- lessons/ tests/test_lessons.py
python -m pytest -q tests/test_lessons.py
python -m pytest -q
~~~

这是动态 batch 的正确性参考实现，仍会重算 active 序列，没有复用 KV Cache。后续要把同样的 active-row 逻辑迁移到 cache batch，并测量实际 token 计算量。

实测 Windows CPU、本地 SmolLM，专项 17 通过，全量 22 通过。

## v0.6.0 · KV Cache Block Pool

**问题**。模型返回的 KV Cache 还没有生命周期管理，调度器无法知道一个请求需要多少显存页。新增 `BlockPool`，按固定 `tokens_per_block` 将 token 预算换算成 block，支持 reserve、容量不足、release 和重复释放错误。

~~~powershell
git diff v0.5.4 v0.6.0 -- lessons/ tests/test_lessons.py
python -m pytest -q tests/test_lessons.py
python -m pytest -q
~~~

这是 CPU 上的资源模型，不存储真实 K/V 张量，也没有分页 attention。下一课将把 block allocation 绑定到请求生命周期。

实测 Windows CPU、本地 SmolLM，专项 18 通过，全量 23 通过。

## v1.0.0 稳定验收
完整验收矩阵和限制见 [发布验收](../docs/RELEASE_v1.0.0.md)。v1.0.0 冻结单设备教学版范围，后续功能使用新的 v1.x.y 版本。
