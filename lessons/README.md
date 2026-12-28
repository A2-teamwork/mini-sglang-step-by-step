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

## 索引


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
