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
