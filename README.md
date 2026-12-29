# mini-sglang

用一个命令在本机部署一个 Hugging Face 因果语言模型。支持 Python 调用、原生 HTTP 生成、OpenAI 风格的文本补全和聊天，以及 SSE 流式输出。独立项目，无需安装 SGLang。

[源码教程 · 跟踪一次推理](docs/tutorials/README.md) · [逐轮观察示例](examples/trace_decode.py)

## 从零实现

[逐版动手教程](lessons/README.md) · [课程代码](lessons/mini.py) · [逐版测试](tests/test_lessons.py)。从 v0.2.0 开始，每次只对比一个增量。直接部署请继续往下读。

## 启动

建议使用 Python 3.12 和独立虚拟环境。在仓库根目录执行以下 PowerShell 命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\mini-sglang.exe --model-path HuggingFaceTB/SmolLM2-135M-Instruct --device cpu
```

Linux 用 `.venv/bin/python` 和 `.venv/bin/mini-sglang`。首次下载需要网络，也可将模型 ID 换成包含权重、配置和分词器的本地目录。已安装 CUDA 版 PyTorch 的用户可指定 `--device cuda`。默认 auto 优先使用 CUDA。

## 发一个请求

另开 PowerShell，使用同一地址。启动完成后也可以打开 [交互文档](http://127.0.0.1:30000/docs)。

```powershell
$base = "http://127.0.0.1:30000"
$body = @{text="The capital of France is"; sampling_params=@{max_new_tokens=12; temperature=0}} | ConvertTo-Json
(Invoke-RestMethod "$base/generate" -Method Post -ContentType "application/json" -Body $body).text
```

聊天请求需要模型自带 chat template。服务默认将模型命名为 `local`，可用 `--served-model-name` 更改。

```powershell
$body = @{model="local"; messages=@(@{role="user";content="What is a KV cache?"}); max_tokens=64} | ConvertTo-Json -Depth 5
(Invoke-RestMethod "$base/v1/chat/completions" -Method Post -ContentType "application/json" -Body $body).choices[0].message.content
```

基础模型请用 `/generate` 或 `/v1/completions`。按 Ctrl+C 停止服务。

## 适用范围

单进程、单模型、单设备，服务串行解码。支持标准 Transformers KV 缓存、贪心解码和温度采样。OpenAI 接口仅覆盖常用文本字段。没有连续合批、跨请求前缀复用、分布式执行或鉴权。默认只监听本机，请勿直接暴露到公网。

[Python 示例、流式协议与验收](docs/tutorials/README.md) · [版本记录](CHANGELOG.md)

## 推送到 GitHub

先在 `pitmates` 和 `a2-teamwork` 下分别创建同名空仓库 `mini-sglang-step-by-step`，再在本机完成 GitHub HTTPS 认证。仓库根目录执行以下脚本即可推送 `main`、`develop` 和全部版本标签。

```powershell
.\scripts\push-to-github.ps1
```

脚本不会创建远程仓库，不会保存密码或令牌。也可以指定其他组织或仓库名。

```powershell
.\scripts\push-to-github.ps1 -RepositoryName "mini-sglang-step-by-step" -Owners @("pitmates", "a2-teamwork")
```

当前稳定标签为 v1.0.0。这是面向学习和单设备部署的精简实现，不等同于生产版 SGLang。
