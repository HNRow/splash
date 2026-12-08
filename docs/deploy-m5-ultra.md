# 在 M5 Ultra 上部署 DeepSeek-V4.1-Flash

本文说明本分支（`feat/ds41-1.7.7`）的生产部署方式：从源码编译、准备权重、装配模型目录、用 launchd 常驻服务、验收，以及升级和回退。适用版本为 `e7301b4a`。版本概况、性能和质量见 [README](../README.md)。

文中路径用 `~/llm` 作根目录，可以按需替换。命令都在部署机上执行，除非另有说明。

## 架构

```text
launchd（com.local.splash，KeepAlive）
  └─ run-splash.sh        读取密钥文件和 env 文件，做单模型互斥检查
      └─ python -m server.server          HTTP API：OpenAI / Anthropic 协议、鉴权、调度
          └─ build/splash serve-native    Metal 引擎：目标模型 + DSpark 草稿 + 视觉
               模型目录 .resolved/<hash>/  （指向原生 safetensors 权重和 DSpark GGUF）
```

每个构建放在独立的部署目录里（例如 `~/llm/splash-next/absorb-<提交>`）。切换版本只需修改 env 文件中的两行路径，然后重启进程；回退时把 env 文件改回原样即可。

## 1. 硬件与系统

| 项目 | 要求 | 生产实测环境 |
| --- | --- | --- |
| 机器 | Apple M5 Ultra，80 核 GPU | Mac Studio M5 Ultra，36 核 CPU，80 核 GPU |
| 统一内存 | 512 GB（更小内存未测试） | 512 GB。520K 上下文请求时 Metal 峰值约 301 GiB |
| SSD 可用空间 | 至少 600 GB；开启持久缓存时预留更多 | 权重 510 GB，草稿 8 GB，持久缓存每日写入上限 100 GB |
| 系统 | macOS 26.4 或更新 | macOS 27.2 |
| 编译工具 | Xcode 26 或更新，Metal 4 编译器需支持 `uint4b_format` | 在另一台 Apple 芯片 Mac 上编译后拷贝 |
| Python | 3.12–3.14 | 3.12 |

Engram 表约 189 GiB（193,365 MiB），不常驻内存，运行时从 SSD 流式读取，内存中只保留 32 GiB 行缓存（`--ple-memory 32G`）。因此 SSD 的读带宽会影响长提示预填充。

同一时间只能加载一个模型。两份 500 GB 级权重同时驻留会耗尽统一内存。启动新实例前，必须确认旧的 `build/splash serve-native` 进程已经退出。

## 2. 编译

```bash
git clone https://github.com/HNRow/splash.git ~/src/splash
cd ~/src/splash
git checkout feat/ds41-1.7.7
make -j8
```

产物在 `build/`：

| 文件 | 说明 |
| --- | --- |
| `build/splash` | 引擎可执行文件 |
| `build/splash.metallib` | 全部 Metal 内核，约 106 MB |
| `build/host-step.metallib` | 主机步内核 |
| `*.config` | 构建配置摘要，用于核对两端是否为同一构建 |

可以在任意满足工具链的 Apple 芯片 Mac 上编译，再拷贝到 M5 Ultra。生产构建就是在 M2 Max 上编译的。

如果部署机还没有接受 Xcode 许可，`/usr/bin/python3` 和 `/usr/bin/git` 会直接报错退出。可以执行 `sudo xcodebuild -license accept`，或者改用独立的 venv Python。也可以设 `DEVELOPER_DIR=/Library/Developer/CommandLineTools` 后再编译。

### 改动后的定向测试

只需跑改动涉及的测试。下面三项覆盖本版本的解码融合、草稿 lm_head 量化和 Markov 训练器：

```bash
make build/engine-tests/deepseek41-kernels build/engine-tests/gguf-preparation \
     build/engine-tests/dspark-markov-trainer
build/engine-tests/dspark-markov-trainer
MTL_SHADER_VALIDATION=1 build/engine-tests/deepseek41-kernels build/splash.metallib
build/engine-tests/gguf-preparation build/splash.metallib \
  dev/tests/fixtures/weight-goldens/goldens.json dev/tests/fixtures/mlx-quantization/fixture.json
```

`gguf-preparation` 开启 shader validation 时有 36 项失败，上游基线同样失败，所以不开校验运行。完整的 Metal 验收（54 项，约 1.5 小时）用 `make test-engine`，见 [validate.md](validate.md)。测试会占用 GPU，必须先暂停生产服务，不要和生产共用 GPU。

## 3. Python 环境

```bash
python3.12 -m venv ~/llm/splash-venv
~/llm/splash-venv/bin/pip install -r ~/src/splash/install/requirements.txt
```

服务端和模型装配都用这个 venv。

## 4. 下载目标权重

使用 `Infatoshi/DeepSeek-V4.1-Flash-1017-MXFP4-uncensored`，并固定 revision：

```bash
~/llm/splash-venv/bin/hf download Infatoshi/DeepSeek-V4.1-Flash-1017-MXFP4-uncensored \
  --revision f07d8148c7432ba5b713af890892fac0d4ae4379 \
  --local-dir ~/llm/models/DeepSeek-V4.1-Flash-1017-MXFP4-uncensored
```

共 104 个文件，510,315,518,165 字节。下载完成后，对照 Hub 上的 LFS 摘要逐个校验：

```python
# verify_weights.py：对照 Hub 元数据校验本地权重（LFS 文件比 SHA-256，其余比大小）
import hashlib
import sys
from pathlib import Path

from huggingface_hub import HfApi

REPO = "Infatoshi/DeepSeek-V4.1-Flash-1017-MXFP4-uncensored"
REVISION = "f07d8148c7432ba5b713af890892fac0d4ae4379"
root = Path(sys.argv[1])
bad = 0
for item in HfApi().model_info(REPO, revision=REVISION, files_metadata=True).siblings:
    path = root / item.rfilename
    if not path.is_file():
        print("缺失", item.rfilename)
        bad += 1
        continue
    if item.lfs:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 24), b""):
                digest.update(chunk)
        ok = digest.hexdigest() == item.lfs.sha256
    else:
        ok = path.stat().st_size == item.size
    if not ok:
        print("不一致", item.rfilename)
        bad += 1
print("全部通过" if bad == 0 else f"{bad} 个文件有问题")
sys.exit(1 if bad else 0)
```

```bash
~/llm/splash-venv/bin/python3 verify_weights.py ~/llm/models/DeepSeek-V4.1-Flash-1017-MXFP4-uncensored
```

## 5. 生成 DSpark 草稿 GGUF

DSpark 草稿的权重就在上面的仓库里。用 ds4 的提取工具把它转成 GGUF，过程中不改动任何权重值：路由专家保持原生 MXFP4；稠密权重能被 F16 精确表示时存 F16，否则存 F32。草稿的词嵌入和输出投影在运行时取自目标模型。

```bash
git clone -b ds4-v41-m5ultra https://github.com/HNRow/ds4-v41-m5ultra.git ~/src/ds4
mkdir -p ~/llm/ds4-models
~/llm/splash-venv/bin/python3 ~/src/ds4/gguf-tools/deepseek41_dspark.py \
  --hf ~/llm/models/DeepSeek-V4.1-Flash-1017-MXFP4-uncensored \
  --source-revision f07d8148c7432ba5b713af890892fac0d4ae4379 \
  --out ~/llm/ds4-models/DeepSeek-V4.1-Flash-1017-DSpark-MXFP4-uncensored.gguf
shasum -a 256 ~/llm/ds4-models/DeepSeek-V4.1-Flash-1017-DSpark-MXFP4-uncensored.gguf
```

生产所用文件为 7,966,294,016 字节，SHA-256 为 `c03b70ce54146916e31f0dbad1138fa5e30e3c99631d8698d073b998eaf3bfce`。

## 6. 建立部署目录

每个构建一个目录。目录里放源码中的 `server/`、`install/` 和编译产物：

```bash
SHA=$(git -C ~/src/splash rev-parse --short=8 HEAD)
DEPLOY=~/llm/splash-next/absorb-$SHA
mkdir -p $DEPLOY/build
git -C ~/src/splash archive HEAD server install | tar -x -C $DEPLOY
cp ~/src/splash/build/{splash,splash.config,splash.metallib,splash.metallib.config,host-step.metallib,host-step.metallib.config} $DEPLOY/build/
shasum -a 256 $DEPLOY/build/splash $DEPLOY/build/splash.metallib
```

如果在另一台 Mac 上编译，用 `scp` 或 `rsync` 传输 `build/` 中的上述文件。传输后在两端各算一次 SHA-256，确认一致。

## 7. 装配模型目录

安装器把目标权重、草稿、视觉和分词器整合成一个带 `model.json` 的模型目录。它只建立符号链接、记录摘要，不复制权重：

```bash
cd $DEPLOY
mkdir -p ~/llm/splash-models-native ~/llm/logs
PYTHONPATH=$PWD HF_HUB_OFFLINE=1 ~/llm/splash-venv/bin/python3 -P -m install.local \
  --models ~/llm/splash-models-native \
  --draft-model ~/llm/ds4-models/DeepSeek-V4.1-Flash-1017-DSpark-MXFP4-uncensored.gguf \
  -- ~/llm/models/DeepSeek-V4.1-Flash-1017-MXFP4-uncensored
```

最后一行输出就是模型目录，形如 `~/llm/splash-models-native/.resolved/<64 位哈希>`。目录中的 `model.json` 应有 `target_format = mlx-affine`（即原生 safetensors）和 `vision_format = safetensors`。之后服务都使用这个目录。

如果报 `DeepSeek-V4.1-Flash loads from a GGUF only`，说明编译的不是本分支：上游 main 和 0afe8812 之前的提交不支持 DeepSeek-V4.1 的原生 safetensors。本分支的 `runtime/model/DeepSeek41.hpp` 中应有 `loadsSafetensors = true`。

## 8. 密钥、env 文件和启动脚本

### API 密钥

```bash
mkdir -p ~/llm/secrets
openssl rand -hex 32 > ~/llm/secrets/api-key
chmod 600 ~/llm/secrets/api-key
```

服务从 `SPLASH_API_KEY` 环境变量读取密钥。启动脚本从文件读出密钥后再导出，这样密钥不会出现在进程参数或 plist 中。不要把密钥写进仓库。

### env 文件：`~/llm/splash/ops/splash-prod.env`

切换版本时只改这个文件：

```bash
# 当前构建；回退时改回上一版的两行路径。用绝对路径，升级脚本按原文替换。
export SPLASH_ROOT=/Users/YOUR_USER/llm/splash-next/absorb-e7301b4a
export SPLASH_BINARY=/Users/YOUR_USER/llm/splash-next/absorb-e7301b4a/build/splash
export SPLASH_MODEL_DIR=/Users/YOUR_USER/llm/splash-models-native/.resolved/<模型目录哈希>
# 多路解码的批内专家重路由（8 路 +13%，单路不触发）
export SPLASH_DS41_OEA=4,12,9
```

### 启动脚本：`~/llm/splash/ops/run-splash.sh`

```bash
#!/usr/bin/env bash
# 功能：Splash 生产启动封装。从受保护文件读取 API 密钥，做单模型互斥检查后 exec 启动服务。
set -euo pipefail

SPLASH_ENV_FILE="${SPLASH_ENV_FILE:-$HOME/llm/splash/ops/splash-prod.env}"
SPLASH_PYTHON="${SPLASH_PYTHON:-$HOME/llm/splash-venv/bin/python3}"
SPLASH_API_KEY_FILE="${SPLASH_API_KEY_FILE:-$HOME/llm/secrets/api-key}"
# shellcheck disable=SC1090
source "$SPLASH_ENV_FILE"

SPLASH_API_KEY="$(tr -d '\r\n' < "$SPLASH_API_KEY_FILE")"
[[ -n "$SPLASH_API_KEY" ]] || { echo "[splash] API key file is empty" >&2; exit 1; }
export SPLASH_API_KEY

# 单模型互斥：严禁同时加载两份模型。
if pgrep -f "build/splash serve-native" >/dev/null 2>&1; then
  echo "[splash] another engine is still running" >&2
  exit 1
fi

ulimit -n 65536 || true
cd "$SPLASH_ROOT"
exec "$SPLASH_PYTHON" -u -m server.server "$SPLASH_MODEL_DIR" \
  --model Infatoshi/DeepSeek-V4.1-Flash-1017-MXFP4-uncensored \
  --served-model-name deepseek-v4.1-flash --announce-served-name \
  --binary "$SPLASH_BINARY" \
  --host 0.0.0.0 --port 8000 --allowed-host "$(scutil --get LocalHostName).local" \
  --max-concurrent-requests 8 \
  --activations auto \
  --cache-history-spacing 64K \
  --ple-memory 32G \
  --idle-release off \
  --persistent-cache --cache-dir "$HOME/llm/splash-cache" --max-cache-disk-writes 100G
```

| 参数 | 作用 |
| --- | --- |
| `--served-model-name deepseek-v4.1-flash --announce-served-name` | 客户端使用短模型名，响应中也返回这个名字 |
| `--host 0.0.0.0 --allowed-host <名字>.local` | 局域网可访问。用 mDNS 名访问时，Host 头必须在白名单内 |
| `--max-concurrent-requests 8` | 最多 8 路并发解码，与 OEA 和多路 Copy Draft 的调优一致 |
| `--activations auto` | 在 M5 上使用 INT8 激活的矩阵乘（预填充 MoE 等），其余保持 BF16 |
| `--ple-memory 32G` | Engram 表的内存行缓存，其余从 SSD 流式读取 |
| `--idle-release off` | 空闲时不释放模型，避免重新加载 500 GB 权重 |
| `--cache-history-spacing 64K` | 长对话的历史恢复点间隔 |
| `--persistent-cache …` | 重启后保留前缀缓存，每日最多写 100 GB |

### launchd：`/Library/LaunchDaemons/com.local.splash.plist`

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key><string>com.local.splash</string>
    <key>UserName</key><string>YOUR_USER</string>
    <key>GroupName</key><string>staff</string>
    <key>ProgramArguments</key>
    <array>
        <string>/bin/bash</string>
        <string>/Users/YOUR_USER/llm/splash/ops/run-splash.sh</string>
    </array>
    <key>EnvironmentVariables</key>
    <dict>
        <key>HOME</key><string>/Users/YOUR_USER</string>
        <key>PATH</key><string>/Users/YOUR_USER/llm/splash-venv/bin:/usr/bin:/bin</string>
    </dict>
    <key>RunAtLoad</key><true/>
    <key>KeepAlive</key><true/>
    <key>ThrottleInterval</key><integer>15</integer>
    <key>ExitTimeOut</key><integer>60</integer>
    <key>SoftResourceLimits</key><dict><key>NumberOfFiles</key><integer>65536</integer></dict>
    <key>HardResourceLimits</key><dict><key>NumberOfFiles</key><integer>65536</integer></dict>
    <key>StandardOutPath</key><string>/Users/YOUR_USER/llm/logs/splash.stdout.log</string>
    <key>StandardErrorPath</key><string>/Users/YOUR_USER/llm/logs/splash.stderr.log</string>
</dict>
</plist>
```

```bash
sudo cp com.local.splash.plist /Library/LaunchDaemons/
sudo launchctl bootstrap system /Library/LaunchDaemons/com.local.splash.plist
```

设置了 `KeepAlive` 后，进程退出时 launchd 会自动拉起。因此重启服务只需结束 `server.server`：`pkill -TERM -f "[s]erver.server"`。

## 9. 验收

启动后约 1–1.5 分钟进入就绪状态：

```bash
KEY=$(tr -d '\r\n' < ~/llm/secrets/api-key)
# 等待就绪
until curl -s -m 3 -H "Authorization: Bearer $KEY" http://127.0.0.1:8000/status | grep -q '"ready": *true'; do sleep 2; done
# 不带密钥应返回 401
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/v1/models
# 真实生成：输出必须包含 323
curl -s -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  http://127.0.0.1:8000/v1/chat/completions \
  -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"17*19=? 只回答数字"}],
       "max_tokens":64,"temperature":0,"chat_template_kwargs":{"thinking":false}}'
# 启动日志：在线 Markov 默认关闭
grep "DSpark online Markov" ~/llm/logs/splash.stderr.log | tail -1
```

`/status` 显示就绪不代表能正常生成，必须用真实生成验收。还建议检查以下几项：Anthropic `/v1/messages` 的思考和 SSE 流式输出、工具调用往返、单张图片和 64 张图片识别（Splash 每个请求最多 64 张图）。

## 10. 升级与回退

升级时不要覆盖正在运行的部署目录，按第 6 节新建一个。确认新目录的二进制 SHA 与编译机一致后，按下面的流程切换。每一步失败都会自动回退：

```bash
OPS=~/llm/splash/ops
ENV=$OPS/splash-prod.env
NEW=~/llm/splash-next/absorb-<新提交>
OLD=$(sed -n 's#^export SPLASH_ROOT=##p' $ENV)
cp $ENV $ENV.before-<新提交>

# 1. 暂停生产：让 launchd 拉起的新进程卡在 HOLD 循环里，再结束当前服务
printf '%s\n' "while [[ -f $OPS/HOLD ]]; do sleep 5; done" >> $ENV
touch $OPS/HOLD
pkill -TERM -f "[s]erver.server"
while pgrep -f "build/splash serve-native" >/dev/null; do sleep 2; done

# 2. 在新目录跑改动涉及的测试（第 2 节），独占 GPU

# 3. 切换：去掉 HOLD 行，并替换路径
sed -e "s#$OLD#$NEW#g" -e '/HOLD/d' $ENV.before-<新提交> > $ENV
pkill -TERM -f "[r]un-splash.sh"; rm -f $OPS/HOLD

# 4. 按第 9 节验收；失败就回退：
# cp $ENV.before-<新提交> $ENV && pkill -TERM -f "[s]erver.server"
```

注意事项：

- 先确认旧引擎进程已经退出，再让新进程加载模型，避免两份模型同时驻留。
- 切换期间服务约中断 1.5–2 分钟，正在处理的请求会被中断。
- Metal 测试不会启动真实的 DS41 运行时，启动期问题只有真实加载后才会暴露。例如 1.7.7 合并时出现的视觉预热缓冲区过小（`ds41 image embedding buffer holds 10240 bytes, needs 40960`），所以第 4 步的真实生成验收不能省。

## 11. 运行时开关

都是环境变量，写进 env 文件后重启生效。默认值就是生产配置。

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `SPLASH_DS41_OEA` | 关（生产设为 `4,12,9`） | 多路解码时批内专家重路由，8 路吞吐 +13%；单路需另设 `SPLASH_DS41_OEA_SOLO=1` |
| `SPLASH_DSPARK_LM_HEAD` | `mxfp4` | 草稿输出头格式：`mxfp4`、`mxfp8`，或 `target`（复用目标模型的 BF16 头） |
| `SPLASH_DS41_ONLINE_MARKOV` | 关 | 在线学习 DSpark Markov 头。实测没有稳定收益，而且各请求共享学习状态，所以默认关闭 |
| `SPLASH_MHC_FUSED_MIX` | 开 | 解码时 mHC 混合合成单个内核，结果逐位一致 |
| `SPLASH_DS41_FUSED_ROTATION` | 开 | 解码时隐空间旋转与提交合并，结果逐位一致 |
| `SPLASH_MHC_POST_PRE_NORM` | 开 | 预填充时 mHC post 与下一子层的 pre-norm 融合，结果逐位一致 |
| `SPLASH_DS41_MOE_INT8` | 开 | 预填充 MoE 走 MXFP4×INT8 融合内核；设为 `0` 时退回 BF16 staged 路径 |
| `SPLASH_DS41_DENSE_ATTN_M64` | 关 | 稠密注意力 M64 瓦片，实测没有收益 |

`SPLASH_DS41_` 开头的其他开关是开发期的 A/B 对照用的，默认值即为测试过的组合，生产不要改。

## 12. 常见问题

| 现象 | 原因与处理 |
| --- | --- |
| `DeepSeek-V4.1-Flash loads from a GGUF only` | 编译的不是本分支，切到 `feat/ds41-1.7.7` 重新编译 |
| `DeepSeek-V4.1 runs with its Engram tables streaming, which these weights do not` | 引擎早于原生权重的 Engram 流式支持，同样需要换成本分支 |
| 启动后 launchd 反复重启 | 查看 `splash.stderr.log` 中最后一条异常。先回退 env 文件，再排查 |
| 客户端首包慢约 1.5 秒 | 用 `<名字>.local` 访问时，部分客户端先尝试 IPv6 链路本地地址，被拒后才回退到 IPv4。服务只监听 IPv4，可以直接用 IPv4 地址加 Host 头访问 |
| `requests support at most 64 images` | Splash 每个请求最多 64 张图，属已知限制 |
| 同一提示两次输出不完全一样 | `--verify-rows auto` 会按实测开销选择验证行数，草稿和并发情况不同时，批内数值会有差异，接近平局的 token 可能翻转。这不是数据损坏 |
