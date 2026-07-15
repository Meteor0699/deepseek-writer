# DeepSeek Writer / DeepSeek Writer Studio

`deepseek-writer` 是面向长篇小说和一般文本创作的本地 CLI。它通过 DeepSeek 的 OpenAI 兼容接口执行单项生成、小说大纲、章节草稿、评审、改写、润色、候选比较、状态提取、批处理和候选评估。

`DeepSeek Writer Studio` 是新增的 Windows 本地桌面产品层。它使用 PySide6 管理小说项目、后台创作任务、AI 审核、人物/世界状态、人工批准、备份和 Word 导出；底层仍调用原有 pipeline、双模型路由、stable prefix、quality gate、resume、usage 和 ChapterState，GUI 不复制或替代核心业务逻辑。

CLI 不会把 API Key 保存到项目文件，也不会主动从 `.env`、Shell Profile 或密钥存储读取 Key。`eval` 默认使用完全离线的 local 模式；所有生成内容和自动评分都必须经过人工最终审核。本项目不保证内容可商用、平台审核通过、文学质量或收益。`pipeline` 仅编排单章、串行、可配置角色模型的工作流，不是无人值守的多章自动创作系统。

## 系统要求

- 推荐：python.org 官方 CPython 3.13 x64。
- 平台：Windows 10/11。
- Python ABI：`win-amd64`，SOABI 不应包含 `mingw`。
- 不推荐：MSYS2/MinGW Python ABI。

OpenAI SDK 依赖 `jiter` 等包含原生扩展的包。MinGW Python 与这些包提供的 Windows 预编译 wheel ABI 不兼容时，安装会退回到不受支持的 Rust 源码构建。问题核心是 ABI，不是简单地认定某个 Python 版本号永远不受支持。

验证解释器：

```powershell
D:\Python313\python.exe --version
D:\Python313\python.exe -c "import sysconfig; print(sysconfig.get_platform()); print(sysconfig.get_config_var('SOABI'))"
```

## 安装

```powershell
cd "D:\solo proj\deepseek-writer"

D:\Python313\python.exe -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

安装桌面应用和打包工具：

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev,desktop,build]"
```

`desktop` 使用 `PySide6-Essentials` 提供正式的 `PySide6` Python 命名空间，并安装 `python-docx`；`build` 安装 PyInstaller。CLI 用户无需安装这两个可选组。

## 发布到 GitHub

在仓库根目录双击或从命令提示符运行 `publish-github.cmd`。脚本会检查 Git 与 GitHub CLI、必要时通过 `winget` 安装 GitHub CLI、引导浏览器登录、运行本地测试、提交当前已跟踪的源码改动、推送当前分支，并创建草稿 PR。

它只添加已跟踪的项目文件和脚本自身；`.gitignore` 中的 EXE、`build/dist/`、`.venv/`、项目正文、导出文件、`.env` 和凭据文件不会被上传。可选地传入提交说明：

```cmd
publish-github.cmd "Update DeepSeek Writer Studio"
```

安装后验证：

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -c "import sysconfig; print(sysconfig.get_platform()); print(sysconfig.get_config_var('SOABI'))"
.\.venv\Scripts\dswriter.exe --help
```

后续命令建议始终显式使用虚拟环境入口：

```powershell
$python = "D:\solo proj\deepseek-writer\.venv\Scripts\python.exe"
$cli = "D:\solo proj\deepseek-writer\.venv\Scripts\dswriter.exe"
```

## DeepSeek Writer Studio

开发环境启动：

```powershell
cd "D:\solo proj\deepseek-writer"
.\.venv\Scripts\deepseek-writer-studio.exe
```

也可以使用：

```powershell
.\.venv\Scripts\python.exe -m deepseek_writer.studio
```

默认数据目录是 `%USERPROFILE%\Documents\DeepSeek Writer Studio`，可在启动进程中通过 `DEEPSEEK_WRITER_STUDIO_HOME` 覆盖。每个项目使用独立目录：

```text
projects/小说名/
├── project.yaml
├── brief.md
├── characters/
├── world/
├── outline/
├── chapters/
├── states/
├── evaluations/
├── tasks/
└── backups/
```

小说项目配置只保存小说元数据和兼容字段。Studio 的非敏感 API 配置独立保存在 `%APPDATA%\DeepSeekWriterStudio\config.yaml`；API Key 不进入该文件或任何小说项目文件。

### Studio API 设置与凭据

打开“模型与 API”页后，可以直接输入 DeepSeek API Key，无需配置环境变量、`.env` 或命令行。页面还可配置 Base URL，以及 writer、critic、evaluator、review-context-builder、state-extractor 五个角色模型。

- Base URL、五个模型 ID、缓存开关、最大重写次数和深度审核开关原子写入 `%APPDATA%\DeepSeekWriterStudio\config.yaml`；格式参见 [studio-api-config.example.yaml](examples/studio-api-config.example.yaml)。
- “仅本次使用”只在当前进程内存中保留 Key，关闭窗口时清除引用，不调用 keyring。
- “安全保存到本机”使用 `keyring` 的 Windows Credential Manager 后端，服务名为 `DeepSeekWriterStudio`，账户名为 `deepseek_api_key`。
- Key 输入框默认使用密码掩码；用户可主动显示 5 秒或立即隐藏。保存后输入框清空，下次启动只显示凭据状态，不会回填 Key。
- “删除已保存 API Key”经确认后同时删除 Credential Manager 凭据并清除会话 Key，不改动普通配置。

“测试连接”直接使用当前表单中的尚未保存 Key、Base URL 和模型 ID，在后台线程调用一次 `/models`。它不发送小说正文、不生成 token、不运行 pipeline、不测试缓存，也不会自动保存 Key 或普通配置。成功后显示实际验证的写作模型；失败会区分认证、超时、网络/API 地址、限流和模型不存在。该按钮是显式的 Live API 操作，可能受网络、代理、账号权限和服务端状态影响。

保存设置后即可创建或打开小说并点击“开始创作”。Studio 启动任务前会验证 Key、Base URL 和模型；缺失时停在设置页，不创建章节产物或 usage。统一凭据提供器按“当前 GUI 会话 → Windows Credential Manager → `DEEPSEEK_API_KEY` 环境变量”解析 Key，再通过线程局部临时上下文交给现有 pipeline。Key 不写入 YAML、SQLite、项目目录、pipeline report、checkpoint、日志、导出文件或崩溃报告。CLI 保持兼容，仍可独立使用下述环境变量。

### 桌面创作流程

“开始创作”在单独后台线程中串行执行：

```text
世界观 → 人物 → 总纲 → 单章计划
→ draft → critique → rewrite → polish
→ review-context → evaluation → proposed state
```

- 暂停在当前安全阶段结束后生效，不会强制终止正在写文件的 API 请求。
- 失败任务保留核心 pipeline checkpoint，下次从已有运行恢复。
- 已终止的审核运行不会被覆盖；“重新修改”会创建 `chapter-NNN-work-2` 等新版本目录。
- 审核页左侧显示最终候选正文，右侧显示总分、维度分、critical/high 问题和修改建议。
- 审核页提供“人工修改意见”输入区；点击“按人工意见重新修改”后，当前候选正文、原章节计划和人工意见会组成新的修订输入，再执行完整写作与审核流水线。意见正文不会写入日志或 pipeline report。
- 从第二章开始，Studio 会把最近 10 个已人工批准章节的完整正文，以及每章持久化的结构化章节记忆，与累计 `ChapterState` 一起提供给章节计划、写作、改写和审核阶段。章节记忆保存在 `states/chapter-memories/chapter-NNN.json`，记录场景、环境与地点变化、人物行动和知识、事件、物品、关系、伏笔、未决问题及结尾钩子；审核上下文不可用时至少保存经验证的章后状态作为降级记录。这样可以利用长上下文回看近期全文，同时用结构化记录维持更长期的细节。
- AI gate 通过仍不提交 canon。只有用户点击“人工通过”，才把候选章节写入 `chapters/chapter-NNN.md`，并把已验证 `proposed-state.json` 原子提交为当前状态。
- “批准后生成下一章”先执行同一人工审批和 canon 提交；只有审批成功后才显式启动下一章。审批失败或候选状态无效时不会发起下一章请求，也不存在无人值守连续生成。
- Word 导出只包含人工通过的章节，生成封面、静态目录、章节标题和正文；点击“导出 Word”后由 Windows 保存对话框选择目录和文件名，取消对话框不会写入文件，未填写 `.docx` 扩展名时会自动补全。
- 项目备份输出 ZIP；版本快照保存在项目 `backups/` 下。

### 打包 Windows EXE

```powershell
cd "D:\solo proj\deepseek-writer"
powershell -ExecutionPolicy Bypass -File ".\build\build.ps1"
```

成功后双击：

```text
build\dist\DeepSeekWriterStudio\DeepSeekWriterStudio.exe
```

构建使用 [DeepSeekWriterStudio.spec](build/DeepSeekWriterStudio.spec)，窗口模式不打开控制台。桌面程序使用 PyInstaller `onedir` 便携目录发布，避免单文件启动时在 `%TEMP%` 解压 PySide6 DLL 所导致的 `Failed to extract entry` 或 `decompression resulted in return code -1`。运行和复制时必须保留整个 `build\dist\DeepSeekWriterStudio` 文件夹，不能只移动其中的 EXE。打包关闭 UPX，降低安全软件误报或拦截运行库的概率。发布前仍应在干净 Windows 10/11 机器上验证启动、Qt 插件、网络代理、字体和 Word 导出。

### 当前桌面版边界

- 当前自动创作单位仍是单章，保留现有 pipeline 的有界重写和人工审批，不会无人值守连续生成整本小说。
- 暂停是阶段间协作式暂停；正在进行的远程请求不会被强杀。
- 项目列表只管理配置根目录下的项目，不会扫描用户电脑其他目录。
- 首版目录为静态章节列表，不是 Microsoft Word 动态 TOC 域。
- 示例模型名必须通过服务端 `/models` 验证；Studio 不会自动更换不可用模型。

## CLI 环境变量

| 变量 | 用途 | 默认值 |
| --- | --- | --- |
| `DEEPSEEK_API_KEY` | CLI API 认证；仅从当前进程环境读取 | 无 |
| `DEEPSEEK_BASE_URL` | OpenAI 兼容接口地址 | `https://api.deepseek.com` |
| `DEEPSEEK_MODEL` | 未显式指定模型时使用的模型 | `deepseek-v4-flash` |

只在需要 Live API 时由用户显式设置占位值：

```powershell
$env:DEEPSEEK_API_KEY = "<your-api-key>"
```

不要把 Key 写入 `.env.example`、源代码、JSONL、日志、元数据或 Git。local eval 和 batch `--dry-run` 不需要 API Key。不要为了测试而配置真实 Key；Live API 使用必须由用户明确发起。

## 命令总览

| 命令 | 用途 | 主要输入与输出 | API |
| --- | --- | --- | --- |
| `doctor` | 检查 Python、Key 是否已设置、Base URL、模型和目录可写性 | 诊断文本；Key 仅显示掩码状态 | 否 |
| `models` | 列出模型并确认默认模型存在 | 模型列表 | 是 |
| `generate` | 通用文本生成 | 提示词/文件、上下文；文本或 JSON 文件 | 是 |
| `fiction-outline` | 依据 brief 与小说圣经生成卷级 JSON 大纲 | 两个输入文件、输出文件 | 是 |
| `fiction-draft` | 根据已批准状态和章节计划生成章节草稿 | 四个输入文件、输出文件 | 是 |
| `critique` | 按 rubric 找问题，不重写正文 | 正文、rubric、JSON 输出 | 是 |
| `rewrite` | 按修改指令重写并保护既定事实 | 正文、指令、保护事实、输出 | 是 |
| `polish` | 只做语言与表达层面的润色 | 正文、预设 profile、输出 | 是 |
| `compare` | 匿名比较多个候选 | 重复 `--inputs`、rubric、JSON 输出 | 是 |
| `extract-state` | 请求模型从正文提取小说状态 JSON | 正文、schema 文件、输出 | 是 |
| `batch` | 串行分发八类写作任务 | UTF-8 JSONL、输出目录、JSON 报告 | dry-run 否；实际执行是 |
| `eval` | 使用统一 rubric 评估候选 | JSONL、JSON/YAML rubric、JSON 报告 | local 否；model 是 |
| `pipeline` | 串行执行单章草稿、评审、有限修订、评分与候选状态提取 | JSON/YAML 配置、运行目录、checkpoint 和报告 | dry-run 否；实际执行是 |

所有参数均以当前 CLI 为准：

```powershell
& $cli generate --help
```

## 单命令示例

下列 API 命令只展示真实 CLI 语法，不应在没有用户明确授权和有效环境配置时执行。

```powershell
& $cli doctor
& $cli models
```

通用生成：

```powershell
& $cli generate `
  --system-file ".\work\system-prompt.md" `
  --prompt-file ".\work\task.md" `
  --context-file ".\work\story-state.json" `
  --output ".\outputs\result.md" `
  --mode non-thinking `
  --max-tokens 4096 `
  --temperature 0.8 `
  --top-p 0.95 `
  --model deepseek-v4-flash `
  --format markdown
```

小说大纲与章节草稿使用位置参数：

```powershell
& $cli fiction-outline `
  ".\work\brief.md" `
  ".\work\story-bible.md" `
  ".\outputs\volume-outline.json"

& $cli fiction-draft `
  ".\work\story-bible.md" `
  ".\work\chapter-plan.md" `
  ".\work\recent-summary.md" `
  ".\work\style-profile.md" `
  ".\outputs\chapter.md"
```

评审、重写与润色：

```powershell
& $cli critique `
  ".\outputs\chapter.md" `
  ".\work\critique-rubric.md" `
  ".\outputs\critique.json" `
  --mode thinking

& $cli rewrite `
  ".\outputs\chapter.md" `
  ".\work\rewrite-instructions.md" `
  ".\work\protected-facts.md" `
  ".\outputs\chapter-rewritten.md"

& $cli polish `
  ".\outputs\chapter-rewritten.md" `
  natural-web-fiction `
  ".\outputs\chapter-polished.md"
```

`rewrite` 可以改变结构、情节表达和内容组织，但必须遵守修改指令与保护事实；`polish` 只改善语言风格，不应承担情节重写。可用 profile 包括 `natural-web-fiction`、`concise-narrative`、`dialogue-focused`、`suspense-paced`、`neutral-article` 和 `professional-article`。

候选比较与状态提取：

```powershell
& $cli compare `
  --inputs ".\examples\candidate-a.md" `
  --inputs ".\examples\candidate-b.md" `
  ".\examples\eval-rubric.yaml" `
  ".\outputs\comparison.json"

& $cli extract-state `
  ".\outputs\chapter-polished.md" `
  ".\examples\fiction-project-state.schema.json" `
  ".\outputs\project-state.json"
```

普通生成命令采用临时文件后替换正文，并生成不含完整提示词的 `.metadata.json` 旁车文件。`extract-state` 不写旁车元数据；它只在状态通过严格 JSON、内置 `ChapterState` Schema 和一致性检查后原子替换目标。CLI 当前没有 `--overwrite`；命令会替换同名目标。覆盖用户已有文件前应先征得确认或改用新路径。

## 推荐小说工作流

单命令仍可由用户或 Agent 显式组合；`pipeline` 提供以下固定的单章串行编排：

```text
fiction-outline
    ↓
fiction-draft
    ↓
critique
    ↓
rewrite
    ↓
polish
    ↓
eval / compare
    ↓
人工审核
    ↓
extract-state
```

每章开始前读取小说圣经、近期摘要和当前状态；完成后检查人物身份、关系、地点、时间线、伤势、物品、角色目标、知识边界、既定事实与伏笔，再更新状态文件。不要在未加载已有状态时盲目续写。

## Pipeline

第一版 `pipeline` 执行 `fiction-draft → critique → rewrite → polish → structural check → 可选 build-review-context → eval → 质量门禁 → extract-state`。`quality_gate_mode=auto` 时，local eval 使用 structural gate，只有正文为空/过短、占位符、严重重复、严重格式失衡或 high severity issue 等阻断问题才触发重写；model eval 才使用综合模型评分。model eval 即使已经通过门禁，只要仍返回明确的 issue、suggestion 或 weakness，且配置的最大重写次数还有余量，pipeline 也会把该次 evaluation/deep-review JSON 交给 writer，额外执行且只执行一次 `rewrite → polish → evaluation`；没有可操作反馈不会空转，达到重写上限也不会越界。local 的约 50–56 分是低置信度启发式参考，不是文学质量不合格结论，也不得因此反复调用 API。显式 `score` 可强制按分数门禁（local 下不推荐），显式 `structural` 则忽略 `min_score`。达到修订上限仍有当前策略的阻断条件时状态为 `quality_gate_failed`，不会提取或提交状态。它不运行 `fiction-outline` 或 `compare`，不支持并发、多候选、多模型评审、多章自动续写、上传、发布或无限重写。

配置支持 `.json`、`.yaml` 和 `.yml`，相对路径以配置文件目录为基准。示例见 [chapter-pipeline.yaml](examples/chapter-pipeline.yaml) 和 [chapter-001-brief.md](examples/chapter-001-brief.md)：

```powershell
& $cli pipeline --config ".\examples\chapter-pipeline.yaml" --dry-run
```

`--dry-run` 会校验配置、rubric、当前 `ChapterState`、全部输入和输出边界，并显示阶段、模型、评估模式、修订上限、门槛、状态提交策略及可能产生 API 调用的阶段；它不读取 API Key、不构造客户端、不创建正式运行目录，也不写正文或 checkpoint。实际执行前应始终先运行 dry-run。

正常运行会在 `output_dir` 写入稳定命名的草稿、评审、每轮 rewrite/polish/eval、独立的 `05-review-context-attempt-N.json`（启用时）、`checkpoint.json`、`pipeline-report.json` 和通过门禁后的 `proposed-state.json`。审核上下文不会追加进 `.md` 正文。每个成功阶段都记录输出 SHA-256；失败会停止后续阶段、保留已有输出，并写入脱敏报告和 checkpoint。修复外部问题后使用同一配置恢复：

```powershell
& $cli pipeline --config ".\examples\chapter-pipeline.yaml" --resume
```

resume 会严格核对配置摘要、chapter ID、模型、rubric、输入状态以及已完成输出的存在性和 SHA-256；任何变化都会拒绝恢复，不会静默从头执行或重复已成功的模型阶段。已成功或已耗尽质量门禁的 pipeline 不能再次 resume。

`commit_state` 默认是 `false`：门禁通过后只写经过严格 JSON、Pydantic 和一致性校验的 `proposed-state.json`，不会替换正式 canon。只有配置显式设为 `true` 且 `state_output` 位于 `output_dir` 内时，才会先生成 proposed state，再通过原子写入提交。即使 pipeline 成功，正文、评分和候选状态仍必须人工审核。

### Pipeline 提示缓存优化与遥测

DeepSeek 上下文缓存是服务端自动功能，客户端不能开启、关闭或保证命中。pipeline 默认的 `prompt_cache_strategy: stable_prefix` 只优化输入前缀：writer 阶段复用同一字节序列的 system message（协议版本、安全边界、写作规则、项目标识、规范化 `ChapterState` 和可选平台规则），阶段名、章节目标、正文、评审意见、rubric 与输出契约放在固定结构的动态 user message 中。model eval 使用独立 evaluator 前缀；不同模型之间不应预期共享缓存。可显式设为 `off` 做 A/B 排查，但这不代表关闭服务端缓存。

状态使用固定键序、UTF-8 中文、紧凑分隔符的 canonical JSON；有语义顺序的列表保持原顺序。文本只统一换行并移除末尾多余换行。稳定前缀不包含时间、绝对路径、pipeline ID、UUID、attempt 或输出文件名。协议结构发生实质变化时才升级 `DSWRITER_PROMPT_PROTOCOL`。

每个真实模型阶段在 `pipeline-report.json` 记录服务端实际返回的 `prompt_cache_hit_tokens`、`prompt_cache_miss_tokens` 和命中率，并按模型汇总；local eval 不计入。resume 的 reused 阶段保留历史统计但不重复计入当前恢复运行。字段缺失显示 `usage not reported`，不会伪装成 0% 命中；首次请求全 miss 也可能完全正常。缓存只涉及输入 token，输出 token 不算 cache hit。

dry-run 只显示 `prompt_cache_strategy`、协议版本和稳定前缀 SHA-256，不显示 Prompt、正文或任何凭据，也不伪造 token 数量。可用哈希比较 writer 前缀是否稳定；不要为提高命中而无限增长上下文或降低输入质量。Mock 测试只能证明前缀稳定及 usage 解析正确，不能证明服务端一定命中。

### 双模型写作与 AI 审核

新配置可按逻辑角色指定真实模型 ID：`writer` 负责 draft/rewrite/polish，`critic` 只输出可执行修改意见，`review_context_builder` 用 Flash 从最终待审正文提取事实导航材料，`evaluator` 独立评分并可执行一次深度复核，`state_extractor` 只提取候选状态。示例使用 Flash/Pro 名称，但这些名称不保证等于服务端当前模型 ID；运行前必须通过 `dswriter models` 验证并在 YAML 中填写真实 ID，缺失时不会自动降级。

- [chapter-pipeline.yaml](examples/chapter-pipeline.yaml)：低成本 local structural 审核，兼容旧配置。
- [chapter-pipeline-dual.yaml](examples/chapter-pipeline-dual.yaml)：Flash 写作 + Pro critique/evaluation，不启用自适应深度复核。
- [chapter-pipeline-dual-adaptive.yaml](examples/chapter-pipeline-dual-adaptive.yaml)：在临界分、低置信度、critical issue 或严重一致性冲突时，每个 attempt 最多执行一次独立深度复核。
- [chapter-pipeline-cache-off.yaml](examples/chapter-pipeline-cache-off.yaml)：仅用于 Prompt 前缀 A/B 排障。

`critique` 和 `evaluation` 严格隔离：critic 不打综合分、不知道门槛，也不决定放行；evaluator 看当前待评正文、章节目标、必要状态和 rubric，但看不到 critique、rewrite 内部指令、上一轮分数或通过门槛。deep-review 使用独立 system prefix 和请求，不接收首次评分，避免锚定。所有结果都必须通过 Pydantic；模型上报的总分不会被直接信任，最终采用 rubric 维度的本地重算结果。

writer 的第一次 rewrite 始终使用 critic 的结构化审稿意见。随后若 model evaluation/deep-review 已通过但仍留下可操作反馈，writer 会在剩余重写额度内再吸收一次该评估 JSON；修改后的正文必须重新 polish 和 evaluation，旧分数不会直接沿用。这一反馈迭代最多触发一次，并继续受 `max_rewrite_attempts` 限制。

`review_context.enabled` 默认是 `false`，旧配置不会增加调用。启用后，只有 polish 正文先通过本地 structural check 才调用 `build-review-context`。该阶段只输出严格 JSON，记录章节摘要、场景、人物、事件、因果、时间线、状态变化、伏笔和未解决问题；不得改写、评分、批准或替正文辩护。产物以 `source_text_sha256` 绑定当前 polish 正文，resume 仅在正文和上下文文件都未变化且重新校验通过时复用。正文改变会使旧上下文失效。

Pro evaluator 同时读取完整正文和已验证的 review context，但上下文只用于导航。正文始终是最高优先级证据；两者冲突时以正文为准，并在 `review_context_validation.mismatches` 中记录。带 review context 的 high/critical issue 必须附带可在正文中定位的证据。context API 或校验失败最多按 `max_retries` 重试一次；`required_for_evaluation: false`（默认）会标记 `review_context_status=unavailable` 并让 Pro 直接审正文，绝不会伪造摘要或自动放行。设为 `true` 时会停止并进入人工审核。

```yaml
review_context:
  enabled: true
  required_for_evaluation: false
  max_retries: 1
  validate_source_hash: true
```

审核上下文从不写入 canonical `ChapterState`。AI 门禁通过后仍只生成 `proposed-state.json`，默认 `commit_state=false`，正式 canon 必须由人工确认。

审核模式如下：

- `evaluation_mode: local` + `quality_gate_mode: auto`：只使用本地 structural gate，不调用 evaluator。
- `evaluation_mode: model` + `quality_gate_mode: auto`：自动解析为 hybrid，即 structural gate 和 model gate 均通过才放行。
- 显式 `score` 或 `structural`：保留兼容行为；显式 `hybrid` 使用双门禁。

hybrid 默认分段为：`weighted_total >= pass_score` 通过；`rewrite_score <= score < pass_score` 定向修改；更低分或 critical issue 触发完整重写。structural 不通过时先跳过 Pro evaluator，避免浪费 token。所有阈值和最大重写次数都来自 `review` 配置；达到上限后状态为 `needs_human_review`，不会无限循环。AI 门禁通过只产生 `approval_status: ai_gate_passed`，绝不会自动产生 `human_approved`、发布正文或提交正式 canon。

Flash 与 Pro 使用 writer、critic、review-context-builder、evaluator、deep-review、state-extractor 六类独立稳定前缀；不同模型之间不假定共享缓存。review-context 前缀只含角色边界、事实性规则和 JSON Schema，不含正文、attempt、路径或时间；正文与哈希位于动态 user message。报告按模型和角色保存真实 usage、缓存字段、验证状态及请求次数，local gate 不计 API usage，resume 的历史 usage 与当前调用分开。未执行真实 API 时不得声称服务端缓存命中。

## 状态提取

`ChapterState` 结构包含：世界观、人物档案、人物关系、已发生事件、时间线、地点、伏笔、已回收伏笔、未回收伏笔、角色当前目标、角色已知信息、角色未知信息、既定事实和下一章可继续情节点。

[fiction-project-state.example.json](examples/fiction-project-state.example.json) 是符合当前 Pydantic `ChapterState` 模型的机器可读示例。

`extract-state` 会检查 schema 文件可读，并在写盘前依次执行严格单一 JSON 对象解析、内置 Pydantic `ChapterState` Schema 校验和确定性一致性检查。它拒绝代码围栏、解释文字、未知字段、缺失或错误类型字段、重复 JSON 键及已知的角色引用、重复项和伏笔状态冲突。任何一步失败都会返回非零退出码，不创建新目标，也不改变已有状态文件；通过后才使用同目录临时文件、`fsync` 和 `os.replace` 安全替换。传入的 schema 文件用于向模型说明目标结构，最终强制校验以程序内置 `ChapterState` 为准。

自动校验只能确认结构和可确定的一致性，不能判断提取内容是否完整或在文学语义上正确。将状态作为正式 canon 前仍需人工核对。可用同一运行时加载器离线复验示例或状态文件：

```powershell
& $python -c "from pathlib import Path; from deepseek_writer.state import load_chapter_state; load_chapter_state(Path(r'.\examples\fiction-project-state.example.json')); print('state schema and consistency valid')"
```

## Batch

输入是 UTF-8 JSONL，每行一个对象，支持 BOM。batch 当前严格串行，已移除 `--max-workers`。

```powershell
& $cli batch `
  ".\examples\batch-tasks.jsonl" `
  ".\outputs\batch" `
  --dry-run
```

顶层字段与 `BatchTask` 一致：`id`、`command`、`input`、`output`、`model`、`system_prompt_file`、`metadata_output`、`parameters`。未知字段会失败。八个命令及其 `parameters`：

| command | `input` | `parameters` |
| --- | --- | --- |
| `generate` | 非空提示词 | `mode`、`max_tokens`、`temperature`、`top_p`、`format`、`context_files` |
| `fiction-outline` | brief 文件 | `story_bible` |
| `fiction-draft` | story bible 文件 | `chapter_plan`、`recent_summary`、`style_profile` |
| `critique` | 正文文件 | `rubric`、可选 `mode` |
| `rewrite` | 正文文件 | `instructions`、`protected_facts` |
| `polish` | 正文文件 | `profile` |
| `compare` | 必须省略 | `inputs` 文件列表、`rubric` |
| `extract-state` | 正文文件 | `schema` |

[batch-tasks.jsonl](examples/batch-tasks.jsonl) 同时给出了普通任务、compare 多候选任务和 extract-state 任务：

```json
{"id":"draft-prompt","command":"generate","input":"写一段不超过二百字的悬疑场景梗概。","output":"generated/scene-outline.md","parameters":{"mode":"non-thinking","format":"markdown"}}
{"id":"compare-candidates","command":"compare","output":"generated/comparison.json","parameters":{"inputs":["candidate-a.md","candidate-b.md"],"rubric":"eval-rubric.yaml"}}
{"id":"extract-project-state","command":"extract-state","input":"candidate-a.md","output":"generated/project-state.json","parameters":{"schema":"fiction-project-state.schema.json"}}
```

相对输入路径以 JSONL 所在目录为基准；输出路径必须相对于 `OUTPUT_DIR`，禁止绝对路径和 `../` 穿越。重复任务 ID、重复输出路径、未知命令或非法字段均会失败。

- 默认在首个失败后停止，之后的任务标记为 `skipped`。
- `--continue-on-error` 会继续剩余任务，但只要存在失败，命令仍返回非零退出码。
- `--dry-run` 完成解析、Schema、参数和路径校验，不构造客户端也不写正文；报告仍会写入 `batch-report.json`。
- 报告记录总数、成功、失败、跳过、dry-run 状态和每项安全错误，不写 API Key、完整提示词或异常堆栈。

## Eval

候选使用 UTF-8 JSONL；rubric 支持 `.json`、`.yaml` 和 `.yml`，均支持 BOM。示例见 [eval-candidates.jsonl](examples/eval-candidates.jsonl) 和 [eval-rubric.yaml](examples/eval-rubric.yaml)。

Rubric 的每个维度包含 `name`、`description`、`weight`，并可设置 `min_score`、`max_score` 和 `threshold`。维度必须非空且唯一；权重不能为负且至少一个大于零；报告同时保存原始权重与归一化权重。

### Local 模式

local 是默认模式，不读取 API Key、不构造 DeepSeek 客户端、不访问网络。它只做确定性、低风险的文本结构启发式检查；无法可靠判断的文学维度使用较低 `confidence`、`heuristic=true` 和局限警告。`objective_truth` 始终为 `false`。

```powershell
Remove-Item Env:DEEPSEEK_API_KEY -ErrorAction SilentlyContinue

& $cli eval `
  --input ".\examples\eval-candidates.jsonl" `
  --rubric ".\examples\eval-rubric.yaml" `
  --output ".\outputs\eval-local-report.json" `
  --mode local
```

### Model 模式

model 模式会产生 API 调用和费用，必须显式指定模型。客户端先通过 `/models` 校验模型，不会自动降级；只接受严格 JSON，结果经 Pydantic 校验。模型返回的总分和排名不会被信任，客户端会使用归一化权重重新计算，并保留 0.01 容差内的并列。报告不保存候选正文。

以下仅为语法示例，不在测试或文档验收中执行：

```powershell
& $cli eval `
  --input ".\examples\eval-candidates.jsonl" `
  --rubric ".\examples\eval-rubric.yaml" `
  --output ".\outputs\eval-model-report.json" `
  --mode model `
  --model deepseek-v4-flash
```

自动评分不是客观真值。不要机械选择总分最高的候选；还应检查硬伤、设定冲突、平台适配、风险、修改成本和用户目标。

## 测试与质量检查

```powershell
$python = "D:\solo proj\deepseek-writer\.venv\Scripts\python.exe"

& $python -m compileall src tests
& $python -m pytest -v
& $python -m pytest --cov=deepseek_writer --cov-report=term-missing --cov-fail-under=85
& $python -m ruff check src tests
& $python -m mypy src
```

测试启动时会清除 DeepSeek 环境变量，并全局禁止真实 socket、HTTP 和 HTTPS 连接。未 Mock 网络会立即报错：`Real network access is forbidden during tests`。model eval 测试完全使用 Mock，不需要 API Key。

当前版本验收快照：

- pytest：89 passed。
- coverage：87.65%。
- Ruff：passed。
- mypy：passed。

这是当前版本的快照；任何代码或测试变更后都应重新运行验收命令。

## 安全设计

- API Key 只从环境变量读取，不写文件。
- 用户可见错误经过脱敏，不显示 Authorization Header、Key 或完整提示词。
- 元数据不保存完整提示词、思维链或敏感响应头。
- OpenAI SDK 自动重试已关闭，避免错误请求产生额外费用。
- 模型不可用时明确失败，不自动切换模型。
- batch 报告不保存异常堆栈或正文。
- 正文使用临时文件加原子替换；覆盖已有目标前仍需人工确认路径。
- 模型输出必须经过人工审核，不能自动上传或发布。

## 常见错误

| 错误 | 原因 | 处理 |
| --- | --- | --- |
| `py` 不存在 | 未安装 Python Launcher | 直接使用 `D:\Python313\python.exe` 或虚拟环境解释器 |
| 使用了 MSYS2 Python | PATH 优先命中 MinGW ABI | 显式使用 python.org `win-amd64` 解释器重建 `.venv` |
| `jiter` / `maturin` 安装失败 | wheel 与 Python ABI 不兼容，退回 Rust 构建 | 删除旧 `.venv`，使用官方 CPython x64 重建并安装 |
| `dswriter` 不在 PATH | 虚拟环境未激活或入口未刷新 | 使用 `.\.venv\Scripts\dswriter.exe`；必要时重新 editable install |
| `DEEPSEEK_API_KEY is not set` | API 命令没有环境 Key | 仅在用户明确发起 Live API 时设置当前进程环境变量 |
| 模型不可用 | `/models` 未返回指定模型 | 查看 `models` 输出并由用户选择；不要自动替换 |
| batch JSONL 非法 | 某行不是对象或字段不符合 Schema | 确保一行一个 JSON 对象并先执行 `--dry-run` |
| 输出路径越界 | 使用绝对路径或 `../` | 将 `output` 改为 `OUTPUT_DIR` 内的相对路径 |
| YAML rubric 非法 | YAML 语法错误、重复维度或权重/范围非法 | 依据 `EvaluationRubric` 字段修正并重新运行 local eval |
| model eval 返回非 JSON | 模型输出不是严格 JSON | 任务失败；检查提示和模型，不从任意文本猜测 JSON |
| coverage 低于 85% | 新分支缺少有效测试 | 为真实分支补测试，不排除核心模块或降低阈值 |
| 测试触发网络拦截 | Mock 未注册或代码尝试真实连接 | 使用 respx、MockTransport 或明确 monkeypatch |

## Windows 与编码注意事项

- 包含空格的 Windows 路径使用双引号。
- JSON、JSONL、YAML 和文本文件推荐 UTF-8；加载器支持 BOM，新文件优先无 BOM UTF-8。
- JSONL 每行只能包含一个完整 JSON 对象。
- PowerShell 反引号必须是该行最后一个字符，后面不能有空格。
- 不要把输出写入 `.venv` 或 `src`；使用独立的 `outputs` 或用户指定目录。

## 卸载

```powershell
.\.venv\Scripts\python.exe -m pip uninstall deepseek-writer
Remove-Item -Recurse -Force .venv
```

删除虚拟环境不会删除存放在其他目录中的用户生成输出。执行递归删除前确认当前目录确实是本项目根目录。
