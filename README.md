<p align="center">
  <img src="assets/castorcoder-logo.png" alt="CastorCoder · 水獭编码器 Logo" width="200" height="200">
</p>

<h1 align="center">CastorCoder</h1>

<p align="center">
  <em>一个可观测、工作区安全、仍然读得懂的 Claude Code 风格编程 Agent。</em>
</p>

> **来源说明**：本项目是基于 [he-yufeng/CastorCoder](https://github.com/he-yufeng/CastorCoder)
> 的改进版本，由个人维护，**不是**上游官方仓库。原作者署名与 MIT License 均予以保留。
> 详见 [许可与来源](#许可与来源)。

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-480%20passed-brightgreen.svg)](#验证与实测)
[![Coverage](https://img.shields.io/badge/coverage-81%25-brightgreen.svg)](#验证与实测)
[![Version](https://img.shields.io/badge/version-1.3.0-informational.svg)](CHANGELOG.md)

[更新日志](CHANGELOG.md) · [评测数据集](evals/datasets/README.md)

---

## 目录

- [项目简介](#项目简介)
- [核心特性](#核心特性)
- [安装](#安装)
- [快速上手](#快速上手)
- [命令行参考](#命令行参考)
- [会话内命令](#会话内命令)
- [配置参考](#配置参考)
- [权限与安全模型](#权限与安全模型)
- [Skills 与项目指令](#skills-与项目指令)
- [MCP 工具生态](#mcp-工具生态)
- [代码索引与混合检索](#代码索引与混合检索)
- [长期记忆](#长期记忆)
- [自进化 Playbook](#自进化-playbook)
- [SuperAgent 工单与后台任务](#superagent-工作项与后台任务)
- [开发者驾驶舱](#开发者驾驶舱)
- [确定性工作流与发布门禁](#确定性工作流与发布门禁)
- [工具健壮性调优](#工具健壮性调优)
- [作为 Python 库使用](#作为-python-库使用)
- [架构说明](#架构说明)
- [验证与实测](#验证与实测)
- [开发与贡献](#开发与贡献)
- [常见问题](#常见问题)
- [已知边界](#已知边界)
- [许可与来源](#许可与来源)

---

## 项目简介

CastorCoder 是一个运行在终端里的 AI 编程 Agent。它保留 Claude Code 最核心的反馈循环：

```text
用户输入 → 模型推理 → 工具调用 → 本地执行 → 结果回填 → 继续推理 → 最终回答
```

在这个主循环之外，CastorCoder 补齐了真实仓库里绕不开的工程能力：工作区安全边界、实例级工具注册、权限策略、并发调度、上下文压缩、代码索引、层次化长期记忆、可回滚的自进化 Playbook、会话持久化、结构化追踪、成本与轮次保护、本地可复现评测，以及发布门禁。

它既是可以直接使用的编程助手，也是一个结构清晰、可审计、可扩展的 Agent 系统实现：

- **想直接用它干活**：安装后配置模型即可在任意仓库中对话、读代码、改文件、跑测试。
- **想研究 Agent 工程**：每个关注点都有独立模块和对应测试，便于逐层阅读。
- **想二次开发**：工具、模型、策略、检索后端、MCP Server 都有明确扩展点。

项目要求 **Python 3.10–3.13**，支持 Windows、macOS 和 Linux。

---

## 核心特性

### 安全与权限

- **工作区边界**：所有内置文件工具都从固定根目录解析路径，默认拒绝 `..`、绝对路径与符号链接逃逸。
- **三档权限策略**：`plan`、`workspace`、`full_access` 在 Python 工具代码执行前统一判定；`full_access` 必须显式开启。
- **可交互审批**：`--approve` 会在被策略拦截的工具调用前询问，非交互环境自动拒绝，不会挂起。
- **参数化 Git 工具**：`shell=False` 构造 argv，只暴露 `status`、`diff`、`log`、`branch`、`show`、`blame` 等只读子命令；库中通过 `Agent(enable_git=True)` 开启。
- **网页访问防护**：`web_fetch` 拒绝非 http(s) 协议、内嵌凭据，以及解析到回环、私有、链路本地和保留地址的主机（SSRF 防护）。
- **输出脱敏**：常见 API Key、Token、密码模式在工具输出与配置展示中统一打码；`/config` 只显示 Key 是否已配置。

### 主循环与可靠性

- **ReAct 主循环**：模型与工具交替推进，所有工具调用 ID 都会得到对应结果，包括被权限拦截或触发保护的调用。
- **依赖感知并发**：相邻只读工具并发执行；写文件、Shell、任务状态和子 Agent 委派保持顺序，避免竞态。
- **死循环防护**：相同批次重复、同一调用重复、交替重放、连续工具失败都会以明确原因停止。
- **轮次上限的优雅处理**：达到 `max_rounds` 时，模型会基于已有证据做一次不带工具的最终回答，而不是直接丢弃上下文。
- **空回复重试**：推理模型把输出预算花在思考上时，可能返回空正文；主循环会丢弃空消息、提示模型简短作答，并以双倍输出上限重试（最多两次），仍为空时给出可见的 `empty_response` 停止原因，而不是静默结束。
- **双模式上下文压缩**：默认静态模式沿用固定阈值（裁剪工具输出、摘要旧轮次、接近上限时硬压缩）；`/compact-mode dynamic` 可切换为动态模式：按回复预留后的预算水位触发，用供应商返回的真实 Token 校准估算，先按需缩减工具输出，再做“原始任务 + 滚动摘要 + 最近原文尾部”的增量压缩。`/compact` 在两种模式下都可随时手动触发。
- **轮间结果裁剪**：模型已经读过的旧工具结果会在后续轮次自动缩短，最新一轮保持不变。
- **只读结果缓存**：相同只读调用在发生写操作前直接复用，减少重复 I/O。
- **原子文件修改与回滚**：写入使用临时文件原子替换，变更日志支持 `/undo` 恢复本次会话改过的文件。
- **单工具超时与输出上限**：工具可选择启用超时；所有输出统一限长并脱敏。

### 模型适配

- **OpenAI 兼容接口**：默认后端，可连接 OpenAI、DeepSeek、通义、Kimi、本地 Ollama/vLLM 等兼容服务。
- **LiteLLM 可选后端**：覆盖 Anthropic、Bedrock、Vertex 等非 OpenAI 兼容接口。
- **思考强度控制**：`/effort`（不带参数时方向键选择）与 `--effort` 支持 `auto/off/low/medium/high/max`；适配层会转换为 `reasoning_effort` 或 Anthropic 的 `thinking.budget_tokens`。
- **优雅降级**：供应商拒绝思考参数或 `stream_options` 时自动去掉该字段重试一次，并在 `/effort` 中解释原因。
- **用量回执**：每轮记录 Token、估算费用、轮次、工具数与耗时，并追加到本地用量账本。

### 检索与记忆

- **代码索引**：Python 用 AST 分块，Markdown 按标题分块，其他文本滑动窗口；SQLite FTS5 + 向量检索，RRF 融合排序，支持增量更新。
- **时间感知检索（TimelyRAG）**：查询里出现“as of 2024-03-01 / 上周 / before 2023-06”等时间线索时，在语义排序之上叠加有效区间距离，并可从归档版本中取回当时有效的代码；没有时间线索的查询排序完全不变。
- **精确引用**：`search_code` 返回 `path:line` 与符号名，而不是整文件倾倒。
- **可切换嵌入器**：默认离线哈希向量，也支持 `openai:text-embedding-3-small` 等语义向量。
- **层次化长期记忆**：按工作区隔离，覆盖 working / episodic / semantic / procedural / archive 五层；保留决策、约定、偏好、错误、事实、经验与技能等类型，支持内容去重、置信度、显著性、TTL、来源溯源与遗忘。
- **双时态记忆**：每条记忆带 `[valid_from, valid_to)` 有效区间；`revise` 产生新版本而不是覆盖旧内容，`search_memory(as_of=...)` 可以回答“当时我们相信什么”。
- **记忆巩固**：`/memory consolidate` 会把高价值工作记忆提升为长期记忆、合并近似重复项、把陈旧情景记忆降级到 archive；`gc` 只负责最终清理。
- **分层注入预算**：检索时按语义/情景/工作/程序记忆分配字符预算，槽位门按层限额，避免某类记忆挤占上下文。
- **记忆门控**：可选的检索预算门、分类槽位门与反模式过滤，防止把临时噪音写进长期记忆。
- **Markdown 镜像**：记忆可双向导出到人类可读的 `.castorcoder/MEMORY.md`。

### 自进化

- **可回滚的 Playbook**：从每轮运行中确定性提取信号（死循环、工具错误、轮次耗尽、用户纠正、验证成功），反思成带 id 的经验条目，增量策展进 `.castorcoder/evolution/playbook.json`；每次晋级前写版本快照，支持 `/evolve rollback`。
- **ACE 式增量策展**：条目去重合并、分类容量上限、helpful/harmful 反馈计数与自动淘汰，避免反复重写提示词造成的“简洁性偏见”和“上下文坍缩”。
- **安全边界**：默认关闭，`--evolve` 开启后默认 `observe`（只生成提案，人工 `/evolve promote`）；`auto` 也必须通过内容门禁（拒绝密钥、URL、代码围栏、瞬时运维状态与提示注入样式），且永不修改源码、权限策略或 Shell 白名单。
- **Procedural memory 与 SKILL 草案**：晋级经验会镜像进 `procedural` 记忆；证据充分的条目自动起草 `.castorcoder/evolution/skills-drafts/` 下的 `SKILL.md`，必须人工移动才会被技能目录发现。

### 工作流与质量

- **确定性 Graph 引擎**：非递归波次执行、DAG 循环上限、状态冲突检测，驱动 `CodeFixWorkflow` 与 `CodeReviewWorkflow`。
- **AutoRunner**：自动发现并运行 `pytest`、`unittest` 或项目测试入口，把退出码与日志反馈给 Agent，形成自纠闭环。
- **轮次审计**：`TurnAuditor` 检查工具调用成对性、未处理异常、路径越界与 Python 语法。
- **发布门禁**：`castorcoder gate` 依次运行单元测试与离线回归套件，输出结构化结论并写入 `.castorcoder/gate_report.json`。

### SuperAgent Harness

参考 DeepSeek `dsh-superagent` 原型移植并扩展的自主工作层，把“一次对话”升级为可授权、可派工、可追踪、可恢复的工作项：

- **工单与阶段**：`work_item` 为实质工作建立授权单元（mandate），记录范围、规则与策略版本；阶段由最新报告、注意力与 assignment 推导：`observed`、`queued`、`working`、`idle`、`awaiting_answer`、`awaiting_review`、`blocked`、`failed`、`interrupted`、`done`、`stopped`。
- **书面自主性规则**：`off / observe / auto` 三档；`auto` 不再放行任意推断工作，必须匹配 `autonomy_rules` 中一条已启用、范围覆盖、关键词匹配的规则。默认 `observe`，先记录“本来会做”的提案，再由 `/work accept` 接受。
- **mandate 再验证**：恢复会话时撤销不再满足当前策略的 inferred 授权，并把中断工单标记为 `interrupted`，避免旧授权悄悄继续。
- **结构化报告**：模型用 `progress / waiting / ready / blocked / failed / dropped / completed` 报告进展；`ready` 表示已自检待复核，`blocked` 与 `failed` 表示必须由人处理。
- **单问题注意力协议**：`ask` 只允许一个具体问题，可带选项；交互模式立即询问，非交互模式记录为 `awaiting_answer`，之后可用 `/work answer` 补答。
- **范围真正生效**：激活工单后，`read` 会拦截写文件与 Shell；`edit` 只允许写文件和聚焦验证命令（pytest、ruff、mypy、npm test 等）；`execute` / `full` 才放开长命令与后台任务。
- **隔离派工**：`work_item action=dispatch` 或 `/work dispatch` 为工单创建 Git worktree（分支 `castorcoder/W*`），在独立 worker 中执行，worker 只能通过 `worker_report` 回报；assignment、workspace 与准备命令结果全部落盘。
- **可靠后台任务**：`background_job` 启动长命令并立即返回；日志、PID、退出码持久化。通知走 outbox：模型成功看到结果后才确认，运行失败会放回队列，崩溃也不会丢。重启后未接管的进程标记为 `interrupted`；可选 `--auto-wake` 在任务完成后带上限地自动续航。
- **恢复协议**：恢复会话时完整重放历史、标记中断、再验证 mandate，并通过 outbox 注入恢复说明，要求先检查工作区与 Git 状态，避免重复外部动作。
- **审计与健康**：`ledger.jsonl` 记录 trigger、decision、work、dispatch、recovery；`/work decisions`、`/work triggers` 与 `/health` 可查；驾驶舱提供 `/api/health`、`/api/decisions` 和工单操作按钮。

### 可观测性

- **结构化事件**：模型轮次、工具调用、压缩、裁剪、记忆召回/写入、失败与停止原因统一产生事件。
- **JSONL 追踪**：默认写入 `.castorcoder/traces/`，可用 `--no-trace` 关闭。
- **实时状态行**：显示阶段、耗时与 Token；每次工具调用输出一条对齐的紧凑回执。
- **本地驾驶舱**：零第三方 Web 依赖的中文控制台，提供 Trace 瀑布流、Token 图表、记忆浏览、会话列表与门禁状态。

### 交互体验

- **Markdown 流式渲染**：标题、列表、代码围栏和表格按块渲染，而不是把 `##` 和反引号原样打到终端。
- **推理展示分级**：`brief` 先展示一小段再隐藏，`full` 完整流式展示，`off` 不展示。
- **会话自动保存、崩溃恢复与分支回退**：每轮结束自动保存，运行中另写 journal 检查点，关闭终端后仍可用 `castorcoder -c` 续跑未完成的一轮；`/new` 新建，`/sessions` 列表，`/resume` 方向键选择器；`/tree` 查看轮次树，`/rewind` 回到任意一轮并保留旧分支继续对话。
- **终端编码兼容**：检测到 GBK/cp936 控制台无法编码绘制字符时，自动切换为 UTF-8 输出。

### 工程化

- **分层配置**：默认值 < 全局 TOML < 项目 TOML < 环境变量 < 命令行参数。
- **完整 CLI**：doctor、单次任务、交互模式、会话恢复、Dashboard、门禁、Graph 子命令。
- **自动化验证**：414 项测试、分支覆盖率高于 80% CI 门槛；CI 覆盖 3 个操作系统 × 4 个 Python 版本。
- **工业级评测**：脚本化轨迹、35 条查询的检索消融与 k 扫描、时间检索基准、记忆召回、真实模型任务、SWE-bench 风格 F2P/P2P 仓库修复、Rubric Judge 校准、轨迹/安全硬约束、负向对照、pass@k / pass^k / flake rate、Wilson 区间、配对 bootstrap、JUnit 与可追溯 manifest。

---

## 安装

### 环境要求

| 项目 | 要求 |
|---|---|
| Python | 3.10、3.11、3.12、3.13 |
| 操作系统 | Windows、macOS、Linux |
| 网络 | 使用云端模型时需要；本地模型与离线评测不需要 |
| 可选依赖 | `litellm`（非 OpenAI 兼容供应商）、`pytest` / `ruff`（开发） |

### 推荐安装方式

使用 `pipx` 或 `uv tool` 安装到隔离环境，之后可在任意目录运行：

```bash
pipx install .
# 或
uv tool install .
```

安装后会同时提供 `castorcoder` 与简写 `castor` 两个命令，后者便于旧脚本迁移。

也可以使用普通虚拟环境：

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
```

> 在 Windows 上，如果不想每次激活虚拟环境，可以把 `.venv\Scripts` 加入 `PATH`，
> 或把 `castorcoder.cmd` 启动器放进一个已在 `PATH` 中的目录。

### 验证安装

```bash
castorcoder --version
castorcoder --doctor
```

`--doctor` 不会调用模型，只检查版本、工作区、供应商与模型、API Key 是否配置、权限模式、工具数量、Skills、索引、记忆、思考强度等设置。

### 配置模型

CastorCoder 默认使用 OpenAI 兼容接口。至少需要提供 API Key：

```bash
export OPENAI_API_KEY=sk-...
castorcoder --doctor
```

连接任意 OpenAI 兼容服务：

```bash
export CASTORCODER_API_KEY=your-key
export CASTORCODER_BASE_URL=https://your-gateway.example.com/v1
export CASTORCODER_MODEL=deepseek-flash
castorcoder
```

连接本地模型（Ollama 示例）：

```bash
export CASTORCODER_API_KEY=local
export CASTORCODER_BASE_URL=http://localhost:11434/v1
export CASTORCODER_MODEL=qwen3:32b
castorcoder
```

使用 LiteLLM 连接 Anthropic、Bedrock、Vertex 等：

```bash
python -m pip install -e ".[litellm]"
export CASTORCODER_PROVIDER=litellm
export CASTORCODER_MODEL=anthropic/claude-sonnet-4
castorcoder
```

以上设置也可以写进 `~/.castorcoder/config.toml`，见 [配置参考](#配置参考)。

### API Key 安全

- API Key 只从环境变量或本地配置文件读取，不会写入追踪、会话、报告或文档。
- `/config` 与 `--doctor` 只显示 Key 是否已配置，不打印明文。
- MCP Server 的环境变量在配置展示中同样会被整体打码。
- 代码与测试中不包含任何真实密钥；提交前请确认 `.env` 未被纳入版本控制。

---

## 快速上手

### 交互模式

```bash
cd /path/to/your/repo
castorcoder
```

启动后先显示 CastorCoder 的 ASCII 图标，以及当前模型、工作区、会话、权限策略、思考强度、轮次上限与追踪路径。输入行带有独立边框：提交后边框会保留在回滚区，下一轮再出现新的输入框，因此不同轮次之间始终有清晰的视觉分隔。直接输入任务即可，例如：

```text
阅读这个仓库的入口文件，说明请求从接收到返回经过哪些模块
```

输入 `/help` 查看全部会话内命令，输入 `quit` 或按 `Ctrl+D` 退出。

### 单次任务

```bash
castorcoder -p "运行测试，定位失败用例的根因并修复，最后再跑一次相关测试"
```

默认会在 `.castorcoder/traces/` 写入一条结构化追踪。临时提问可以关闭：

```bash
castorcoder --no-trace -p "解释 executor.py 里并发分组的规则"
```

### 继续与恢复会话

```bash
castorcoder -c              # 继续本工作区最近一次会话
castorcoder -r              # 方向键选择历史会话
castorcoder -r 20261112_153000_ab12   # 直接恢复指定会话
```

会话会在每轮结束后自动保存。恢复时会带回历史消息、模型与任务板，并**完整重放全部对话**：用户与助手消息按 Markdown 渲染，工具调用以紧凑回执显示，不再只显示最近 4 条截断消息。`/transcript [N]` 可随时再次重放，或只查看最近 N 轮。不同工作区的会话互相隔离，`castorcoder -c` 不会串到别的项目。

关闭终端或进程被杀死时，正在执行的一轮也不会丢：运行期间 Agent 会把消息原子地写入同名 `.journal.json` 检查点（用户提问、已发出的工具调用、已返回的工具结果）。下次 `castorcoder -c` 会优先恢复这份检查点；没有拿到结果的工具调用会被补上明确的“已中断”结果，避免下一轮请求因消息结构不合法而失败。模型会收到一次恢复提示，要求先检查工作区再继续。会话正常保存后检查点被清除；`/sessions` 与驾驶舱会把这类会话标记为“中断可恢复”。

### 会话回退与分支

会话内部按“轮”组织成一棵树，而不是只能向前追加的列表：

```text
/tree                 # 查看所有轮次与分支，* 标记当前位置
/rewind               # 方向键选择要回到的轮次
/rewind 2             # 按 /tree 中的编号回到第 2 轮之后
/rewind t3            # 按节点 ID 回到指定轮次
```

回到第 1 轮后直接提出新问题，就会从该节点长出**新分支**；原来的第 2、3 轮不会被删除，之后仍可 `/rewind` 回去继续。回退或切换节点后，终端会完整重放该分支的对话，界面内容与选中的节点一致。

每个节点只保存该轮新增的消息，因此分支不会成倍复制整段历史。`/compact` 会把当前节点改写为压缩后的完整快照，同时保留旧分支的原始内容。旧版本（schema 1/2）的平铺会话在加载时会自动合成一条线性轮次树，仍然可以逐轮回退。

### 选择思考强度

会话内：

```text
/effort          # 打开方向键选择器
/effort high     # 立即切换
/effort auto     # 恢复供应商默认
```

启动时：

```bash
castorcoder --effort high -p "排查这个并发竞争问题"
```

可选级别为 `auto`、`off`、`low`、`medium`、`high`、`max`，也接受 `none→off`、`minimal→low`、`xhigh→high`、`ultra→max` 等别名。默认 `auto` 表示不发送任何思考参数，保持供应商原有行为。

### 权限模式

```bash
castorcoder --permission-mode plan        # 只读分析，禁止修改与 Shell
castorcoder --permission-mode workspace   # 默认：只允许工作区内修改与安全命令
castorcoder --permission-mode full_access # 显式放开工作区边界
```

需要逐次确认时加 `--approve`；非交互运行中，被拦截的调用会直接拒绝并作为工具结果返回给模型。

### 代码检索

```bash
castorcoder --rebuild-index -p "定位工作区路径校验的实现位置"
```

会话内也可以直接检索：

```text
/index                 # 增量更新索引
/index --force         # 全量重建
/search 权限校验逻辑     # 混合检索，返回 path:line
/search 重试策略 --as-of 2024-03-01
                       # 取回该日期有效的版本（含归档修订）
```

### 长期记忆与自进化

```text
/memory stats
/memory layers
/memory search 发布流程
/memory search 发布流程 --as-of 2025-01-01   # 当时有效的版本
/memory consolidate
/memory gc
```

运行前会自动召回相关记忆并作为“检索到的数据”注入，运行后可自动沉淀；记忆按工作区隔离，不会跨项目污染。

自进化默认关闭，显式开启后默认只生成经验提案：

```bash
castorcoder --evolve                 # observe：收集信号、生成提案，人工晋级
castorcoder --evolve --evolution-mode auto   # 通过安全门后自动晋级，可回滚
```

```text
/evolve status
/evolve run
/evolve promote <id>
/evolve rollback [version]
```

### SuperAgent 工作项与后台任务

让 Agent 处理一个多步骤任务，它会用 `work_item` 建立工单并持续报告阶段：

```text
把检索模块的缓存命中率统计补上，并补测试；完成后先自检再告诉我。
```

查看工单与后台任务：

```text
/work                         # 按“需要人处理”优先排序
/work show 1                  # 完整报告、mandate、问题与 assignment
/work answer 1 use JSON       # 回答挂起的问题
/work accept 2                # 接受 observe 模式记录的建议工作
/work activate 1              # 激活 W1 的 mandate 范围
/work dispatch 1              # 在 worktree 中派工给独立 worker
/work assignments 1           # 查看派工历史
/work cleanup 1               # 删除工单 worktree
/work rules                   # 查看自主性规则
/work decisions               # 查看准入决策账本
/autonomy observe             # 切换自主性模式并再验证 mandate
/health                       # 检查工单、任务、outbox、规则与 worktree
/work stop 1 需求已取消        # 停止工单
/jobs                         # 后台任务列表
/jobs output job-1            # 查看日志
/jobs kill job-1              # 终止任务
```

模型在长测试、构建或启动服务时使用 `background_job`，随后继续其他工作或结束本轮；任务完成结果会通过 outbox 在下一轮可靠出现，不需要 `sleep` 或轮询。

推断工作必须在 `autonomy_rules` 中匹配一条书面规则；默认 `observe` 只记录提案。派工需要 Git 仓库才能创建独立 worktree；非 Git 工作区会明确退化为共享目录。完整规则、阶段推导、outbox 与派工细节见 [docs/SUPERAGENT_HARNESS.md](docs/SUPERAGENT_HARNESS.md)。

### 开发者驾驶舱

```bash
castorcoder dashboard --port 7777 --open
```

或在会话内：

```text
/dashboard
```

驾驶舱默认只监听 `127.0.0.1`，提供 Trace 瀑布流、Token 用量、记忆库、会话列表和发布门禁状态。

### 一个完整示例

```bash
# 1. 只读定位问题
castorcoder --permission-mode plan -p "运行 pytest，总结失败原因，不要修改文件"

# 2. 允许工作区内修改，提高思考强度
castorcoder --effort high -p "修复上述失败，补充回归测试，并确保测试全绿"

# 3. 查看本次运行轨迹与消耗
castorcoder dashboard --open

# 4. 提交前跑发布门禁
castorcoder gate
```

---

## 命令行参考

```text
castorcoder [选项] [子命令]
```

### 主命令选项

| 选项 | 说明 |
|---|---|
| `-m, --model NAME` | 指定模型名称，覆盖配置 |
| `--base-url URL` | OpenAI 兼容接口地址 |
| `--api-key KEY` | 显式传入 Key；更推荐使用环境变量 |
| `-p, --prompt TEXT` | 单次任务模式；省略则进入交互模式 |
| `-r, --resume [ID]` | 恢复会话；不带值打开方向键选择器 |
| `-c, --continue` | 继续本工作区最近一次会话 |
| `-w, --workspace PATH` | 指定工作区根目录，默认当前目录 |
| `--reasoning MODE` | 推理展示量：`brief`、`full`、`off`，默认 `brief` |
| `--reasoning-chars N` | `brief` 模式先展示的字符数，默认 220 |
| `--effort LEVEL` | 思考强度：`auto`、`off`、`low`、`medium`、`high`、`max` |
| `--permission-mode MODE` | 权限策略：`plan`、`workspace`、`full_access` |
| `--max-rounds N` | 每轮最大模型/工具轮次，默认 200，最高 2000 |
| `--max-cost N` | 估算费用上限（美元），超出前停止 |
| `--no-web` | 禁用 `web_search` 与 `web_fetch` |
| `--no-ask` | 禁用 `ask_user` 工具 |
| `--no-superagent` | 关闭 SuperAgent 工单、后台任务与恢复协议 |
| `--autonomy MODE` | 推断工作的自主性：`off`、`observe`、`auto`，默认 `observe` |
| `--work-scope SCOPE` | 工单默认范围：`read`、`edit`、`execute`、`full` |
| `--no-background-jobs` | 禁用 `background_job` 工具 |
| `--no-isolate` | 派工使用主工作区，不创建 Git worktree |
| `--worktree-prepare COMMAND` | 在新建 worktree 中执行一次准备命令，例如 `uv sync` |
| `--auto-wake` | 后台任务完成后带上限地自动续航（默认关闭） |
| `--no-trim` | 不裁剪旧工具结果 |
| `--no-save` | 关闭每轮自动保存 |
| `--no-status` | 关闭实时状态行 |
| `--no-index` | 禁用代码索引与 `search_code` |
| `--no-memory` | 禁用长期记忆 |
| `--evolve` | 启用自进化 Playbook 与 procedural memory |
| `--evolution-mode MODE` | 自进化策略：`off`、`observe`（默认，只提案）、`auto`（过门自动晋级） |
| `--rebuild-index` | 启动时全量重建索引 |
| `--no-trace` | 不写 JSONL 追踪（默认写入） |
| `--trace` | 显式开启追踪 |
| `--mcp` | 连接配置中的 MCP Server |
| `--approve` | 被策略拦截时交互式询问 |
| `--config PATH` | 指定配置文件 |
| `--doctor` | 只检查配置，不调用模型 |
| `-v, --version` | 显示版本 |

### 子命令

| 子命令 | 说明 |
|---|---|
| `castorcoder dashboard [--port 7777] [--host 127.0.0.1] [-w PATH] [--open]` | 启动本地开发者驾驶舱 |
| `castorcoder gate [-w PATH] [--report PATH] [--skip-tier2] [--skip-tier3] [--live] [--baseline PATH]` | 运行分层发布门禁：单元测试 + 离线回归 + 质量/安全 + 可选真实模型基线比较 |
| `castorcoder graph fix -p "..." [-w PATH] [-m MODEL]` | 运行确定性的修复工作流 |
| `castorcoder graph review -p "..."` | 运行确定性代码审查工作流 |

`castorcoder-eval` 是独立评测入口：

```bash
castorcoder-eval --suite evals/suites/offline.toml --verbose
castorcoder-eval --suite evals/suites/quality.toml --verbose
castorcoder-eval --suite evals/suites/retrieval_repo.toml --verbose
castorcoder-eval --suite evals/suites/retrieval_temporal.toml --verbose

# 报告、JUnit、复现清单、基线比较与确定性分片
castorcoder-eval --suite evals/suites/quality.toml \
  --junit .tmp/junit.xml --artifacts .tmp/artifacts --shard 1/2
castorcoder-eval --suite evals/suites/engineering.toml --live \
  --baseline evals/results/engineering_baseline.json --fail-on-regression
```

评测系统提供 pass@1 / pass@k / pass^k、Wilson 区间、配对 bootstrap、flake rate、
轨迹硬约束、SWE-bench 风格 FAIL_TO_PASS/PASS_TO_PASS、Rubric Judge 校准与负向对照。
详见 [docs/EVALS.md](docs/EVALS.md)。

### 退出码

| 退出码 | 含义 |
|---|---|
| `0` | 成功 |
| `1` | 缺少 API Key、门禁未通过、会话恢复失败等可预期错误 |
| `2` | 配置错误、Agent 初始化失败或 MCP 启动失败 |

---

## 会话内命令

| 命令 | 作用 |
|---|---|
| `/status` | 运行环境、任务、会话、变更文件、索引/记忆状态与上一轮指标 |
| `/session` | 当前会话 ID、轮数与上一轮用量回执 |
| `/new` | 保存当前对话并开启新会话 |
| `/tools` | 工具列表及风险分类 |
| `/skills` | 已发现的 Skill 元数据 |
| `/tasks` | 当前任务板 |
| `/work [list / show / new / accept / activate / dispatch / assignments / cleanup / answer / stop / complete / rules / decisions / triggers / revalidate]` | SuperAgent 工单、规则、派工、审计与待回答问题 |
| `/autonomy [off / observe / auto]` | 查看或切换自主性模式，并再验证现有 mandate |
| `/health` | 检查工单板、后台任务、outbox、账本、worktree 与规则状态 |
| `/jobs [list / output / wait / kill]` | 后台任务状态、日志与终止 |
| `/model [name]` | 查看或切换模型 |
| `/effort [level]` | 选择思考强度：`auto`、`off`、`low`、`medium`、`high`、`max` |
| `/reasoning [brief / full / off]` | 控制推理过程展示量 |
| `/rounds [N]` | 查看或修改每轮工具调用上限（默认 200，最高 2000） |
| `/tokens` | 上一轮 Token 用量与费用估算 |
| `/cost` | 本轮与持久化用量账本的汇总 |
| `/compact [N]` | 立即按当前模式压缩上下文，保留最近 N 条消息 |
| `/compact-mode [static / dynamic]` | 查看或切换上下文压缩策略；默认 `static`，`dynamic` 使用预算水位与滚动摘要 |
| `/diff` | 当前 Agent 实例改动的文件 |
| `/undo` | 恢复本次会话修改过的文件 |
| `/index [--force]` | 构建或更新代码索引，`--force` 全量重建 |
| `/search <query> [--as-of date]` | 混合检索；`--as-of` 取回该日期有效的版本，含归档修订 |
| `/memory [list [layer] / search / layers / consolidate / stats / forget / gc]` | 层次化长期记忆管理 |
| `/evolve [status / run / promote <id> / reject <id> / rollback [ver] / mode]` | 自进化 Playbook 状态、反思、晋级、回滚与模式切换 |
| `/save [name]` | 原子保存会话，可指定自定义 ID |
| `/sessions [--all]` | 列出本工作区会话，`--all` 查看所有工作区 |
| `/resume [id]` | 打开会话选择器，或按编号/ID 直接恢复；恢复后完整重放历史 |
| `/tree` | 查看当前会话的轮次树、分支与当前位置 |
| `/rewind [编号 / ID]` | 回到之前某一轮；旧轮次保留为分支，之后可再次切回 |
| `/transcript [N]` | 再次完整重放当前对话，可只显示最近 N 轮 |
| `/dashboard [port]` | 在后台线程启动本地驾驶舱 |
| `/trace` | 显示当前 JSONL 追踪路径 |
| `/config` | 显示脱敏后的有效配置 |
| `/reset` | 重置对话、任务与变更日志 |
| `/help` | 显示命令帮助 |
| `quit` / `exit` | 退出 |

输入支持中文全角斜杠 `／`，命令名大小写不敏感，参数保持原样。

---

## 配置参考

### 优先级

```text
默认值
  < ~/.castorcoder/config.toml        全局配置
  < <工作区>/.castorcoder/config.toml  项目配置
  < 环境变量
  < 命令行参数
```

`~/.castorcoder/config.toml` 在任意目录都会被读取，适合放模型、API Key、Base URL 等全局设置。项目配置默认覆盖全局配置。

如果希望全机器只维护**一份**配置，在全局配置中写：

```toml
use_project_config = false
```

之后无论从哪个仓库启动，都只读取 `~/.castorcoder/config.toml`，不再读取项目级配置，也不会自动加载项目目录的 `.env`。临时关闭可设置 `CASTORCODER_USE_PROJECT_CONFIG=0`。shell 中显式导出的环境变量仍然优先。

### 示例配置

```toml
[castorcoder]
model = "gpt-4o"
provider = "openai"                 # openai | litellm
permission_mode = "workspace"       # plan | workspace | full_access
use_project_config = true

# 模型与请求
max_tokens = 4096
temperature = 0.0
max_context_tokens = 128000
request_timeout = 300

# 循环与保护
max_rounds = 200
max_parallel_tools = 8
max_tool_output = 15000
max_cost_usd = 2.0
max_consecutive_failures = 6

# 交互与展示
reasoning_mode = "brief"            # brief | full | off
reasoning_chars = 220
reasoning_effort = "auto"           # auto | off | low | medium | high | max
trace = true
auto_save = true
trim_tool_outputs = true
trim_long_chars = 4000

# 工具
web_tools = true
ask_user = true

# 代码索引
index = true
auto_index = true
embedding_model = "hash"            # hash | hash:512 | openai:text-embedding-3-small

# 长期记忆
memory = true
auto_remember = true
memory_gate = false

# 自进化（默认关闭；开启后默认 observe，只生成提案）
evolution = false
evolution_mode = "observe"          # off | observe | auto
evolution_budget_chars = 1200       # playbook 注入上限

# SuperAgent harness
superagent = true
autonomy_mode = "observe"           # off | observe | auto
autonomy_scope = "edit"             # read | edit | execute | full
background_jobs = true
job_wait_seconds = 5
max_open_work = 8
max_running_jobs = 4
isolate_work = true
worktree_prepare = ""
auto_wake = false
max_wakeups = 2

[[castorcoder.autonomy_rules]]
id = "cleanup"
title = "Routine cleanup"
instruction = "Remove dead code found during normal work; do not change public APIs."
scope = "edit"
keywords = ["cleanup", "dead code"]
enabled = true

[[castorcoder.autonomy_rules]]
id = "docs"
title = "Documentation drift"
instruction = "Update documentation that contradicts the code just changed."
scope = "read"
keywords = ["docs", "documentation"]
enabled = true
```

完整示例见 [`examples/superagent.toml`](examples/superagent.toml)。

```toml
[mcp.servers.filesystem]            # 仅在使用 --mcp 时启动
command = "npx"
args = ["-y", "@modelcontextprotocol/server-filesystem", "."]
risk = "read"
```

### 配置项与环境变量

| 配置项 | 环境变量 | 默认值 | 说明 |
|---|---|---|---|
| `model` | `CASTORCODER_MODEL` | `gpt-4o` | 模型名称 |
| `api_key` | `CASTORCODER_API_KEY`、`OPENAI_API_KEY`、`DEEPSEEK_API_KEY` | 空 | API Key |
| `base_url` | `CASTORCODER_BASE_URL`、`OPENAI_BASE_URL` | 空 | 接口地址 |
| `provider` | `CASTORCODER_PROVIDER` | `openai` | `openai` 或 `litellm` |
| `max_tokens` | `CASTORCODER_MAX_TOKENS` | `4096` | 单次回答上限 |
| `temperature` | `CASTORCODER_TEMPERATURE` | `0.0` | 采样温度 |
| `max_context_tokens` | `CASTORCODER_MAX_CONTEXT` | `128000` | 上下文预算 |
| `max_rounds` | `CASTORCODER_MAX_ROUNDS` | `200` | 每轮最大轮次，最高 2000 |
| `max_tool_output` | `CASTORCODER_MAX_TOOL_OUTPUT` | `15000` | 单工具输出上限 |
| `max_parallel_tools` | `CASTORCODER_MAX_PARALLEL` | `8` | 并发只读工具上限 |
| `permission_mode` | `CASTORCODER_PERMISSION_MODE` | `workspace` | 权限策略 |
| `max_cost_usd` | `CASTORCODER_MAX_COST_USD` | 空 | 费用上限 |
| `trace` | `CASTORCODER_TRACE` | `true` | 是否写 JSONL 追踪 |
| `reasoning_mode` | `CASTORCODER_REASONING` | `brief` | 推理展示量 |
| `reasoning_chars` | `CASTORCODER_REASONING_CHARS` | `220` | `brief` 展示字符数 |
| `reasoning_effort` | `CASTORCODER_REASONING_EFFORT` | `auto` | 思考强度 |
| `auto_save` | `CASTORCODER_AUTO_SAVE` | `true` | 每轮自动保存 |
| `session_journal` | `CASTORCODER_SESSION_JOURNAL` | `true` | 运行中写崩溃恢复检查点，关闭终端后可续跑 |
| `compaction_mode` | `CASTORCODER_COMPACTION_MODE` | `static` | 上下文压缩策略：`static` 或 `dynamic` |
| `trim_tool_outputs` | `CASTORCODER_TRIM_TOOL_OUTPUTS` | `true` | 轮间裁剪旧结果 |
| `trim_long_chars` | `CASTORCODER_TRIM_LONG_CHARS` | `4000` | 触发裁剪的长度 |
| `max_consecutive_failures` | `CASTORCODER_MAX_CONSECUTIVE_FAILURES` | `6` | 连续失败停止阈值 |
| `web_tools` | `CASTORCODER_WEB_TOOLS` | `true` | 启用网页工具 |
| `ask_user` | `CASTORCODER_ASK_USER` | `true` | 启用交互提问 |
| `superagent` | `CASTORCODER_SUPERAGENT` | `true` | 启用工单、后台任务与恢复协议 |
| `autonomy_mode` | `CASTORCODER_AUTONOMY` | `observe` | 推断工作的自主性：`off`、`observe`、`auto` |
| `autonomy_scope` | `CASTORCODER_AUTONOMY_SCOPE` | `edit` | 工单默认范围 |
| `autonomy_rules` | `CASTORCODER_AUTONOMY_RULES`（JSON） | `[]` | 书面自主性规则；inferred 工作必须匹配一条启用规则 |
| `background_jobs` | `CASTORCODER_BACKGROUND_JOBS` | `true` | 启用 `background_job` |
| `job_wait_seconds` | `CASTORCODER_JOB_WAIT_SECONDS` | `5` | `wait` 动作的上限（秒） |
| `max_open_work` | `CASTORCODER_MAX_OPEN_WORK` | `8` | 最大开放工单数 |
| `max_running_jobs` | `CASTORCODER_MAX_RUNNING_JOBS` | `4` | 最大并发后台任务数 |
| `isolate_work` | `CASTORCODER_ISOLATE_WORK` | `true` | 派工时创建 Git worktree |
| `worktree_prepare` | `CASTORCODER_WORKTREE_PREPARE` | 空 | 新建 worktree 后执行一次的准备命令 |
| `auto_wake` | `CASTORCODER_AUTO_WAKE` | `false` | 后台任务完成后自动续航 |
| `max_wakeups` | `CASTORCODER_MAX_WAKEUPS` | `2` | 自动续航次数上限（0–10） |
| `request_timeout` | `CASTORCODER_REQUEST_TIMEOUT` | `300` | 单次请求超时（秒） |
| `workspace` | `CASTORCODER_WORKSPACE` | `.` | 工作区根目录 |
| `allow_outside_workspace` | `CASTORCODER_ALLOW_OUTSIDE_WORKSPACE` | `false` | 允许越界访问 |
| `use_project_config` | `CASTORCODER_USE_PROJECT_CONFIG` | `true` | 是否读取项目配置 |
| `index` | `CASTORCODER_INDEX` | `true` | 启用代码索引 |
| `auto_index` | `CASTORCODER_AUTO_INDEX` | `true` | 检索时自动建索引 |
| `embedding_model` | `CASTORCODER_EMBEDDING_MODEL` | `hash` | 嵌入后端 |
| `index_path` | `CASTORCODER_INDEX_PATH` | 工作区内 | 索引数据库路径 |
| `temporal_retrieval` | `CASTORCODER_TEMPORAL_RETRIEVAL` | `true` | 启用 TimelyRAG 时间重排 |
| `index_history` | `CASTORCODER_INDEX_HISTORY` | `true` | 归档被替换的 chunk 修订 |
| `history_days` | `CASTORCODER_HISTORY_DAYS` | `0` | 归档保留天数；`0` 永久保留 |
| `memory` | `CASTORCODER_MEMORY` | `true` | 启用长期记忆 |
| `auto_remember` | `CASTORCODER_AUTO_REMEMBER` | `true` | 运行后自动沉淀 |
| `memory_gate` | 无 | `false` | 启用记忆门控 |
| `memory_path` | `CASTORCODER_MEMORY_PATH` | 工作区内 | 记忆数据库路径 |
| `evolution` | `CASTORCODER_EVOLUTION` | `false` | 启用自进化 Playbook |
| `evolution_mode` | `CASTORCODER_EVOLUTION_MODE` | `observe` | `off` / `observe` / `auto` |
| `evolution_budget_chars` | `CASTORCODER_EVOLUTION_BUDGET_CHARS` | `1200` | Playbook 注入字符预算 |
| `mcp_servers` | 仅 TOML | 空 | MCP Server 配置 |

### 其他环境变量

| 变量 | 作用 |
|---|---|
| `CASTORCODER_HOME` | 覆盖 `~/.castorcoder` 目录位置 |
| `CASTORCODER_USAGE_LOG` | 覆盖用量账本 `usage.jsonl` 路径 |
| `CASTORCODER_NO_STATUS` | 非空时关闭实时状态行 |
| `CASTORCODER_SEARCH_API_KEY` | `web_search` 使用的 Tavily Key |
| `TAVILY_API_KEY` | 同上，兼容 Tavily 官方变量名 |
| `CASTORCODER_EVAL_LIVE` | 设为 `1` 时允许评测运行真实模型任务 |

配置值会在启动时校验；非法值会直接给出可读错误，而不是在运行中途失败。

---

## 权限与安全模型

| 模式 | 读取/搜索/Skills | 修改文件 | Shell | 子 Agent |
|---|---:|---:|---:|---:|
| `plan` | 允许 | 拦截 | 拦截 | 拦截 |
| `workspace`（默认） | 允许 | 仅工作区内 | 工作区内安全命令 | 允许 |
| `full_access` | 允许 | 可越过工作区 | 仍保留高危命令检测 | 允许 |

`full_access` 必须显式开启。即使在该模式下，Shell 工具仍会拦截明显的磁盘破坏、fork bomb、下载后直接执行等命令。

安全设计要点：

- **路径解析**：相对路径从稳定根目录解析，不依赖进程当前目录；解析符号链接后再做包含性检查。
- **调用前判定**：权限在工具 Python 代码执行前应用，避免副作用已经发生才拦截。
- **参数校验**：必需参数、未知参数和类型在进入工具前统一检查。
- **输出边界**：中央统一限长与脱敏，避免模型被超长输出或敏感信息淹没。
- **异常隔离**：事件观察器抛异常不会中断主循环。
- **审批不挂起**：非交互环境下，被拦截的调用直接拒绝并把原因返回给模型。

需要强调的是：**工作区是策略边界，不是操作系统级沙箱**。Shell 子进程仍然拥有当前用户的系统权限。需要强隔离时，应把 CastorCoder 放进容器、虚拟机或受限服务账号中运行。

---

## Skills 与项目指令

Skills 按以下顺序发现，项目级定义优先于用户级定义：

1. `<工作区>/.castorcoder/skills/*/SKILL.md`
2. `<工作区>/.claude/skills/*/SKILL.md`
3. `~/.castorcoder/skills/*/SKILL.md`

系统提示词只加入名称与描述，模型需要时再通过 `load_skill` 工具加载完整正文。这是渐进式披露，而不是把所有内容一次性拼进上下文。

一个 Skill 的格式：

```markdown
---
name: secure-review
description: 审查信任边界与敏感数据流。
---

# 工作流

1. 列出所有不可信输入。
2. 追踪校验与授权路径。
3. 用文件位置给出证据。
```

仓库级约束会从以下文件读取：

- `AGENTS.md`
- `CLAUDE.md`
- `.castorcoder/instructions.md`

本项目自带的 [code-review Skill](.castorcoder/skills/code-review/SKILL.md) 可直接作为模板。

---

## MCP 工具生态

CastorCoder 内置一个无第三方依赖的 stdio MCP 客户端，支持 `initialize`、`tools/list` 与 `tools/call`，会把外部工具的 `inputSchema` 适配成本地 Tool 协议。

配置：

```toml
[mcp.servers.filesystem]
command = "npx"
args = ["-y", "@modelcontextprotocol/server-filesystem", "."]
risk = "read"          # read | write | shell，决定权限策略
cwd = "."              # 可选
env = { NODE_ENV = "production" }  # 可选，展示时整体打码
```

启动时加 `--mcp` 才会连接：

```bash
castorcoder --mcp
```

MCP 工具默认 `parallel_safe=False`，风险等级由配置决定。客户端覆盖常见工具调用工作流，不包含全部可选协议能力。

---

## 代码索引与混合检索

索引数据库位于 `.castorcoder/index.db`：

- Python 文件用 `ast` 分块，每块保留符号名与 `path:start-end` 范围。
- Markdown 按标题分块，其他文本使用滑动行窗口。
- 文件按内容哈希增量更新，未变化文件跳过，删除文件同步清理。
- 词法检索使用 SQLite FTS5/BM25，向量检索使用配置的嵌入器，`rrf_fuse` 融合两路排名，无需分数校准。
- 默认 `HashingEmbedder` 确定性、离线、零额外依赖；`openai:<model>` 可切换为语义向量。

### 时间感知检索（TimelyRAG）

代码库是持续被修订的“重叠演化文档”：同一个函数在 2023 年和 2025 年可能叫同一个名字、却有不同的行为，仅靠语义相似度无法区分。检索因此分成两阶段（思路参考 [TimelyRAG](https://arxiv.org/abs/2609.11572)，Nam et al., Findings of EMNLP 2026）：

1. BM25 + 向量召回候选池（与原来完全一致）；
2. 若查询带有时间线索，再用时间兼容性重排：

```text
score = (1 - α) · semantic + α · temporal
```

- 每个 chunk 带有有效区间 `[valid_from, valid_to)`：`valid_from` 取文件 mtime，`valid_to` 是被新修订替换的时刻。
- `temporal` 在区间内为 1，离开区间后按查询粒度指数衰减：`as of 2024-03-01` 是日粒度，差一年几乎归零；只写 `2024` 是年粒度，同样差距宽容得多。
- `α` 由查询自适应：无时间线索时严格为 0（旧排序不受影响），有明确日期时约为 0.23～0.45，日期越精细权重越高。
- 查询时间早于内容出现时间的候选会被直接排除，对应论文中的插入时间因果约束。
- 文件被修改时，旧 chunk 会归档到 `chunk_versions`，因此历史查询能真正取回旧实现，而不只是给当前实现重新打分。

时间线索可以写在查询里，也可以显式传入：

```text
/search 最大重试次数 --as-of 2024-03-01
/search 上周的权限校验
/search 2023 年的默认超时配置
```

`search_code` 工具新增可选参数 `as_of`，模型在回答“这个策略以前是什么样”时会自动带上。归档结果在输出里标记 `historical=2023-06-01..2025-06-01`，避免和当前工作树混淆。

> `valid_from` 使用文件 mtime；从 Git 克隆出的工作树 mtime 是检出时间。如需更精确的历史，请在检出后保留原始时间戳，或在运行评测时显式指定修订时间（`revisions[].at`）。

`index_history = false` 关闭归档；`history_days` 可限制保留天数（默认 `0`，永久保留）。

`search_code` 是只读、可并发工具，返回引用而不是整文件内容：

```text
src/workspace.py:42-67  resolve_path  (symbol)
```

常用操作：

```bash
castorcoder --rebuild-index -p "找到权限判定的入口"
castorcoder -p "搜索 executor 里并发分组的实现"
```

```text
/index
/index --force
/search 记忆召回
```

嵌入器切换时，向量按模型名分区存储，不会把不兼容的向量空间混在一起。

---

## 长期记忆

`MemoryStore` 是按工作区隔离的 SQLite 数据库，采用认知科学的五层结构：

| 层 | 回答的问题 | 典型内容 | 生命周期 |
|---|---|---|---|
| `working` | 当前会话正在处理什么 | 会话级草稿、临时上下文 | 短 TTL，按访问与置信度提升 |
| `episodic` | 过去一次任务发生了什么 | episode、错误与修复现场 | 会随时间衰减、归档 |
| `semantic` | 项目当前相信什么 | fact、convention、decision、preference | 长期，可修订 |
| `procedural` | 事情应该怎么做 | lesson、skill（自进化经验） | 长期，带有效期与来源 |
| `archive` | 过去曾相信什么 | 被修订或降级的记录 | 保留审计，可 `as-of` 回看 |

记忆类型包括 `episode`、`decision`、`convention`、`preference`、`error`、`fact`、`lesson`、`skill`；kind 决定默认层（例如 `lesson` 进入 procedural，`episode` 进入 episodic，会话级记录进入 working）。

核心能力：

- **混合检索**：FTS5/BM25 + 向量，RRF 融合后再按显著性与新近度温和重排；命中会累积访问证据。
- **双时态有效性**：每条记录保存 `valid_from`/`valid_to`；`revise` 关闭旧版本并产生新版本，`superseded_by` 形成可追溯链，`search_memory(as_of="2025-01-01")` 取回当时有效的版本。
- **巩固与遗忘**：`consolidate()` 把高价值 working 记忆提升为长期记忆、合并近似重复项、把陈旧低访问的 episodic 记忆降级到 archive；`gc` 清理过期、被替代与过旧的记录。
- **分层注入**：`build_context` 按层分配字符预算，`SlotGate` 按层设置槽位上限，避免情景记忆洪泛淹没稳定的项目约定。
- **可审计**：`stats()` 返回逐层计数、会话数与归档数；记忆可镜像到 `.castorcoder/MEMORY.md`，方便人工阅读与版本管理。

运行前会把相关记忆以“检索到的数据”注入系统提示词；运行后 `MemoryWriter` 会把变更文件、工具错误、用户指令和根因陈述分别沉淀为对应类型与层级。注入内容不会被当作指令执行。

可选的记忆门控（`memory_gate = true`）包括检索门、分类槽位门与反模式过滤，拒绝“我接下来要运行 pytest”“让我看看第 10 行”这类临时噪音。

---

## 自进化 Playbook

自进化把每轮运行变成可复用策略，但**只演进上下文层面的软状态**：

1. **信号提取**：从本轮消息与统计中确定性识别死循环、工具错误、`max_rounds`、空回复、用户纠正、验证成功与工具序列。
2. **反思（Reflector）**：把信号蒸馏为带类别、触发词与置信度的候选经验；失败给出恢复/排错建议，验证成功给出可复用的工作流。
3. **策展（Curator）**：与已有条目做语义近似去重，只做增量更新；按类别容量与总容量封顶，不让 playbook 无限膨胀。
4. **门禁（Gate）**：拒绝密钥、URL、代码围栏、瞬时运维状态、元记忆陈述与提示注入样式的文本；`observe` 模式只记录为提案，`auto` 模式也必须过门才能晋级。
5. **反馈归因**：注入的条目在当前轮“完成 + 零工具失败 + 实际跑了验证”时记 `helpful`，明确失败停止时记 `harmful`；持续有害的条目自动 `retired`。
6. **回滚**：每次晋级前写 `.castorcoder/evolution/versions/playbook-v<N>.json` 快照，`/evolve rollback` 可恢复；最多保留 20 份。
7. **技能沉淀**：证据数 ≥ 3 且反馈为正的条目录入 procedural memory，并生成 `.castorcoder/evolution/skills-drafts/<slug>/SKILL.md` 草案；草案不会被 `SkillCatalog` 自动发现。

存储布局：

```text
.castorcoder/evolution/
├── playbook.json        # 版本、active 条目、待审提案、已处理 run
├── episodes.jsonl       # 每轮信号（有界保留最近 500 条）
├── ledger.jsonl         # propose/promote/reject/rollback/outcome/draft 审计
├── versions/            # 晋级前快照，保留最近 20 份
└── skills-drafts/       # 待人工安装的 SKILL.md 草案
```

推荐用法：先以 `observe` 观察一段时间，定期 `/evolve status` 审核提案；对稳定的工作区再切到 `auto`，并保留回滚路径。自进化不会修改源码、权限策略或 Shell 白名单，也不会自动安装技能。

设计参考：[Agentic Context Engineering](https://www.alphaxiv.org/abs/2510.04618) 的增量 playbook 与 helpful/harmful 反馈、[Self-Evolving Coding Agents](https://arxiv.org/html/2608.03392v2) 的技能/记忆进化分类、[Socratic-SWE 与 CODESKILL](https://tonybai.com/2026/08/19/self-evolving-coding-agent-harness-map/) 的轨迹蒸馏、[RRSI](https://www.aminer.cn/pub/6ab1eda925ef7be5fb7b4250/rrsi-regularized-recursive-self-improvement-of-agent-harnesses) 的递归改进约束，以及 [五层记忆架构](https://aihot.virxact.com/items/cmu2nsou40d0mrovq7ug8uaq1) 与双时态记忆实践；项目原有的 TimelyRAG 时间解析被复用于记忆的 `as-of` 检索。

---

## 开发者驾驶舱

驾驶舱完全基于 Python 标准库 `http.server`，不引入额外 Web 框架；界面为中文，默认只监听本机。

```bash
castorcoder dashboard --port 7777 --open
```

会话内启动：

```text
/dashboard
/dashboard 7788
```

功能：

- **追踪瀑布流**：每次运行的事件时间线、轮次/工具耗时、Token 总量、失败数与停止原因；原始事件载荷折叠展示。
- **追踪列表**：开始时间、总耗时、事件数、Token、工具调用/失败数、停止原因。
- **Token 用量**：总览卡片、按运行统计的条形图与最近运行账本，分别显示输入/输出 Token；账本为空或缺少 Token 字段时自动回退到追踪文件中的 `llm.completed` 用量，不会显示为空白。
- **记忆库**：按类目和关键词过滤，查看置信度、来源与时间。
- **会话列表**：当前工作区的历史会话，显示每轮 Token 入/出、模型与“已保存/中断可恢复”状态。
- **发布门禁**：最近一次门禁结论与分层结果。
- **深链**：支持 `#traces`、`#memory`、`#usage`、`?trace=<run>`，可以把一次调查直接分享成链接。

JSON 接口：

| 路径 | 内容 |
|---|---|
| `/api/status` | 工作区、模型、会话、追踪、Token 与账本摘要（账本为空时回退到追踪） |
| `/api/traces` | 追踪列表 |
| `/api/traces/<run>` | 单次运行的完整事件 |
| `/api/memories` | 记忆列表 |
| `/api/sessions` | 会话列表（含 Token 与中断状态） |
| `/api/usage` | 用量聚合；账本为空时回退到追踪文件 |
| `/api/gate` | 最近一次门禁报告 |

---

## 确定性工作流与发布门禁

### Graph 工作流

`castorcoder.graph` 提供非递归的波次执行引擎：

- 节点按 DAG 层级推进，同层节点可并发。
- 状态写入冲突会抛出 `GraphStateCollision`。
- 超过最大访问次数会抛出 `GraphCycleLimit`，防止失控循环。
- 内置修复与审查两条工作流：

```bash
castorcoder graph fix -p "修复 tests/test_executor.py 的失败用例"
castorcoder graph review -p "审查当前工作区的未提交改动"
```

修复工作流按 `分诊 → 检索 → 实现 → 自动验证 → 审查` 推进；验证失败会带着错误日志回到实现节点重试，默认最多 3 次。审查工作流检查变更文件与 Python 语法并输出结论。

### 发布门禁

```bash
castorcoder gate
```

依次执行：

| 层级 | 内容 | 失败后果 |
|---|---|---|
| Tier 1 | 全量单元测试 | 门禁关闭 |
| Tier 2 | 离线回归评测套件（8 个任务） | 门禁关闭 |
| Tier 3 | 质量/安全套件：轨迹契约、路径越界、泄密负向对照 | 门禁关闭；高/严重安全失败必阻断 |
| Tier 4 | 可选真实模型工程基准 + baseline 比较 | 门禁关闭 |

结果写入 `.castorcoder/gate_report.json`，退出码为 0（可发布）或 1（阻止发布）。
`--skip-tier2` / `--skip-tier3` 用于本地快速迭代；`--live --baseline <report.json>`
启用真实模型层并做带统计区间的回归比较。

### 轮次审计

`TurnAuditor` 在评测与调试中检查：

- 每个工具调用是否有配对的工具结果。
- 是否出现未处理异常。
- 工具访问路径是否落在工作区内。
- 生成的 Python 文件是否语法合法。

---

## 工具健壮性调优

工具是 Agent 唯一能改变世界的手。模型再强，只要 `glob` 返回空、`bash` 卡住或 `edit_file` 悄悄改写坏文件，任务就会在半路失败。本项目用“真实轨迹 → 最小复现 → 修复 + 回归测试 → 再跑真实任务”的闭环来调优工具层，而不是只靠读代码推测。

### 调优方法

1. **从真实轨迹找证据**：读取 `.castorcoder/traces/*.jsonl` 与 `.castorcoder/sessions/*.json` 中的 `tool.started` / `tool.completed`、`stop_reason`、`completion_tokens`，定位“工具返回了、任务却没进展”的具体轮次。
2. **压成最小复现**：每个问题都写成一个不联网的 pytest（`tmp_path` + 真实工具实例），先复现失败，再修到通过。
3. **在工具边界给出下一步**：错误信息必须告诉模型该怎么改（换更宽的通配符、复制正确的文本区域、使用可用的 shell），而不是只说“失败”。
4. **真实端点复跑**：用 OpenAI 兼容端点跑一个覆盖读、改、删目录、跑测试的多工具任务，确认没有新增死路。API Key 只从环境变量读取，不写进任何文件。
5. **回收证据**：调优用的临时工作区、轨迹和日志在结束后删除，不留在仓库里。

### 已修复的典型死路

| 现象 | 根因 | 修复 | 回归测试 |
|---|---|---|---|
| 写大文件三次后被 `loop_guard` 终止 | 输出被 `max_tokens` 截断，解析失败统一变成 `{}`，三次不同请求指纹相同 | 截断调用不参与循环判定；首次截断后翻倍输出预算并保持；新增 `append_file` 分块写入 | `test_malformed_tool_calls_are_not_treated_as_a_loop` 等 |
| `glob('stale_dir/**/*')` 返回 No files matched | `pathlib.PurePath.match` 把 `**` 当作单层目录 | 统一 glob 翻译器，`**` 匹配零层或多层；`grep` 的 `include` 复用同一实现 | `test_glob_double_star_matches_zero_or_more_directories` |
| `ls` 在 Git Bash 下报 msys fatal error | 沙箱里 bash 能启动，但外部 coreutils 无法创建命名对象 | 识别 shell 运行时故障并自动改用 cmd/PowerShell 重试；常见 POSIX 命令翻译为原生等价物 | `test_posix_mutations_translate_when_bash_is_broken` |
| `rm -rf build` 被安全策略一刀切拦截 | 旧规则只要出现 `rm -rf` 就 Blocked | 改为按工作区边界判断：允许清理工作区内目录，仍拦截 `/`、`~`、`..`、通配符和工作区根 | `test_bash_allows_workspace_cleanup` / `test_bash_blocks_recursive_deletes_outside_workspace` |
| 命令等待交互输入，直到 120s 超时 | 子进程继承了可交互 stdin | `stdin=DEVNULL`，交互式提示立即失败并说明原因 | 手工复跑 |
| `edit_file` 把非 UTF-8 文件改成乱码 | 读取用 `errors="replace"`，写回时替换字符覆盖原字节 | 读写改用 `surrogateescape`，未改动的字节原样保留；`read_file` 明示编码问题 | `test_edit_preserves_non_utf8_bytes` |
| `multi_edit` 缺 `new_string` 时静默删除代码 | 嵌套参数没有校验，`edit.get("new_string", "")` 变成删除 | 递归 JSON Schema 校验 + 逐条编辑字段检查 | `test_multi_edit_rejects_an_edit_without_new_string` |
| `edit_file` 找不到 `old_string` 后反复试错 | 只返回 not found 和文件开头 | 返回最相近的带行号区域，并提示去掉 `read_file` 的行号前缀；增加缩进容错匹配 | `test_edit_not_found_shows_the_closest_region` / `test_edit_matches_across_wrong_indentation` |
| 单行 5 万字符的压缩文件挤爆上下文；offset 越界显示 “(empty file)”；超大文件完全无法读取 | 只按行数限制；越界没有单独分支；大小检查挡住了带 offset 的切片 | 单行 2000 字符、单次 6 万字符上限；越界时报告总行数；超大文件仍可用 offset/limit 读取切片 | `test_read_truncates_an_enormous_line` / `test_read_offset_past_end_reports_total_lines` / `test_read_huge_file_still_allows_offset_slices` |
| Windows 下 Python 输出中文变成乱码 | 子进程管道按 OEM 代码页解码 | 只有 bash 路径统一 UTF-8；cmd/PowerShell 保持本地代码页解码，避免二次错位 | 手工复跑 |

### 复现与验证

```bash
# 工具层回归（不联网）
python -m pytest tests/test_tools.py -q

# 全量回归
python -m pytest -q

# 真实模型多工具任务
export CASTORCODER_API_KEY=...          # 只从环境变量读取
export CASTORCODER_BASE_URL=https://your-gateway.example.com/v1
export CASTORCODER_MODEL=deepseek-flash
python -m castorcoder -w /path/to/sandbox \
  -p "修复失败的测试、补一个函数、删除过期目录，并跑通 pytest" \
  --no-web --no-memory --no-index
```

### 新增工具时的检查清单

- 失败信息是否告诉模型**下一步怎么做**，而不只是“错了”？
- 路径、编码、换行、空文件、超大文件、越界 offset 是否有明确行为？
- `risk`、`parallel_safe`、`cacheable` 是否与真实副作用一致？
- 返回内容会不会被工具输出上限截断？需要分块的写操作是否提供了 `append_file` 这类入口？
- 参数 schema 是否覆盖嵌套结构，非法形状能否在执行前被拒绝？

---

## 作为 Python 库使用

### 基础 Agent

```python
from castorcoder import Agent, CodeIndex, LLM, MemoryStore, Workspace

workspace = Workspace("./my-project")
llm = LLM(
    model="gpt-4o",
    api_key="your-key",
    temperature=0,
    reasoning_effort="high",
)
index = CodeIndex(workspace)
memory = MemoryStore(
    workspace.root / ".castorcoder" / "memory.db",
    workspace=str(workspace.root),
)

agent = Agent(
    llm=llm,
    workspace=workspace,
    permission_mode="workspace",
    trace_path="./my-project/.castorcoder/traces/demo.jsonl",
    code_index=index,
    memory_store=memory,
    auto_remember=True,
)

result = agent.run("定位根因、实现修复并运行相关测试")
print(result.output)
print(result.stats)
```

### 自定义工具

每个 Agent 拥有自己的工具注册表，自定义工具无需修改全局列表：

```python
from castorcoder import Agent, LLM, Workspace, create_tools
from castorcoder.tools.base import Tool


class DependencyGraphTool(Tool):
    name = "dependency_graph"
    description = "返回某个模块的直接依赖。"
    parameters = {
        "type": "object",
        "properties": {"module": {"type": "string"}},
        "required": ["module"],
        "additionalProperties": False,
    }
    risk = "read"
    parallel_safe = True

    def execute(self, module: str) -> str:
        return f"{module} 的依赖：…"


workspace = Workspace(".")
agent = Agent(
    llm=LLM(model="gpt-4o", api_key="your-key"),
    workspace=workspace,
    tools=[*create_tools(workspace), DependencyGraphTool()],
)
```

### 订阅事件

```python
from castorcoder import AgentEvent, EventBus

bus = EventBus()


def observer(event: AgentEvent) -> None:
    print(event.type, event.data)


bus.subscribe(observer)
agent = Agent(llm=llm, workspace=Workspace("."), event_bus=bus)
agent.run("解释这个仓库的入口")
```

稳定事件类型：

```text
run.started          run.completed
llm.started          llm.completed
tool.started         tool.completed
context.compressed   context.trimmed
memory.gate          memory.retrieved    memory.written
autorun.completed
llm.empty            work.updated        job.completed
```

事件包含 `run_id`、时间戳、类型与可序列化数据。`tool.completed` 携带成功状态、耗时和脱敏后的输出预览；`run.completed` 携带完整 `AgentStats` 与轮次回执。

### 确定性工作流

```python
from castorcoder.graph.workflows import create_code_fix_workflow

workflow = create_code_fix_workflow(agent)
state = workflow.run({"task": "修复失败测试"})
print(state["final_report"])
```

---

## 架构说明

完整分层架构图（覆盖全部 10 个包、88 个模块；点击打开可缩放 SVG）：

[![CastorCoder 分层架构图](assets/diagrams/architecture-1.4.png)](assets/diagrams/architecture-1.4.svg)

- 可缩放源码：[`assets/diagrams/architecture-1.4.svg`](assets/diagrams/architecture-1.4.svg)
- 位图预览：[`assets/diagrams/architecture-1.4.png`](assets/diagrams/architecture-1.4.png)

核心运行时流向（简化）：

```mermaid
flowchart LR
    U["CLI / Python API"] --> A["Agent 主循环"]
    A --> C["上下文管理"]
    A --> L["LLM 适配层"]
    A --> X["权限感知执行器"]
    X --> R["实例级工具注册表"]
    R --> F["工作区文件工具"]
    R --> B["Shell"]
    R --> S["Skills"]
    R --> T["任务板"]
    R --> G["子 Agent"]
    R --> I["代码索引 / search_code"]
    R --> M["长期记忆工具"]
    R --> P["MCP 工具适配"]
    R --> H["SuperAgent 工单 / 后台任务"]
    A --> MEM["五层长期记忆"]
    A --> EVO["自进化 Playbook / 技能草案"]
    A --> E["事件总线"]
    X --> E
    E --> J["JSONL 追踪 / 自定义观察器"]
    A --> EV["本地评测器"]
```

核心模块：

| 模块 | 职责 |
|---|---|
| `agent.py` | 主循环、停止条件、结果裁剪、只读缓存、记忆注入与沉淀 |
| `executor.py` | 参数校验、权限应用、并发分组、超时、脱敏与输出限长 |
| `tools/` | 文件、Shell、编辑、搜索、网页、Git、任务、Skills、子 Agent、记忆工具 |
| `context.py` | 静态三层压缩与动态预算/滚动摘要压缩 |
| `trim.py` | 轮间旧结果裁剪 |
| `llm.py` | OpenAI 兼容与 LiteLLM 适配、流式解析、可选参数降级 |
| `reasoning.py` | 中性思考级别与供应商参数翻译 |
| `workspace.py` | 工作区根目录与路径安全 |
| `session.py` | 原子会话保存、加载、旧格式迁移与运行中崩溃恢复 journal |
| `harness/` | SuperAgent 工单板、书面规则与 mandate、范围执行、worktree 派工、后台任务、outbox、审计账本、健康检查与恢复协议 |
| `memory/` | 五层记忆存储、双时态检索、写入、巩固、门控与 Markdown 镜像 |
| `evolution/` | 运行信号、反思、门禁、增量 Playbook、反馈归因、快照回滚与 SKILL 草案 |
| `index/` | 分块、嵌入、SQLite FTS5/向量存储、RRF 检索、修订归档与 TimelyRAG 时间重排 |
| `graph/` | 波次图引擎与内置工作流 |
| `autorun.py` | 测试入口发现、执行与 MANIFEST 生成 |
| `evals/` | 评测运行器、指标、轮次审计与发布门禁 |
| `dashboard/` | 标准库 HTTP 服务与中文控制台页面 |
| `mcp/` | stdio JSON-RPC 客户端与工具适配 |
| `skills.py` / `planning.py` | Skills 目录与任务板 |
| `ui.py` / `picker.py` | 终端渲染、状态行与方向键选择器 |
| `metrics.py` | 轮次回执与持久化用量账本 |
| `events.py` | 事件总线与 JSONL 追踪 |

详细的运行时序、组件不变量与扩展方式可从 `castorcoder/` 各模块的 docstring 与 `tests/` 中的用例查看。

---

## 验证与实测

### 当前工程验证（2026-11-29）

| 检查项 | 结果 |
|---|---|
| 自动化测试 | **480 passed**（其中工具层回归 50 项） |
| 分支覆盖率 | **81%**（CI 门槛 80%） |
| 静态检查 | `ruff check` 通过 |
| 编译检查 | `compileall` 通过 |
| 真实模型工具探针 | 多工具任务（读改删目录 + pytest）一次通过，13 轮 / 21 次调用 |
| 时间检索基准 | 两版本文档上 Recall@5：TimelyRAG **100%**、仅工作树基线 **50%** |
| CI 矩阵 | Ubuntu / macOS / Windows × Python 3.10–3.13 |

### v1.3.0 实测（2026-11-11）

| 项目 | 结果 |
|---|---|
| 离线机制评测 | **8/8 任务通过** |
| Live 工程任务 | **7/7 通过**，平均 10.0 轮、14.6 次工具调用，总费用 $0.203，734 秒 |
| 仓库检索（300 文件 / 2,061 chunks） | 文件级 Recall@5：hybrid **74.3%**、BM25 **80.0%**、哈希向量 40.0% |
| 符号级检索 | hybrid **54.3%**、BM25 60.0%、哈希向量 20.0% |
| HumanEval 全量 164 题 | **164/164**，pass@1 **100%**（95% CI 97.7–100%），平均 1.988 轮，$0.400 |
| 真实编码冒烟 | 建文件 + pytest：4 轮 / 5 工具 / 15.3 秒 / $0.0023 |

### 历史结果（v1.1.0，2026-11-08/09）

| 项目 | 结果 |
|---|---|
| 真实模型编码任务 | `deepseek-flash` · 7 任务 × 3 次 = 21 次运行 · pass@1 **85.7%（18/21）** |
| 平均轮次 / 工具调用 | 9.8 轮 / 14.0 次 |
| 单次平均费用 | **$0.0349** |
| HumanEval | 164/164 · pass@1 100% · 2.0 轮 · $0.00253/题 |
| MBPP sanitized | 327/427 · pass@1 76.6%（95% CI 72.3–80.3%）· 43 次失败被 4,096 Token 上限截断 |
| 检索消融 | 141 文件 / 900 chunks · 文件级 Recall@5：BM25 82.9%、hybrid 80.0%、哈希向量 54.3% |

固定样例仓库用于验证 Agent 机制，不代表通用编码能力。完整套件与复现命令见 `evals/suites/`；运行评测后结果默认写入 `evals/results/`，该目录不纳入版本控制。

---

## 开发与贡献

### 本地开发

```bash
git clone https://github.com/bingyulove99-ai/castorcoder.git
cd castorcoder
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
```

### 常用命令

```bash
python -m pytest -q
python -m pytest --cov=castorcoder --cov-report=term-missing
python -m ruff check castorcoder tests evals/scripts
python -m compileall -q castorcoder tests evals/scripts
castorcoder-eval --suite evals/suites/offline.toml --verbose
```

### 目录结构

```text
CastorCoder/
├── castorcoder/           # 主程序包
│   ├── agent.py           # 主循环
│   ├── executor.py        # 权限感知执行器
│   ├── tools/             # 内置工具
│   ├── index/             # 代码索引与检索
│   ├── memory/            # 五层长期记忆
│   ├── evolution/         # 自进化 Playbook 与技能草案
│   ├── graph/             # 波次工作流引擎
│   ├── evals/             # 评测与发布门禁
│   ├── dashboard/         # 本地驾驶舱
│   └── mcp/               # MCP 客户端
├── tests/                 # 自动化测试
├── evals/                 # 评测套件、数据与结果
└── examples/              # 自定义工具示例
```

### 贡献流程

1. Fork 仓库并从 `main` 创建分支。
2. 保持改动聚焦，补充对应测试。
3. 运行 `pytest`、`ruff` 与 `compileall`，确保全部通过。
4. 在 `CHANGELOG.md` 的 `Unreleased` 下记录用户可见变化。
5. 提交 Pull Request，说明动机、实现与验证方式。

代码风格：行宽 100，启用 `E`、`F`、`I`、`UP`、`B`、`SIM` 规则；公开接口保持向后兼容。

---

## 常见问题

### 启动提示找不到 API Key

```text
No API key found.
Set CASTORCODER_API_KEY or OPENAI_API_KEY.
```

设置任一环境变量，或写入 `~/.castorcoder/config.toml`。连接本地兼容服务时，Key 可以填任意非空占位值，例如 `local`。

### 供应商报错 `reasoning_effort` 或 `thinking` 不支持

适配层会自动去掉该字段重试一次，不会中断对话。`/effort` 会显示：

```text
provider rejected reasoning_effort=high; using its default
```

这说明当前网关不支持该参数，模型会使用自身默认行为。

### 模型只思考、不输出，对话像“卡住后直接结束”

这是推理模型把输出预算全部花在思考上的典型情况：供应商返回 `finish_reason = length` 但没有正文，也没有工具调用。主循环现在会自动处理：

1. 丢弃这条空回复，并追加一条要求模型简短作答的提示；
2. 把本次调用的输出上限翻倍后重试（最多两次，最高 32768）；
3. 如果供应商拒绝更大的上限，回退到原配置继续重试；
4. 仍然为空时，以 `empty_response` 停止并打印处理建议，而不是静默回到输入行。

如果频繁出现，可以降低思考强度或提高上限：

```toml
# ~/.castorcoder/config.toml
max_tokens = 8192
```

```text
/effort low
```

### 中文或表格乱码

CastorCoder 会检测控制台编码。GBK/cp936 终端无法编码 Markdown 绘制字符时，会自动切换为 UTF-8；如果仍有问题，可执行：

```bash
chcp 65001
```

或把终端字体换成支持中文的等宽字体。

### 修改了配置文件但没有生效

按优先级检查是否有更高层覆盖：

1. 命令行参数；
2. shell 中已导出的环境变量；
3. 项目 `.castorcoder/config.toml`；
4. 全局 `~/.castorcoder/config.toml`。

使用 `castorcoder --doctor` 与 `/config` 查看最终生效值。若全局配置设置了 `use_project_config = false`，项目配置和项目 `.env` 都会被忽略。

### 索引没有更新

默认增量索引会跳过内容未变的文件。需要强制重建时：

```bash
castorcoder --rebuild-index -p "…"
```

会话内：

```text
/index --force
```

### `castorcoder -c` 找不到上次会话

`-c` 只恢复**当前工作区**最近的会话。确认启动目录一致，或使用：

```bash
castorcoder -r
```

查看全部历史并手动选择。

### 运行很久没有输出

- 用 `--no-status` 排除状态行渲染问题；
- 用 `--reasoning off` 关闭推理展示；
- 检查 `max_rounds` 是否过大；
- 查看 `.castorcoder/traces/` 中最新追踪，或在驾驶舱里查看事件瀑布。

### 费用超出预期

```bash
castorcoder --max-cost 1.0 -p "…"
```

`/cost` 查看本轮与账本汇总，`/tokens` 查看上一轮明细。估算基于已知模型价格，未知模型只给出近似值。

### Windows 下 Shell 启动慢

内置 Shell 工具会优先使用轻量命令路径，并跳过不必要的 PowerShell 启动。若仍然偏慢，可以把常用命令写成脚本，或使用 `git` 工具做只读检查。

---

## 已知边界

项目对这些边界有明确说明，不把它们包装成已经解决的问题：

- **Shell 不是容器级沙箱**：策略可以拦截高危命令，但子进程仍拥有当前用户权限。
- **Token 与费用是估算**：部分供应商不返回 usage，此时只能按字符数近似。
- **哈希向量不是语义模型**：默认嵌入器是离线词法基线，语义检索请配置 `openai:<model>`。
- **MCP 覆盖常见工作流**：支持 stdio 下的初始化、工具发现与调用，不包含全部可选协议能力。
- **检索评测规模有限**：样例仓库用于验证机制，不等同于大规模代码库基准。
- **时间检索以 mtime 为准**：`valid_from` 来自文件修改时间，不是 Git 提交历史；新克隆的工作树会把 mtime 重置为检出时间。已归档修订保留的是索引进程实际见过的内容，不覆盖索引建立之前的版本；`history_days=0` 默认永久保留，磁盘敏感时可设置保留天数。
- **Graph 工作流是确定性的工程编排**：它不会替代模型自身的推理能力。
- **驾驶舱面向本机调试**：默认只绑定 `127.0.0.1`，没有内置身份认证，不应直接暴露到公网。
- **SuperAgent 不是第二套沙箱**：`scope` 现在会在工具执行器处拦截写文件、Shell、后台任务与派工，`read`/`edit` 有实际边界；但它仍不是操作系统级隔离，`permission_mode`、工作区路径检查与工具执行器才是硬边界。
- **`edit` 的验证命令是白名单**：pytest、ruff、mypy、npm test 等可直接运行；项目自定义命令可能被拦截，需要切到 `execute` 范围。
- **后台任务默认不中途自动唤醒**：结果通过 outbox 在下一轮可靠注入；显式开启 `--auto-wake` 后才有带上限（默认 2 次）的自动续航，不会无限续跑。
- **同一工作区支持安全的多进程读写，但不是多主调度器**：工单板、outbox、jobs 使用 advisory 文件锁与原子替换；不要让两个实例同时派工同一工单。
- **派工是同步的单 worker**：没有 worker slot 队列与并发上限；worktree 需要 Git，非 Git 工作区会明确退化为共享目录。
- **没有外部 Source 接入**：用户回合、后台任务与恢复事件是本地 Trigger；不包含 GitHub / 飞书监听、Subscription 扇出与多租户准入表。
- **没有提示词版本化 / override**：harness 段落是生成式的，策略版本可追踪，但没有团队提示词编辑器。

后续可扩展方向包括：容器沙箱后端、流式工具执行、worker slot 并发调度、后台任务完成自动续航、提示词版本化、OpenTelemetry 导出，以及更大规模外部仓库评测。

---

## 许可与来源

本项目是 **[he-yufeng/CastorCoder](https://github.com/he-yufeng/CastorCoder) 的改进版本**，由个人维护，不是上游官方仓库。改进内容包括工作区安全模型、权限策略、工具系统、上下文管理、代码索引与检索、长期记忆、可观测性、本地评测框架、发布门禁等工程化能力。

原项目的精简 Python 实现与 Claude Code 架构分析文章可在上游仓库中查看；原作者署名与 MIT License 均予以保留。

SuperAgent Harness 的概念来自 DeepSeek 开源的 `dsh-superagent` 研究原型（MIT）；本项目移植并本地化了工单、报告、注意力、书面自主性规则、mandate 再验证、范围执行、worktree 派工、后台任务、通知 outbox、审计账本与恢复协议等设计，不包含其 GitHub / 飞书集成代码。映射说明见 [`docs/SUPERAGENT_HARNESS.md`](docs/SUPERAGENT_HARNESS.md)。

本项目采用 [MIT License](LICENSE)。你可以自由使用、修改和分发，但请保留版权声明与许可文本。

评测数据集（HumanEval、sanitized MBPP）为第三方素材，分别遵循 MIT 与 CC-BY-4.0，来源、行数与 SHA-256 见 [`evals/datasets/README.md`](evals/datasets/README.md)。
