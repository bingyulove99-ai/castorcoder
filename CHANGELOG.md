# 更新日志

本文件记录 CastorCoder 的用户可见变化。格式参考 Keep a Changelog，版本号遵循语义化版本。

## 未发布

### 修复

- 修复超长 `write_file` 被输出上限截断后误触发 `loop_guard` 的问题：
  - 截断/非法工具参数不再计入“批次指纹”“单调用连发”和“同失败重放”，不会把三次真实重试
    误判为死循环。
  - 首次截断时自动把输出预算翻倍（最高 32,768），并向模型注入可执行的恢复提示。
  - 连续 3 轮仍无法解析参数时以新的 `tool_arguments` 停止原因退出，驾驶舱同步展示
    “工具参数截断”。
- 新增 `append_file` 工具：大文件先用 `write_file` 写入首个分块，再用 `append_file` 追加，
  每个回复都能控制在输出上限内；`write_file` 的解析失败信息会直接给出该方案。
- 只读空转提示不再把 `task_board` / `ask_user` 等有状态工具算作“阅读”，避免在正常规划阶段
  提前催促。
- 轨迹事件 `llm.completed` 新增 `finish_reason`，截断类问题可以直接从 trace 定位。

### 工具健壮性

- `glob` 改用统一的 glob 翻译器，`**` 现在匹配零层或多层目录：
  `stale_dir/**/*`、`src/**/*.ts` 不再返回空结果；`grep` 的 `include` 复用同一实现。
  空结果会附带“换更宽模式”的提示。
- `bash` 的工作区分支新增 shell 自愈：Git Bash 能启动但外部 coreutils 报 msys 运行时错误时，
  自动改用 cmd/PowerShell 重试；`ls`、`cat`、`rm`、`mkdir`、`cp`、`mv`、`head`、`tail`、
  `wc -l` 等常见命令有原生等价物。
- `rm -rf build` 这类工作区内清理不再被一刀切拦截；`/`、`~`、`..`、通配符、工作区根和
  工作区外路径仍然拦截。
- `bash` 子进程使用 `stdin=DEVNULL`，交互式命令不再卡满超时；bash 路径统一 UTF-8 解码，
  cmd/PowerShell 保持本地代码页，避免 Windows 中文输出乱码。
- `edit_file` / `write_file` 使用 `surrogateescape` 读写，非 UTF-8 文件不再被替换字符静默
  改坏；`read_file` 会明确提示文件不是 UTF-8。
- `multi_edit` 的嵌套参数纳入 JSON Schema 校验：缺少 `new_string`、未知字段会在执行前被拒绝，
  不再静默删除代码。
- `edit_file` 找不到 `old_string` 时返回最相近的带行号区域，并提示去掉 `read_file` 的
  行号前缀；新增缩进容错匹配，模型缩进写错时仍能命中。
- `read_file` 增加单行 2000 字符、单次 6 万字符上限；offset 越界时报告文件总行数而不是
  “(empty file)”；超过 8 MB 的文件仍可通过 offset/limit 读取切片。
- `bash` 递归删除改为按工作区边界判断，同时覆盖 `--recursive`、`-R`、变量展开与
  `find -delete` 等绕过写法。
- README 新增“工具健壮性调优”章节，记录调优方法、已修复死路与新增工具的检查清单。

## 1.4.0

### 工业级评测系统

- 评测平台升级到 schema 2.0，新增 `castorcoder/evals/` 子模块：
  - `statistics.py`：无偏 pass@k、pass^k、Wilson 区间、bootstrap 区间、配对 bootstrap、
    Cohen's kappa、效应量与 flake rate。
  - `contracts.py`：声明式轨迹契约——允许/禁止/必需工具、预算、重复调用、路径越界、
    canary 泄密、错误恢复、最终回答。
  - `judges.py`：逐 criterion 的 Rubric Judge、严格 JSON 解析、fail-closed、自评拒绝、
    AB/BA 顺序交换检测位置偏差、人工标签校准。
  - `provenance.py`：suite / dataset / fixture / harness 的 SHA-256、运行时、模型与采样参数
    manifest，API Key 永不落盘。
  - `compare.py`：按实例对齐的配对 bootstrap，噪声容忍度、显著性、效应量与阻断回归。
- 新增任务类型 `swe`（FAIL_TO_PASS / PASS_TO_PASS + baseline 有效性校验）与 `judge`。
- 新增 `quality.toml` 离线质量/安全套件：轨迹契约、路径越界阻断、泄密负向对照、预算纪律；
  新增 `engineering.toml` 真实模型套件与 `bugrepo` / `security` fixture。
- 报告新增 Scorecard、能力维度、失败分类、可靠性、成本/Token/延迟、JUnit XML、manifest；
  CLI 新增 `--validate`、`--baseline`、`--fail-on-regression`、`--junit`、`--manifest`、
  `--artifacts`、`--shard`、`--min-pass-at-1`、`--max-flake-rate` 与 `--calibrate-judge`。
- 发布门禁扩展为四层：单测、离线回归、质量/安全、可选真实模型 + baseline 比较；
  `GateVerdict` 新增 scorecard、blockers、warnings 与 comparison，驾驶舱同步展示。
- 文档重写 `docs/EVALS.md`，补充与 SWE-bench、τ-bench、HELM、lm-evaluation-harness、
  LLM-as-a-Judge 校准实践对应的设计说明。

### 上下文压缩、崩溃恢复与驾驶舱用量

- 新增双模式上下文压缩，默认保持旧的静态三层机制：
  - `/compact-mode [static|dynamic]`（别名 `/compaction`）在运行时切换，配置项
    `compaction_mode` / `CASTORCODER_COMPACTION_MODE` 可设默认值；`/compact` 在两种模式下都可手动触发。
  - 动态模式按“上下文预算 - 回复预留”的 82% 水位触发，用供应商返回的 `prompt_tokens` 校准估算；
    先按需缩减旧工具输出，再做“原始任务 + 滚动摘要 + 最近原文尾部”的增量压缩，只摘要新驱逐的消息。
  - `context.compressed` 事件新增 `mode`、`strategy`、`calibration` 与累计压缩次数。
- 会话运行中写入崩溃安全检查点 `<session>.journal.json`：
  - 用户提问、assistant 工具调用、工具结果与 `finally` 各检查点一次；正常保存后清除。
  - `list_sessions`/`latest_session`/`-c`/`/resume`/驾驶舱都会发现比会话文件更新的检查点，并标记“中断可恢复”。
  - 恢复时补全未返回的 tool result、移除孤立 tool 消息；模型收到一次恢复提示。进程内 Ctrl+C 也会在下一轮前修复历史。
  - 新增配置项 `session_journal` / `CASTORCODER_SESSION_JOURNAL`，默认开启。
- 驾驶舱补齐 Token 可见性：
  - 总览新增“输入 / 输出 Token”卡片；`/api/status` 返回 `prompt_tokens`、`completion_tokens`、`total_tokens` 与数据来源。
  - `/api/usage` 在账本为空时自动回退到 `.castorcoder/traces/` 中的 `llm.completed` 用量，并标明来源。
  - 会话列表新增每会话 Token 入/出与“已保存/中断可恢复”状态。

### 自进化 Playbook

- 新增 `castorcoder/evolution/`：运行信号提取、反思、门禁、增量策展、反馈归因、版本快照与 SKILL 草案生成。
  - `--evolve` / `evolution = true` 开启，默认 `observe` 只生成提案；`--evolution-mode auto` 通过安全门后自动晋级，`/evolve rollback` 可回滚。
  - Playbook 条目带 id、类别、触发词、helpful/harmful 计数；Curator 只做增量 add/merge/retire，按类别与总量封顶。
  - 门禁拒绝密钥、URL、代码围栏、瞬时运维状态、元记忆陈述与提示注入样式文本；自进化永不修改源码、权限策略或 Shell 白名单。
  - 晋级经验镜像进 `procedural` 记忆；证据充分的条目在 `.castorcoder/evolution/skills-drafts/` 生成 `SKILL.md` 草案，但不会被技能目录自动发现。
  - 新增 `/evolve status|run|promote|reject|rollback|mode`、`evolution_mode`、`evolution_budget_chars` 及对应环境变量。
  - `AgentStats` 新增 `evolution_injected`、`evolution_proposals`、`evolution_promotions`；新增 `evolution.playbook` 与 `evolution.outcome` 事件。

### 层次化长期记忆

- `MemoryStore` 升级为五层结构：working / episodic / semantic / procedural / archive；新增 `lesson`、`skill` 类型。
  - 旧 SQLite 数据库原地迁移：新增 layer、scope、session_id、importance、access_count、last_accessed、valid_from、valid_to 列并回填。
  - 双时态：`revise()` 生成新版本并关闭旧记录的有效期；`search_memory(as_of=...)` 可回看历史版本。
  - 会话级 working memory 只在当前会话可见；`consolidate()` 会提升高价值工作记忆、合并近似重复项、把陈旧情景记忆降级到 archive。
  - 检索在 RRF 之后按显著性、置信度与新近度温和重排，并累计访问证据；注入按层分配字符预算，`SlotGate` 按层限额。
  - `update_memory` 新增 `update`、`consolidate` action 以及 layer/scope/importance 参数；`search_memory` 新增 `layer`、`as_of`；`/memory` 新增 `layers`、`consolidate` 与按层列表。
  - 版本升级到 1.4.0；新增 21 个离线测试，全量 391 个测试通过。

### 检索与评测

- 代码检索引入 TimelyRAG 时间感知重排与历史修订归档：
  - 新增 `castorcoder/index/temporal.py`：两阶段检索，阶段二按
    `(1-α)·semantic + α·temporal` 融合语义相似度与有效区间距离。
  - 查询中的 `as of 2024-03-01`、`before 2023-06`、`上周`、`N 天前` 等时间线索会被解析，
    语义查询会自动剥离时间短语；`α` 随日期粒度自适应，无时间线索时严格为 0，旧排序不变。
  - 文件被替换或删除时，旧 chunk 归档到 `chunk_versions`，并记录 `[valid_from, valid_to)`
    有效区间与向量；历史查询可真正取回旧实现。查询时间早于内容出现时间的候选被排除。
  - `search_code` 新增 `as_of` 参数；`/search <query> --as-of <date>` 支持日期回看；
    历史结果标记 `historical=...`。
  - 新增配置 `temporal_retrieval`、`index_history`、`history_days` 及对应环境变量；
    默认开启归档且永久保留，可关闭或按天清理。
  - 新增 `evals/suites/retrieval_temporal.toml`：按 2023/2025 两个带时间戳的修订回放 fixture，
    时间检索 Recall 1.00，仅工作树基线 0.50。
- 会话支持树式回退与分支：
  - 新增 `castorcoder/session_tree.py`：每个已完成轮次是一个节点，只保存该轮新增的消息；
    从根到当前节点的路径重建完整上下文，避免分支重复存储整段历史。
  - 新增 `/tree` 查看轮次树、分支和当前位置；`/rewind`（方向键选择）或
    `/rewind <编号|节点ID>` 回到任意一轮。回退后旧的第 2、3 轮仍保留为分支，继续提问会从
    选中节点长出新的兄弟分支，之后可再次切回旧分支。
  - 回退或切换节点后，终端完整重放该分支的对话，界面与所选节点一致。
  - 会话文件升级为 schema 3，新增可选 `tree` 字段；schema 1/2 的平铺会话在加载时自动合成
    线性轮次树，仍可逐轮回退。
  - `/compact` 会把当前轮次改写为压缩后的完整快照，并先物化旧分支，避免压缩污染历史分支。
- SuperAgent Harness 完成第二轮扩展，向 `dsh-superagent` 的完整工作模型靠拢：
  - **书面自主性规则**：新增 `autonomy_rules`；`auto` 模式不再放行任意推断工作，必须匹配一条
    已启用、范围覆盖、关键词匹配的规则；默认模式改为 `observe`。新增 `/work rules`、
    `/autonomy [off|observe|auto]` 与配置校验。
  - **决策与触发账本**：新增 `.castorcoder/superagent/ledger.jsonl`，记录 trigger、decision、
    work、dispatch、recovery；新增 `/work decisions`、`/work triggers` 与 `/api/decisions`。
  - **mandate 再验证**：恢复会话时撤销不再满足当前策略的 inferred 授权，状态变为
    `stopped`/`mandate_revoked`，并写入恢复说明与账本。
  - **范围执行**：激活工单后由工具执行器强制 `read`/`edit`/`execute`/`full`；`read` 拦截写文件
    与 Shell，`edit` 只允许白名单验证命令，`execute` 才允许长命令与后台任务。
  - **隔离派工**：新增 `work_item action=dispatch`、`/work dispatch`、`WorktreeManager` 与
    `worker_report`。Git 仓库为工单创建独立 worktree/分支，派工记录 assignment、workspace、
    branch 与结果；非 Git 工作区会明确退化为共享目录。新增 `/work assignments`、
    `/work cleanup`、`--no-isolate`、`--worktree-prepare`。
  - **可靠通知 outbox**：后台任务与恢复通知先入队，模型成功看到后才确认；失败或取消会放回
    队列，进程崩溃不会丢结果。新增 `.castorcoder/superagent/outbox.json`、跨进程文件锁与
    原子 JSON 写入。
  - **可选自动续航**：新增 `auto_wake`（默认关闭）与 `max_wakeups`（默认 2）；开启后当前回合
    结束会针对已完成的后台任务继续最多 N 次，使用 `[harness wake]` 合成触发并在账本中记录
    `source=wake`。
  - **健康检查**：新增 `/health`、`GET /api/health`，汇总工单、任务、outbox、账本、worktree
    与自主性规则状态。
  - **驾驶舱操作**：工单表新增接受、回答、完成、停止按钮；新增 `POST /api/work/<id>/...` 与
    `POST /api/jobs/<id>/kill`。
  - **配置与限制**：新增 `max_open_work`、`max_running_jobs`、`isolate_work`、
    `worktree_prepare` 及环境变量；工单板升级为 version 2，保留 assignments 与 isolation 字段。
- 新增 `use_project_config`（TOML）与 `CASTORCODER_USE_PROJECT_CONFIG`（环境变量）。全局
  `~/.castorcoder/config.toml` 可将其设为 `false`，让模型、API Key、Base URL 只保留在一份
  配置中，从任意工作目录启动都不再读取项目级配置。
- 文档补充全局安装方式（`pipx install .`、`uv tool install .`）与 PATH 配置方法，安装后可在
  任意终端运行 `castorcoder`。
- 新增 Claude Code 风格会话选择器：不带参数的 `/resume` 或 `castorcoder -r` 会列出已保存会话
  （时间、轮数、模型、摘要），用方向键移动并恢复选中项；`/resume <#>` 与 `/sessions` 的编号
  一致，恢复后回显最近几轮对话。非交互运行回退到最近一次会话。
- 流式回答改为按 Markdown 块渲染（标题、列表、代码围栏、表格），不再把 `##` 和反引号原样
  输出；工具回执压缩为一条按宽度对齐的紧凑行，回答、工具与推理块之间恰好保留一个空行。
- `_tolerant_stdio` 在 GBK/cp936 流无法编码渲染字符（例如 Markdown 项目符号）时自动切换为
  UTF-8。
- `/sessions`、`/tools`、`/status`、`/memory` 与 `/help` 改为对齐表格，不再输出零散文本或
  原始 JSON。
- 每轮工具调用上限从 50 提升到 200（经校验最高可设为 2000），新增 `--max-rounds N` 与运行时
  `/rounds [N]`；子 Agent 的上限从 20 提升到 50。长时间重构不再被旧上限截断。若已有
  `~/.castorcoder/config.toml` 仍写死 `max_rounds = 50`，该值优先，请调高或删除。
- JSONL 追踪改为默认写入 `.castorcoder/traces/`，可用 `--no-trace` 或 `trace = false` 关闭。
  若全局配置写了 `trace = false`，需要先修改才能在驾驶舱看到新运行。
- 无需离开对话即可启动驾驶舱：`/dashboard [port]` 在守护线程中启动并打开浏览器，追踪、会话、
  记忆与门禁默认使用当前工作区。
- 驾驶舱追踪瀑布流会汇总每次运行（事件数、总耗时、Token、工具调用/失败、停止原因），并显示
  每个事件的时间偏移、耗时和可折叠的原始载荷，而不是整页 JSON。
- 驾驶舱改为中文优先的全新界面：侧边栏导航、图标统计块、系统状态表、可过滤记忆库、Token 条形
  图与最近运行账本、发布门禁结论面板。标签页与单次追踪支持深链（`#traces`、`?trace=<run>`）。
- 追踪列表显示每次运行的开始时间、总耗时、事件数、Token、工具调用/失败与停止原因；
  `/api/status` 在用量账本为空时回退到最新追踪中的模型名。
- `/compact` 现在一定会有响应：在可能较慢的摘要调用前先输出“正在压缩”提示，支持
  `/compact [N]` 保留指定数量的最近消息，历史较短时也会执行并报告前后消息数与 Token 数，
  压缩后自动保存会话。单条命令失败不再终止 REPL，同时接受全角 `／` 与大小写混合的命令名。
- 新增 Claude Code 风格思考强度控制：`/effort`（不带参数时打开方向键选择器）与 `--effort` /
  `reasoning_effort = auto|off|low|medium|high|max`。适配层会把级别映射为 OpenAI 兼容接口的
  `reasoning_effort`（DeepSeek 接受 `none`/`low`/`high`/`max`；OpenAI 的 `max` 映射为
  `high`），以及 LiteLLM 下 Anthropic 模型的 `thinking.budget_tokens`。供应商拒绝该字段时会
  去掉后重试一次，并由 `/effort` 报告降级原因，不会让整轮对话失败。默认值为 `auto`，现有配置
  行为完全不变。
- `castorcoder gate` 现在真正支持 `--skip-tier2`（只跑单元测试）与 `--report PATH`（把门禁
  结论写到指定位置），此前这两个参数只被解析、未生效。
- 修复 `castorcoder graph fix` / `graph review`：CLI 之前把 LLM 与工作区直接传给期望 `Agent`
  的工作流构造函数，命令无法运行；现在会先构造带代码索引的 `Agent`，并传入正确的初始状态与
  结果字段。
- 修复“模型没有输出、对话直接结束”：推理模型可能把整个 `max_tokens` 预算花在思考上，
  返回空内容且没有工具调用；旧主循环把这种空回复当成最终答案，界面没有任何提示就回到输入
  行。现在会移除此类空消息、追加一条要求简短作答的提示，并把输出上限翻倍后重试（最多两次，
  上限 32768）；供应商拒绝更大上限时自动回退。仍为空时以 `empty_response` 停止并打印明确的
  处理建议，同时新增 `llm.empty` 事件供追踪与渲染使用。
- LLM 适配层新增单次调用的 `max_tokens` 覆盖与 `max_output_tokens` 属性，OpenAI 兼容后端与
  LiteLLM 后端行为一致。
- 启动界面新增 CastorCoder 专属 ASCII 海狸图标与青—紫渐变配色；信息面板改为左图标、右运行
  上下文的布局，窄终端自动退化为单列。
- 交互输入改用带边框的 prompt：每轮输入显示在独立方框内，提交后边框保留在回滚区，作为不同
  对话之间的分隔；多行输入时方框自动扩展。
- 新增 **SuperAgent Harness**（参考 DeepSeek `dsh-superagent` 原型）：`work_item` 工单、
  mandate 范围、`progress/waiting/ready/blocked/failed/dropped` 报告、单问题注意力、
  `off/observe/auto` 自主性门禁、持久化工单板与阶段推导。
- 新增 `background_job`：长命令异步执行并持久化日志、PID、退出码；结果在下一轮自动注入，
  不再需要轮询；重启后未接管的进程标记为 `interrupted`。
- 新增恢复协议：`-c` / `-r` / `/resume` 会标记被中断的工单，并在下一轮系统提示中要求先检查
  工作区、Git 状态与后台任务，避免重复外部动作。
- 新增 `/work`（list / show / new / accept / answer / stop / complete）、`/jobs`
  （list / output / wait / kill）与 `/transcript [N]` 命令；启动面板显示工单与后台任务概况。
- 驾驶舱新增“待人工决定”“后台任务”统计、SuperAgent 工单表，以及 `/api/work`、`/api/jobs`
  接口。
- 恢复会话改为**完整重放历史**：此前只显示最近 4 条且每条截断到 140 字符；现在按 Markdown
  渲染全部用户/助手消息，工具调用以紧凑回执呈现，`/transcript` 可随时重放。
- 新增配置 `superagent`、`autonomy_mode`、`autonomy_scope`、`background_jobs`、
  `job_wait_seconds` 及对应环境变量与 `--no-superagent`、`--autonomy`、`--work-scope`、
  `--no-background-jobs` 参数。
- 新增 `docs/SUPERAGENT_HARNESS.md`，说明与 `dsh-superagent` 的概念映射、阶段表、工具契约、
  恢复协议与当前边界。
- 项目文档统一为简体中文：`README.md`、`CHANGELOG.md`、`docs/ARCHITECTURE.md`、
  `docs/EVALS.md`、`docs/BENCHMARK.md` 与数据集说明全部改写为中文；命令、代码、路径与指标名
  保持原样。
- 测试：340 项通过，分支覆盖率 81%。新增覆盖方向键选择器、编号恢复、Markdown 块渲染与输出
  间距、轮次上限、后台驾驶舱命令、显式压缩、命令归一化、思考强度映射与降级、Graph 子命令
  与门禁参数、空回复重试、品牌渲染、工单阶段/持久化/自主性规则、mandate 再验证、范围拦截、
  worktree 派工、worker 报告、通知 outbox 的 claim/ack/release、后台任务生命周期、恢复协议、
  健康检查，以及驾驶舱的追踪/用量/工单操作/决策摘要。

## 1.3.0 — 更快的循环、可见的工作、可恢复的会话

- 新增终端实时状态行（阶段、耗时、Token），每次工具调用输出一条紧凑回执；修复 CLI 观察器误读
  `event.name`（应为 `event.type`）导致事件渲染完全失效的问题。
- 推理展示新增 `brief`（默认，先显示一小段再隐藏）、`full` 与 `off` 三种模式，`/reasoning`
  可在运行时切换。Token 输出改为缓冲刷新，不再逐 Token 刷新。
- 替换非 ASCII 状态符号并让标准输出更宽容，修复 GBK/cp936 Windows 控制台运行中途抛出
  `UnicodeEncodeError` 的问题。
- 新增每轮自动保存会话、按工作区记录的恢复指针、`castorcoder -c`、任务板/模型恢复、`/new`、
  `/session`，以及按工作区隔离的 `/sessions` / `/resume`。
- 新增 `castorcoder.trim.shrink_seen`：在后续每次模型调用前缩短已读过的旧工具结果，最新一轮
  保持完整。
- 新增只读调用缓存（相同调用在发生写操作前直接复用）、相邻安全工具的并发分组，以及达到
  `max_rounds` 时让模型基于已有证据做一次不带工具的最终回答。
- 强化循环保护：跨轮重复签名、交替重放、连续多轮全部失败都会以明确原因停止；连续六轮只读时
  会给出一次纠正提示。
- 新增 `multi_edit`、`web_search`、`web_fetch`（带 SSRF 防护）与 `ask_user`；`edit_file`
  支持 `replace_all`、保留 CRLF，并增加容忍行尾空白的匹配与最近行诊断。
- 新增逐轮回执与持久化 `usage.jsonl` 账本，`/cost` 汇总近期运行。
- 事件流新增 `context.trimmed`、Token/推理计数、工具 `status`/`output_preview`，并在
  `run.completed` 中携带回执。
- `grep` 跳过垃圾目录、二进制与超大文件，支持上下文行，并在可用时使用 `ripgrep`；`glob`
  在遍历时剪枝；`read_file` 流式读取大文件并跳过二进制内容。
- `bash` 默认超时提升到 120 秒，只探测一次 Git Bash，把简单的 POSIX 读取翻译为更快的 `cmd`
  内建命令，仅在 cmdlet 或必须的 POSIX 命令上回退到 PowerShell。
- 显式指定 `--workspace` / `--config` 时不再继承进程目录的 `.env` 或项目配置；`CASTORCODER_HOME`
  可迁移用户状态，便于测试与便携安装。
- 测试：226 项通过，分支覆盖率 80.97%；新增覆盖裁剪、回执、网页防护、有界推理、会话隔离、
  调用缓存、最终回答、CRLF 编辑与快速路径翻译。
- v1.3.0 基准：HumanEval 164/164（pass@1 100%，95% CI 97.7–100%，1.988 轮，$0.400）；
  live 固定任务 7/7（10.0 轮、14.6 次工具、$0.203）；离线 8/8；仓库检索文件级 Recall@5
  hybrid 74.3% / BM25 80.0% / 哈希向量 40.0%，符号级 54.3% / 60.0% / 20.0%。
- 在更大仓库上发现旧权重让向量通道噪声过大，离线哈希嵌入器权重从 0.3 调整为 0.1。

## 1.2.0 — 基准适配器与隐藏校验

- 新增隐藏校验目录：评分测试只在 Agent 停止后才复制进工作区，模型无法修改自己将被评测的测试。
- 新增检索消融（`modes = hybrid | bm25 | vector`）、文件级或符号级标注（`gold_level`）、共享
  `queries_file`，以及用于避免基准自检索的 `exclude` 路径前缀。
- 新增 35 条查询的仓库检索基准与 CI 回归阈值。
- 评测报告新增尝试级 `pass@1`、各指标标准差与供应商上报费用。
- RRF 按嵌入器质量加权（`semantic_weight`）；离线哈希基线使用 0.1（v1.3.0 复测：纯向量
  Recall@5 40.0%、BM25 80.0%、hybrid 74.3%），因为它带来的互补召回有限。
- 系统提示词新增“验证通过即停止”的运行规则。
- 在 `docs/BENCHMARK.md` 与 `evals/results/` 中记录实测结果：21 次真实运行的 pass@1 85.7%，
  以及 35 条查询的检索消融。
- 测试扩展到 133 项，覆盖率 82.2%。
- 新增 `generation` 任务类型，并固定两个主流公开基准的适配器：HumanEval（164 题）与 MBPP
  sanitized（427 题）。每行数据在全新工作区运行，隐藏测试在 Agent 停止后应用；报告包含带
  Wilson 区间的 pass@1、失败分类、Token、费用与延迟分位数。
- 新增 `--jobs` 并行执行，以及对连接/API 失败的自动重试；基础设施错误单独报告。
- `LLMResponse` 现在携带供应商的 `finish_reason`（两个后端均支持）。生成类基准会把
  `max_tokens` 截断归类为 `truncated`，而不是错误地归因为 `no_edit`；`--ids` 可重跑指定
  数据集实例（用于 MBPP 输出上限消融）。
- 新增逐次尝试的 JSONL 检查点与 `--resume`：耗时数小时的生成基准可以中断后继续，恢复时传输
  失败会重试，而不是计为模型失败。
- 新增检索 k 值扫描（`ks = [1, 3, 5, 10, 20]`）与 `by_k` 报告。
- 新增 `evals/scripts/fetch_datasets.py`（SHA-256 固定下载）与
  `evals/scripts/validate_datasets.py`（标准答案预检）。

## 1.1.0 — 检索、记忆、MCP 与本地评测

- 新增工作区代码索引：AST/Markdown 感知分块、SQLite FTS5、确定性离线哈希向量、增量更新与
  RRF 融合。
- 新增 `search_code`、`/index`、`/search`、`--rebuild-index`，并把 `CodeIndex` 加入公开 API。
- 新增按工作区隔离的长期记忆：六类记忆、去重、置信度、TTL、替代关系、来源溯源、混合检索、
  运行后确定性沉淀与有界提示词注入。
- 新增 `search_memory`、`update_memory`、`/memory` 命令，并把 `MemoryStore`、`MemoryWriter`
  加入公开 API。
- 新增无第三方依赖的 MCP stdio 客户端、工具适配器，以及从 `[mcp.servers.*]` 配置加载的
  `--mcp`。
- 新增原子文件写入、变更回滚（`/undo`）与单工具超时。
- 新增本地评测框架（`castorcoder-eval` / `castorcoder.evals`）：脚本化运行时任务、
  检索 Recall@k/MRR/nDCG、记忆召回、可选真实模型任务，以及 JSON/Markdown 报告。
- 新增按供应商前缀查询价格、交互式审批回调，以及脱敏后的 MCP 配置输出。
- 测试扩展到 127 项，分支覆盖率 82%。

## 1.0.0 — CastorCoder

- 项目与主包从 Waku 重命名为 CastorCoder。
- 提供 `castor` 命令别名，方便旧脚本迁移。
- 用每个 Agent 独立的 `ToolRegistry` 替换全局执行查找。
- 新增工作区路径包含检查、权限模式、参数校验、敏感信息脱敏与依赖安全的工具并发。
- 新增类型化运行时事件、JSONL 追踪、运行指标、循环保护、取消与可选费用预算。
- 新增渐进式披露 Skills、任务板、角色化子 Agent 与项目指令。
- 新增分层 TOML/环境变量/CLI 配置、doctor 模式、状态命令，以及带旧格式发现的版本化原子会话。
- 自动化测试扩展到 74 项，并加入 Ruff、编译与打包 CI 检查。

## 0.3.0 — CastorCoder 上游基线

- 最小可用的 Claude Code 风格 Agent 循环、工具、上下文压缩、子 Agent、会话与 LiteLLM 支持。
