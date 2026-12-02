# 束搜索解码演示服务（Go）

给古树名木巡查报告模型配的解码实验台：模型本身用一个**固定种子、无状态的模拟模型**代替
（给定上文 → 下一个词概率），解码层实现了可配置的分组多样性束搜索，并提供网页逐步展示
每个候选的概率、被哪条规则剪掉、束里保留了谁、各是多少分。

## 运行

```bash
go run .                      # 默认监听 :8080
ADDR=:18091 go run .          # 自定义端口
# 浏览器打开 http://localhost:8080
```

## 目录结构

```
internal/model/      固定种子模拟模型（splitmix64 + softmax，无任何可变状态）
internal/decode/     束搜索解码器 + 全部请求/响应类型与确定性规则
internal/reference/  独立 DFS 暴力穷举参照实现（不引用 decode 包代码）
internal/server/     HTTP 接口 + go:embed 网页
main.go              入口
```

## 解码规则（均有测试锁定）

### 1. 束宽与每候选扩展数（请求级配置）

- 每一步、每个存活候选先向**全部 V 个 token** 展开（网页能看到完整概率分布）；
- 扩展阶段按「多样性调整后的单步分数降序，同分 token id 升序」只留 `expansionPerBeam` 个，
  被剪掉的标注 `expansion_limit`；
- 各组再把所有存活后继按「调整后总分降序」竞争，只留 `beamWidth` 个，
  被剪掉的标注 `beam_width`；若与某个保留候选同分，则标注 `tie_break`。

### 2. 确定性平局规则

所有同分场景使用**同一条**平局规则：token id 序列字典序，小者保留。
解码器不使用全局随机源、不使用当前时间、不依赖 map 迭代顺序；
模拟模型也是纯函数。因此同一请求无论运行多少次、与多少其他请求并发，
输出（含浮点位数与 trace 顺序）逐字节一致。由 `TestDeterminismSameRequest`（16 goroutine 并发）
和 400 组随机请求的 `TestRandomizedSweep` 验证，并通过 `-race` 检测。

### 3. 分组多样性束搜索

- 请求可设 `groups` 个组，组间按组号顺序在同一步内依次决策；
- 第 g 组对「前面各组本步已选入束的 token」计数，候选总分减去
  `penalty = 被选中次数 × diversityPenalty`；
- 网页/响应中给出组间距离：两两最优序列的逐位差异（长度差也算差异）除以较长长度，
  以及各组最优序列去重数。强扣分下各组最优序列必须不同（`TestGroupDiversity`）；
  扣分为 0 时多组结果退化为相互独立的单组搜索（`TestGroupNoPenaltyEqualsIndependentRuns`）。

### 4. 多候选并行生成、完成与整体停止规则

完成判定（每个候选每步检查，优先级从高到低）：

1. 新 token 是 EOS → `eos`；
2. 序列以某个停止词组结尾（停止词可跨任意多个 token 边界，纯后缀匹配）→ `stop_phrase`；
3. 到达 `maxLength` → `max_length`。

整体停止（响应的 `stopReason`）：

- `no_alive_beam`：所有组都没有存活候选；
- `required_finished`：完成池累计达到请求的 `requiredFinished`（默认 `beamWidth × groups`）；
- `max_length`：走到最大长度仍有存活候选，这些候选在最后一步按 `max_length` 收入完成池。

### 5. 长度修正

Google NMT 风格长度惩罚：

```
lp(len, α) = ((5 + len) / 6)^α
normalized = 累计对数概率 / lp
```

- `α = 0`：不修正，按原始累计对数概率排名（偏好短序列）；
- `α` 越大，分母随长度增长越快，越偏好长序列；
- 请求可传多个 α，响应为每个 α 独立给出一份排名，网页并排卡片展示，
  长短偏好可直接对比（`TestLengthAlphaBias`）。

### 6. Top-K 完整结果与逐步对账

- `topK` 控制每个 α 排名返回前若干条完整结果；`allFinished` 给出未截断的完整池；
- 每条结果带 `stepLogProbs` / `stepProbs`：第 i 项是第 i 个生成 token 在**当时上下文**下
  模拟模型给出的对数概率/概率，其逐项之和严格等于该结果总分
  （`TestStepProbabilityReconciliation`、sweep 中逐条复算）。

### 7. 最大长度与跨边界停止词

见上节完成判定。停止词以 token id 序列数组给出（如 `[[2,4,1],[3]]`），
匹配只看序列后缀，与词边界无关；返回中带 `finishReason` 与 `matchedPhrase`。

## HTTP 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 可视化网页（embed，无外部依赖） |
| GET | `/api/vocab?seed=&vocabSize=&temperature=` | 查看词表与 EOS 位置 |
| POST | `/api/generate` | 执行解码，返回完整逐步 trace |

请求体示例：

```json
{
  "seed": 42, "vocabSize": 10, "temperature": 0.9,
  "decode": {
    "beamWidth": 3, "expansionPerBeam": 3, "groups": 2,
    "diversityPenalty": 0.8, "maxLength": 6,
    "lengthAlphas": [0, 0.7, 1.4], "topK": 4,
    "requiredFinished": 0,
    "prompt": [0],
    "stopPhrases": [[2, 3]]
  }
}
```

## 自测体系

```bash
go test -count=1 ./...          # 全量
go test -race ./...             # 含竞态检测
go test -v ./internal/decode/   # 查看逐条用例
```

关键验收项与对应测试：

| 验收要求 | 测试 |
| --- | --- |
| 大束宽 + 全扩展时与 DFS 穷举的完整结果集合逐一一致（序列/得分/原因/逐步概率） | `TestExhaustiveEquivalenceLargeBeam` |
| 各 α 下第一名与穷举排名第一名一致、修正分一致 | `TestExhaustiveOptimalTop1` |
| 停止词跨 3 个 token 边界识别，且与穷举命中集合一致 | `TestStopPhraseCrossBoundary`、`TestStopPhraseWithScriptedModel` |
| EOS > 停止词 > 最大长度的优先级 | `TestFinishPriorityEOSOverStopPhrase`、`TestMaxLengthFinish` |
| 同请求串行/16 路并发完全一致，与其他请求无关 | `TestDeterminismSameRequest` |
| 400 个随机请求全不变量（概率对账、束宽/E 约束、完成合法性、排名公式） | `TestRandomizedSweep` |
| 强多样性扣分下各组结果确实不同、零扣分退化为独立搜索 | `TestGroupDiversity`、`TestGroupNoPenaltyEqualsIndependentRuns` |
| 等概率桩模型制造同分，平局严格按字典序 | `TestTieBreakDeterministic` |
| 长度修正强度变化时长度偏好可见、公式可复算 | `TestLengthAlphaBias` |
| 模型概率归一、非负、同上下文逐位一致、低温更尖锐 | `model` 包测试 |
| 参照实现自身的逐步对账、计数交叉验证、排名顺序 | `reference` 包测试 |
| HTTP 层确定性、400 错误、静态网页 | `server` 包测试 |

## 设计说明

- **模拟模型**：`splitmix64` 把（种子、完整上文、位置、token id）混合成确定随机值，
  softmax 前 EOS 带一个随已生成长度线性增强的偏置（开局少结束、越后越倾向结束），
  让停止词与分组分化有足够展开空间；所有计算 float64、无全局状态，并发安全。
- **内存安全**：候选扩展时永远复制切片、构造新对象，多个组共享根候选也不会互相污染。
- **可观测性**：每一步展开全部 V 个后继并记录去向（保留/三种剪枝/完成），
  网页表格与 JSON 字段一一对应，任何数字都可以拿模型接口逐步复算。
