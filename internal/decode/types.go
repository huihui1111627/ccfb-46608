// Package decode 实现可配置的束搜索解码，支持：
//   - 每步每候选扩展数 (expansionPerBeam) 与束宽 (beamWidth) 按请求配置；
//   - 完全确定的平局规则（同分时按 token id 序列字典序）；
//   - 分组多样性束搜索（后组对前组同一步已选词施加多样性扣分）；
//   - 多候选并行生成、长度修正得分、多强度并排对比；
//   - 最大长度与跨词边界停止词；
//   - 每一步每个候选的概率、剪枝原因、束内保留情况的完整追踪。
package decode

import "math"

// Request 是一次解码请求的全部可调参数。
type Request struct {
	// 提示词的 token id 序列（不含 BOS）；为空则从句首开始。
	Prompt []int `json:"prompt"`
	// 束宽：每组保留的存活候选数。
	BeamWidth int `json:"beamWidth"`
	// 每个候选每步最多扩展出的后继数量（取调整后分数最高的若干个）。
	ExpansionPerBeam int `json:"expansionPerBeam"`
	// 分组数（1 表示普通束搜索）。
	Groups int `json:"groups"`
	// 多样性扣分强度 lambda：后组每命中一个前组已选词，总分减去 lambda。
	DiversityPenalty float64 `json:"diversityPenalty"`
	// 最大生成长度（步数），必为正数。
	MaxLength int `json:"maxLength"`
	// 停止词组，每组是一串 token id；生成序列以该串结尾即触发停止。
	StopPhrases [][]int `json:"stopPhrases"`
	// 长度修正强度 alpha 列表；每个 alpha 独立给出一份最终排名，便于并排对比。
	LengthAlphas []float64 `json:"lengthAlphas"`
	// 要求收集到多少个完整结果后整体停止；0 表示 beamWidth*groups。
	RequiredFinished int `json:"requiredFinished"`
	// 最终返回前若干个完整结果；0 表示 beamWidth*groups。
	TopK int `json:"topK"`
}

// TokenView 是对外展示用的单步 token 信息。
type TokenView struct {
	TokenID int     `json:"tokenId"`
	Token   string  `json:"token"`
	Prob    float64 `json:"prob"`
	LogProb float64 `json:"logProb"`
}

// ChildTrace 记录一次候选扩展产生的一个后继的去向。
type ChildTrace struct {
	ParentBeam   int     `json:"parentBeam"` // 父候选在该组上一步束中的下标（-1 表示根）
	TokenID      int     `json:"tokenId"`    // 本步新增 token
	Token        string  `json:"token"`
	Prob         float64 `json:"prob"`         // 模拟模型给的条件概率
	LogProb      float64 `json:"logProb"`      // 对应的对数概率
	BaseScore    float64 `json:"baseScore"`    // 扣分前累计对数概率
	Penalty      float64 `json:"penalty"`      // 多样性扣分（被几个前组选中 * lambda）
	Adjusted     float64 `json:"adjusted"`     // 用于本步排序的调整后分数
	Kept         bool    `json:"kept"`         // 是否进入该组新束/完成池
	PrunedBy     string  `json:"prunedBy"`     // 剪枝规则（见下方常量），保留时为 ""
	Finished     bool    `json:"finished"`     // 是否在本步成为完整结果
	FinishReason string  `json:"finishReason"` // 完整时的停止原因
}

// BeamSlot 展示某一步束中保留下来的一个候选。
type BeamSlot struct {
	Rank       int      `json:"rank"`   // 在束中的名次（0 起）
	Tokens     []int    `json:"tokens"` // 完整 token 序列
	TokenTexts []string `json:"tokenTexts"`
	Score      float64  `json:"score"` // 累计对数概率（不含多样性扣分）
	// 仅在 FinishedAdded 中使用：完成原因与命中的停止词。
	Reason        string `json:"reason,omitempty"`
	MatchedPhrase []int  `json:"matchedPhrase,omitempty"`
}

// GroupStepTrace 是某一组在某一步的完整快照。
type GroupStepTrace struct {
	Step              int          `json:"step"`
	SelectedByEarlier [][]int      `json:"selectedByEarlier"` // 各组（含本组之前的组）在本步选中的 token
	Children          []ChildTrace `json:"children"`          // 本步全部扩展后继及其去向
	Beam              []BeamSlot   `json:"beam"`              // 剪枝后束中保留的候选
	FinishedAdded     []BeamSlot   `json:"finishedAdded"`     // 本步进入完成池的候选
}

// StepTrace 汇总同一步所有组的情况。
type StepTrace struct {
	Step   int              `json:"step"`
	Groups []GroupStepTrace `json:"groups"`
}

// FinishedResult 是一个完整候选序列及其多强度长度修正排名信息。
type FinishedResult struct {
	Tokens        []int    `json:"tokens"`
	TokenTexts    []string `json:"tokenTexts"`
	Score         float64  `json:"score"`        // 逐步对数概率之和
	Length        int      `json:"length"`       // 生成 token 数
	FinishReason  string   `json:"finishReason"` // eos / stop_phrase / max_length
	MatchedPhrase []int    `json:"matchedPhrase,omitempty"`
	Group         int      `json:"group"`
	// 各 alpha 下的长度修正得分，与请求中的 LengthAlphas 一一对应。
	NormScores []float64 `json:"normScores"`
	// 逐步对账：第 i 项是第 i 个生成 token 在当时上下文下的模型对数概率，
	// 它们之和必须等于 Score。
	StepLogProbs []float64 `json:"stepLogProbs"`
	StepProbs    []float64 `json:"stepProbs"`
}

// AlphaRanking 是某一个长度修正强度下的最终排名。
type AlphaRanking struct {
	Alpha   float64          `json:"alpha"`
	Results []FinishedResult `json:"results"`
}

// Divergence 描述各组最优结果之间差多远。
type Divergence struct {
	PairwiseTokenDistance []PairDistance `json:"pairwiseTokenDistance"` // 每两组最优序列的逐位差异
	MeanTokenDistance     float64        `json:"meanTokenDistance"`     // 上述距离的平均值
	DistinctBestSequences int            `json:"distinctBestSequences"` // 各组最优序列去重后的数量
}

// PairDistance 是两组之间的距离。
type PairDistance struct {
	GroupA   int     `json:"groupA"`
	GroupB   int     `json:"groupB"`
	Distance float64 `json:"distance"` // 对称差 / 较长序列长度，范围 [0,1]
}

// Response 是一次解码的完整输出。
type Response struct {
	Effective Request     `json:"effective"` // 填充默认值并校验后的实际生效参数
	Vocab     []string    `json:"vocab"`
	EOS       int         `json:"eos"`
	Steps     []StepTrace `json:"steps"`
	// 按 alpha 分别给出的最终排名（每个 alpha 独立排序，含 TopK 截断）。
	Rankings []AlphaRanking `json:"rankings"`
	// 全部完整候选（未做 TopK 截断），按原始累计对数概率排序，便于对账。
	AllFinished []FinishedResult `json:"allFinished"`
	Divergence  Divergence       `json:"divergence"`
	StopReason  string           `json:"stopReason"` // 整体停止原因
}

// 剪枝规则标识。
const (
	PruneExpansionLimit = "expansion_limit" // 扩展阶段：不在每候选 top-E 内
	PruneBeamWidth      = "beam_width"      // 束宽阶段：调整后总分未进每组前 W
	PruneTieBreak       = "tie_break"       // 同分但字典序更大（确定性平局规则淘汰）
)

// 停止原因标识。
const (
	FinishEOS        = "eos"
	FinishStopPhrase = "stop_phrase"
	FinishMaxLength  = "max_length"

	StopMaxLength        = "max_length"
	StopNoAliveBeam      = "no_alive_beam"
	StopRequiredFinished = "required_finished"
)

// LengthPenalty 是 Google NMT 风格的长度修正：
//
//	lp = ((5 + len) / 6) ^ alpha
//	normalized = score / lp
//
// alpha=0 时不修正；alpha 越大越偏向长序列。
func LengthPenalty(length int, alpha float64) float64 {
	if alpha == 0 {
		return 1
	}
	return math.Pow((5.0+float64(length))/6.0, alpha)
}

// NormalizedScore 返回长度修正后的得分。
func NormalizedScore(score float64, length int, alpha float64) float64 {
	return score / LengthPenalty(length, alpha)
}
