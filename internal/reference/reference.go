// Package reference 是解码器的独立参照实现：
// 用 DFS 在整个可达序列空间里暴力穷举每一条合法完整序列，
// 直接向模拟模型逐个查询概率并累加，不引用 decode 包的任何代码。
// 用途：在小词表、短长度上限下，作为束搜索结果的正确性基准。
package reference

import (
	"math"
	"sort"
)

// SeqModel 是参照实现需要的模型能力（与 decode.SequenceModel 结构同形，
// 但故意独立声明，保证两边没有共享代码、不会共享同一份错误）。
type SeqModel interface {
	LogProbs(context []int) []float64
	EOS() int
}

// Seq 是一条穷举出来的完整序列。
type Seq struct {
	Tokens        []int
	Score         float64 // 逐步对数概率之和
	StepLogProbs  []float64
	StepProbs     []float64
	FinishReason  string
	MatchedPhrase []int
}

func suffixMatches(tokens, phrase []int) bool {
	if len(tokens) < len(phrase) {
		return false
	}
	off := len(tokens) - len(phrase)
	for i, p := range phrase {
		if tokens[off+i] != p {
			return false
		}
	}
	return true
}

func lexLess(a, b []int) bool {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	for i := 0; i < n; i++ {
		if a[i] != b[i] {
			return a[i] < b[i]
		}
	}
	return len(a) < len(b)
}

// Exhaustive 穷举从 prompt 出发、长度不超过 maxLength 的所有完整序列。
// 完成规则（与解码器逐一对应，优先级相同）：
//  1. 新 token 是 EOS；
//  2. 序列以某个停止词组结尾（停止词可以跨多个 token 边界）；
//  3. 长度达到 maxLength。
//
// 每条序列只在它"第一次完成"的位置收录一次；未完成的分支继续扩展。
func Exhaustive(model SeqModel, prompt []int, maxLength int, stopPhrases [][]int) []Seq {
	eos := model.EOS()
	var out []Seq

	var dfs func(prefix []int, stepLogProbs, stepProbs []float64, score float64)
	dfs = func(prefix []int, lps, probs []float64, score float64) {
		step := len(lps)
		if step >= maxLength {
			out = append(out, Seq{
				Tokens:       append([]int{}, prefix...),
				Score:        score,
				StepLogProbs: append([]float64{}, lps...),
				StepProbs:    append([]float64{}, probs...),
				FinishReason: "max_length",
			})
			return
		}
		lp := model.LogProbs(prefix)
		for id, v := range lp {
			newPrefix := append(append([]int{}, prefix...), id)
			newLPS := append(append([]float64{}, lps...), v)
			newProbs := append(append([]float64{}, probs...), math.Exp(v))
			newScore := score + v

			switch {
			case id == eos:
				out = append(out, Seq{
					Tokens:       append([]int{}, newPrefix...),
					Score:        newScore,
					StepLogProbs: append([]float64{}, newLPS...),
					StepProbs:    append([]float64{}, newProbs...),
					FinishReason: "eos",
				})
			case matchPhrase(newPrefix, stopPhrases) != nil:
				out = append(out, Seq{
					Tokens:        append([]int{}, newPrefix...),
					Score:         newScore,
					StepLogProbs:  append([]float64{}, newLPS...),
					StepProbs:     append([]float64{}, newProbs...),
					FinishReason:  "stop_phrase",
					MatchedPhrase: append([]int{}, matchPhrase(newPrefix, stopPhrases)...),
				})
			default:
				dfs(newPrefix, newLPS, newProbs, newScore)
			}
		}
	}

	dfs(append([]int{}, prompt...), nil, nil, 0)
	sort.SliceStable(out, func(i, j int) bool {
		if out[i].Score != out[j].Score {
			return out[i].Score > out[j].Score
		}
		return lexLess(out[i].Tokens, out[j].Tokens)
	})
	return out
}

func matchPhrase(tokens []int, phrases [][]int) []int {
	for _, p := range phrases {
		if suffixMatches(tokens, p) {
			return p
		}
	}
	return nil
}

// LengthPenalty 与 decode.LengthPenalty 同公式，独立实现一份用于参照排名。
func LengthPenalty(length int, alpha float64) float64 {
	if alpha == 0 {
		return 1
	}
	return math.Pow((5.0+float64(length))/6.0, alpha)
}

// TopByAlpha 按长度修正分数返回前 topK 条序列（同分按字典序）。
func TopByAlpha(seqs []Seq, alpha float64, topK int) []Seq {
	rs := append([]Seq{}, seqs...)
	sort.SliceStable(rs, func(i, j int) bool {
		si := rs[i].Score / LengthPenalty(len(rs[i].StepLogProbs), alpha)
		sj := rs[j].Score / LengthPenalty(len(rs[j].StepLogProbs), alpha)
		if si != sj {
			return si > sj
		}
		return lexLess(rs[i].Tokens, rs[j].Tokens)
	})
	if topK > 0 && len(rs) > topK {
		rs = rs[:topK]
	}
	return rs
}
