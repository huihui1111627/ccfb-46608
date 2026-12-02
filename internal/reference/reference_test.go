package reference

import (
	"math"
	"testing"

	"decoding-demo/internal/model"
)

// TestExhaustiveBasicProperties：穷举结果必须
//  1. 每条序列的逐步对数概率与模型逐次查询一致、之和等于总分；
//  2. 按总分降序排列；
//  3. 每条序列都满足其标注的完成条件。
func TestExhaustiveBasicProperties(t *testing.T) {
	m, _ := model.New(123, 5, 0.9)
	maxLength := 5
	phrases := [][]int{{0, 2}, {3}}
	seqs := Exhaustive(m, nil, maxLength, phrases)
	if len(seqs) == 0 {
		t.Fatal("穷举结果为空")
	}
	for _, s := range seqs {
		var sum float64
		ctx := []int{}
		for i, id := range s.Tokens {
			lp := m.LogProbs(ctx)[id]
			if lp != s.StepLogProbs[i] {
				t.Fatalf("序列 %v 第 %d 步对数概率与模型不一致", s.Tokens, i)
			}
			if math.Abs(math.Exp(lp)-s.StepProbs[i]) > 1e-12 {
				t.Fatalf("序列 %v 概率与对数概率不自洽", s.Tokens)
			}
			sum += lp
			ctx = append(ctx, id)
		}
		if sum != s.Score {
			t.Fatalf("序列 %v 总分 %v 与逐步之和 %v 不一致", s.Tokens, s.Score, sum)
		}
		switch s.FinishReason {
		case "eos":
			if s.Tokens[len(s.Tokens)-1] != m.EOS() {
				t.Fatalf("eos 序列末 token 异常: %v", s.Tokens)
			}
		case "stop_phrase":
			matched := false
			for _, p := range phrases {
				if suffixMatches(s.Tokens, p) {
					matched = true
				}
			}
			if !matched {
				t.Fatalf("stop_phrase 序列不匹配任何词组: %v", s.Tokens)
			}
		case "max_length":
			if len(s.Tokens) != maxLength {
				t.Fatalf("max_length 序列长度异常: %v", s.Tokens)
			}
		default:
			t.Fatalf("未知完成原因: %s", s.FinishReason)
		}
	}
	for i := 1; i < len(seqs); i++ {
		if seqs[i].Score > seqs[i-1].Score {
			t.Fatal("穷举结果未按总分降序")
		}
	}
}

// TestExhaustiveCount：无停止词、V 个 token、长度上限 L 时，
// 穷举序列数有确定的递推上界，这里校验小规模下的精确计数。
func TestExhaustiveCount(t *testing.T) {
	m, _ := model.New(7, 4, 1.0)
	seqs := Exhaustive(m, nil, 3, nil)
	// 计数 = 第1步结束数 + 第2步结束数 + 第3步全部末端，
	// 用另一种独立的 DFS 计数交叉验证。
	want := independentCount(m, nil, 3)
	if len(seqs) != want {
		t.Fatalf("穷举计数 %d 与独立 DFS 计数 %d 不一致", len(seqs), want)
	}
}

// independentCount 用与 Exhaustive 不同的写法（显式层叠递归）统计完整序列数。
func independentCount(m *model.Model, prefix []int, budget int) int {
	if budget == 0 {
		return 1 // 长度耗尽 -> max_length 完成
	}
	lp := m.LogProbs(prefix)
	count := 0
	for id := range lp {
		next := append(append([]int{}, prefix...), id)
		if id == m.EOS() {
			count++
			continue
		}
		count += independentCount(m, next, budget-1)
	}
	return count
}

// TestTopByAlphaOrdering：长度修正排名必须按公式排序且遵守 topK 截断。
func TestTopByAlphaOrdering(t *testing.T) {
	m, _ := model.New(9, 5, 0.8)
	seqs := Exhaustive(m, nil, 5, nil)
	top := TopByAlpha(seqs, 1.1, 3)
	if len(top) != 3 {
		t.Fatalf("topK 截断异常: %d", len(top))
	}
	for i := 1; i < len(top); i++ {
		s0 := top[i-1].Score / LengthPenalty(len(top[i-1].StepLogProbs), 1.1)
		s1 := top[i].Score / LengthPenalty(len(top[i].StepLogProbs), 1.1)
		if s1 > s0 {
			t.Fatal("长度修正排名未降序")
		}
	}
}
