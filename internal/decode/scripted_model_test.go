package decode

import "math"

// scriptedModel 是按上下文定制分布的确定性桩模型：
// 在指定上下文下让指定 token 拥有高概率，其余概率质量平均分配。
// 用于精确测试停止词跨边界、EOS 优先级等需要特定路径的场景。
type scriptedModel struct {
	vocabSize int
	eos       int
	// contextKey(上下文) -> 偏好 token id -> 偏好概率（其余 token 平分剩余质量）
	prefer map[string]map[int]float64
	vocab  []string
}

func newScriptedModel(vocabSize, eos int, prefer map[string]map[int]float64) *scriptedModel {
	vocab := make([]string, vocabSize)
	for i := range vocab {
		if i == eos {
			vocab[i] = "<EOS>"
		} else {
			vocab[i] = "t" + itoaLocal(i)
		}
	}
	return &scriptedModel{vocabSize: vocabSize, eos: eos, prefer: prefer, vocab: vocab}
}

func contextKey(context []int) string {
	b := make([]byte, 0, len(context)*4+1)
	b = append(b, byte(len(context)))
	for _, t := range context {
		b = append(b, byte(t>>24), byte(t>>16), byte(t>>8), byte(t))
	}
	return string(b)
}

func (s *scriptedModel) LogProbs(context []int) []float64 {
	probs := make([]float64, s.vocabSize)
	rest := 1.0
	if prefs, ok := s.prefer[contextKey(context)]; ok {
		for id, p := range prefs {
			probs[id] = p
			rest -= p
		}
	}
	// 剩余质量平均分给所有未指定的 token（含 EOS，除非被显式指定）。
	freeCount := 0
	for id := range probs {
		if probs[id] == 0 {
			freeCount++
		}
	}
	if freeCount > 0 {
		share := rest / float64(freeCount)
		for id := range probs {
			if probs[id] == 0 {
				probs[id] = share
			}
		}
	}
	out := make([]float64, s.vocabSize)
	for i, p := range probs {
		out[i] = math.Log(p)
	}
	return out
}

func (s *scriptedModel) Vocab() []string { return s.vocab }
func (s *scriptedModel) EOS() int        { return s.eos }
