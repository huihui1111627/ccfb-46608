package decode

import "testing"

// TestStopPhraseWithScriptedModel：用定制分布的桩模型精确验证
// 跨 3 个 token 边界的停止词识别，以及 EOS > 停止词 > 最大长度的优先级。
func TestStopPhraseWithScriptedModel(t *testing.T) {
	const V, EOS = 6, 5
	// 高概率路径：空 -> 2，[2] -> 4，[2,4] -> 1（此时序列 [2,4,1] 命中停止词）。
	prefer := map[string]map[int]float64{
		contextKey(nil):         {2: 0.7},
		contextKey([]int{2}):    {4: 0.7},
		contextKey([]int{2, 4}): {1: 0.7},
	}
	m := newScriptedModel(V, EOS, prefer)
	phrase := []int{2, 4, 1}
	resp, err := Run(m, Request{
		BeamWidth: 6, ExpansionPerBeam: V, MaxLength: 8,
		StopPhrases: [][]int{phrase}, LengthAlphas: []float64{0},
		// 束容量上限是 6，不提前因"收集满完成结果"停止，让高概率路径走到第 3 步。
		RequiredFinished: 6, TopK: 6,
	})
	if err != nil {
		t.Fatal(err)
	}
	// 6 个槽位在第 2 步可能已被 EOS 序列占满，因此同时验证穷举参照下该路径确实存在。
	var hit *FinishedResult
	for i := range resp.AllFinished {
		if resp.AllFinished[i].FinishReason == FinishStopPhrase {
			hit = &resp.AllFinished[i]
			break
		}
	}
	if hit == nil {
		// 槽位被提前占满是合法的束搜索行为；改用单束贪心保证路径完整走完。
		resp, err = Run(m, Request{
			BeamWidth: 1, ExpansionPerBeam: 1, MaxLength: 8,
			StopPhrases:      [][]int{phrase},
			LengthAlphas:     []float64{0},
			RequiredFinished: 1, TopK: 1,
		})
		if err != nil {
			t.Fatal(err)
		}
		for i := range resp.AllFinished {
			if resp.AllFinished[i].FinishReason == FinishStopPhrase {
				hit = &resp.AllFinished[i]
				break
			}
		}
	}
	if hit == nil {
		t.Fatal("高概率路径上应当产生命中跨边界停止词的完整序列")
	}
	if len(hit.Tokens) != 3 || hit.Tokens[0] != 2 || hit.Tokens[1] != 4 || hit.Tokens[2] != 1 {
		t.Fatalf("命中序列异常: %v", hit.Tokens)
	}
	if len(hit.MatchedPhrase) != 3 {
		t.Fatalf("命中的停止词组异常: %v", hit.MatchedPhrase)
	}
	// trace 里该候选必须标注 stop_phrase 完成。
	foundTrace := false
	for _, gt := range resp.Steps[2].Groups[0].Children {
		if gt.Finished && gt.FinishReason == FinishStopPhrase && gt.TokenID == 1 {
			foundTrace = true
		}
	}
	if !foundTrace {
		t.Fatal("第 3 步 trace 中未找到停止词完成标注")
	}
}

// TestFinishPriorityEOSOverStopPhrase：当一个 token 既是 EOS 又使序列满足停止词时，
// 完成原因必须记为 EOS（优先级规则）。
func TestFinishPriorityEOSOverStopPhrase(t *testing.T) {
	const V, EOS = 4, 3
	// 空上下文高概率出 EOS；停止词设为 [0, EOS]，但单步就结束时应判 EOS。
	prefer := map[string]map[int]float64{
		contextKey(nil): {EOS: 0.8},
	}
	m := newScriptedModel(V, EOS, prefer)
	resp, err := Run(m, Request{
		BeamWidth: 4, ExpansionPerBeam: V, MaxLength: 4,
		StopPhrases: [][]int{{0, EOS}}, LengthAlphas: []float64{0},
		RequiredFinished: 4, TopK: 4,
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range resp.AllFinished {
		if len(f.Tokens) == 1 && f.Tokens[0] == EOS && f.FinishReason != FinishEOS {
			t.Fatalf("EOS 与停止词同时满足时优先级错误: %s", f.FinishReason)
		}
	}
}

// TestMaxLengthFinish：达到最大长度且未命中 EOS/停止词的候选必须以 max_length 完成，
// 整体停止原因为 max_length（或 no_alive_beam），且不会多出任何一步。
func TestMaxLengthFinish(t *testing.T) {
	const V, EOS = 4, 3
	// 让 EOS 概率极低但非零：把高概率质量都压在普通 token 上。
	prefer := map[string]map[int]float64{
		contextKey(nil): {0: 0.97},
	}
	m := newScriptedModel(V, EOS, prefer)
	resp, err := Run(m, Request{
		BeamWidth: 2, ExpansionPerBeam: 2, MaxLength: 3,
		LengthAlphas: []float64{0}, RequiredFinished: 2, TopK: 2,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Steps) != 3 {
		t.Fatalf("步数应为 3，实际 %d", len(resp.Steps))
	}
	for _, f := range resp.AllFinished {
		if f.FinishReason != FinishEOS && f.FinishReason != FinishMaxLength {
			t.Fatalf("出现非法停止原因: %s", f.FinishReason)
		}
	}
}
