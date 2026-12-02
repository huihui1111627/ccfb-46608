package decode

import (
	"math"
	"sync"
	"testing"

	"decoding-demo/internal/model"
)

// 构造一组测试用配置，覆盖各种参数组合。
func testRequests(vocabSize int) []Request {
	return []Request{
		{BeamWidth: 1, ExpansionPerBeam: 1, MaxLength: 4},                                    // 贪心
		{BeamWidth: 3, ExpansionPerBeam: 2, MaxLength: 5},                                    // 窄束
		{BeamWidth: 5, ExpansionPerBeam: vocabSize, MaxLength: 6},                            // 全扩展
		{BeamWidth: 4, ExpansionPerBeam: 3, Groups: 3, DiversityPenalty: 0.3, MaxLength: 6},  // 分组
		{BeamWidth: 4, ExpansionPerBeam: 3, Groups: 3, DiversityPenalty: 2.0, MaxLength: 6},  // 强多样性
		{BeamWidth: 2, ExpansionPerBeam: 4, MaxLength: 6, StopPhrases: [][]int{{0, 1}, {2}}}, // 停止词
		{BeamWidth: 3, ExpansionPerBeam: 3, MaxLength: 4, Prompt: []int{0, 2}},               // 带提示词
		{BeamWidth: 2, ExpansionPerBeam: 2, Groups: 2, DiversityPenalty: 0.8, MaxLength: 5,
			LengthAlphas: []float64{0, 0.5, 1.0, 2.0}, TopK: 3}, // 多 alpha
	}
}

// TestDeterminismSameRequest：同一请求串行多次 + 高并发，结果必须逐字节一致，
// 且与同时处理的其他请求无关。
func TestDeterminismSameRequest(t *testing.T) {
	m, err := model.New(20240101, 12, 0.8)
	if err != nil {
		t.Fatal(err)
	}
	reqs := testRequests(12)
	baseline := make([]string, len(reqs))
	for i, req := range reqs {
		resp, err := Run(m, req)
		if err != nil {
			t.Fatalf("req %d: %v", i, err)
		}
		baseline[i] = stableDigest(resp)
	}

	// 串行重复 5 次。
	for round := 0; round < 5; round++ {
		for i, req := range reqs {
			resp, err := Run(m, req)
			if err != nil {
				t.Fatalf("round %d req %d: %v", round, i, err)
			}
			if d := stableDigest(resp); d != baseline[i] {
				t.Fatalf("串行第 %d 轮请求 %d 结果不一致", round, i)
			}
		}
	}

	// 并发：所有请求混在一起，每个请求在多个 goroutine 里同时跑。
	const workers = 16
	var wg sync.WaitGroup
	var once sync.Once
	var firstFailure string
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i, req := range reqs {
				resp, err := Run(m, req)
				if err != nil {
					once.Do(func() { firstFailure = err.Error() })
					return
				}
				if d := stableDigest(resp); d != baseline[i] {
					once.Do(func() { firstFailure = "并发结果与基线不一致: req " + itoaLocal(i) })
				}
			}
		}()
	}
	wg.Wait()
	if firstFailure != "" {
		t.Fatal(firstFailure)
	}
}

// TestStepProbabilityReconciliation：每个完成序列逐步对数概率之和必须等于总分，
// 且每一步的概率必须与模拟模型在当时上下文下重新计算的结果完全一致。
func TestStepProbabilityReconciliation(t *testing.T) {
	m, _ := model.New(777, 14, 1.0)
	for i, req := range testRequests(14) {
		resp, err := Run(m, req)
		if err != nil {
			t.Fatalf("req %d: %v", i, err)
		}
		if len(resp.AllFinished) == 0 {
			t.Fatalf("req %d 没有任何完整结果", i)
		}
		for _, f := range resp.AllFinished {
			var sum float64
			promptLen := len(req.Prompt)
			for step, lp := range f.StepLogProbs {
				context := append(append([]int{}, req.Prompt...), f.Tokens[promptLen:promptLen+step]...)
				modelLP := m.LogProbs(context)[f.Tokens[promptLen+step]]
				if lp != modelLP {
					t.Fatalf("req %d 序列 %v 第 %d 步对数概率对不上: trace=%v model=%v",
						i, f.Tokens, step, lp, modelLP)
				}
				if f.StepProbs[step] != math.Exp(lp) {
					t.Fatalf("req %d 序列 %v 第 %d 步概率与对数概率不自洽", i, f.Tokens, step)
				}
				sum += lp
			}
			if sum != f.Score {
				t.Fatalf("req %d 序列 %v 逐步对数概率之和 %v != 总分 %v", i, f.Tokens, sum, f.Score)
			}
		}
	}
}

// TestTraceProbabilitiesMatchModel：逐步追踪里每个扩展候选的概率，
// 都要能与模型在该父候选上下文下给出的概率逐一对上。
func TestTraceProbabilitiesMatchModel(t *testing.T) {
	m, _ := model.New(31337, 10, 0.7)
	req := Request{BeamWidth: 3, ExpansionPerBeam: 4, Groups: 2, DiversityPenalty: 0.6, MaxLength: 5}
	resp, err := Run(m, req)
	if err != nil {
		t.Fatal(err)
	}
	promptLen := len(req.Prompt)
	for _, step := range resp.Steps {
		for g, gt := range step.Groups {
			kept := 0
			// 上一步该组的束（按名次），第 1 步只有根（prompt）。
			var prevBeam [][]int
			if step.Step == 1 {
				prevBeam = [][]int{resp.Effective.Prompt}
			} else {
				for _, b := range resp.Steps[step.Step-2].Groups[g].Beam {
					prevBeam = append(prevBeam, b.Tokens)
				}
			}
			for _, c := range gt.Children {
				if c.ParentBeam >= len(prevBeam) {
					t.Fatalf("第 %d 步组 %d 父束下标越界", step.Step, g)
				}
				parentTokens := prevBeam[c.ParentBeam]
				modelLP := m.LogProbs(parentTokens)[c.TokenID]
				if c.LogProb != modelLP {
					t.Fatalf("第 %d 步组 %d token %d 概率对不上: trace=%v model=%v",
						step.Step, g, c.TokenID, c.LogProb, modelLP)
				}
				// 调整后分数 = 父累计分 + 本步对数概率 - 多样性扣分。
				var parentScore float64
				if step.Step > 1 {
					parentScore = resp.Steps[step.Step-2].Groups[g].Beam[c.ParentBeam].Score
				}
				if c.Adjusted != parentScore+c.LogProb-c.Penalty {
					t.Fatalf("第 %d 步组 %d token %d 调整分计算对不上", step.Step, g, c.TokenID)
				}
				if c.Kept {
					kept++
				}
				if c.Kept && c.PrunedBy != "" {
					t.Fatal("标记为保留的候选不应有剪枝原因")
				}
				if !c.Kept && c.PrunedBy == "" {
					t.Fatal("未保留候选必须注明剪枝规则")
				}
				if math.Abs(c.LogProb-math.Log(c.Prob)) > 1e-12 {
					t.Fatalf("trace 概率不自洽: %v vs %v", c.LogProb, math.Log(c.Prob))
				}
			}
			// 保留数 = 新束大小 + 本步完成数。
			if kept != len(gt.Beam)+len(gt.FinishedAdded) {
				t.Fatalf("第 %d 步保留候选数 %d != 束 %d + 完成 %d",
					step.Step, kept, len(gt.Beam), len(gt.FinishedAdded))
			}
		}
	}
	_ = promptLen
}

// TestTieBreakDeterministic：用一个人为构造的桩模型制造完全同分，
// 验证平局时严格按 token id 字典序保留，且多次运行一致。
func TestTieBreakDeterministic(t *testing.T) {
	// 5 个 token（id 0..4），全部概率相等 -> 所有同层候选同分。
	stub := &uniformModel{vocabSize: 5, eos: 4}
	req := Request{BeamWidth: 2, ExpansionPerBeam: 3, MaxLength: 2}
	first, err := Run(stub, req)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 10; i++ {
		resp, err := Run(stub, req)
		if err != nil {
			t.Fatal(err)
		}
		if stableDigest(resp) != stableDigest(first) {
			t.Fatal("同分布桩模型下多次运行结果不一致")
		}
	}
	// 第 1 步：5 个等概率 token，取 E=3 个扩展 -> id 0,1,2；束宽 2 -> 保留 id 0,1。
	step0 := first.Steps[0].Groups[0]
	wantKept := map[int]bool{0: true, 1: true}
	for _, c := range step0.Children {
		if c.Kept != wantKept[c.TokenID] {
			t.Fatalf("token %d 的保留状态不符合字典序平局规则: kept=%v", c.TokenID, c.Kept)
		}
		if !c.Kept && c.PrunedBy != PruneTieBreak && c.PrunedBy != PruneExpansionLimit {
			t.Fatalf("token %d 剪枝原因异常: %s", c.TokenID, c.PrunedBy)
		}
	}
	if len(step0.Beam) != 2 || step0.Beam[0].Tokens[0] != 0 || step0.Beam[1].Tokens[0] != 1 {
		t.Fatalf("平局后束内次序错误: %+v", step0.Beam)
	}
}

// uniformModel 是所有 token 等概率的确定性桩模型。
type uniformModel struct {
	vocabSize int
	eos       int
}

func (u *uniformModel) LogProbs(context []int) []float64 {
	lp := math.Log(1.0 / float64(u.vocabSize))
	out := make([]float64, u.vocabSize)
	for i := range out {
		out[i] = lp
	}
	return out
}

func (u *uniformModel) Vocab() []string {
	out := make([]string, u.vocabSize)
	for i := range out {
		if i == u.eos {
			out[i] = "<EOS>"
		} else {
			out[i] = "t" + itoaLocal(i)
		}
	}
	return out
}

func (u *uniformModel) EOS() int { return u.eos }

func itoaLocal(i int) string {
	if i == 0 {
		return "0"
	}
	var buf [20]byte
	pos := len(buf)
	for i > 0 {
		pos--
		buf[pos] = byte('0' + i%10)
		i /= 10
	}
	return string(buf[pos:])
}
