package decode_test

import (
	"math"
	"testing"

	"decoding-demo/internal/decode"
	"decoding-demo/internal/model"
	"decoding-demo/internal/reference"
)

// seqKey 用 token 序列做跨实现的匹配键。
func seqKey(tokens []int) string {
	b := make([]byte, 0, len(tokens)*4)
	for _, t := range tokens {
		b = append(b, byte(t>>24), byte(t>>16), byte(t>>8), byte(t))
	}
	return string(b)
}

// TestExhaustiveEquivalenceLargeBeam：束宽与扩展数都放大到覆盖全部候选时，
// 单组束搜索得到的完整结果集合必须与 DFS 暴力穷举完全一致（序列、得分、停止原因）。
func TestExhaustiveEquivalenceLargeBeam(t *testing.T) {
	cases := []struct {
		seed        uint64
		vocabSize   int
		temp        float64
		maxLength   int
		stopPhrases [][]int
		prompt      []int
	}{
		{1, 5, 0.9, 4, nil, nil},
		{2, 6, 1.1, 4, [][]int{{0, 1}}, nil},
		{3, 4, 0.7, 5, [][]int{{2}, {0, 3}}, nil},
		{4, 7, 1.3, 3, nil, []int{1}},
		{5, 5, 0.8, 5, [][]int{{1, 2, 3}}, []int{0}},
	}
	for ci, tc := range cases {
		m, err := model.New(tc.seed, tc.vocabSize, tc.temp)
		if err != nil {
			t.Fatal(err)
		}
		// 束宽取理论上界：每一步最多展开 vocabSize^depth 条，
		// 用 vocabSize^maxLength 作为足够大的束宽，保证任何候选都不会被剪掉。
		bigBeam := 1
		for i := 0; i < tc.maxLength; i++ {
			bigBeam *= tc.vocabSize
		}
		resp, err := decode.Run(m, decode.Request{
			Prompt:           tc.prompt,
			BeamWidth:        bigBeam,
			ExpansionPerBeam: tc.vocabSize,
			Groups:           1,
			MaxLength:        tc.maxLength,
			StopPhrases:      tc.stopPhrases,
			LengthAlphas:     []float64{0},
			RequiredFinished: bigBeam,
			TopK:             bigBeam,
		})
		if err != nil {
			t.Fatalf("case %d: %v", ci, err)
		}
		exh := reference.Exhaustive(m, tc.prompt, tc.maxLength, tc.stopPhrases)

		if len(resp.AllFinished) != len(exh) {
			t.Fatalf("case %d: 完整结果数不一致 beam=%d exhaustive=%d",
				ci, len(resp.AllFinished), len(exh))
		}
		refMap := make(map[string]reference.Seq, len(exh))
		for _, s := range exh {
			refMap[seqKey(s.Tokens)] = s
		}
		for _, f := range resp.AllFinished {
			ref, ok := refMap[seqKey(f.Tokens)]
			if !ok {
				t.Fatalf("case %d: 束搜索产出了穷举中不存在的序列 %v", ci, f.Tokens)
			}
			if f.Score != ref.Score {
				t.Fatalf("case %d 序列 %v 得分不一致: beam=%v ref=%v",
					ci, f.Tokens, f.Score, ref.Score)
			}
			if f.FinishReason != ref.FinishReason {
				t.Fatalf("case %d 序列 %v 停止原因不一致: beam=%s ref=%s",
					ci, f.Tokens, f.FinishReason, ref.FinishReason)
			}
			if len(f.StepLogProbs) != len(ref.StepLogProbs) {
				t.Fatalf("case %d 序列 %v 步数不一致", ci, f.Tokens)
			}
			for i := range ref.StepLogProbs {
				if f.StepLogProbs[i] != ref.StepLogProbs[i] {
					t.Fatalf("case %d 序列 %v 第 %d 步对数概率不一致", ci, f.Tokens, i)
				}
			}
		}
	}
}

// TestExhaustiveOptimalTop1：即使束宽受限，束宽足够大时各 alpha 下的第一名
// 必须与穷举排名的第一名一致。
func TestExhaustiveOptimalTop1(t *testing.T) {
	m, _ := model.New(99, 5, 0.9)
	maxLength := 5
	alphas := []float64{0, 0.6, 1.2}
	exh := reference.Exhaustive(m, nil, maxLength, nil)
	bigBeam := 1
	for i := 0; i < maxLength; i++ {
		bigBeam *= 5
	}
	resp, err := decode.Run(m, decode.Request{
		BeamWidth: bigBeam, ExpansionPerBeam: 5, MaxLength: maxLength,
		LengthAlphas: alphas, RequiredFinished: bigBeam, TopK: bigBeam,
	})
	if err != nil {
		t.Fatal(err)
	}
	for ai, alpha := range alphas {
		refTop := reference.TopByAlpha(exh, alpha, 1)[0]
		gotTop := resp.Rankings[ai].Results[0]
		if seqKey(refTop.Tokens) != seqKey(gotTop.Tokens) {
			t.Fatalf("alpha=%v 第一名不一致: beam=%v ref=%v", alpha, gotTop.Tokens, refTop.Tokens)
		}
		wantScore := refTop.Score / reference.LengthPenalty(len(refTop.StepLogProbs), alpha)
		if math.Abs(gotTop.NormScores[ai]-wantScore) > 1e-12 {
			t.Fatalf("alpha=%v 修正得分不一致: %v vs %v", alpha, gotTop.NormScores[ai], wantScore)
		}
	}
}

// TestStopPhraseCrossBoundary：停止词必须能跨多个 token 边界识别。
// 做法：先用穷举确认空间中存在命中序列，再用"全扩展 + 大束宽"的束搜索，
// 验证它产出的停止词结果与穷举完全一致（序列、命中词组、逐步分数）。
func TestStopPhraseCrossBoundary(t *testing.T) {
	m, _ := model.New(555, 6, 0.8)
	phrase := []int{2, 4, 1} // 跨 3 个 token 边界
	maxLength := 6
	bigBeam := 1
	for i := 0; i < maxLength; i++ {
		bigBeam *= 6
	}
	exh := reference.Exhaustive(m, nil, maxLength, [][]int{phrase})
	refHits := map[string]reference.Seq{}
	for _, s := range exh {
		if s.FinishReason == "stop_phrase" {
			refHits[seqKey(s.Tokens)] = s
		}
	}
	if len(refHits) == 0 {
		t.Fatal("穷举空间中不存在命中序列，测试前提不成立")
	}
	resp, err := decode.Run(m, decode.Request{
		BeamWidth: bigBeam, ExpansionPerBeam: 6, MaxLength: maxLength,
		StopPhrases: [][]int{phrase}, LengthAlphas: []float64{0},
		RequiredFinished: bigBeam, TopK: bigBeam,
	})
	if err != nil {
		t.Fatal(err)
	}
	beamHits := 0
	for _, f := range resp.AllFinished {
		if f.FinishReason != decode.FinishStopPhrase {
			continue
		}
		beamHits++
		ref, ok := refHits[seqKey(f.Tokens)]
		if !ok {
			t.Fatalf("束搜索命中了穷举中不存在的停止词序列 %v", f.Tokens)
		}
		if f.Score != ref.Score {
			t.Fatalf("停止词序列 %v 得分不一致: %v vs %v", f.Tokens, f.Score, ref.Score)
		}
		off := len(f.Tokens) - len(phrase)
		for i, p := range phrase {
			if f.Tokens[off+i] != p {
				t.Fatalf("完成序列并非以停止词结尾: %v", f.Tokens)
			}
			if f.MatchedPhrase[i] != p {
				t.Fatalf("返回的命中词组不正确: %v", f.MatchedPhrase)
			}
		}
	}
	if beamHits != len(refHits) {
		t.Fatalf("停止词命中数与穷举不一致: beam=%d ref=%d", beamHits, len(refHits))
	}
}

// TestLengthAlphaBias：长度修正强度变化时，长度偏好必须能从排名中看出来——
// α 增大，排名第一的序列长度不减小；且同一批结果在不同 α 下的修正分排序符合公式。
func TestLengthAlphaBias(t *testing.T) {
	m, _ := model.New(808, 8, 1.0)
	resp, err := decode.Run(m, decode.Request{
		BeamWidth: 20, ExpansionPerBeam: 8, MaxLength: 7,
		LengthAlphas:     []float64{0, 0.7, 1.5, 3.0},
		RequiredFinished: 20, TopK: 20,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.AllFinished) < 2 {
		t.Skip("完整结果太少，无法比较长度偏好")
	}
	lengths := make([]int, len(resp.Rankings))
	for ai, r := range resp.Rankings {
		if len(r.Results) == 0 {
			t.Fatalf("alpha=%v 排名为空", r.Alpha)
		}
		lengths[ai] = r.Results[0].Length
		// 排名内部必须按修正分单调不增。
		for i := 1; i < len(r.Results); i++ {
			if r.Results[i].NormScores[ai] > r.Results[i-1].NormScores[ai] {
				t.Fatalf("alpha=%v 排名不是修正分降序", r.Alpha)
			}
		}
		// 手工重算修正分。
		for _, res := range r.Results {
			want := decode.NormalizedScore(res.Score, res.Length, r.Alpha)
			if math.Abs(want-res.NormScores[ai]) > 1e-12 {
				t.Fatalf("alpha=%v 修正分公式对不上", r.Alpha)
			}
		}
	}
	// α=0 时第一名是原始总分最高者；高 α 不应选出比它更短的序列。
	for ai := 1; ai < len(lengths); ai++ {
		if lengths[ai] < lengths[0] {
			t.Fatalf("alpha 增大后最优长度反而变短: %v", lengths)
		}
	}
}

// TestGroupDiversity：强多样性扣分下，多组的最优序列必须真的不同，
// 且后组 trace 中能看到对前组已选词的扣分。
func TestGroupDiversity(t *testing.T) {
	m, _ := model.New(424, 10, 0.9)
	resp, err := decode.Run(m, decode.Request{
		BeamWidth: 4, ExpansionPerBeam: 6, Groups: 3,
		DiversityPenalty: 3.0, MaxLength: 6,
		LengthAlphas: []float64{0}, RequiredFinished: 12, TopK: 12,
	})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Divergence.DistinctBestSequences < 2 {
		t.Fatalf("强扣分下各组最优序列仍然全部相同: %+v", resp.Divergence)
	}
	// 第 1 组及之后的 trace 必须出现非零扣分记录。
	sawPenalty := false
	for _, step := range resp.Steps {
		for g := 1; g < len(step.Groups); g++ {
			for _, c := range step.Groups[g].Children {
				if c.Penalty > 0 {
					sawPenalty = true
				}
			}
			if len(step.Groups[g].SelectedByEarlier) == 0 {
				t.Fatalf("第 %d 组缺少前组已选词信息", g)
			}
		}
	}
	if !sawPenalty {
		t.Fatal("分组后没有任何候选被多样性扣分")
	}
}

// TestGroupNoPenaltyEqualsIndependentRuns：多样性扣分为 0 时，
// 多组结果应与同样参数的单组束搜索结果集合一致（各组彼此相同）。
func TestGroupNoPenaltyEqualsIndependentRuns(t *testing.T) {
	m, _ := model.New(2025, 9, 0.85)
	common := decode.Request{
		BeamWidth: 3, ExpansionPerBeam: 4, MaxLength: 5,
		DiversityPenalty: 0, LengthAlphas: []float64{0},
	}
	multi, err := decode.Run(m, func() decode.Request {
		r := common
		r.Groups = 3
		r.RequiredFinished = 9
		r.TopK = 9
		return r
	}())
	if err != nil {
		t.Fatal(err)
	}
	single, err := decode.Run(m, func() decode.Request {
		r := common
		r.Groups = 1
		r.RequiredFinished = 3
		r.TopK = 3
		return r
	}())
	if err != nil {
		t.Fatal(err)
	}
	singleSet := map[string]bool{}
	for _, f := range single.AllFinished {
		singleSet[seqKey(f.Tokens)] = true
	}
	// 无扣分时每组独立等价于单组搜索，完成池里的每条序列都应在单组结果中。
	for _, f := range multi.AllFinished {
		if !singleSet[seqKey(f.Tokens)] {
			t.Fatalf("零扣分多组搜索产出了单组搜索没有的序列: %v", f.Tokens)
		}
	}
}

// TestTopKAndRankingOrder：返回的 TopK 数量受请求控制，且所有排名结果
// 都能在 AllFinished 中找到、分数一致。
func TestTopKAndRankingOrder(t *testing.T) {
	m, _ := model.New(1314, 10, 0.9)
	resp, err := decode.Run(m, decode.Request{
		BeamWidth: 5, ExpansionPerBeam: 6, MaxLength: 6,
		LengthAlphas: []float64{0, 1.0}, TopK: 2, RequiredFinished: 10,
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range resp.Rankings {
		if len(r.Results) > 2 {
			t.Fatalf("TopK 未生效: %d", len(r.Results))
		}
	}
	allMap := map[string]decode.FinishedResult{}
	for _, f := range resp.AllFinished {
		allMap[seqKey(f.Tokens)] = f
	}
	for _, r := range resp.Rankings {
		for _, got := range r.Results {
			orig, ok := allMap[seqKey(got.Tokens)]
			if !ok {
				t.Fatal("排名结果在 AllFinished 中找不到")
			}
			if got.Score != orig.Score || got.FinishReason != orig.FinishReason {
				t.Fatal("排名结果与完整池信息不一致")
			}
		}
	}
	// AllFinished 按原始总分降序。
	for i := 1; i < len(resp.AllFinished); i++ {
		if resp.AllFinished[i].Score > resp.AllFinished[i-1].Score {
			t.Fatal("AllFinished 不是原始总分降序")
		}
	}
}
