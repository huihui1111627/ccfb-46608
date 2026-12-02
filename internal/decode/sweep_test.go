package decode

import (
	"testing"

	"decoding-demo/internal/model"
)

// lcg 是测试专用的确定性线性同余发生器，保证每次 go test 的扫描序列完全相同。
type lcg struct{ state uint64 }

func (l *lcg) next() uint64 {
	l.state = l.state*6364136223846793005 + 1442695040888963407
	return l.state
}
func (l *lcg) intn(n int) int { return int(l.next()>>33) % n }

func seqKeyLocal(tokens []int) string {
	b := make([]byte, 0, len(tokens)*4)
	for _, t := range tokens {
		b = append(b, byte(t>>24), byte(t>>16), byte(t>>8), byte(t))
	}
	return string(b)
}

// TestRandomizedSweep：固定种子生成大量随机请求，逐条验证全部核心不变量：
//  1. 每步概率与模拟模型逐步对账；
//  2. 逐步对数概率之和等于完成序列总分；
//  3. 剪枝/保留标记自洽，束宽与扩展数约束被严格遵守；
//  4. 平局规则确定（同序列同分排序稳定）；
//  5. 长度修正排名符合公式；
//  6. 重复运行结果完全一致。
func TestRandomizedSweep(t *testing.T) {
	const N = 400
	rng := &lcg{state: 0xdec0de}
	m, _ := model.New(20261203, 14, 0.9)
	vocabSize := 14
	eos := m.EOS()

	for iter := 0; iter < N; iter++ {
		groups := 1 + rng.intn(3)
		beamW := 1 + rng.intn(5)
		exp := 1 + rng.intn(vocabSize)
		maxLen := 2 + rng.intn(5)
		req := Request{
			BeamWidth:        beamW,
			ExpansionPerBeam: exp,
			Groups:           groups,
			DiversityPenalty: float64(rng.intn(5)) * 0.4,
			MaxLength:        maxLen,
			LengthAlphas:     []float64{0, 0.6, 1.3},
			TopK:             1 + rng.intn(beamW*groups),
		}
		if rng.intn(2) == 0 {
			req.RequiredFinished = 1 + rng.intn(beamW*groups)
		}
		// 随机提示词。
		if rng.intn(2) == 0 {
			pLen := rng.intn(3)
			for i := 0; i < pLen; i++ {
				req.Prompt = append(req.Prompt, rng.intn(vocabSize-1)) // 不含 EOS
			}
		}
		// 随机停止词（普通 token 组合，长度 1~3，可跨边界）。
		if rng.intn(3) == 0 {
			nPhrases := 1 + rng.intn(2)
			for p := 0; p < nPhrases; p++ {
				phraseLen := 1 + rng.intn(3)
				phrase := make([]int, phraseLen)
				for i := range phrase {
					phrase[i] = rng.intn(vocabSize - 1)
				}
				req.StopPhrases = append(req.StopPhrases, phrase)
			}
		}

		resp, err := Run(m, req)
		if err != nil {
			t.Fatalf("iter %d req=%+v: %v", iter, req, err)
		}
		eff := resp.Effective
		assertResponseInvariants(t, m, eos, eff, resp, iter)

		// 同请求再跑一次，结果必须完全一致。
		resp2, err := Run(m, req)
		if err != nil {
			t.Fatalf("iter %d 第二次运行报错: %v", iter, err)
		}
		if stableDigest(resp2) != stableDigest(resp) {
			t.Fatalf("iter %d 同一请求两次运行结果不一致", iter)
		}
	}
}

// assertResponseInvariants 对一次解码响应做完整的结构与对账校验。
func assertResponseInvariants(t *testing.T, m *model.Model, eos int, eff Request, resp *Response, iter int) {
	t.Helper()
	if len(resp.Steps) > eff.MaxLength {
		t.Fatalf("iter %d 步数超过最大长度", iter)
	}
	for si, step := range resp.Steps {
		if step.Step != si+1 {
			t.Fatalf("iter %d 步编号不连续", iter)
		}
		if len(step.Groups) != eff.Groups {
			t.Fatalf("iter %d 组数不对", iter)
		}
		for g, gt := range step.Groups {
			if len(gt.Beam) > eff.BeamWidth {
				t.Fatalf("iter %d 步 %d 组 %d 束宽超限: %d", iter, si, g, len(gt.Beam))
			}
			// 每个父候选最多保留 E 个扩展（完成的不计入束但占用扩展名额）。
			expanded := map[int]int{}
			keptPerParent := map[int]int{}
			for _, c := range gt.Children {
				expanded[c.ParentBeam]++
				// 概率对账。
				var parentTokens []int
				if si == 0 {
					parentTokens = eff.Prompt
				} else {
					parentTokens = resp.Steps[si-1].Groups[g].Beam[c.ParentBeam].Tokens
				}
				modelLP := m.LogProbs(parentTokens)[c.TokenID]
				if c.LogProb != modelLP {
					t.Fatalf("iter %d 步 %d 组 %d token %d 概率对不上", iter, si, g, c.TokenID)
				}
				if c.Kept {
					keptPerParent[c.ParentBeam]++
				}
			}
			parentCount := 1
			if si > 0 {
				parentCount = len(resp.Steps[si-1].Groups[g].Beam)
			}
			if parentCount == 0 && len(gt.Children) != 0 {
				t.Fatalf("iter %d 无父候选却产生了扩展", iter)
			}
			for p, n := range expanded {
				if n != m.VocabSize() {
					t.Fatalf("iter %d 父候选 %d 扩展数 %d != 词表大小", iter, p, n)
				}
			}
			for p, n := range keptPerParent {
				if n > eff.ExpansionPerBeam {
					t.Fatalf("iter %d 父候选 %d 保留扩展 %d 超过 E=%d", iter, p, n, eff.ExpansionPerBeam)
				}
			}
			// 束内候选由"调整后总分降序、同分字典序"选出；
			// 展示的 Score 是扣多样性分之前的原始累计分，多组场景下不保证单调。
			// 这里校验名次连续且束内无重复序列。
			seenSeq := map[string]bool{}
			for k, b := range gt.Beam {
				if b.Rank != k {
					t.Fatalf("iter %d 束内名次不连续", iter)
				}
				key := seqKeyLocal(b.Tokens)
				if seenSeq[key] {
					t.Fatalf("iter %d 束内出现重复序列", iter)
				}
				seenSeq[key] = true
			}
		}
	}

	// 完成序列对账与合法性。
	for _, f := range resp.AllFinished {
		var sum float64
		promptLen := len(eff.Prompt)
		for step, lp := range f.StepLogProbs {
			ctx := append(append([]int{}, eff.Prompt...), f.Tokens[promptLen:promptLen+step]...)
			if m.LogProbs(ctx)[f.Tokens[promptLen+step]] != lp {
				t.Fatalf("iter %d 完成序列逐步概率对不上", iter)
			}
			sum += lp
		}
		if sum != f.Score {
			t.Fatalf("iter %d 完成序列总分对不上: %v vs %v", iter, sum, f.Score)
		}
		if f.Length != len(f.StepLogProbs) || f.Length == 0 {
			t.Fatalf("iter %d 完成序列长度异常", iter)
		}
		switch f.FinishReason {
		case FinishEOS:
			if f.Tokens[len(f.Tokens)-1] != eos {
				t.Fatalf("iter %d EOS 完成但末 token 不是 EOS", iter)
			}
		case FinishStopPhrase:
			ok := false
			for _, phrase := range eff.StopPhrases {
				if suffixMatches(f.Tokens, phrase) {
					ok = true
				}
			}
			if !ok {
				t.Fatalf("iter %d 标注停止词完成但序列不匹配任何停止词: %v", iter, f.Tokens)
			}
		case FinishMaxLength:
			if f.Length != eff.MaxLength {
				t.Fatalf("iter %d max_length 完成但长度=%d 上限=%d", iter, f.Length, eff.MaxLength)
			}
		default:
			t.Fatalf("iter %d 未知完成原因: %s", iter, f.FinishReason)
		}
	}

	// 排名约束：每个 alpha 下按修正分降序、不超过 TopK。
	for ai, r := range resp.Rankings {
		if len(r.Results) > eff.TopK {
			t.Fatalf("iter %d TopK 超限", iter)
		}
		for k := 1; k < len(r.Results); k++ {
			prev := NormalizedScore(r.Results[k-1].Score, r.Results[k-1].Length, r.Alpha)
			cur := NormalizedScore(r.Results[k].Score, r.Results[k].Length, r.Alpha)
			if cur > prev {
				t.Fatalf("iter %d alpha=%v 排名未按修正分降序", iter, r.Alpha)
			}
		}
		if ai >= len(eff.LengthAlphas) || r.Alpha != eff.LengthAlphas[ai] {
			t.Fatalf("iter %d alpha 排名与请求不对应", iter)
		}
	}
}
