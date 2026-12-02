package decode

import (
	"errors"
	"fmt"
	"math"
	"sort"
)

// SequenceModel 是解码器依赖的最小模型接口，模拟模型与测试桩都实现它。
type SequenceModel interface {
	// LogProbs 返回给定上下文下全部 token 的对数概率（按 id 升序）。
	LogProbs(context []int) []float64
	Vocab() []string
	EOS() int
}

// candidate 是束中的一个存活候选（或刚完成的候选）。
// 注意：扩展时永远构造新对象、复制底层切片，根候选被多组共享也不会被原地修改。
type candidate struct {
	tokens       []int
	score        float64   // 逐步对数概率之和（不含多样性扣分）
	stepLogProbs []float64 // 每个生成 token 当时的模型对数概率，用于逐步对账
	stepProbs    []float64
}

// ValidateAndFill 校验请求并填充默认值，返回实际生效的请求副本。
// 它是纯函数：同样的入参永远得到同样的出参。
func ValidateAndFill(req Request, vocabSize int) (Request, error) {
	out := req
	if out.BeamWidth <= 0 {
		out.BeamWidth = 3
	}
	if out.ExpansionPerBeam <= 0 {
		out.ExpansionPerBeam = 3
	}
	if out.ExpansionPerBeam > vocabSize {
		out.ExpansionPerBeam = vocabSize
	}
	if out.Groups <= 0 {
		out.Groups = 1
	}
	if out.MaxLength <= 0 {
		out.MaxLength = 8
	}
	if len(out.LengthAlphas) == 0 {
		out.LengthAlphas = []float64{0, 0.6, 1.2}
	}
	for _, a := range out.LengthAlphas {
		if a < 0 {
			return out, errors.New("长度修正强度 lengthAlphas 不能为负")
		}
	}
	if out.DiversityPenalty < 0 {
		return out, errors.New("多样性扣分 diversityPenalty 不能为负")
	}
	limit := out.BeamWidth * out.Groups
	if out.RequiredFinished <= 0 {
		out.RequiredFinished = limit
	}
	if out.TopK <= 0 {
		out.TopK = limit
	}
	if out.RequiredFinished > limit {
		// 存活候选总数上限就是 W*G，不可能收集到更多完整结果。
		out.RequiredFinished = limit
	}
	for _, id := range out.Prompt {
		if id < 0 || id >= vocabSize {
			return out, fmt.Errorf("prompt 中存在越界 token id: %d", id)
		}
	}
	for gi, phrase := range out.StopPhrases {
		if len(phrase) == 0 {
			return out, fmt.Errorf("第 %d 组停止词为空", gi)
		}
		for _, id := range phrase {
			if id < 0 || id >= vocabSize {
				return out, fmt.Errorf("停止词中存在越界 token id: %d", id)
			}
		}
	}
	return out, nil
}

// lexLess 按 token id 序列做字典序比较，是所有同分场景的唯一平局规则。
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

// suffixMatches 判断 tokens 是否以 phrase 结尾（跨词边界的停止词识别）。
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

type expandedChild struct {
	parentRank int
	tokenID    int
	logProb    float64
	prob       float64
	baseScore  float64 // 父累计分 + 本步对数概率（扣分前）
	penalty    float64 // 多样性扣分（被前几组选中的次数 * lambda）
	adjusted   float64 // 参与本步排序的调整后分数
	cand       *candidate
}

// Run 执行一次完整解码。整个过程不依赖任何可变全局状态，
// 所有随机来源只有模型本身（固定种子的纯函数），因此：
//  1. 同一请求无论调用多少次、与多少其他请求并发，结果逐位一致；
//  2. 所有排序都有确定的平局规则。
func Run(model SequenceModel, req Request) (*Response, error) {
	vocab := model.Vocab()
	eff, err := ValidateAndFill(req, len(vocab))
	if err != nil {
		return nil, err
	}
	eos := model.EOS()

	root := &candidate{tokens: append([]int{}, eff.Prompt...)}
	alive := make([][]*candidate, eff.Groups)
	finished := make([][]*candidate, eff.Groups)
	for g := 0; g < eff.Groups; g++ {
		alive[g] = []*candidate{root}
	}

	resp := &Response{
		Effective: eff,
		Vocab:     append([]string{}, vocab...),
		EOS:       eos,
	}

	stopReason := StopMaxLength
	for step := 1; step <= eff.MaxLength; step++ {
		stepTrace := StepTrace{Step: step, Groups: make([]GroupStepTrace, eff.Groups)}
		// selected[g] 是第 g 组本步进入新束的 token（去重升序），供更靠后的组扣分。
		selected := make([][]int, eff.Groups)
		totalFinished := 0

		for g := 0; g < eff.Groups; g++ {
			gtrace := GroupStepTrace{Step: step}
			earlierSelected := map[int]int{} // token -> 被前面各组选中的次数
			for h := 0; h < g; h++ {
				gtrace.SelectedByEarlier = append(gtrace.SelectedByEarlier, append([]int{}, selected[h]...))
				for _, t := range selected[h] {
					earlierSelected[t]++
				}
			}

			var allChildren []expandedChild
			// pruneMark 记录扩展阶段被剪掉的 (父束下标, tokenID)。
			pruneMark := map[[2]int]bool{}

			for parentRank, parent := range alive[g] {
				lp := model.LogProbs(parent.tokens)
				penaltyOf := func(id int) float64 {
					return float64(earlierSelected[id]) * eff.DiversityPenalty
				}
				// 1) 确定该父候选的 top-E 扩展集合：
				//    调整后单步分数降序，同分按 token id 升序（确定性）。
				ranked := make([]int, len(lp))
				for id := range ranked {
					ranked[id] = id
				}
				sort.Slice(ranked, func(i, j int) bool {
					ai := lp[ranked[i]] - penaltyOf(ranked[i])
					aj := lp[ranked[j]] - penaltyOf(ranked[j])
					if ai != aj {
						return ai > aj
					}
					return ranked[i] < ranked[j]
				})
				topE := map[int]bool{}
				for k := 0; k < eff.ExpansionPerBeam && k < len(ranked); k++ {
					topE[ranked[k]] = true
				}

				// 2) 展开全部 V 个后继（完整概率都要在网页上可对账），记录剪枝标记。
				for id, v := range lp {
					penalty := penaltyOf(id)
					childTokens := append(append([]int{}, parent.tokens...), id)
					child := &candidate{
						tokens:       childTokens,
						score:        parent.score + v,
						stepLogProbs: append(append([]float64{}, parent.stepLogProbs...), v),
						stepProbs:    append(append([]float64{}, parent.stepProbs...), math.Exp(v)),
					}
					allChildren = append(allChildren, expandedChild{
						parentRank: parentRank,
						tokenID:    id,
						logProb:    v,
						prob:       math.Exp(v),
						baseScore:  child.score,
						penalty:    penalty,
						adjusted:   parent.score + v - penalty,
						cand:       child,
					})
					if !topE[id] {
						pruneMark[[2]int{parentRank, id}] = true
					}
				}
			}

			// 3) 分流：扩展剪枝 / 完成（EOS、停止词、最大长度）/ 参与束宽竞争。
			var beamContenders []expandedChild
			for _, c := range allChildren {
				trace := ChildTrace{
					ParentBeam: c.parentRank,
					TokenID:    c.tokenID,
					Token:      vocab[c.tokenID],
					Prob:       c.prob,
					LogProb:    c.logProb,
					BaseScore:  c.baseScore,
					Penalty:    c.penalty,
					Adjusted:   c.adjusted,
				}
				if pruneMark[[2]int{c.parentRank, c.tokenID}] {
					trace.PrunedBy = PruneExpansionLimit
					gtrace.Children = append(gtrace.Children, trace)
					continue
				}
				if reason, phrase, ok := finishOf(c.cand, eos, eff.StopPhrases, step, eff.MaxLength); ok {
					trace.Kept = true
					trace.Finished = true
					trace.FinishReason = reason
					finished[g] = append(finished[g], c.cand)
					gtrace.Children = append(gtrace.Children, trace)
					gtrace.FinishedAdded = append(gtrace.FinishedAdded,
						beamSlot(c.cand, vocab, len(gtrace.FinishedAdded)))
					gtrace.FinishedAdded[len(gtrace.FinishedAdded)-1].Reason = reason
					gtrace.FinishedAdded[len(gtrace.FinishedAdded)-1].MatchedPhrase = phrase
					continue
				}
				beamContenders = append(beamContenders, c)
			}

			// 4) 束宽竞争：调整后总分降序，同分按完整 token 序列字典序。
			sort.Slice(beamContenders, func(i, j int) bool {
				a, b := beamContenders[i], beamContenders[j]
				if a.adjusted != b.adjusted {
					return a.adjusted > b.adjusted
				}
				return lexLess(a.cand.tokens, b.cand.tokens)
			})
			keptSet := map[[2]int]bool{}
			var newAlive []*candidate
			for k, c := range beamContenders {
				if k < eff.BeamWidth {
					keptSet[[2]int{c.parentRank, c.tokenID}] = true
					newAlive = append(newAlive, c.cand)
				}
			}
			for _, c := range beamContenders {
				trace := ChildTrace{
					ParentBeam: c.parentRank,
					TokenID:    c.tokenID,
					Token:      vocab[c.tokenID],
					Prob:       c.prob,
					LogProb:    c.logProb,
					BaseScore:  c.baseScore,
					Penalty:    c.penalty,
					Adjusted:   c.adjusted,
				}
				if keptSet[[2]int{c.parentRank, c.tokenID}] {
					trace.Kept = true
				} else {
					trace.PrunedBy = PruneBeamWidth
					// 若与某个保留候选同分，则淘汰完全由确定性平局规则决定。
					for k := 0; k < eff.BeamWidth && k < len(beamContenders); k++ {
						if beamContenders[k].adjusted == c.adjusted {
							trace.PrunedBy = PruneTieBreak
							break
						}
					}
				}
				gtrace.Children = append(gtrace.Children, trace)
			}
			// children 按 (父束下标, token id) 稳定排序，展示与对账顺序确定。
			sort.SliceStable(gtrace.Children, func(i, j int) bool {
				a, b := gtrace.Children[i], gtrace.Children[j]
				if a.ParentBeam != b.ParentBeam {
					return a.ParentBeam < b.ParentBeam
				}
				return a.TokenID < b.TokenID
			})

			for rank, cand := range newAlive {
				gtrace.Beam = append(gtrace.Beam, BeamSlot{
					Rank:       rank,
					Tokens:     append([]int{}, cand.tokens...),
					TokenTexts: toTexts(cand.tokens, vocab),
					Score:      cand.score,
				})
				selected[g] = append(selected[g], cand.tokens[len(cand.tokens)-1])
			}
			selected[g] = uniqueSorted(selected[g])
			alive[g] = newAlive
			stepTrace.Groups[g] = gtrace
		}

		for g := 0; g < eff.Groups; g++ {
			totalFinished += len(finished[g])
		}
		resp.Steps = append(resp.Steps, stepTrace)

		anyAlive := false
		for g := 0; g < eff.Groups; g++ {
			if len(alive[g]) > 0 {
				anyAlive = true
			}
		}
		if !anyAlive {
			stopReason = StopNoAliveBeam
			break
		}
		if totalFinished >= eff.RequiredFinished {
			stopReason = StopRequiredFinished
			break
		}
	}

	resp.StopReason = stopReason
	resp.AllFinished = collectFinished(finished, vocab, eff, eos)
	resp.Rankings = buildRankings(resp.AllFinished, eff)
	resp.Divergence = buildDivergence(finished, alive, eff.Groups)
	return resp, nil
}

// finishOf 判断候选在本步是否完成，返回停止原因与命中的停止词。
// 优先级：EOS > 停止词 > 到达最大长度。
func finishOf(c *candidate, eos int, phrases [][]int, step, maxLength int) (string, []int, bool) {
	if c.tokens[len(c.tokens)-1] == eos {
		return FinishEOS, nil, true
	}
	for _, phrase := range phrases {
		if suffixMatches(c.tokens, phrase) {
			return FinishStopPhrase, append([]int{}, phrase...), true
		}
	}
	if step >= maxLength {
		return FinishMaxLength, nil, true
	}
	return "", nil, false
}

func beamSlot(c *candidate, vocab []string, rank int) BeamSlot {
	return BeamSlot{
		Rank:       rank,
		Tokens:     append([]int{}, c.tokens...),
		TokenTexts: toTexts(c.tokens, vocab),
		Score:      c.score,
	}
}

func toTexts(ids []int, vocab []string) []string {
	out := make([]string, len(ids))
	for i, id := range ids {
		out[i] = vocab[id]
	}
	return out
}

func uniqueSorted(in []int) []int {
	if len(in) == 0 {
		return nil
	}
	out := append([]int{}, in...)
	sort.Ints(out)
	w := 1
	for i := 1; i < len(out); i++ {
		if out[i] != out[w-1] {
			out[w] = out[i]
			w++
		}
	}
	return out[:w]
}

func collectFinished(finished [][]*candidate, vocab []string, eff Request, eos int) []FinishedResult {
	var out []FinishedResult
	for g := range finished {
		for _, c := range finished[g] {
			reason, phrase, _ := finishOf(c, eos, eff.StopPhrases, len(c.stepLogProbs), eff.MaxLength)
			fr := FinishedResult{
				Tokens:        append([]int{}, c.tokens...),
				TokenTexts:    toTexts(c.tokens, vocab),
				Score:         c.score,
				Length:        len(c.stepLogProbs),
				FinishReason:  reason,
				MatchedPhrase: phrase,
				Group:         g,
				StepLogProbs:  append([]float64{}, c.stepLogProbs...),
				StepProbs:     append([]float64{}, c.stepProbs...),
				NormScores:    make([]float64, len(eff.LengthAlphas)),
			}
			for i, a := range eff.LengthAlphas {
				fr.NormScores[i] = NormalizedScore(c.score, fr.Length, a)
			}
			out = append(out, fr)
		}
	}
	sort.SliceStable(out, func(i, j int) bool {
		if out[i].Score != out[j].Score {
			return out[i].Score > out[j].Score
		}
		return lexLess(out[i].Tokens, out[j].Tokens)
	})
	return out
}

func buildRankings(all []FinishedResult, eff Request) []AlphaRanking {
	rankings := make([]AlphaRanking, len(eff.LengthAlphas))
	for i, a := range eff.LengthAlphas {
		rs := append([]FinishedResult{}, all...)
		sort.SliceStable(rs, func(x, y int) bool {
			sx := NormalizedScore(rs[x].Score, rs[x].Length, a)
			sy := NormalizedScore(rs[y].Score, rs[y].Length, a)
			if sx != sy {
				return sx > sy
			}
			return lexLess(rs[x].Tokens, rs[y].Tokens)
		})
		if len(rs) > eff.TopK {
			rs = rs[:eff.TopK]
		}
		rankings[i] = AlphaRanking{Alpha: a, Results: rs}
	}
	return rankings
}

// buildDivergence 以各组得分最高的完整序列（无完成序列时取最优存活候选）为代表，
// 计算两两距离：逐位比较，长度差与不同 token 都计为差异，除以较长序列长度。
func buildDivergence(finished [][]*candidate, alive [][]*candidate, groups int) Divergence {
	best := make([][]int, groups)
	pickBest := func(list []*candidate) *candidate {
		var pick *candidate
		for _, c := range list {
			if pick == nil || c.score > pick.score || (c.score == pick.score && lexLess(c.tokens, pick.tokens)) {
				pick = c
			}
		}
		return pick
	}
	for g := 0; g < groups; g++ {
		pick := pickBest(finished[g])
		if pick == nil {
			pick = pickBest(alive[g])
		}
		if pick != nil {
			best[g] = append([]int{}, pick.tokens...)
		}
	}
	var div Divergence
	sum, pairs := 0.0, 0
	for a := 0; a < groups; a++ {
		for b := a + 1; b < groups; b++ {
			d := sequenceDistance(best[a], best[b])
			div.PairwiseTokenDistance = append(div.PairwiseTokenDistance,
				PairDistance{GroupA: a, GroupB: b, Distance: d})
			sum += d
			pairs++
		}
	}
	if pairs > 0 {
		div.MeanTokenDistance = sum / float64(pairs)
	}
	seen := map[string]bool{}
	for _, seq := range best {
		seen[fmt.Sprint(seq)] = true
	}
	div.DistinctBestSequences = len(seen)
	return div
}

func sequenceDistance(a, b []int) float64 {
	longest := len(a)
	if len(b) > longest {
		longest = len(b)
	}
	if longest == 0 {
		return 0
	}
	diff := 0
	for i := 0; i < longest; i++ {
		if i >= len(a) || i >= len(b) || a[i] != b[i] {
			diff++
		}
	}
	return float64(diff) / float64(longest)
}
