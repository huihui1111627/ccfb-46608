// Package model 实现一个无状态的模拟语言模型：
// 给定上文 token 序列，按固定种子确定性地给出下一个 token 的概率分布。
//
// 设计要点：
//   - 整个模型只有配置，没有任何可变状态；同一(上下文)调用在任何 goroutine、
//     任何时间点返回的浮点数完全一致，不依赖全局 math/rand 源；
//   - 概率由 splitmix64 伪随机数 + softmax 计算，所有运算使用 float64，
//     同一架构/Go 版本下结果逐位确定；
//   - BOS 是一个不出现在词表里的虚拟 token，EOS 在词表内，也参与正常分布。
package model

import (
	"errors"
	"math"
)

// BOS 是句首虚拟 token，词表中的真实 token id 从 0 开始。
const BOS = -1

// 固定的中文词表骨架，vocabSize 小于该长度时取前缀，大于时在尾部补充"词_编号"。
var baseVocab = []string{
	"土壤", "湿润", "日照", "充足", "树干", "树皮", "裂纹", "虫孔",
	"枝叶", "枯黄", "新芽", "鸟窝", "白蚁", "真菌", "苔藓", "排水",
	"围栏", "标牌", "巡查", "记录", "浇水", "施肥", "修剪", "加固",
	"覆草", "封土", "报告", "建议", "明显", "轻微", "正常", "异常",
	"东侧", "西侧", "南侧", "北侧", "上方", "根部", "中部", "冠层",
	"发现", "未见", "需要", "继续", "保持", "观察", "处置", "上报",
}

// Model 是按上文给出下一个词概率的小型模拟模型。
type Model struct {
	seed      uint64
	vocab     []string
	eos       int
	tokenToID map[string]int
	temp      float64 // softmax 温度，控制分布尖锐程度
}

// New 按固定种子构造模型。
//   - seed：随机种子；
//   - vocabSize：词表大小（含 EOS），至少 3；
//   - temperature：softmax 温度，越小分布越尖锐，<=0 时取 1.0。
func New(seed uint64, vocabSize int, temperature float64) (*Model, error) {
	if vocabSize < 3 {
		return nil, errors.New("vocabSize 至少为 3（普通词 + EOS）")
	}
	if temperature <= 0 {
		temperature = 1.0
	}
	vocab := make([]string, len(baseVocab))
	copy(vocab, baseVocab)
	if vocabSize < len(vocab) {
		vocab = vocab[:vocabSize]
	} else {
		for i := len(baseVocab); i < vocabSize; i++ {
			vocab = append(vocab, "词_"+itoa(i))
		}
	}
	// EOS 固定放在词表末尾，保证不同 vocabSize 下语义稳定。
	vocab[vocabSize-1] = "<EOS>"
	m := &Model{
		seed:      seed,
		vocab:     vocab,
		eos:       vocabSize - 1,
		tokenToID: make(map[string]int, vocabSize),
		temp:      temperature,
	}
	for i, t := range vocab {
		m.tokenToID[t] = i
	}
	return m, nil
}

// Vocab 返回词表（含末尾的 <EOS>）。
func (m *Model) Vocab() []string { return m.vocab }

// VocabSize 返回词表大小。
func (m *Model) VocabSize() int { return len(m.vocab) }

// EOS 返回结束符 id。
func (m *Model) EOS() int { return m.eos }

// TokenID 按词面查 id，不存在时返回 false。
func (m *Model) TokenID(token string) (int, bool) {
	id, ok := m.tokenToID[token]
	return id, ok
}

// splitmix64 是无内部状态的确定性伪随机函数：同一输入永远得到同一输出。
func splitmix64(x uint64) uint64 {
	x += 0x9e3779b97f4a7c15
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
	x = (x ^ (x >> 27)) * 0x94d049bb133111eb
	return x ^ (x >> 31)
}

// mixContext 把(种子, 上文)混合成一个稳定的 64 位值。
// 上文长度参与混合，且最后一个 token 权重更高，使分布既依赖整句历史又有局部结构。
func (m *Model) mixContext(context []int) uint64 {
	h := m.seed ^ 0xabcddcba12345678
	h = splitmix64(h ^ uint64(len(context)+1)*0x9e3779b97f4a7c15)
	for i, tok := range context {
		// 位置和 token 都参与混合，顺序敏感。
		h = splitmix64(h ^ (uint64(tok) + 0x517cc1b727220a95) ^ uint64(i+1)*0x6c62272e07bb0142)
	}
	last := BOS
	if len(context) > 0 {
		last = context[len(context)-1]
	}
	h = splitmix64(h ^ uint64(last+2)*0xd6e8feb86659fd93)
	return h
}

// rawUnit 返回某 token 在给定上下文下的原始随机值，范围 [0,1)。
func (m *Model) rawUnit(context []int, tokenID int) float64 {
	h := m.mixContext(context)
	h = splitmix64(h ^ (uint64(tokenID)+1)*0x94d049bb133111eb)
	// 取高 53 位作为尾数，得到 [0,1) 内均匀 double。
	return float64(h>>11) / float64(uint64(1)<<53)
}

// LogProbs 返回给定上下文下每个 token 的对数概率（自然对数），按 id 升序。
func (m *Model) LogProbs(context []int) []float64 {
	n := len(m.vocab)
	logits := make([]float64, n)
	maxLogit := math.Inf(-1)
	// EOS 偏置随已生成长度线性增强：开局很少结束、越往后越倾向结束。
	// 这样短序列有机会充分展开（停止词、分组差异才有机会显现），
	// 同时所有分支仍会在最大长度附近收敛，完全确定且不引入任何全局状态。
	eosBias := -2.0 + 0.45*float64(len(context))
	for id := 0; id < n; id++ {
		// 映射到 [-3, 3]，再除以温度：温度小则分布尖锐。
		logit := (m.rawUnit(context, id)*6.0 - 3.0) / m.temp
		if id == m.eos {
			logit += eosBias
		}
		logits[id] = logit
		if logit > maxLogit {
			maxLogit = logit
		}
	}
	// 数值稳定的 softmax：先减最大值，再 log-sum-exp。
	sumExp := 0.0
	exp := make([]float64, n)
	for id, l := range logits {
		e := math.Exp(l - maxLogit)
		exp[id] = e
		sumExp += e
	}
	logProbs := make([]float64, n)
	logNorm := math.Log(sumExp)
	for id := range logProbs {
		logProbs[id] = (logits[id] - maxLogit) - logNorm
	}
	return logProbs
}

// Probs 返回归一化后的概率，按 id 升序；与 LogProbs 严格对应。
func (m *Model) Probs(context []int) []float64 {
	lp := m.LogProbs(context)
	out := make([]float64, len(lp))
	for i, v := range lp {
		out[i] = math.Exp(v)
	}
	return out
}

// LogProb 返回单个 token 的对数概率。
func (m *Model) LogProb(context []int, tokenID int) float64 {
	return m.LogProbs(context)[tokenID]
}

func itoa(i int) string {
	if i == 0 {
		return "0"
	}
	var buf [20]byte
	pos := len(buf)
	neg := i < 0
	if neg {
		i = -i
	}
	for i > 0 {
		pos--
		buf[pos] = byte('0' + i%10)
		i /= 10
	}
	if neg {
		pos--
		buf[pos] = '-'
	}
	return string(buf[pos:])
}
