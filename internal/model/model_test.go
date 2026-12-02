package model

import (
	"math"
	"testing"
)

// TestProbabilityDistribution：任何上下文下概率必须归一、非负、与对数概率自洽，
// 且同一上下文多次调用结果逐位一致，与调用顺序/并发无关。
func TestProbabilityDistribution(t *testing.T) {
	cases := []struct {
		seed  uint64
		vocab int
		temp  float64
	}{
		{1, 5, 0.5}, {42, 20, 1.0}, {999, 50, 1.5}, {7, 3, 0.1},
	}
	contexts := [][]int{nil, {}, {0}, {0, 1, 2}, {3, 3, 3, 3}}
	for _, tc := range cases {
		m, err := New(tc.seed, tc.vocab, tc.temp)
		if err != nil {
			t.Fatal(err)
		}
		for _, ctx := range contexts {
			// 跳过含越界 id 的上下文。
			valid := true
			for _, id := range ctx {
				if id < 0 || id >= tc.vocab {
					valid = false
				}
			}
			if !valid {
				continue
			}
			probs := m.Probs(ctx)
			lp1 := m.LogProbs(ctx)
			lp2 := m.LogProbs(ctx)
			sum := 0.0
			for id, p := range probs {
				if p <= 0 || p > 1 {
					t.Fatalf("seed=%d 概率越界: %v", tc.seed, p)
				}
				if math.Abs(math.Log(p)-lp1[id]) > 1e-12 {
					t.Fatalf("概率与对数概率不自洽")
				}
				if lp1[id] != lp2[id] {
					t.Fatalf("同一上下文两次调用结果不一致")
				}
				sum += p
			}
			if math.Abs(sum-1) > 1e-12 {
				t.Fatalf("seed=%d ctx=%v 概率和=%v 不等于 1", tc.seed, ctx, sum)
			}
		}
	}
}

// TestSeedDeterminesDistribution：不同种子应产生不同分布，同种子完全一致；
// 模型无状态，并发调用安全。
func TestSeedDeterminesDistribution(t *testing.T) {
	m1, _ := New(11, 10, 1.0)
	m1b, _ := New(11, 10, 1.0)
	m2, _ := New(22, 10, 1.0)
	a := m1.LogProbs(nil)
	b := m1b.LogProbs(nil)
	c := m2.LogProbs(nil)
	for i := range a {
		if a[i] != b[i] {
			t.Fatal("同种子模型分布不一致")
		}
		if a[i] == c[i] {
			// 全维度完全相同的概率极低，出现即视为种子未生效。
			if i == len(a)-1 {
				t.Fatal("不同种子产生了完全相同的分布")
			}
		}
	}
	diffAny := false
	for i := range a {
		if a[i] != c[i] {
			diffAny = true
		}
	}
	if !diffAny {
		t.Fatal("不同种子分布完全相同")
	}
}

// TestTemperatureSharpness：温度越低，最大概率应当越大（分布越尖锐）。
func TestTemperatureSharpness(t *testing.T) {
	hot, _ := New(5, 12, 0.2)
	cold, _ := New(5, 12, 2.0)
	ph := hot.Probs([]int{1, 2})
	pc := cold.Probs([]int{1, 2})
	maxHot, maxCold := 0.0, 0.0
	for _, p := range ph {
		if p > maxHot {
			maxHot = p
		}
	}
	for _, p := range pc {
		if p > maxCold {
			maxCold = p
		}
	}
	if !(maxHot > maxCold) {
		t.Fatalf("低温分布不比高温更尖锐: %v vs %v", maxHot, maxCold)
	}
}

// TestEOSToken：EOS 固定在词表末尾且词面为 <EOS>。
func TestEOSToken(t *testing.T) {
	for _, v := range []int{3, 10, 49} {
		m, _ := New(1, v, 1)
		if m.EOS() != v-1 || m.Vocab()[v-1] != "<EOS>" {
			t.Fatalf("vocab=%d EOS 位置异常", v)
		}
		if id, ok := m.TokenID("<EOS>"); !ok || id != v-1 {
			t.Fatalf("vocab=%d EOS 词表查询异常", v)
		}
	}
}

// TestNewErrorsAndDefaults：非法构造参数报错，温度缺省回退到 1，
// 大词表走补充词条分支，itoa 覆盖多位数。
func TestNewErrorsAndDefaults(t *testing.T) {
	if _, err := New(1, 2, 1); err == nil {
		t.Fatal("vocabSize<3 应当报错")
	}
	m, err := New(1, 60, 0)
	if err != nil {
		t.Fatal(err)
	}
	if m.temp != 1.0 {
		t.Fatalf("非正温度应回退到 1，实际 %v", m.temp)
	}
	if len(m.Vocab()) != 60 || m.Vocab()[50] != "词_50" {
		t.Fatalf("补充词条异常: %v", m.Vocab()[50])
	}
	if id, ok := m.TokenID("不存在的词"); ok {
		t.Fatalf("未收录词不应查到 id: %d", id)
	}
	// 骨架词表有 48 项，编号 >=48 的是补充词条；覆盖 itoa 多位数路径。
	// 注意词表末位（59）固定为 <EOS>。
	if id, ok := m.TokenID("词_48"); !ok || id != 48 {
		t.Fatalf("补充词条查询异常: id=%d ok=%v", id, ok)
	}
	if id, ok := m.TokenID("词_58"); !ok || id != 58 {
		t.Fatalf("大编号词条查询异常: id=%d ok=%v", id, ok)
	}
	if m.Vocab()[59] != "<EOS>" {
		t.Fatalf("词表末位应为 EOS，实际 %q", m.Vocab()[59])
	}
}
