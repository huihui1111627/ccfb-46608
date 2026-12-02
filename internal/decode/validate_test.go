package decode

import "testing"

func TestValidateAndFillDefaultsAndErrors(t *testing.T) {
	// 默认值填充。
	eff, err := ValidateAndFill(Request{}, 10)
	if err != nil {
		t.Fatal(err)
	}
	if eff.BeamWidth != 3 || eff.ExpansionPerBeam != 3 || eff.Groups != 1 ||
		eff.MaxLength != 8 || eff.RequiredFinished != 3 || eff.TopK != 3 {
		t.Fatalf("默认值填充异常: %+v", eff)
	}
	if len(eff.LengthAlphas) != 3 {
		t.Fatalf("默认 alpha 列表异常: %v", eff.LengthAlphas)
	}

	// 扩展数超过词表时被截断到词表大小。
	eff, err = ValidateAndFill(Request{BeamWidth: 2, ExpansionPerBeam: 99, MaxLength: 3}, 5)
	if err != nil {
		t.Fatal(err)
	}
	if eff.ExpansionPerBeam != 5 {
		t.Fatalf("扩展数应截断到词表大小，实际 %d", eff.ExpansionPerBeam)
	}

	// requiredFinished 超过束容量时被截断。
	eff, err = ValidateAndFill(Request{BeamWidth: 2, Groups: 2, RequiredFinished: 99, MaxLength: 3}, 5)
	if err != nil {
		t.Fatal(err)
	}
	if eff.RequiredFinished != 4 {
		t.Fatalf("requiredFinished 应截断到 W*G=4，实际 %d", eff.RequiredFinished)
	}

	badCases := []Request{
		{LengthAlphas: []float64{-1}, MaxLength: 3}, // 负 alpha
		{DiversityPenalty: -1, MaxLength: 3},        // 负多样性扣分
		{Prompt: []int{99}, MaxLength: 3},           // prompt 越界
		{StopPhrases: [][]int{{}}, MaxLength: 3},    // 空停止词
		{StopPhrases: [][]int{{-1}}, MaxLength: 3},  // 停止词越界
	}
	for i, bad := range badCases {
		if _, err := ValidateAndFill(bad, 5); err == nil {
			t.Fatalf("非法用例 %d 未被拒绝: %+v", i, bad)
		}
	}
}

func TestLexLess(t *testing.T) {
	if !lexLess([]int{1}, []int{1, 2}) {
		t.Fatal("前缀较短的序列应当字典序更小")
	}
	if lexLess([]int{1, 2}, []int{1}) {
		t.Fatal("较长前缀不应更小")
	}
	if !lexLess([]int{1, 2}, []int{1, 3}) {
		t.Fatal("同位 token 更小者应字典序更小")
	}
	if lexLess([]int{1}, []int{1}) {
		t.Fatal("相等序列不应 lexLess")
	}
}

func TestSequenceDistance(t *testing.T) {
	if d := sequenceDistance(nil, nil); d != 0 {
		t.Fatalf("两个空序列距离应为 0，实际 %v", d)
	}
	// [1,2] vs [1,3]：1 位不同 / 长度 2 = 0.5。
	if d := sequenceDistance([]int{1, 2}, []int{1, 3}); d != 0.5 {
		t.Fatalf("距离应为 0.5，实际 %v", d)
	}
	// [1] vs [1,2]：1 位长度差 / 长度 2 = 0.5。
	if d := sequenceDistance([]int{1}, []int{1, 2}); d != 0.5 {
		t.Fatalf("长度差距离应为 0.5，实际 %v", d)
	}
}
