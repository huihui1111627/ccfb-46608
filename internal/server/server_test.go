package server

import (
	"bytes"
	"encoding/json"
	"io/fs"
	"net/http"
	"net/http/httptest"
	"testing"
	"testing/fstest"

	"decoding-demo/internal/decode"
)

func testServer(t *testing.T) *Server {
	t.Helper()
	static := fstest.MapFS{
		"index.html": &fstest.MapFile{Data: []byte("<html>demo</html>")},
	}
	return New(static)
}

func TestGenerateAndDeterminism(t *testing.T) {
	srv := testServer(t)
	body := apiRequest{
		Seed: 42, VocabSize: 10, Temperature: 0.9,
		Decode: decode.Request{
			BeamWidth: 3, ExpansionPerBeam: 3, Groups: 2, DiversityPenalty: 0.6,
			MaxLength: 5, LengthAlphas: []float64{0, 1}, TopK: 3,
		},
	}
	raw, _ := json.Marshal(body)
	post := func() []byte {
		req := httptest.NewRequest(http.MethodPost, "/api/generate", bytes.NewReader(raw))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		srv.Routes().ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("状态码 %d: %s", rec.Code, rec.Body.String())
		}
		return rec.Body.Bytes()
	}
	first := post()
	for i := 0; i < 5; i++ {
		if !bytes.Equal(first, post()) {
			t.Fatal("HTTP 层同一请求多次响应不一致")
		}
	}
	var resp decode.Response
	if err := json.Unmarshal(first, &resp); err != nil {
		t.Fatal(err)
	}
	if len(resp.Steps) == 0 || len(resp.Rankings) != 2 {
		t.Fatal("响应结构不完整")
	}
	if resp.Effective.BeamWidth != 3 || resp.EOS != 9 {
		t.Fatalf("生效参数异常: %+v eos=%d", resp.Effective, resp.EOS)
	}
}

func TestBadRequest(t *testing.T) {
	srv := testServer(t)
	// 越界 token。
	bad, _ := json.Marshal(map[string]any{
		"seed": 1, "vocabSize": 5,
		"decode": map[string]any{"maxLength": 3, "prompt": []int{99}},
	})
	req := httptest.NewRequest(http.MethodPost, "/api/generate", bytes.NewReader(bad))
	rec := httptest.NewRecorder()
	srv.Routes().ServeHTTP(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("越界 token 应返回 400，实际 %d", rec.Code)
	}
	var errResp map[string]string
	if err := json.Unmarshal(rec.Body.Bytes(), &errResp); err != nil || errResp["error"] == "" {
		t.Fatal("错误响应缺少 error 字段")
	}

	// 非法 JSON。
	req = httptest.NewRequest(http.MethodPost, "/api/generate", bytes.NewReader([]byte("{not json")))
	rec = httptest.NewRecorder()
	srv.Routes().ServeHTTP(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("非法 JSON 应返回 400，实际 %d", rec.Code)
	}
}

func TestVocabAndStatic(t *testing.T) {
	srv := testServer(t)
	req := httptest.NewRequest(http.MethodGet, "/api/vocab?seed=7&vocabSize=6&temperature=0.8", nil)
	rec := httptest.NewRecorder()
	srv.Routes().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("vocab 状态码 %d", rec.Code)
	}
	var v struct {
		Vocab []string `json:"vocab"`
		EOS   int      `json:"eos"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &v); err != nil {
		t.Fatal(err)
	}
	if len(v.Vocab) != 6 || v.EOS != 5 || v.Vocab[5] != "<EOS>" {
		t.Fatalf("词表响应异常: %+v", v)
	}

	// 静态网页。
	req = httptest.NewRequest(http.MethodGet, "/", nil)
	rec = httptest.NewRecorder()
	srv.Routes().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK || !bytes.Contains(rec.Body.Bytes(), []byte("demo")) {
		t.Fatalf("静态网页响应异常: code=%d", rec.Code)
	}
}

func TestVocabBadParamsAndDefaults(t *testing.T) {
	srv := testServer(t)
	// 非法 seed。
	req := httptest.NewRequest(http.MethodGet, "/api/vocab?seed=abc", nil)
	rec := httptest.NewRecorder()
	srv.Routes().ServeHTTP(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("非法 seed 应 400，实际 %d", rec.Code)
	}
	// 非法 vocabSize。
	req = httptest.NewRequest(http.MethodGet, "/api/vocab?vocabSize=xx", nil)
	rec = httptest.NewRecorder()
	srv.Routes().ServeHTTP(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("非法 vocabSize 应 400，实际 %d", rec.Code)
	}
	// 非法 temperature。
	req = httptest.NewRequest(http.MethodGet, "/api/vocab?temperature=hot", nil)
	rec = httptest.NewRecorder()
	srv.Routes().ServeHTTP(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("非法 temperature 应 400，实际 %d", rec.Code)
	}
	// 全缺省走默认值（vocabSize 默认 20）。
	req = httptest.NewRequest(http.MethodGet, "/api/vocab", nil)
	rec = httptest.NewRecorder()
	srv.Routes().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("缺省请求应 200，实际 %d", rec.Code)
	}
	var v struct {
		Vocab []string `json:"vocab"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &v); err != nil {
		t.Fatal(err)
	}
	if len(v.Vocab) != 20 {
		t.Fatalf("默认词表大小应为 20，实际 %d", len(v.Vocab))
	}
}

func TestGenerateInvalidModelConfig(t *testing.T) {
	srv := testServer(t)
	bad, _ := json.Marshal(map[string]any{"seed": 1, "vocabSize": 2})
	req := httptest.NewRequest(http.MethodPost, "/api/generate", bytes.NewReader(bad))
	rec := httptest.NewRecorder()
	srv.Routes().ServeHTTP(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("非法模型配置应 400，实际 %d", rec.Code)
	}
}

// 保证测试用的 fstest 实现 fs.FS 接口。
var _ fs.FS = fstest.MapFS{}
