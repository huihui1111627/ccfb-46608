// Package server 提供解码服务的 HTTP 接口与嵌入的网页。
package server

import (
	"encoding/json"
	"io/fs"
	"net/http"

	"decoding-demo/internal/decode"
	"decoding-demo/internal/model"
)

// Server 持有词表规模内可复用的模拟模型缓存。
// 模型本身无状态、并发安全，同一(seed, vocabSize, temperature) 共享一个实例即可。
type Server struct {
	StaticFS fs.FS
}

// apiRequest 是网页/客户端提交的完整请求。
type apiRequest struct {
	Seed        uint64         `json:"seed"`
	VocabSize   int            `json:"vocabSize"`
	Temperature float64        `json:"temperature"`
	Decode      decode.Request `json:"decode"`
}

// New 构造 Server，static 是嵌入的网页文件系统。
func New(static fs.FS) *Server {
	return &Server{StaticFS: static}
}

// Routes 注册全部路由。
func (s *Server) Routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/vocab", s.handleVocab)
	mux.HandleFunc("POST /api/generate", s.handleGenerate)
	mux.Handle("GET /", http.FileServerFS(s.StaticFS))
	return mux
}

// handleVocab 返回指定配置下的词表，供网页把 token id 映射成文字。
func (s *Server) handleVocab(w http.ResponseWriter, r *http.Request) {
	var seed uint64
	var vocabSize int
	var temp float64 = 1
	// 查询参数全部可选。
	q := r.URL.Query()
	if v := q.Get("seed"); v != "" {
		if _, err := parseUint(v, &seed); err != nil {
			writeError(w, http.StatusBadRequest, "seed 参数无效: "+err.Error())
			return
		}
	}
	if v := q.Get("vocabSize"); v != "" {
		if _, err := parseInt(v, &vocabSize); err != nil {
			writeError(w, http.StatusBadRequest, "vocabSize 参数无效: "+err.Error())
			return
		}
	}
	if v := q.Get("temperature"); v != "" {
		if _, err := parseFloat(v, &temp); err != nil {
			writeError(w, http.StatusBadRequest, "temperature 参数无效: "+err.Error())
			return
		}
	}
	m, err := model.New(seed, vocabSizeOrDefault(vocabSize), temp)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"vocab": m.Vocab(),
		"eos":   m.EOS(),
	})
}

// handleGenerate 执行一次解码并返回完整逐步追踪。
func (s *Server) handleGenerate(w http.ResponseWriter, r *http.Request) {
	var req apiRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20)).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "请求体不是合法 JSON: "+err.Error())
		return
	}
	m, err := model.New(req.Seed, vocabSizeOrDefault(req.VocabSize), req.Temperature)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	resp, err := decode.Run(m, req.Decode)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, resp)
}

func vocabSizeOrDefault(v int) int {
	if v <= 0 {
		return 20
	}
	return v
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	_ = enc.Encode(v)
}

func writeError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]string{"error": msg})
}
