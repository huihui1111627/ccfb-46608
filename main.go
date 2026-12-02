// Command decoding-server 启动束搜索解码可视化服务。
package main

import (
	"embed"
	"io/fs"
	"log"
	"net/http"
	"os"

	"decoding-demo/internal/server"
)

//go:embed internal/server/static
var staticFS embed.FS

func main() {
	addr := ":8080"
	if v := os.Getenv("ADDR"); v != "" {
		addr = v
	}
	sub, err := fs.Sub(staticFS, "internal/server/static")
	if err != nil {
		log.Fatal(err)
	}
	srv := server.New(sub)
	log.Printf("解码可视化服务已启动: http://localhost%s", addr)
	if err := http.ListenAndServe(addr, srv.Routes()); err != nil {
		log.Fatal(err)
	}
}
