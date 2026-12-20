package main

import (
	"net/http"
	"net/http/httptest"
	"testing"
)

// A mixture-of-experts model needs only its share on the GPU when ROUTER_MOE_FIT says so; other models all of it.
func TestMoeFit(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/tags" {
			w.Write([]byte(`{"models":[{"name":"moe:20b","size":12884901888},{"name":"dense:20b","size":12884901889}]}`))
			return
		}
		b := make([]byte, 100)
		n, _ := r.Body.Read(b)
		if string(b[:n]) == `{"model":"moe:20b"}` {
			w.Write([]byte(`{"model_info":{"gptoss.expert_count":32,"gptoss.expert_used_count":4}}`))
			return
		}
		w.Write([]byte(`{"model_info":{"llama.block_count":40}}`))
	}))
	defer srv.Close()
	oldRoutes, oldFit, oldMargin := routes, *moeFit, *marginMB
	defer func() { routes, *moeFit, *marginMB = oldRoutes, oldFit, oldMargin; invalidateSizes() }()
	routes, *marginMB = []*route{{n: 1, base: srv.URL}}, 1000
	invalidateSizes()
	full := 12288*11/10 + 1000
	*moeFit = 1
	if got := needMB("moe:20b"); got != full {
		t.Fatalf("switched off: %d, want %d", got, full)
	}
	*moeFit = 0.5
	if got := needMB("moe:20b"); got != 6144*11/10+1000 {
		t.Fatalf("half: %d", got)
	}
	if got := needMB("dense:20b"); got != full {
		t.Fatalf("a dense model needs all of it: %d", got)
	}
}
