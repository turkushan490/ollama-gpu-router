package main

import (
	"net/http/httptest"
	"testing"
)

func TestFindRoute(t *testing.T) {
	routes = []*route{
		{n: 1, name: "GPU 1 (Tesla T4)", uuid: "GPU-aaa"},
		{n: 2, name: "GPU 0 (NVIDIA GeForce RTX 3080)", uuid: "GPU-bbb"},
		{n: 3, name: "CPU", cpu: true},
	}
	cases := map[string]int{"GPU-BBB": 2, "cpu": 3, "1": 1, "option 2": 2, "gpu 0": 2, "gpu 1": 1}
	for in, want := range cases {
		if r := findRoute(in); r == nil || r.n != want {
			t.Errorf("findRoute(%q) = %v, want option %d", in, r, want)
		}
	}
	if findRoute("GPU-zzz") != nil || findRoute("9") != nil {
		t.Error("an unknown route matched")
	}
	req := httptest.NewRequest("POST", "/api/chat", nil)
	if r, e := pinnedRoute(req); r != nil || e != "" {
		t.Error("no header must mean no pin")
	}
	req.Header.Set(pinHeader, "auto")
	if r, e := pinnedRoute(req); r != nil || e != "" {
		t.Error("auto must mean no pin")
	}
	req.Header.Set(pinHeader, "nope")
	if _, e := pinnedRoute(req); e == "" {
		t.Error("an unknown route must be an error")
	}
	notePin("qwen3:latest")
	if !pinnedLately(normName("qwen3")) {
		t.Error("a pinned model must be skipped by the idle mover")
	}
}
