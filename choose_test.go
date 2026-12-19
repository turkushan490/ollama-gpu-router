package main

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

// gpuWith is a GPU route that had freeMB free for the whole stable window.
func gpuWith(n, freeMB int) *route {
	r := &route{n: n}
	for s := *stableSec; s >= 0; s-- {
		r.hist = append(r.hist, sample{t: time.Now().Add(-time.Duration(s) * time.Second), freeMB: freeMB})
	}
	return r
}

func knownModel(mb int) {
	sizes.mb = map[string]int{"big:latest": mb}
	sizes.when = time.Now()
}

func TestTooBigForAnyGPU(t *testing.T) {
	small, large, cpu := gpuWith(1, 7370), gpuWith(2, 16177), &route{n: 3, cpu: true}
	routes = []*route{small, large, cpu}
	knownModel(17862) // needs about 20.6 GB
	if r, why := choose("big"); r != large {
		t.Errorf("choose = option %d (%s), want the GPU holding the biggest part", r.n, why)
	}
	if r := better(cpu, "big"); r != large {
		t.Errorf("from the CPU: %v, want the GPU holding the biggest part", r)
	}
	if r := better(large, "big"); r != nil {
		t.Errorf("moved to option %d, which holds less of the model", r.n)
	}
	large.inflight.Add(1)
	if r := better(cpu, "big"); r != nil {
		t.Errorf("moved onto a GPU that is answering (option %d)", r.n)
	}
}

func TestFirstGPUWhenItFits(t *testing.T) {
	first, second, cpu := gpuWith(1, 9000), gpuWith(2, 16177), &route{n: 3, cpu: true}
	routes = []*route{first, second, cpu}
	knownModel(4000)
	if r, _ := choose("big"); r != first {
		t.Errorf("choose = option %d, want 1", r.n)
	}
	if r := better(second, "big"); r != first {
		t.Error("a model that fits must move up to the first GPU")
	}
}

func TestOwnMemory(t *testing.T) {
	now := time.Now()
	at := func(s int) time.Time { return now.Add(time.Duration(s) * time.Second) }
	var o ownMem
	steps := []struct {
		what         string
		sec          int
		used, listed int
		sure, active bool
		want         int
	}{
		{"empty: 207 MB of other programs", 0, 207, 0, false, false, 0},
		{"loading, not listed yet", 10, 9000, 0, false, true, 8793},
		{"loaded, listed as 1.1 GB", 20, 14604, 1093, false, true, 14397},
		{"just unloaded, memory not freed yet", 21, 14604, 0, false, false, 14397},
		{"unloaded and freed", 22, 207, 0, false, false, 207},
		{"another program takes the GPU later", 40, 9000, 0, false, false, 0},
		{"a model Ollama lists correctly", 50, 12000, 3000, true, true, 3000},
	}
	for _, s := range steps {
		if got := o.see(s.used, s.listed, s.sure, s.active, at(s.sec)); got != s.want {
			t.Errorf("%s: %d MB ours, want %d", s.what, got, s.want)
		}
	}
}

func TestListedVRAM(t *testing.T) {
	knownModel(17862)
	// The numbers Ollama 0.40 really gave for gemma4:26b on the T4.
	if mb, sure := listedVRAM([]psModel{{Name: "big", Size: 1499316875, SizeVRAM: 1146387166}}); sure || mb != 1093 {
		t.Errorf("listed far too small: %d MB, sure=%v", mb, sure)
	}
	if _, sure := listedVRAM([]psModel{{Name: "big", Size: 19000 << 20, SizeVRAM: 14000 << 20}}); !sure {
		t.Error("a full size must be trusted")
	}
	if _, sure := listedVRAM(nil); sure {
		t.Error("an empty list says nothing about a model that is loading")
	}
}

// The model is loaded on a GPU whose memory counts as full: stay there, not the CPU.
func TestStaysWhereItIsLoaded(t *testing.T) {
	ps := func(models string) string {
		s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { fmt.Fprintf(w, `{"models":[%s]}`, models) }))
		t.Cleanup(s.Close)
		return s.URL
	}
	small, large, cpu := gpuWith(1, 9688), gpuWith(2, 1794), &route{n: 3, cpu: true}
	small.base, large.base, cpu.base = ps(""), ps(`{"name":"big:latest","size":1499316875,"size_vram":1146387166}`), ps("")
	routes = []*route{small, large, cpu}
	knownModel(17862)
	if r, why := choose("big"); r != large {
		t.Errorf("choose = option %d (%s), want the GPU it is loaded on", r.n, why)
	}
	if r := better(cpu, "big"); r != large {
		t.Errorf("from the CPU: %v, want the GPU it is loaded on", r)
	}
}
