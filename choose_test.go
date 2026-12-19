package main

import (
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
		active       bool
		want         int
	}{
		{"empty: 207 MB of other programs", 0, 207, 0, false, 0},
		{"loading, not listed yet", 10, 9000, 0, true, 8793},
		{"loaded, listed with 0 VRAM", 20, 14604, 0, true, 14397},
		{"just unloaded, memory not freed yet", 21, 14604, 0, false, 14397},
		{"unloaded and freed", 22, 207, 0, false, 207},
		{"another program takes the GPU later", 40, 9000, 0, false, 0},
		{"a model Ollama lists correctly", 50, 12000, 3000, true, 3000},
	}
	for _, s := range steps {
		if got := o.see(s.used, s.listed, s.active, at(s.sec)); got != s.want {
			t.Errorf("%s: %d MB ours, want %d", s.what, got, s.want)
		}
	}
}
