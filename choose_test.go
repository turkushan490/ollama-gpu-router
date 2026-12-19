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

func TestOwnMemoryAfterUnload(t *testing.T) {
	var o ownMem
	now := time.Now()
	if o.see(14000, now) != 14000 {
		t.Fatal("loaded")
	}
	if got := o.see(0, now.Add(time.Second)); got != 14000 {
		t.Errorf("just unloaded: %d, want 14000 still counted as ours", got)
	}
	if got := o.see(0, now.Add(unloadGrace+time.Second)); got != 0 {
		t.Errorf("after the grace time: %d, want 0", got)
	}
}
