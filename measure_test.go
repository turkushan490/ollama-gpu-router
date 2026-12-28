package main

import "testing"

// 2026-12-28: a 6246 MB file that loads as 5530 MB went to the slow card, the fast one had 7430 MB free.
func TestMeasuredSize(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	oldRoutes, oldMargin := routes, *marginMB
	reset := func() { seen.Lock(); seen.m, seen.loaded = nil, false; seen.Unlock() }
	defer func() { routes, *marginMB = oldRoutes, oldMargin; reset() }()
	*marginMB = 1024
	reset()
	knownModel(6246)
	fast, slow := gpuWith(1, 7430), gpuWith(2, 13000)
	routes = []*route{fast, slow}
	if r, why := choose("big"); r != slow {
		t.Fatalf("before it was measured: option %d (%s)", r.n, why)
	}
	measure(psModel{Name: "big", Size: 5530 << 20, SizeVRAM: 5530 << 20})
	if r, why := choose("big"); r != fast {
		t.Fatalf("measured: option %d (%s)", r.n, why)
	}
	reset() // a restart: read back from the file
	if got := measuredMB("big"); got != 5530 {
		t.Fatalf("after a restart: %d", got)
	}
	measure(psModel{Name: "big", Size: 6000 << 20, SizeVRAM: 6000 << 20}) // a bigger context
	measure(psModel{Name: "big", Size: 5000 << 20, SizeVRAM: 5000 << 20}) // a smaller one does not lower it
	measure(psModel{Name: "big", Size: 9000 << 20, SizeVRAM: 7000 << 20}) // partly on the CPU: says nothing
	measure(psModel{Name: "big", Size: 1500 << 20, SizeVRAM: 1500 << 20}) // listed wrong
	if got := measuredMB("big"); got != 6000 {
		t.Fatalf("the biggest size counts: %d", got)
	}
	knownModel(7000) // a new version of the model
	if got := measuredMB("big"); got != 0 {
		t.Fatalf("another file: %d", got)
	}
}
