package main

import (
	"testing"
	"time"
)

// twoCards is the owner's machine: 10 GB card, both cards, 16 GB card, CPU.
func twoCards(freeSmall, freeLarge int) (small, both, large, cpu *route) {
	small, large = gpuWith(1, freeSmall), gpuWith(3, freeLarge)
	small.uuid, small.name, large.uuid, large.name = "GPU-a", "GPU 0 (RTX 3080)", "GPU-b", "GPU 1 (Tesla T4)"
	both = &route{n: 2, name: "0+1"}
	cpu = &route{n: 4, name: "CPU", cpu: true}
	routes = []*route{small, both, large, cpu}
	joinParts([]gpu{{"0", "GPU-a", "RTX 3080"}, {"1", "GPU-b", "Tesla T4"}})
	for range 3 {
		both.hist = append(both.hist, both.together(time.Now()))
	}
	return
}

func TestBigModelUsesBothCards(t *testing.T) {
	small, both, large, _ := twoCards(9468, 16055)
	if both.devices() != "GPU-a,GPU-b" || both.name != "GPU 0 (RTX 3080) + GPU 1 (Tesla T4)" {
		t.Fatalf("devices %q, name %q", both.devices(), both.name)
	}
	knownModel(17862)
	if r, why := choose("big"); r != both {
		t.Errorf("a model too big for one card: option %d (%s), want both cards", r.n, why)
	}
	knownModel(5600)
	if r, _ := choose("big"); r != small {
		t.Errorf("a model that fits the first card: option %d", r.n)
	}
	// The first card answers something else: the second card alone, never both.
	small.inflight.Add(1)
	if r, _ := choose("big"); r != large {
		t.Errorf("first card busy: option %d, want the second card", r.n)
	}
	small.inflight.Add(-1)
	// Both cards answer the big model: neither card is free for another one.
	both.inflight.Add(1)
	if r, why := choose("big"); r == small || r == large {
		t.Errorf("both cards busy: option %d (%s)", r.n, why)
	}
}

func TestJoinPartsNeedsOwnOptions(t *testing.T) {
	routes = []*route{{name: "GPU 0 (A)", uuid: "GPU-a"}, {name: "0+1"}, {name: "CPU", cpu: true}}
	joinParts([]gpu{{"0", "GPU-a", "A"}, {"1", "GPU-b", "B"}})
	if len(routes) != 2 || routes[1].n != 2 || !routes[1].cpu {
		t.Errorf("an option with an unknown GPU must be dropped, got %d options", len(routes))
	}
}
