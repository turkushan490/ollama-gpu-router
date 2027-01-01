package main

// Making a half-loaded model whole. Ollama decides once, when it loads a model, how
// many layers go on the GPU. When another program (a picture or video job, say) held
// part of the GPU at that moment, the rest of the model runs on the CPU, many times
// slower, and it stays that way for as long as the model is used, also when the GPU is
// empty a minute later. Here such a copy is loaded again as soon as all of it fits:
// before a request, between requests, and during an answer (the answer continues on
// the reloaded model).

import (
	"context"
	"log"
	"sync"
	"time"
)

const (
	healMarginMB = 512             // room above the size Ollama lists, which counts the context already
	healAgain    = 3 * time.Minute // after a try, so a GPU that fills up again does not cause load after load
)

// healWait is how long a reload waits for the other answers on the route to leave.
var healWait = 30 * time.Second

// layersAsked remembers models a client gave a number of GPU layers (num_gpu): partly
// on the CPU is what it asked for.
var layersAsked sync.Map

func noteLayers(model string, req map[string]any) {
	o, _ := req["options"].(map[string]any)
	if n, ok := o["num_gpu"].(float64); ok && n >= 0 && n < 99 {
		layersAsked.Store(normName(model), true)
	} else {
		layersAsked.Delete(normName(model))
	}
}

func copyOn(r *route, model string) (psModel, bool) {
	for _, m := range psOf(r) {
		if normName(m.Name) == normName(model) {
			return m, true
		}
	}
	return psModel{}, false
}

func isSplit(m psModel) bool { return m.Size > 0 && m.SizeVRAM < m.Size*98/100 }

// healable reports whether the model's copy on this GPU is partly on the CPU while the
// GPU has had room for all of it for the whole stable window.
func (r *route) healable(model string) bool {
	if r.cpu || r.base == "" || r.stay.Load() > 0 {
		return false
	}
	if _, asked := layersAsked.Load(normName(model)); asked {
		return false
	}
	if t, ok := r.healed.Load(normName(model)); ok && time.Since(t.(time.Time)) < healAgain {
		return false
	}
	m, ok := copyOn(r, model)
	if !ok || !isSplit(m) {
		return false
	}
	fits, _ := r.fits(int(m.Size>>20)+healMarginMB, true)
	return fits
}

// squeezedOut reports whether the model is loaded here with almost nothing on the GPU.
func (r *route) squeezedOut(model string) bool {
	if r.cpu || r.base == "" {
		return false
	}
	if _, asked := layersAsked.Load(normName(model)); asked {
		return false
	}
	m, ok := copyOn(r, model)
	return ok && m.Size > 0 && m.SizeVRAM < m.Size/10
}

// heal unloads a half-loaded copy, so the request that follows loads it whole. Requests
// that come in meanwhile wait here. Call it before counting the request as in flight.
func (r *route) heal(model string) bool {
	r.healMu.Lock()
	defer r.healMu.Unlock()
	if !r.healable(model) {
		return false
	}
	r.healed.Store(normName(model), time.Now())
	// The other answers on this copy see the same and leave it too.
	for end := time.Now().Add(healWait); r.inflight.Load() > 0; time.Sleep(50 * time.Millisecond) {
		if time.Now().After(end) {
			log.Printf("option %d %s: %s is partly on the CPU, but another answer still uses it", r.n, r.name, model)
			return false
		}
	}
	log.Printf("option %d %s: %s was partly on the CPU and fits now, loading it again", r.n, r.name, model)
	post(context.Background(), r.base+"/api/generate", mustJSON(map[string]any{"model": model, "keep_alive": 0}))
	for end := time.Now().Add(20 * time.Second); time.Now().Before(end); time.Sleep(100 * time.Millisecond) {
		if _, there := copyOn(r, model); !there {
			break
		}
	}
	time.Sleep(healSettle) // the driver frees the memory just after Ollama lets go
	return true
}

var healSettle = time.Second

// keepContext gives a request without a context size, or with a smaller one, the size
// the model is loaded with. Ollama loads the whole model again for every other size, so
// a chat and its short side questions kept reloading each other's model. A copy partly
// on the CPU is left out: a smaller context can make that one fit.
func keepContext(r *route, model string, up map[string]any) {
	if r.cpu {
		return
	}
	m, ok := copyOn(r, model)
	if !ok || m.ContextLength <= 0 || isSplit(m) {
		return
	}
	o, _ := up["options"].(map[string]any)
	if n, ok := o["num_ctx"].(float64); ok && int(n) >= m.ContextLength {
		return
	}
	if o = clone(o); o == nil {
		o = map[string]any{}
	}
	o["num_ctx"] = m.ContextLength
	up["options"] = o
}
