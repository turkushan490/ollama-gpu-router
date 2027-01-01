package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"
)

// ollamaWith is an Ollama with one loaded model; a load after an unload puts all of it on the GPU.
type ollamaWith struct {
	sync.Mutex
	loaded, split bool
	vramMB        int // with split: what is on the GPU, 5600 when not set
	ctx, loads    int
	asked         []int // num_ctx of every chat, 0 when not given
	delay         time.Duration
}

func (o *ollamaWith) serve(t *testing.T) string {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			KeepAlive any `json:"keep_alive"`
			Options   struct {
				NumCtx int `json:"num_ctx"`
			} `json:"options"`
		}
		json.NewDecoder(r.Body).Decode(&req)
		o.Lock()
		switch {
		case r.URL.Path == "/api/ps":
			if o.loaded {
				vram := 8000 << 20
				if o.split {
					vram = 5600 << 20
					if o.vramMB > 0 {
						vram = o.vramMB << 20
					}
				}
				fmt.Fprintf(w, `{"models":[{"name":"big","size":%d,"size_vram":%d,"context_length":%d}]}`, 8000<<20, vram, o.ctx)
			} else {
				fmt.Fprint(w, `{"models":[]}`)
			}
			o.Unlock()
			return
		case r.URL.Path == "/api/generate" && req.KeepAlive == float64(0):
			o.loaded = false
			o.Unlock()
			return
		}
		want := req.Options.NumCtx
		if r.URL.Path == "/api/chat" {
			o.asked = append(o.asked, want)
		}
		if want == 0 {
			want = 4096
		}
		if !o.loaded || o.ctx != want {
			o.loaded, o.split, o.ctx = true, false, want
			o.loads++
		}
		word, delay := "whole", time.Millisecond
		if o.split {
			word, delay = "half", o.delay
		}
		o.Unlock()
		for range 30 {
			fmt.Fprintf(w, `{"message":{"role":"assistant","content":" %s"},"done":false}`+"\n", word)
			w.(http.Flusher).Flush()
			select {
			case <-r.Context().Done():
				return
			case <-time.After(delay):
			}
		}
		fmt.Fprintln(w, `{"message":{"role":"assistant","content":""},"done":true,"eval_count":30}`)
	}))
	t.Cleanup(s.Close)
	return s.URL
}

func halfLoaded(t *testing.T, freeMB int) (*route, *ollamaWith) {
	healSettle = 0
	o := &ollamaWith{loaded: true, split: true, ctx: 32768, delay: 200 * time.Millisecond}
	r := gpuWith(1, freeMB)
	r.base = o.serve(t)
	routes = []*route{r}
	knownModel(4500)
	layersAsked.Delete("big:latest")
	return r, o
}

func ask(extra string) string {
	w := httptest.NewRecorder()
	generate(w, httptest.NewRequest("POST", "/api/chat", strings.NewReader(`{"model":"big","messages":[{"role":"user","content":"hi"}]`+extra+`}`)))
	return w.Body.String()
}

const ctx32 = `,"options":{"num_ctx":32768}`

func TestHalfLoadedModelIsMadeWholeBeforeARequest(t *testing.T) {
	r, o := halfLoaded(t, 9400)
	if out := ask(ctx32); strings.Contains(out, "half") || strings.Count(out, "whole") != 30 || o.loads != 1 {
		t.Errorf("not reloaded first (%d loads): %.200s", o.loads, out)
	}
	if r.inflight.Load() != 0 || r.stay.Load() != 0 {
		t.Error("the route still counts as busy")
	}
}

func TestHalfLoadedModelStaysWithoutRoom(t *testing.T) {
	_, o := halfLoaded(t, 7000)
	if out := ask(ctx32); strings.Contains(out, "whole") || o.loads != 0 {
		t.Errorf("reloaded without room: %.200s", out)
	}
}

// Another program took the GPU during the load: the answer goes to the slower GPU.
func TestSqueezedOutModelGoesToTheOtherGPU(t *testing.T) {
	first, o := halfLoaded(t, 1000)
	second := gpuWith(2, 15000)
	second.base = (&ollamaWith{}).serve(t)
	routes = append(routes, second)
	if r := better(first, "big"); r != nil {
		t.Errorf("most of it is on the GPU, yet it moved to option %d", r.n)
	}
	o.vramMB = 200
	if r := better(first, "big"); r != second {
		t.Errorf("better = %v, want the second GPU", r)
	}
	second.inflight.Add(1)
	if r := better(first, "big"); r != nil {
		t.Error("moved onto a GPU that is answering")
	}
}

func TestAskedLayersAreLeftAlone(t *testing.T) {
	_, o := halfLoaded(t, 9400)
	if ask(`,"options":{"num_ctx":32768,"num_gpu":20}`); o.loads != 0 {
		t.Error("the client asked for 20 layers on the GPU")
	}
}

// The GPU gets free during the answer: it goes on, on the whole model, and ends once.
// A second answer on the same half copy moves along, with one load for both.
func TestAnswersGoOnWhenTheGPUGetsFree(t *testing.T) {
	r, o := halfLoaded(t, 6000)
	time.AfterFunc(1500*time.Millisecond, func() { setFree(r, 9400) })
	var wg sync.WaitGroup
	outs := make([]string, 2)
	for i := range outs {
		wg.Add(1)
		go func() { defer wg.Done(); outs[i] = ask(ctx32) }()
	}
	wg.Wait()
	for _, out := range outs {
		if h, w := strings.Index(out, "half"), strings.Index(out, "whole"); h < 0 || w < h || strings.Count(out, `"done":true`) != 1 {
			t.Errorf("want half, then whole, one end: %.300s", out)
		}
	}
	if o.loads != 1 {
		t.Errorf("%d loads, want 1", o.loads)
	}
	if r.inflight.Load() != 0 || r.stay.Load() != 0 {
		t.Error("the route still counts as busy")
	}
}

// An answer that can not move (a fixed output format) is never cut off.
func TestFixedAnswerIsNotCutOff(t *testing.T) {
	r, o := halfLoaded(t, 6000)
	o.delay = 50 * time.Millisecond
	time.AfterFunc(300*time.Millisecond, func() { setFree(r, 9400) })
	if out := ask(ctx32 + `,"format":"json"`); strings.Contains(out, "whole") || strings.Count(out, "half") != 30 {
		t.Errorf("cut off: %.200s", out)
	}
}

func TestIdleHalfLoadedModelIsMadeWhole(t *testing.T) {
	_, o := halfLoaded(t, 9400)
	moveOneIdle(map[string]time.Time{})
	if !o.loaded || o.split || o.ctx != 32768 || o.loads != 1 {
		t.Errorf("loaded %v split %v ctx %d loads %d", o.loaded, o.split, o.ctx, o.loads)
	}
	moveOneIdle(map[string]time.Time{})
	if o.loads != 1 {
		t.Error("loaded again for nothing")
	}
}

func TestSmallerContextUsesTheLoadedOne(t *testing.T) {
	_, o := halfLoaded(t, 9400)
	o.split = false
	ask("")
	ask(`,"options":{"num_ctx":8192}`)
	ask(ctx32)
	if o.loads != 0 {
		t.Errorf("%d loads for side questions, want 0 (asked %v)", o.loads, o.asked)
	}
	if ask(`,"options":{"num_ctx":65536}`); o.loads != 1 || o.ctx != 65536 {
		t.Errorf("a bigger context must load: %d loads, ctx %d", o.loads, o.ctx)
	}
}
