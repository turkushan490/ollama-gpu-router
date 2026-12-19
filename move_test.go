package main

import (
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// fakeOllama answers /api/chat with 30 words from its own name, one per delay, after
// the given silence. asked counts the chats.
func fakeOllama(t *testing.T, word string, silence, delay time.Duration) (string, *atomic.Int32) {
	asked := &atomic.Int32{}
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/chat" {
			fmt.Fprint(w, `{"models":[]}`)
			return
		}
		asked.Add(1)
		io.Copy(io.Discard, r.Body)
		select {
		case <-r.Context().Done():
			return
		case <-time.After(silence):
		}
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
	return s.URL, asked
}

func setFree(r *route, mb int) {
	h := gpuWith(r.n, mb).hist
	r.mu.Lock()
	r.hist = h
	r.mu.Unlock()
}

func askBig() string {
	w := httptest.NewRecorder()
	generate(w, httptest.NewRequest("POST", "/api/chat", strings.NewReader(`{"model":"big","messages":[{"role":"user","content":"hi"}]}`)))
	return w.Body.String()
}

// CPU first, then the second GPU becomes free, then the first one: the answer follows.
func TestAnswerMovesUpTwice(t *testing.T) {
	first, second, cpu := gpuWith(1, 500), gpuWith(2, 500), &route{n: 3, cpu: true}
	first.base, _ = fakeOllama(t, "first", 0, time.Millisecond)
	second.base, _ = fakeOllama(t, "second", 0, 200*time.Millisecond)
	cpu.base, _ = fakeOllama(t, "cpu", 0, 200*time.Millisecond)
	routes = []*route{first, second, cpu}
	knownModel(5600)
	time.AfterFunc(1500*time.Millisecond, func() { setFree(second, 15000) })
	time.AfterFunc(4*time.Second, func() { setFree(first, 9400) })
	out := askBig()
	i, j, k := strings.Index(out, "cpu"), strings.Index(out, "second"), strings.Index(out, "first")
	if i < 0 || j < i || k < j {
		t.Errorf("want cpu, second, first in that order, got %d %d %d", i, j, k)
	}
	if strings.Count(out, `"done":true`) != 1 {
		t.Error("the answer must end exactly once")
	}
	if first.inflight.Load()+second.inflight.Load()+cpu.inflight.Load() != 0 {
		t.Error("a route still counts as busy")
	}
}

// The first GPU becomes free while the second one still reads the prompt.
func TestMovesBeforeTheFirstWord(t *testing.T) {
	first, second := gpuWith(1, 500), gpuWith(2, 15000)
	first.base, _ = fakeOllama(t, "first", 0, time.Millisecond)
	second.base, _ = fakeOllama(t, "second", 20*time.Second, time.Millisecond)
	routes = []*route{first, second}
	knownModel(5600)
	time.AfterFunc(500*time.Millisecond, func() { setFree(first, 9400) })
	start := time.Now()
	out := askBig()
	if !strings.Contains(out, "first") || strings.Contains(out, "second") || time.Since(start) > 10*time.Second {
		t.Errorf("did not move after %s: %.200s", time.Since(start), out)
	}
}

// A big model answers on the second card; the first card becomes free: use both.
func TestAnswerMovesToBothCards(t *testing.T) {
	small, both, large, cpu := twoCards(9468, 16055)
	small.base, _ = fakeOllama(t, "small", 0, time.Millisecond)
	both.base, _ = fakeOllama(t, "both", 0, time.Millisecond)
	large.base, _ = fakeOllama(t, "large", 0, 200*time.Millisecond)
	cpu.base, _ = fakeOllama(t, "cpu", 0, time.Millisecond)
	setFree(both, 25500)
	small.inflight.Add(1) // the first card answers something else
	knownModel(17862)
	time.AfterFunc(1500*time.Millisecond, func() { small.inflight.Add(-1) })
	out := askBig()
	if i, j := strings.Index(out, "large"), strings.Index(out, "both"); i < 0 || j < i {
		t.Errorf("want large, then both, got %d %d", i, j)
	}
}
