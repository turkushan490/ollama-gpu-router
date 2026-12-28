package main

// Moving idle models up. A model that was loaded on a lower route (the second
// GPU or the CPU) because the first GPU was busy stays there until it unloads.
// The idle mover looks every few seconds: when a higher GPU route has been free
// for the stable window with room for the whole model, and nothing is running
// on the model's route, it loads the model there (same context and keep-alive)
// and unloads the old copy. The next request then lands on the faster GPU
// without waiting for a load.

import (
	"context"
	"encoding/json"
	"log"
	"net/http"
	"sync"
	"time"
)

var idleMove = env("ROUTER_IDLE_MOVE", "true") != "false"

// cpuAsked remembers models a client asked to run on the CPU (num_gpu 0): never moved up.
var cpuAsked sync.Map

type psModel struct {
	Name          string `json:"name"`
	Size          int64  `json:"size"`
	SizeVRAM      int64  `json:"size_vram"`
	ExpiresAt     string `json:"expires_at"`
	ContextLength int    `json:"context_length"`
}

func psOf(r *route) []psModel {
	var ps struct {
		Models []psModel `json:"models"`
	}
	if getJSON(r.base+"/api/ps", &ps) != nil {
		return nil
	}
	if !r.cpu {
		for _, m := range ps.Models {
			measure(m)
		}
	}
	return ps.Models
}

type moveNote struct {
	At    time.Time `json:"at"`
	Model string    `json:"model"`
	From  string    `json:"from"`
	To    string    `json:"to"`
	OK    bool      `json:"ok"`
	Why   string    `json:"why,omitempty"`
}

var moves = struct {
	sync.Mutex
	list []moveNote
}{}

func noteMove(n moveNote) {
	moves.Lock()
	defer moves.Unlock()
	moves.list = append(moves.list, n)
	if len(moves.list) > 20 {
		moves.list = moves.list[len(moves.list)-20:]
	}
}

// keepAliveLeft is what is left of a loaded model's keep-alive, as Ollama accepts it.
func keepAliveLeft(m psModel) any {
	t, err := time.Parse(time.RFC3339Nano, m.ExpiresAt)
	if err != nil {
		return "5m"
	}
	left := time.Until(t)
	if left > 365*24*time.Hour {
		return -1
	}
	if left < time.Minute {
		left = time.Minute
	}
	return left.Round(time.Second).String()
}

func idleMover() {
	failed := map[string]time.Time{}
	for {
		time.Sleep(5 * time.Second)
		if !idleMove {
			continue
		}
		moveOneIdle(failed)
	}
}

// moveOneIdle moves at most one model per look (one load at a time).
func moveOneIdle(failed map[string]time.Time) {
	for _, from := range routes {
		if from.inflight.Load() > 0 {
			continue
		}
		for _, m := range psOf(from) {
			name := normName(m.Name)
			if from.cpu {
				if _, asked := cpuAsked.Load(name); asked {
					continue
				}
			}
			if pinnedLately(name) {
				continue
			}
			if t, ok := failed[name+"@"+from.base]; ok && time.Since(t) < 10*time.Minute {
				continue
			}
			to := better(from, m.Name)
			if to == nil || to.inflight.Load() > 0 || to.rivalLoaded(from) {
				continue
			}
			ok, why := moveIdle(m, from, to)
			noteMove(moveNote{At: time.Now(), Model: m.Name, From: from.name, To: to.name, OK: ok, Why: why})
			if ok {
				log.Printf("idle %s: moved from option %d %s to option %d %s", m.Name, from.n, from.name, to.n, to.name)
				delete(failed, name+"@"+from.base)
			} else {
				log.Printf("idle %s: could not move from option %d to option %d: %s", m.Name, from.n, to.n, why)
				failed[name+"@"+from.base] = time.Now()
			}
			return
		}
	}
}

func moveIdle(m psModel, from, to *route) (bool, string) {
	req := map[string]any{"model": m.Name, "keep_alive": keepAliveLeft(m)}
	if m.ContextLength > 0 {
		req["options"] = map[string]any{"num_ctx": m.ContextLength}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()
	if from == to {
		to.heal(m.Name)
	}
	to.inflight.Add(1)
	if from.inflight.Load() == 0 {
		to.makeRoom() // the old copy first when both routes use the same GPU
	}
	resp, err := postJSON(ctx, to.base+"/api/generate", req)
	to.inflight.Add(-1)
	if err != nil {
		return false, "load failed: " + err.Error()
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return false, "load failed: " + resp.Status
	}
	// Loaded on the higher route; drop the old copy unless a request started on it meanwhile.
	if from != to && from.inflight.Load() == 0 {
		post(context.Background(), from.base+"/api/generate", mustJSON(map[string]any{"model": m.Name, "keep_alive": 0}))
	}
	for _, x := range psOf(to) {
		if normName(x.Name) == normName(m.Name) {
			if !to.cpu && x.SizeVRAM < x.Size*98/100 {
				return true, "loaded, but partly on the CPU"
			}
			return true, ""
		}
	}
	return false, "not listed on the new route after loading"
}

// routerStatus answers GET /router/status: each route with its loaded models and the last idle moves.
func routerStatus(w http.ResponseWriter) {
	type rs struct {
		Option   int       `json:"option"`
		Name     string    `json:"name"`
		CPU      bool      `json:"cpu"`
		UUID     string    `json:"uuid,omitempty"`
		Inflight int64     `json:"inflight"`
		FreeMB   int       `json:"free_mb"`
		Models   []psModel `json:"models"`
	}
	out := []rs{}
	for _, r := range routes {
		x := rs{Option: r.n, Name: r.name, CPU: r.cpu, UUID: r.uuid, Inflight: r.inflight.Load(), FreeMB: -1, Models: psOf(r)}
		if x.Models == nil {
			x.Models = []psModel{}
		}
		if !r.cpu {
			x.FreeMB = r.minFree()
		}
		out = append(out, x)
	}
	moves.Lock()
	mv := append([]moveNote{}, moves.list...)
	moves.Unlock()
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]any{"routes": out, "moves": mv, "idle_move": idleMove})
}
