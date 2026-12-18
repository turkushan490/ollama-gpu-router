package main

// Pinning a request to one route. A client that wants a model on a given GPU
// (a benchmark that compares GPUs, for example) sends the header
//
//	X-Ollama-Route: <GPU UUID> | <option number> | gpu <nvidia-smi index> | cpu
//
// The request then runs on that route only: it is not moved mid-answer, and
// the idle mover leaves the model alone for a while, so the next pinned
// request finds it where it was put.

import (
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"
)

const pinHeader = "X-Ollama-Route"

// pinFor is how long the idle mover leaves a pinned model alone.
const pinFor = 30 * time.Minute

var pinnedAt sync.Map // normName(model) -> time.Time

// pinnedRoute returns the route the client pinned, nil when it did not, or an
// error text when the header names no route.
func pinnedRoute(r *http.Request) (*route, string) {
	v := strings.TrimSpace(r.Header.Get(pinHeader))
	if v == "" || strings.EqualFold(v, "auto") {
		return nil, ""
	}
	if rt := findRoute(v); rt != nil {
		return rt, ""
	}
	return nil, "no route matches " + pinHeader + ": " + strings.ReplaceAll(v, `"`, "")
}

// findRoute matches a UUID, "cpu", an option number ("option 2" or "2") or
// an nvidia-smi index ("gpu 1").
func findRoute(v string) *route {
	low := strings.ToLower(strings.TrimSpace(v))
	for _, rt := range routes {
		if (rt.cpu && low == "cpu") || (rt.uuid != "" && strings.EqualFold(rt.uuid, v)) {
			return rt
		}
	}
	if n, err := strconv.Atoi(strings.TrimSpace(strings.TrimPrefix(low, "option"))); err == nil {
		for _, rt := range routes {
			if rt.n == n {
				return rt
			}
		}
	}
	if strings.HasPrefix(low, "gpu") {
		idx := strings.TrimSpace(strings.TrimPrefix(low, "gpu"))
		for _, rt := range routes {
			if !rt.cpu && strings.HasPrefix(strings.ToLower(rt.name), "gpu "+idx+" ") {
				return rt
			}
		}
	}
	return nil
}

func notePin(model string) {
	if model != "" {
		pinnedAt.Store(normName(model), time.Now())
	}
}

func pinnedLately(name string) bool {
	t, ok := pinnedAt.Load(name)
	return ok && time.Since(t.(time.Time)) < pinFor
}
