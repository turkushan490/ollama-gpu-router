// ollama-gpu-router: one public Ollama endpoint in front of two Ollama
// instances, one per GPU. Requests use the fast GPU when it has been free for
// a while, otherwise the fallback GPU (or the CPU for models too big for it).
// A streamed answer that started on the fallback moves to the fast GPU as soon
// as that one becomes free, and continues where it stopped.
package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

var (
	listen    = flag.String("listen", "0.0.0.0:11434", "public address")
	fastURL   = flag.String("fast", "http://127.0.0.1:11435", "Ollama instance on the fast GPU")
	slowURL   = flag.String("slow", "http://127.0.0.1:11436", "Ollama instance on the fallback GPU")
	fastGPU   = flag.String("fast-gpu", "0", "nvidia-smi index or UUID of the fast GPU")
	fastName  = flag.String("fast-name", "fast-gpu", "name of the fast GPU in logs")
	slowName  = flag.String("slow-name", "slow-gpu", "name of the fallback GPU in logs")
	stableSec = flag.Int("stable", 15, "seconds the fast GPU must stay free before it is used")
	busyPct   = flag.Int("busy", 20, "load (%) of other programs on the fast GPU that counts as busy")
	slowMaxGB = flag.Float64("slow-max-gb", 6, "models up to this size use the fallback GPU, bigger ones the CPU")
	marginMB  = flag.Int("margin-mb", 1024, "VRAM needed on top of the model file size")
)

var (
	fastInflight atomic.Int64
	httpc        = &http.Client{}
)

// ---------- fast GPU monitor ----------

type sample struct {
	t      time.Time
	freeMB int
	busy   bool
	why    string
}

type monitor struct {
	mu   sync.Mutex
	hist []sample
}

var mon = &monitor{}

func (m *monitor) run() {
	for {
		m.add(m.poll())
		time.Sleep(time.Second)
	}
}

func (m *monitor) poll() sample {
	now := time.Now()
	out, err := exec.Command("nvidia-smi", "-i", *fastGPU,
		"--query-gpu=memory.total,memory.used,utilization.gpu,utilization.encoder,utilization.decoder",
		"--format=csv,noheader,nounits").Output()
	if err != nil {
		return sample{now, 0, true, "nvidia-smi failed"}
	}
	f := strings.Split(strings.TrimSpace(string(out)), ",")
	v := make([]int, 5)
	for i := 0; i < 5 && i < len(f); i++ {
		v[i], _ = strconv.Atoi(strings.TrimSpace(f[i]))
	}
	ours := ourVRAM(*fastURL)
	foreign := v[1] - ours
	if foreign < 0 {
		foreign = 0
	}
	s := sample{t: now, freeMB: v[0] - foreign}
	switch {
	case v[3] > *busyPct || v[4] > *busyPct:
		s.busy, s.why = true, fmt.Sprintf("video engine busy (enc %d%%, dec %d%%)", v[3], v[4])
	case fastInflight.Load() == 0 && v[2] > *busyPct:
		s.busy, s.why = true, fmt.Sprintf("other program at %d%%", v[2])
	}
	return s
}

func (m *monitor) add(s sample) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.hist = append(m.hist, s)
	keep := time.Now().Add(-time.Duration(*stableSec+5) * time.Second)
	i := 0
	for i < len(m.hist)-1 && m.hist[i].t.Before(keep) {
		i++
	}
	m.hist = m.hist[i:]
}

// usable reports whether the fast GPU has been free, with needMB of VRAM,
// for the whole stable window.
func (m *monitor) usable(needMB int) (bool, string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	cut := time.Now().Add(-time.Duration(*stableSec) * time.Second)
	if len(m.hist) == 0 || m.hist[0].t.After(cut) {
		return false, "still measuring"
	}
	for _, s := range m.hist {
		if s.t.Before(cut) {
			continue
		}
		if s.busy {
			return false, s.why
		}
		if s.freeMB < needMB {
			return false, fmt.Sprintf("%d MB free, model needs %d MB", s.freeMB, needMB)
		}
	}
	return true, ""
}

func ourVRAM(base string) int {
	var ps struct {
		Models []struct {
			SizeVRAM int64 `json:"size_vram"`
		} `json:"models"`
	}
	if getJSON(base+"/api/ps", &ps) != nil {
		return 0
	}
	var n int64
	for _, m := range ps.Models {
		n += m.SizeVRAM
	}
	return int(n >> 20)
}

// ---------- model sizes ----------

var sizes = struct {
	sync.Mutex
	mb   map[string]int
	when time.Time
}{mb: map[string]int{}}

func normName(n string) string {
	if !strings.Contains(n, ":") {
		n += ":latest"
	}
	return strings.ToLower(n)
}

func modelMB(name string) int {
	sizes.Lock()
	defer sizes.Unlock()
	n := normName(name)
	if mb, ok := sizes.mb[n]; ok && time.Since(sizes.when) < 5*time.Minute {
		return mb
	}
	var tags struct {
		Models []struct {
			Name string `json:"name"`
			Size int64  `json:"size"`
		} `json:"models"`
	}
	if getJSON(*fastURL+"/api/tags", &tags) == nil {
		sizes.mb = map[string]int{}
		for _, m := range tags.Models {
			sizes.mb[normName(m.Name)] = int(m.Size >> 20)
		}
		sizes.when = time.Now()
	}
	return sizes.mb[n]
}

func invalidateSizes() {
	sizes.Lock()
	sizes.when = time.Time{}
	sizes.Unlock()
}

// ---------- routing ----------

type target struct {
	name string
	base string
	fast bool
	cpu  bool
}

func needMB(model string) int {
	return modelMB(model)*11/10 + *marginMB
}

func choose(model string) (target, string) {
	size := modelMB(model)
	ok, why := mon.usable(needMB(model))
	if ok || size == 0 {
		return target{*fastName, *fastURL, true, false}, "free"
	}
	if float64(size) <= *slowMaxGB*1024 {
		return target{*slowName, *slowURL, false, false}, why
	}
	return target{"CPU", *slowURL, false, true}, why + ", too big for " + *slowName
}

func proxyTo(base string) *httputil.ReverseProxy {
	u, _ := url.Parse(base)
	p := httputil.NewSingleHostReverseProxy(u)
	p.FlushInterval = -1
	return p
}

var fastProxy, slowProxy *httputil.ReverseProxy

func main() {
	flag.Parse()
	fastProxy, slowProxy = proxyTo(*fastURL), proxyTo(*slowURL)
	go mon.run()
	http.HandleFunc("/", handle)
	log.Printf("router on %s: %s=%s, %s=%s, fast GPU %s", *listen, *fastName, *fastURL, *slowName, *slowURL, *fastGPU)
	log.Fatal(http.ListenAndServe(*listen, nil))
}

func handle(w http.ResponseWriter, r *http.Request) {
	switch r.URL.Path {
	case "/api/chat", "/api/generate":
		generate(w, r)
	case "/v1/chat/completions", "/v1/completions", "/api/embed", "/api/embeddings", "/v1/embeddings":
		routed(w, r)
	case "/api/ps":
		mergePS(w)
	default:
		switch r.URL.Path {
		case "/api/pull", "/api/create", "/api/delete", "/api/copy":
			defer invalidateSizes()
		}
		fastProxy.ServeHTTP(w, r)
	}
}

// routed sends a whole request to one instance, chosen at the start.
func routed(w http.ResponseWriter, r *http.Request) {
	body, err := io.ReadAll(r.Body)
	if err != nil {
		http.Error(w, err.Error(), 400)
		return
	}
	var req map[string]any
	_ = json.Unmarshal(body, &req)
	model, _ := req["model"].(string)
	t, why := choose(model)
	if t.cpu && strings.HasPrefix(r.URL.Path, "/api/") {
		setOpt(req, "num_gpu", 0)
		body, _ = json.Marshal(req)
	}
	log.Printf("%s %s -> %s (%s)", r.URL.Path, model, t.name, why)
	r.Body = io.NopCloser(bytes.NewReader(body))
	r.ContentLength = int64(len(body))
	if t.fast {
		fastInflight.Add(1)
		defer fastInflight.Add(-1)
		fastProxy.ServeHTTP(w, r)
	} else {
		slowProxy.ServeHTTP(w, r)
	}
}

func mergePS(w http.ResponseWriter) {
	var all []any
	for _, b := range []string{*fastURL, *slowURL} {
		var ps struct {
			Models []any `json:"models"`
		}
		if getJSON(b+"/api/ps", &ps) == nil {
			all = append(all, ps.Models...)
		}
	}
	if all == nil {
		all = []any{}
	}
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]any{"models": all})
}

// ---------- /api/chat and /api/generate with mid-answer switching ----------

type acc struct {
	content, thinking strings.Builder
	tokens            int
	toolCalls         []any
	last              map[string]any
}

func (a *acc) addChat(c map[string]any) {
	msg, _ := c["message"].(map[string]any)
	s, _ := msg["content"].(string)
	t, _ := msg["thinking"].(string)
	a.add(s, t)
	if tc, ok := msg["tool_calls"].([]any); ok {
		a.toolCalls = append(a.toolCalls, tc...)
	}
}

func (a *acc) addGen(c map[string]any) {
	s, _ := c["response"].(string)
	t, _ := c["thinking"].(string)
	a.add(s, t)
}

func (a *acc) add(s, t string) {
	a.content.WriteString(s)
	a.thinking.WriteString(t)
	if s != "" || t != "" {
		a.tokens++
	}
}

func generate(w http.ResponseWriter, r *http.Request) {
	isChat := r.URL.Path == "/api/chat"
	body, err := io.ReadAll(r.Body)
	if err != nil {
		http.Error(w, err.Error(), 400)
		return
	}
	var req map[string]any
	if err := json.Unmarshal(body, &req); err != nil {
		http.Error(w, `{"error":"invalid JSON"}`, 400)
		return
	}
	model, _ := req["model"].(string)
	msgs, _ := req["messages"].([]any)
	prompt, _ := req["prompt"].(string)
	empty := (isChat && len(msgs) == 0) || (!isChat && prompt == "")

	// Unload requests go to both instances, so the model leaves every GPU.
	if empty && isZero(req["keep_alive"]) {
		post(context.Background(), *slowURL+r.URL.Path, body)
		r.Body = io.NopCloser(bytes.NewReader(body))
		fastProxy.ServeHTTP(w, r)
		return
	}

	// The client asked for CPU only (num_gpu 0): respect that, never move it.
	clientCPU := false
	if o, ok := req["options"].(map[string]any); ok {
		if n, ok := o["num_gpu"].(float64); ok && n == 0 {
			clientCPU = true
		}
	}
	var t target
	var why string
	if clientCPU {
		t, why = target{"CPU", *slowURL, false, true}, "client asked for CPU"
	} else {
		t, why = choose(model)
	}
	log.Printf("%s %s -> %s (%s)", r.URL.Path, model, t.name, why)
	clientStream := req["stream"] != false

	up := clone(req)
	up["stream"] = true
	if t.cpu {
		setOpt(up, "num_gpu", 0)
	}
	// Tool requests may move too, as long as no tool call was written yet.
	canSwitch := !t.fast && !clientCPU && !empty && !set(req["format"]) &&
		!set(req["raw"]) && !set(req["suffix"]) && !set(req["context"]) && !set(req["template"])
	if !t.fast && !clientCPU && !canSwitch {
		log.Printf("%s %s: this answer stays on %s (format/raw/suffix/context/template set)", r.URL.Path, model, t.name)
	}

	ctx1, cancel1 := context.WithCancel(r.Context())
	defer cancel1()
	if t.fast {
		fastInflight.Add(1)
		defer fastInflight.Add(-1)
	}
	resp, err := postJSON(ctx1, t.base+r.URL.Path, up)
	if err != nil {
		http.Error(w, `{"error":"backend unavailable"}`, 502)
		return
	}
	if resp.StatusCode != 200 {
		copyResp(w, resp)
		return
	}

	out := newWriter(w, clientStream)
	a := &acc{}
	need := needMB(model)
	lastCheck := time.Now()
	lastWhy := why
	rd := bufio.NewReaderSize(resp.Body, 1<<16)
	for {
		line, err := rd.ReadBytes('\n')
		if len(bytes.TrimSpace(line)) > 0 {
			var c map[string]any
			if json.Unmarshal(line, &c) != nil {
				break
			}
			if isChat {
				a.addChat(c)
			} else {
				a.addGen(c)
			}
			a.last = c
			out.line(line)
			if c["done"] == true || c["error"] != nil {
				out.finish(a, isChat)
				resp.Body.Close()
				return
			}
			if canSwitch && len(a.toolCalls) == 0 && time.Since(lastCheck) >= time.Second {
				lastCheck = time.Now()
				// Switch before anything was written, or once the visible answer has
				// started (not in the middle of the thinking part).
				if a.tokens == 0 || a.content.Len() > 0 {
					ok, why := mon.usable(need)
					if !ok && why != lastWhy {
						log.Printf("%s %s: staying on %s (%s)", r.URL.Path, model, t.name, why)
						lastWhy = why
					}
					if ok {
						cancel1()
						resp.Body.Close()
						continueOnFast(r, isChat, req, a, out, t)
						return
					}
				}
			}
		}
		if err != nil {
			break
		}
	}
	resp.Body.Close()
	out.finish(a, isChat)
}

func continueOnFast(r *http.Request, isChat bool, req map[string]any, a *acc, out *writer, from target) {
	model, _ := req["model"].(string)
	go post(context.Background(), *slowURL+"/api/generate", mustJSON(map[string]any{"model": model, "keep_alive": 0}))
	fastInflight.Add(1)
	defer fastInflight.Add(-1)

	var path string
	var up map[string]any
	convert := false
	prev := a.tokens
	if a.tokens == 0 {
		path, up = r.URL.Path, clone(req)
	} else {
		path, up = "/api/chat", clone(req)
		var msgs []any
		if isChat {
			msgs, _ = req["messages"].([]any)
			msgs = append([]any{}, msgs...)
		} else {
			convert = true
			if s, _ := req["system"].(string); s != "" {
				msgs = append(msgs, map[string]any{"role": "system", "content": s})
			}
			u := map[string]any{"role": "user", "content": req["prompt"]}
			if im, ok := req["images"]; ok {
				u["images"] = im
			}
			msgs = append(msgs, u)
			for _, k := range []string{"prompt", "system", "images", "template"} {
				delete(up, k)
			}
		}
		up["messages"] = append(msgs, map[string]any{"role": "assistant", "content": a.content.String()})
		if a.thinking.Len() > 0 {
			up["think"] = false
		}
		if o, ok := up["options"].(map[string]any); ok {
			if n, ok := o["num_predict"].(float64); ok && n > 0 {
				o["num_predict"] = max(1, int(n)-a.tokens)
			}
		}
	}
	up["stream"] = true
	if o, ok := up["options"].(map[string]any); ok && from.cpu {
		delete(o, "num_gpu")
	}
	log.Printf("%s %s: %s became free, moving to it after %d tokens", path, model, *fastName, a.tokens)

	resp, err := postJSON(r.Context(), *fastURL+path, up)
	if err != nil || resp.StatusCode != 200 {
		if resp != nil {
			resp.Body.Close()
		}
		log.Printf("switch to %s failed: %v", *fastName, err)
		out.finish(a, isChat)
		return
	}
	defer resp.Body.Close()
	rd := bufio.NewReaderSize(resp.Body, 1<<16)
	for {
		line, err := rd.ReadBytes('\n')
		if len(bytes.TrimSpace(line)) > 0 {
			var c map[string]any
			if json.Unmarshal(line, &c) != nil {
				break
			}
			if convert {
				line = chatLineToGen(line)
				c = nil
				json.Unmarshal(line, &c)
				a.addGen(c)
			} else if path == "/api/chat" {
				a.addChat(c)
			} else {
				a.addGen(c)
			}
			if c["done"] == true && prev > 0 {
				// Count the tokens written before the switch as well.
				n, _ := c["eval_count"].(float64)
				c["eval_count"] = int(n) + prev
				line = withField(line, "eval_count", int(n)+prev)
			}
			a.last = c
			out.line(line)
			if c["done"] == true || c["error"] != nil {
				break
			}
		}
		if err != nil {
			break
		}
	}
	out.finish(a, isChat)
}

// withField sets one top-level field of a JSON line, keeping other bytes as they are.
func withField(line []byte, k string, v any) []byte {
	var m map[string]json.RawMessage
	if json.Unmarshal(line, &m) != nil {
		return line
	}
	m[k] = mustJSON(v)
	return append(mustJSON(m), '\n')
}

// chatLineToGen turns one /api/chat stream line into an /api/generate line.
// It works on the raw JSON so text bytes pass through unchanged.
func chatLineToGen(line []byte) []byte {
	var c map[string]json.RawMessage
	if json.Unmarshal(line, &c) != nil {
		return line
	}
	var msg map[string]json.RawMessage
	json.Unmarshal(c["message"], &msg)
	g := map[string]json.RawMessage{"response": json.RawMessage(`""`)}
	if v, ok := msg["content"]; ok {
		g["response"] = v
	}
	if v, ok := msg["thinking"]; ok && string(v) != `""` {
		g["thinking"] = v
	}
	for _, k := range []string{"model", "created_at", "done", "error", "done_reason", "total_duration",
		"load_duration", "prompt_eval_count", "prompt_eval_duration", "eval_count", "eval_duration"} {
		if v, ok := c[k]; ok {
			g[k] = v
		}
	}
	return append(mustJSON(g), '\n')
}

// writer streams NDJSON lines to the client, or, for non-streaming clients,
// sends one combined JSON answer at the end.
type writer struct {
	w      http.ResponseWriter
	stream bool
	done   bool
}

func newWriter(w http.ResponseWriter, stream bool) *writer {
	if stream {
		w.Header().Set("Content-Type", "application/x-ndjson")
	} else {
		w.Header().Set("Content-Type", "application/json; charset=utf-8")
	}
	return &writer{w: w, stream: stream}
}

func (o *writer) line(b []byte) {
	if !o.stream || o.done {
		return
	}
	o.w.Write(b)
	if f, ok := o.w.(http.Flusher); ok {
		f.Flush()
	}
}

func (o *writer) finish(a *acc, isChat bool) {
	if o.done {
		return
	}
	o.done = true
	if o.stream {
		return
	}
	final := a.last
	if final == nil {
		final = map[string]any{"error": "no answer from backend"}
	}
	if e, ok := final["error"]; ok {
		o.w.WriteHeader(500)
		json.NewEncoder(o.w).Encode(map[string]any{"error": e})
		return
	}
	final = clone(final)
	if isChat {
		msg := map[string]any{"role": "assistant", "content": a.content.String()}
		if a.thinking.Len() > 0 {
			msg["thinking"] = a.thinking.String()
		}
		if len(a.toolCalls) > 0 {
			msg["tool_calls"] = a.toolCalls
		}
		final["message"] = msg
	} else {
		final["response"] = a.content.String()
		if a.thinking.Len() > 0 {
			final["thinking"] = a.thinking.String()
		}
		delete(final, "message")
	}
	json.NewEncoder(o.w).Encode(final)
}

// ---------- helpers ----------

func clone(m map[string]any) map[string]any {
	var c map[string]any
	json.Unmarshal(mustJSON(m), &c)
	return c
}

func mustJSON(v any) []byte {
	b, _ := json.Marshal(v)
	return b
}

func setOpt(req map[string]any, k string, v any) {
	o, ok := req["options"].(map[string]any)
	if !ok {
		o = map[string]any{}
		req["options"] = o
	}
	o[k] = v
}

// set reports whether a request field is present with a meaningful value.
func set(v any) bool {
	switch x := v.(type) {
	case nil:
		return false
	case string:
		return x != ""
	case bool:
		return x
	case []any:
		return len(x) > 0
	case map[string]any:
		return len(x) > 0
	}
	return true
}

func isZero(v any) bool {
	switch x := v.(type) {
	case float64:
		return x == 0
	case string:
		return x == "0" || x == "0s" || x == "0m"
	}
	return false
}

func postJSON(ctx context.Context, u string, v any) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, "POST", u, bytes.NewReader(mustJSON(v)))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	return httpc.Do(req)
}

func post(ctx context.Context, u string, body []byte) {
	req, err := http.NewRequestWithContext(ctx, "POST", u, bytes.NewReader(body))
	if err != nil {
		return
	}
	req.Header.Set("Content-Type", "application/json")
	if resp, err := httpc.Do(req); err == nil {
		io.Copy(io.Discard, resp.Body)
		resp.Body.Close()
	}
}

func getJSON(u string, v any) error {
	c := http.Client{Timeout: 3 * time.Second}
	resp, err := c.Get(u)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	return json.NewDecoder(resp.Body).Decode(v)
}

func copyResp(w http.ResponseWriter, resp *http.Response) {
	defer resp.Body.Close()
	for k, v := range resp.Header {
		w.Header()[k] = v
	}
	w.WriteHeader(resp.StatusCode)
	io.Copy(w, resp.Body)
}
