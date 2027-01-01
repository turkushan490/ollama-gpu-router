// ollama-gpu-router: one Ollama endpoint for a machine with several GPUs.
//
// It starts one "ollama serve" per route (one GPU each, or the CPU) and listens
// on the normal Ollama port. Routes are tried in the order given: a request
// uses the first GPU that has been free long enough with room for the model,
// then a GPU that can hold part of it, then the CPU. A streamed answer moves
// to a higher route as soon as one becomes free, and continues where it
// stopped.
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
	"os"
	"os/exec"
	"os/signal"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
)

func env(k, def string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return def
}

func envInt(k string, def int) int {
	if n, err := strconv.Atoi(os.Getenv(k)); err == nil {
		return n
	}
	return def
}

func envFloat(k string, def float64) float64 {
	if n, err := strconv.ParseFloat(os.Getenv(k), 64); err == nil {
		return n
	}
	return def
}

var (
	listen    = flag.String("listen", env("OLLAMA_HOST", "0.0.0.0:11434"), "public address (env OLLAMA_HOST)")
	routesArg = flag.String("routes", os.Getenv("OLLAMA_ROUTES"), "routes in order, e.g. 0,1,cpu (env OLLAMA_ROUTES; default: every GPU, then cpu)")
	ollamaBin = flag.String("ollama", env("ROUTER_OLLAMA_BIN", "/bin/ollama"), "ollama binary (env ROUTER_OLLAMA_BIN)")
	basePort  = flag.Int("base-port", envInt("ROUTER_BASE_PORT", 11500), "first internal port (env ROUTER_BASE_PORT)")
	stableSec = flag.Int("stable", envInt("ROUTER_STABLE_SECONDS", 15), "seconds a GPU must stay free before it is used (env ROUTER_STABLE_SECONDS)")
	busyPct   = flag.Int("busy", envInt("ROUTER_BUSY_PERCENT", 20), "load (%) of other programs that makes a GPU busy (env ROUTER_BUSY_PERCENT)")
	moeFit    = flag.Float64("moe-fit", envFloat("ROUTER_MOE_FIT", 1), "share of a mixture-of-experts model a GPU must hold; below 1 for a llama.cpp with the MoE cache, which keeps the busiest experts on the GPU (env ROUTER_MOE_FIT)")
	minFit    = flag.Float64("min-fit", envFloat("ROUTER_MIN_FIT", 0.5), "share of a model a GPU must hold to run it partly on the CPU (env ROUTER_MIN_FIT)")
	spread    = flag.Bool("spread", env("ROUTER_SPREAD", "true") != "false", "run parallel requests on different GPUs when they fit (env ROUTER_SPREAD)")
	marginMB  = flag.Int("margin-mb", envInt("ROUTER_MARGIN_MB", 1024), "VRAM needed on top of the model file (env ROUTER_MARGIN_MB)")
)

var httpc = &http.Client{}

// ---------- routes ----------

type sample struct {
	t      time.Time
	freeMB int
	busy   bool
	why    string
}

type route struct {
	n        int // option number, 1-based
	name     string
	uuid     string
	cpu      bool
	base     string
	proxy    *httputil.ReverseProxy
	inflight atomic.Int64
	stay     atomic.Int64 // requests in flight that can not move to another copy
	healMu   sync.Mutex
	healed   sync.Map // model -> when its half-loaded copy was last loaded again
	mu       sync.Mutex
	hist     []sample
	own      ownMem
	parts    []*route // a route over several GPUs: the routes (or stand-ins) of its GPUs
}

// ownMem works out how much of a GPU's used memory is ours. What Ollama lists is
// not enough on its own:
//   - some models are listed far too small (gemma4:26b, a 17 GB file, as 1.5 GB
//     while it filled a 16 GB GPU), and a model that is still loading is not listed;
//   - a model that unloads leaves the list before the driver has freed its memory.
//
// Counted as another program's, that memory keeps the GPU "full", and the next
// request for the very model that is loaded there goes to the CPU.
type ownMem struct {
	base  int // used by other programs when nothing of ours was there
	mb    int
	until time.Time
}

const unloadGrace = 8 * time.Second

// see returns our part of the used memory. listed is the VRAM Ollama reports, sure
// whether that number can be right; active means a model is loaded on the route or
// a request is running there.
func (o *ownMem) see(used, listed int, sure, active bool, now time.Time) int {
	mb := listed
	if active && !sure {
		mb = max(listed, used-o.base)
	}
	if mb >= o.mb || now.After(o.until) {
		o.mb, o.until = mb, now.Add(unloadGrace)
	}
	if !active && o.mb == 0 {
		o.base = used
	}
	return min(o.mb, used)
}

var routes []*route

type gpu struct {
	index, uuid, name string
}

func listGPUs() []gpu {
	out, err := exec.Command("nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader").Output()
	if err != nil {
		return nil
	}
	var gs []gpu
	for _, l := range strings.Split(strings.TrimSpace(string(out)), "\n") {
		f := strings.SplitN(l, ",", 3)
		if len(f) == 3 {
			gs = append(gs, gpu{strings.TrimSpace(f[0]), strings.TrimSpace(f[1]), strings.TrimSpace(f[2])})
		}
	}
	return gs
}

// gpuRoute finds the route already set up for a GPU index or UUID.
func gpuRoute(gs []gpu, id string) *route {
	for _, g := range gs {
		if g.index == id || strings.EqualFold(g.uuid, id) {
			for _, r := range routes {
				if r.uuid == g.uuid {
					return r
				}
			}
		}
	}
	return nil
}

// joinParts fills in the options over several GPUs ("0+1") and drops those whose GPUs
// are not options of their own.
func joinParts(gs []gpu) {
	keep := []*route{}
	for _, r := range routes {
		if !r.cpu && r.uuid == "" {
			id, names := r.name, []string{}
			for _, p := range strings.Split(id, "+") {
				if g := gpuRoute(gs, strings.TrimSpace(p)); g != nil && !slices.Contains(r.parts, g) {
					r.parts = append(r.parts, g)
					names = append(names, g.name)
				}
			}
			if len(names) < 2 || len(names) != strings.Count(id, "+")+1 {
				log.Printf("route %q: every GPU in it must be an option of its own, skipped", id)
				continue
			}
			r.name = strings.Join(names, " + ")
		}
		r.n = len(keep) + 1
		keep = append(keep, r)
	}
	routes = keep
}

// devices is CUDA_VISIBLE_DEVICES for the route.
func (r *route) devices() string {
	if r.cpu {
		return "-1"
	}
	if r.parts == nil {
		return r.uuid
	}
	var ids []string
	for _, p := range r.parts {
		ids = append(ids, p.uuid)
	}
	return strings.Join(ids, ",")
}

// rivals are the other routes that use a GPU of this route.
func (r *route) rivals() []*route {
	var out []*route
	for _, o := range routes {
		if o == r {
			continue
		}
		for _, p := range o.parts {
			if p == r || slices.Contains(r.parts, p) {
				out = append(out, o)
				break
			}
		}
		if slices.Contains(r.parts, o) {
			out = append(out, o)
		}
	}
	return out
}

// rivalAnswers reports whether a request runs on another route with a GPU of this one.
// The one request that may move here from route "from" does not count.
func (r *route) rivalAnswers(from *route) bool {
	for _, o := range r.rivals() {
		own := int64(0)
		if o == from {
			own = 1
		}
		if int64(o.inflight.Load()) > own {
			return true
		}
	}
	return false
}

// rivalLoaded reports whether another route (not "from") has a model on a GPU of this one.
func (r *route) rivalLoaded(from *route) bool {
	for _, o := range r.rivals() {
		if o != from && len(psOf(o)) > 0 {
			return true
		}
	}
	return false
}

// makeRoom unloads the idle models of the other routes on this route's GPUs. Each
// route is an Ollama of its own and cannot unload another one's models.
func (r *route) makeRoom() {
	unloaded := false
	for _, o := range r.rivals() {
		if o.inflight.Load() > 0 {
			continue
		}
		for _, m := range psOf(o) {
			log.Printf("option %d %s: unloading %s from option %d", r.n, r.name, m.Name, o.n)
			post(context.Background(), o.base+"/api/generate", mustJSON(map[string]any{"model": m.Name, "keep_alive": 0}))
			unloaded = true
		}
	}
	if !unloaded {
		return
	}
	for end := time.Now().Add(10 * time.Second); time.Now().Before(end) && r.rivalLoaded(nil); {
		time.Sleep(200 * time.Millisecond)
	}
	time.Sleep(time.Second) // the driver frees the memory just after Ollama lets go
}

func setupRoutes() {
	gs := listGPUs()
	spec := strings.TrimSpace(*routesArg)
	if spec == "" {
		var ids []string
		for _, g := range gs {
			ids = append(ids, g.index)
		}
		spec = strings.Join(append(ids, "cpu"), ",")
	}
	seen := map[string]bool{}
	for _, id := range strings.Split(spec, ",") {
		id = strings.TrimSpace(id)
		if id == "" {
			continue
		}
		r := &route{}
		if strings.EqualFold(id, "cpu") {
			r.cpu, r.name = true, "CPU"
		} else if strings.Contains(id, "+") {
			r.name = id // named once every GPU option is known, see joinParts
		} else {
			for _, g := range gs {
				if g.index == id || strings.EqualFold(g.uuid, id) {
					r.uuid, r.name = g.uuid, fmt.Sprintf("GPU %s (%s)", g.index, g.name)
				}
			}
			if r.uuid == "" {
				log.Printf("route %q: no such GPU (see nvidia-smi -L), skipped", id)
				continue
			}
		}
		key := r.uuid
		if r.cpu {
			key = "cpu"
		} else if r.uuid == "" {
			key = strings.ToLower(id)
		}
		if seen[key] {
			log.Printf("route %q: listed twice, skipped", id)
			continue
		}
		seen[key] = true
		r.n = len(routes) + 1
		port := *basePort + len(routes)
		r.base = fmt.Sprintf("http://127.0.0.1:%d", port)
		u, _ := url.Parse(r.base)
		r.proxy = httputil.NewSingleHostReverseProxy(u)
		r.proxy.FlushInterval = -1
		routes = append(routes, r)
	}
	joinParts(gs)
	if len(routes) == 0 {
		log.Printf("no usable route, using the CPU")
		*routesArg = "cpu"
		setupRoutes()
	}
}

// ---------- ollama instances ----------

var (
	childMu  sync.Mutex
	children = map[*route]*exec.Cmd{}
	stopping atomic.Bool
)

func runInstance(r *route, port int) {
	for !stopping.Load() {
		cmd := exec.Command(*ollamaBin, "serve")
		cmd.Env = append(os.Environ(), fmt.Sprintf("OLLAMA_HOST=127.0.0.1:%d", port), "CUDA_VISIBLE_DEVICES="+r.devices())
		// The driver compiles GPU code on first use (over 2 minutes with two kinds of
		// GPU) and keeps it in the home folder, which a container update throws away.
		if home, err := os.UserHomeDir(); err == nil && os.Getenv("CUDA_CACHE_PATH") == "" {
			cmd.Env = append(cmd.Env, "CUDA_CACHE_PATH="+home+"/.ollama/cuda-cache", "CUDA_CACHE_MAXSIZE=4294967296")
		}
		pr, pw := io.Pipe()
		cmd.Stdout, cmd.Stderr = pw, pw
		go func() {
			sc := bufio.NewScanner(pr)
			sc.Buffer(make([]byte, 1<<20), 1<<20)
			for sc.Scan() {
				fmt.Printf("[route %d %s] %s\n", r.n, r.name, sc.Text())
			}
		}()
		if err := cmd.Start(); err != nil {
			log.Printf("route %d: cannot start ollama: %v", r.n, err)
		} else {
			childMu.Lock()
			children[r] = cmd
			childMu.Unlock()
			cmd.Wait()
		}
		pw.Close()
		if !stopping.Load() {
			log.Printf("route %d: ollama stopped, restarting in 2 s", r.n)
			time.Sleep(2 * time.Second)
		}
	}
}

func stopChildren() {
	stopping.Store(true)
	childMu.Lock()
	defer childMu.Unlock()
	for _, c := range children {
		if c.Process != nil {
			c.Process.Signal(syscall.SIGTERM)
		}
	}
}

// ---------- GPU monitor ----------

func monitor() {
	for {
		out, err := exec.Command("nvidia-smi",
			"--query-gpu=uuid,memory.total,memory.used,utilization.gpu,utilization.encoder,utilization.decoder",
			"--format=csv,noheader,nounits").Output()
		now := time.Now()
		stats := map[string][]int{}
		if err == nil {
			for _, l := range strings.Split(strings.TrimSpace(string(out)), "\n") {
				f := strings.Split(l, ",")
				if len(f) < 6 {
					continue
				}
				v := make([]int, 5)
				for i := range v {
					v[i], _ = strconv.Atoi(strings.TrimSpace(f[i+1]))
				}
				stats[strings.TrimSpace(f[0])] = v
			}
		}
		for _, r := range routes {
			if r.cpu || r.parts != nil {
				continue
			}
			v, ok := stats[r.uuid]
			s := sample{t: now}
			if !ok {
				s.busy, s.why = true, "nvidia-smi gave no data"
			} else {
				listed, sure, loaded := ourVRAM(r)
				running := r.inflight.Load() > 0 || r.rivalAnswers(nil)
				// A model over several GPUs: Ollama does not say how much of it is on this one.
				if r.rivalLoaded(nil) {
					sure, loaded = false, true
				}
				s.freeMB = v[0] - (v[1] - r.own.see(v[1], listed, sure, loaded || running, now))
				switch {
				case v[3] > *busyPct || v[4] > *busyPct:
					s.busy, s.why = true, fmt.Sprintf("video engine busy (enc %d%%, dec %d%%)", v[3], v[4])
				case !running && v[2] > *busyPct:
					s.busy, s.why = true, fmt.Sprintf("other program at %d%%", v[2])
				}
			}
			r.add(s)
		}
		for _, r := range routes {
			if r.parts != nil {
				r.add(r.together(now))
			}
		}
		time.Sleep(time.Second)
	}
}

// together is the sample of a route over several GPUs: all their room, busy when one is.
func (r *route) together(now time.Time) sample {
	s := sample{t: now}
	for _, p := range r.parts {
		p.mu.Lock()
		last := p.hist[len(p.hist)-1]
		p.mu.Unlock()
		s.freeMB += last.freeMB
		if last.busy && !s.busy {
			s.busy, s.why = true, last.why
		}
	}
	return s
}

func (r *route) add(s sample) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.hist = append(r.hist, s)
	keep := time.Now().Add(-time.Duration(*stableSec+5) * time.Second)
	i := 0
	for i < len(r.hist)-1 && r.hist[i].t.Before(keep) {
		i++
	}
	r.hist = r.hist[i:]
}

// fits reports whether the route has been free, with room for needMB (full)
// or for the min-fit share of it (partial), for the whole stable window.
func (r *route) fits(needMB int, full bool) (bool, string) { return r.fitsFrom(nil, needMB, full) }

// fitsFrom is fits for a model that moves here from route "from".
func (r *route) fitsFrom(from *route, needMB int, full bool) (bool, string) {
	if r.cpu {
		return true, ""
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if len(r.hist) < 2 {
		return false, "still measuring"
	}
	if r.rivalAnswers(from) {
		return false, "its GPU is answering a request of another option"
	}
	limit := needMB
	if !full {
		limit = int(float64(needMB) * *minFit)
	}
	cut := time.Now().Add(-time.Duration(*stableSec) * time.Second)
	for _, s := range r.hist {
		if s.t.Before(cut) {
			continue
		}
		if s.busy {
			return false, s.why
		}
		if s.freeMB < limit {
			return false, fmt.Sprintf("%d MB free, model needs %d MB", s.freeMB, needMB)
		}
	}
	return true, ""
}

// fitsMem is fits without the "busy" rule: the whole model fits in memory even
// though another program (a video encoder, say) uses the GPU. Such a GPU is still
// far faster than the CPU, so it is the last choice before the CPU.
func (r *route) fitsMem(needMB int) bool {
	if r.cpu {
		return true
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if len(r.hist) < 2 || r.rivalAnswers(nil) {
		return false
	}
	cut := time.Now().Add(-time.Duration(*stableSec) * time.Second)
	for _, s := range r.hist {
		if !s.t.Before(cut) && s.freeMB < needMB {
			return false
		}
	}
	return true
}

// minFree is the lowest free VRAM of the route within the stable window.
func (r *route) minFree() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	cut := time.Now().Add(-time.Duration(*stableSec) * time.Second)
	low := -1
	for _, s := range r.hist {
		if !s.t.Before(cut) && (low < 0 || s.freeMB < low) {
			low = s.freeMB
		}
	}
	return low
}

// ourVRAM is the VRAM Ollama lists for the route, whether that can be right, and
// whether a model is loaded there.
func ourVRAM(r *route) (mb int, sure, loaded bool) {
	models := psOf(r)
	mb, sure = listedVRAM(models)
	return mb, sure, len(models) > 0
}

// listedVRAM adds up what Ollama lists. A model listed with less than half the size
// of its file is listed wrong; nothing listed says nothing about a model that loads.
func listedVRAM(models []psModel) (mb int, sure bool) {
	sure = len(models) > 0
	for _, m := range models {
		mb += int(m.SizeVRAM >> 20)
		if int(m.Size>>20) < modelMB(m.Name)/2 {
			sure = false
		}
	}
	return mb, sure
}

// loadedOn returns the GPU the model is loaded on already (the first one).
func loadedOn(model string, idleOnly bool) *route {
	for _, r := range routes {
		if r.cpu || (idleOnly && r.inflight.Load() > 0) {
			continue
		}
		for _, m := range psOf(r) {
			if normName(m.Name) == normName(model) {
				return r
			}
		}
	}
	return nil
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
	if getJSON(routes[0].base+"/api/tags", &tags) == nil {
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

func needMB(model string) int {
	mb := modelMB(model)
	if *moeFit > 0 && *moeFit < 1 && isMoE(model) {
		mb = int(float64(mb) * *moeFit)
	}
	need := mb*11/10 + *marginMB
	// What it really took the last times beats the guess from the file: a 6.2 GB file that
	// loads as 5.5 GB was kept off a card with 7.4 GB free.
	if real := measuredMB(model); real > 0 {
		need = min(need, real+*marginMB)
	}
	return need
}

// moe remembers which models are mixtures of experts (by name and size: a new version asks again).
var moe sync.Map

func isMoE(model string) bool {
	key := fmt.Sprintf("%s %d", normName(model), modelMB(model))
	if v, ok := moe.Load(key); ok {
		return v.(bool)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	resp, err := postJSON(ctx, routes[0].base+"/api/show", map[string]any{"model": model})
	if err != nil {
		return false
	}
	defer resp.Body.Close()
	var show struct {
		Info map[string]any `json:"model_info"`
	}
	if resp.StatusCode != 200 || json.NewDecoder(resp.Body).Decode(&show) != nil {
		return false
	}
	is := hasExperts(show.Info)
	moe.Store(key, is)
	return is
}

func hasExperts(info map[string]any) bool {
	for k, v := range info {
		if n, ok := v.(float64); ok && n > 1 && strings.HasSuffix(k, ".expert_count") {
			return true
		}
	}
	return false
}

// ---------- choosing a route ----------

// choose picks the route for a model: the first route with room for all of
// it, else the GPU that can hold the biggest part of it, else the CPU, else
// route 1.
func choose(model string) (*route, string) {
	if modelMB(model) == 0 {
		return routes[0], "unknown model size"
	}
	need := needMB(model)
	var why []string
	// With spreading on, a GPU that is already answering another request is
	// only used when no other GPU has room for the whole model, so two
	// requests run side by side on two GPUs.
	var shared *route
	for _, r := range routes {
		if r.cpu {
			continue
		}
		ok, w := r.fits(need, true)
		if ok {
			if !*spread || r.inflight.Load() == 0 {
				if shared != nil {
					return r, fmt.Sprintf("free; option %d is answering another request", shared.n)
				}
				return r, "free"
			}
			if shared == nil {
				shared = r
			}
			continue
		}
		why = append(why, fmt.Sprintf("%d: %s", r.n, w))
	}
	if shared != nil {
		return shared, "free, shared with a running request"
	}
	// No GPU has room for all of it, but one holds it already: never load it again elsewhere.
	if r := loadedOn(model, false); r != nil {
		return r, "already loaded there"
	}
	// Busy with another program but the whole model fits: still far faster than the CPU.
	for _, r := range routes {
		if !r.cpu && r.fitsMem(need) {
			return r, fmt.Sprintf("fits, shared with another program (%s)", strings.Join(why, "; "))
		}
	}
	if part := biggestPart(need, false); part != nil {
		return part, "holds the biggest part of the model; " + strings.Join(why, "; ")
	}
	for _, r := range routes {
		if r.cpu {
			return r, strings.Join(why, "; ")
		}
	}
	return routes[0], "every route busy; " + strings.Join(why, "; ")
}

// biggestPart returns the GPU that can hold the biggest part of a model no GPU has
// full room for (at least the min-fit share). With idleOnly, GPUs that are answering
// a request are left out.
func biggestPart(need int, idleOnly bool) *route {
	var part *route
	partMB := 0
	for _, r := range routes {
		if r.cpu || (idleOnly && r.inflight.Load() > 0) {
			continue
		}
		if ok, _ := r.fits(need, false); ok {
			if mb := r.minFree(); mb > partMB {
				part, partMB = r, mb
			}
		}
	}
	return part
}

// better returns a higher route than cur that now has room for all of the model, or,
// from the CPU, a GPU that can hold a big part of it.
func better(cur *route, model string) *route {
	need := needMB(model)
	for _, r := range routes {
		if r == cur {
			break
		}
		if r.cpu || (*spread && r.inflight.Load() > 0) {
			continue
		}
		if ok, _ := r.fitsFrom(cur, need, true); ok {
			return r
		}
		// From the CPU, a GPU that another program uses is still much faster.
		if cur.cpu && r.fitsMem(need) {
			return r
		}
	}
	// A model too big for any GPU: most of it on a GPU still beats all of it on the CPU.
	if cur.cpu {
		if r := loadedOn(model, true); r != nil {
			return r
		}
		return biggestPart(need, true)
	}
	// Its own GPU, when the model is partly on the CPU there and all of it fits now.
	if cur.healable(model) {
		return cur
	}
	// Another program took the card while the model loaded: next to nothing of it is on
	// this GPU, so a slower GPU with room for it is far better.
	if cur.squeezedOut(model) {
		for _, r := range routes {
			if r == cur || r.cpu || r.inflight.Load() > 0 {
				continue
			}
			if ok, _ := r.fits(need, true); ok {
				return r
			}
		}
	}
	return nil
}

func cpuRoute() *route {
	for _, r := range routes {
		if r.cpu {
			return r
		}
	}
	return nil
}

// ---------- main ----------

func main() {
	flag.Parse()
	setupRoutes()
	for i, r := range routes {
		go runInstance(r, *basePort+i)
		log.Printf("option %d: %s", r.n, r.name)
	}
	go monitor()
	go idleMover()

	sig := make(chan os.Signal, 1)
	signal.Notify(sig, syscall.SIGTERM, syscall.SIGINT)
	go func() {
		<-sig
		stopChildren()
		time.Sleep(3 * time.Second)
		os.Exit(0)
	}()

	http.HandleFunc("/", handle)
	log.Printf("ollama-gpu-router listening on %s", *listen)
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
	case "/router/net":
		netStatus(w)
	case "/router/status":
		routerStatus(w)
	default:
		switch r.URL.Path {
		case "/api/pull", "/api/create", "/api/delete", "/api/copy":
			defer invalidateSizes()
		}
		if r.URL.Path == "/api/pull" {
			pulls.Add(1)
			defer pulls.Add(-1)
		}
		routes[0].proxy.ServeHTTP(w, r)
	}
}

// routed sends a whole request to one route, chosen at the start.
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
	pin, pinErr := pinnedRoute(r)
	if pinErr != "" {
		http.Error(w, `{"error":"`+pinErr+`"}`, 400)
		return
	}
	if pin != nil {
		t, why = pin, "pinned by the client ("+pinHeader+")"
		notePin(model)
	}
	log.Printf("%s %s -> option %d %s (%s)", r.URL.Path, model, t.n, t.name, why)
	r.Body = io.NopCloser(bytes.NewReader(body))
	r.ContentLength = int64(len(body))
	t.inflight.Add(1)
	defer t.inflight.Add(-1)
	t.stay.Add(1)
	defer t.stay.Add(-1)
	t.proxy.ServeHTTP(w, r)
}

func mergePS(w http.ResponseWriter) {
	all := []any{}
	for _, rt := range routes {
		var ps struct {
			Models []any `json:"models"`
		}
		if getJSON(rt.base+"/api/ps", &ps) == nil {
			all = append(all, ps.Models...)
		}
	}
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]any{"models": all})
}

// ---------- /api/chat and /api/generate, with moving mid-answer ----------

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

	// Unload requests go to every route, so the model leaves every GPU.
	if empty && isZero(req["keep_alive"]) {
		for _, rt := range routes[1:] {
			post(context.Background(), rt.base+r.URL.Path, body)
		}
		r.Body = io.NopCloser(bytes.NewReader(body))
		routes[0].proxy.ServeHTTP(w, r)
		return
	}

	// A client asking for CPU only (num_gpu 0) stays where it asked.
	clientCPU := false
	if o, ok := req["options"].(map[string]any); ok {
		if n, ok := o["num_gpu"].(float64); ok && n == 0 {
			clientCPU = true
		}
	}
	var t *route
	var why string
	pin, pinErr := pinnedRoute(r)
	if pinErr != "" {
		http.Error(w, `{"error":"`+pinErr+`"}`, 400)
		return
	}
	if pin != nil {
		t, why = pin, "pinned by the client ("+pinHeader+")"
		notePin(model)
	} else if c := cpuRoute(); clientCPU && c != nil {
		t, why = c, "client asked for CPU"
		cpuAsked.Store(normName(model), true)
	} else if clientCPU {
		t, why = routes[0], "client asked for CPU"
	} else {
		t, why = choose(model)
	}
	log.Printf("%s %s -> option %d %s (%s)", r.URL.Path, model, t.n, t.name, why)
	clientStream := req["stream"] != false
	noteLayers(model, req)

	up := clone(req)
	up["stream"] = true
	// Requests that may move later. Tool requests may move until a tool call
	// was written; constrained or raw requests stay where they start.
	canMove := pin == nil && !clientCPU && !empty && !set(req["format"]) &&
		!set(req["raw"]) && !set(req["suffix"]) && !set(req["context"]) && !set(req["template"])

	ctx1, cancel1 := context.WithCancel(r.Context())
	defer cancel1()
	t.heal(model)
	t.inflight.Add(1)
	if !canMove {
		t.stay.Add(1)
		defer t.stay.Add(-1)
	}
	t.makeRoom()
	if pin == nil {
		keepContext(t, model, up)
	}
	stop, early := func() {}, &atomic.Pointer[route]{}
	if canMove {
		stop, early = watchStart(t, model, cancel1)
	}
	resp, err := postJSON(ctx1, t.base+r.URL.Path, up)
	stop()
	if to := early.Load(); to != nil && r.Context().Err() == nil {
		if resp != nil {
			resp.Body.Close()
		}
		t.inflight.Add(-1)
		moveTo(to, t, r, isChat, req, &acc{}, newWriter(w, clientStream))
		return
	}
	if err != nil {
		t.inflight.Add(-1)
		http.Error(w, `{"error":"backend unavailable"}`, 502)
		return
	}
	if resp.StatusCode != 200 {
		t.inflight.Add(-1)
		copyResp(w, resp)
		return
	}

	out := newWriter(w, clientStream)
	a := &acc{}
	lastCheck := time.Now()
	var moving *route // a better route was found; move at the next word break
	movingSince := time.Time{}
	move := func(to *route) {
		cancel1()
		resp.Body.Close()
		t.inflight.Add(-1)
		moveTo(to, t, r, isChat, req, a, out)
	}
	rd := bufio.NewReaderSize(resp.Body, 1<<16)
	for {
		line, err := rd.ReadBytes('\n')
		if len(bytes.TrimSpace(line)) > 0 {
			var c map[string]any
			if json.Unmarshal(line, &c) != nil {
				break
			}
			// Cut between two words: before a piece that starts with a space or
			// newline, or after one that ended with it. The piece that starts the
			// next word is not sent; the new route writes it. Waits at most 3 s.
			if msg, _ := c["message"].(map[string]any); msg != nil && msg["tool_calls"] != nil {
				moving = nil // a tool call started: stay here
			}
			if moving != nil && c["done"] != true {
				piece := pieceOf(c, isChat)
				s := a.content.String()
				if piece == "" || strings.TrimLeft(piece, " \n\t") != piece ||
					strings.TrimRight(s, " \n\t") != s || time.Since(movingSince) > 3*time.Second {
					move(moving)
					return
				}
			}
			if isChat {
				a.addChat(c)
			} else {
				a.addGen(c)
			}
			a.last = c
			out.line(line)
			if c["done"] == true || c["error"] != nil {
				break
			}
			// Move before anything was written, or once the visible answer has
			// started (not in the middle of the thinking part or a tool call).
			// Also while it is still thinking when the new route is many times faster:
			// it starts the thinking over, nothing visible was written yet.
			thinking := a.content.Len() == 0 && a.thinking.Len() > 0
			if moving == nil && canMove && len(a.toolCalls) == 0 && time.Since(lastCheck) >= time.Second &&
				(a.tokens == 0 || a.content.Len() > 0 || thinking) {
				lastCheck = time.Now()
				if to := better(t, model); to != nil && (!thinking || restartThinking(t, to)) {
					if thinking {
						log.Printf("%s %s: thinking on option %d %s, starting it over on option %d %s", r.URL.Path, model, t.n, t.name, to.n, to.name)
						a.thinking.Reset()
						a.tokens = 0
					}
					if a.tokens == 0 {
						move(to)
						return
					}
					moving, movingSince = to, time.Now()
				}
			}
		}
		if err != nil {
			break
		}
	}
	resp.Body.Close()
	t.inflight.Add(-1)
	out.finish(a, isChat)
}

// restartThinking reports whether starting the thinking over on "to" is worth it: from
// the CPU always, from a GPU only when the whole model fits a single higher GPU.
func restartThinking(from, to *route) bool {
	return from.cpu || to.parts == nil
}

// watchStart looks for a higher route while a request has no first word yet (the model
// loads or reads the prompt) and cancels the request when there is one. Call stop when
// the answer starts; after that early no longer changes.
func watchStart(cur *route, model string, cancel func()) (stop func(), early *atomic.Pointer[route]) {
	early = &atomic.Pointer[route]{}
	done, ended := make(chan struct{}), make(chan struct{})
	go func() {
		defer close(ended)
		tick := time.NewTicker(time.Second)
		defer tick.Stop()
		for {
			select {
			case <-done:
				return
			case <-tick.C:
				if to := better(cur, model); to != nil && restartThinking(cur, to) {
					early.Store(to)
					cancel()
					return
				}
			}
		}
	}()
	return func() { close(done); <-ended }, early
}

// moveTo continues an answer on route "to" after stopping it on "from". When a still
// higher route becomes free it moves on again.
func moveTo(to, from *route, r *http.Request, isChat bool, req map[string]any, a *acc, out *writer) {
	model, _ := req["model"].(string)
	if from != to {
		go post(context.Background(), from.base+"/api/generate", mustJSON(map[string]any{"model": model, "keep_alive": 0}))
	}
	to.heal(model)
	to.inflight.Add(1)
	release := sync.OnceFunc(func() { to.inflight.Add(-1) })
	defer release()
	to.makeRoom()

	path, up, convert, prev := r.URL.Path, clone(req), false, a.tokens
	if a.tokens > 0 {
		// Same conversation plus the answer so far, which the model continues.
		path = "/api/chat"
		var msgs []any
		if isChat {
			m, _ := req["messages"].([]any)
			msgs = append([]any{}, m...)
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
	keepContext(to, model, up)
	log.Printf("%s %s: option %d %s became free, moving there from option %d after %d tokens",
		r.URL.Path, model, to.n, to.name, from.n, a.tokens)

	ctx, cancel := context.WithCancel(r.Context())
	defer cancel()
	stop, early := watchStart(to, model, cancel)
	resp, err := postJSON(ctx, to.base+path, up)
	stop()
	if b := early.Load(); b != nil && r.Context().Err() == nil {
		if resp != nil {
			resp.Body.Close()
		}
		release()
		moveTo(b, to, r, isChat, req, a, out)
		return
	}
	if err != nil || resp.StatusCode != 200 {
		if resp != nil {
			resp.Body.Close()
		}
		log.Printf("moving to option %d failed: %v", to.n, err)
		out.finish(a, isChat)
		return
	}
	defer resp.Body.Close()
	rd := bufio.NewReaderSize(resp.Body, 1<<16)
	var next *route
	lastCheck := time.Now()
	for {
		line, err := rd.ReadBytes('\n')
		if len(bytes.TrimSpace(line)) > 0 {
			var c map[string]any
			if json.Unmarshal(line, &c) != nil {
				break
			}
			if c["done"] != true && len(a.toolCalls) == 0 && !hasToolCall(c) && time.Since(lastCheck) >= time.Second {
				lastCheck = time.Now()
				if b := better(to, model); b != nil && (a.content.Len() > 0 || a.tokens == 0 || restartThinking(to, b)) {
					next = b
				}
			}
			if next != nil && (c["done"] == true || hasToolCall(c)) {
				next = nil
			}
			if next != nil {
				piece, s := pieceOf(c, isChat || path == "/api/chat"), a.content.String()
				if s == "" || (piece != "" && strings.TrimLeft(piece, " \n\t") != piece) || strings.TrimRight(s, " \n\t") != s {
					if s == "" {
						a.thinking.Reset()
						a.tokens = 0
					}
					cancel()
					resp.Body.Close()
					release()
					moveTo(next, to, r, isChat, req, a, out)
					return
				}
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
				// Count the tokens written before the move as well.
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

func hasToolCall(c map[string]any) bool {
	m, _ := c["message"].(map[string]any)
	return m != nil && m["tool_calls"] != nil
}

// pieceOf returns the visible text of one stream line.
func pieceOf(c map[string]any, isChat bool) string {
	if isChat {
		msg, _ := c["message"].(map[string]any)
		s, _ := msg["content"].(string)
		return s
	}
	s, _ := c["response"].(string)
	return s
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

// withField sets one top-level field of a JSON line, keeping other bytes as they are.
func withField(line []byte, k string, v any) []byte {
	var m map[string]json.RawMessage
	if json.Unmarshal(line, &m) != nil {
		return line
	}
	m[k] = mustJSON(v)
	return append(mustJSON(m), '\n')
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
