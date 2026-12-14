// Network watch: which connections leave this container (and so the machine's LAN).
//
// The router runs inside the Ollama container, so it shares Ollama's network
// namespace: /proc/net/tcp here lists Ollama's own connections. A watcher reads
// it every second and remembers every ESTABLISHED connection to an address
// outside the LAN / docker / VPN ranges, with the program that holds it.
//
//	GET /router/net               everything seen since the router started
//	GET /router/net?since=<RFC3339> only connections still open or seen after that time
//
// Apps (HiveMind's Model test) ask this before and after they test a model, to
// see whether the model server sent anything out while it ran. Nothing is
// blocked: this only watches. Turn it off with ROUTER_NETWATCH=false.
package main

import (
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Conn is one outside connection seen by the watcher.
type Conn struct {
	Remote    string    `json:"remote"` // ip:port
	Program   string    `json:"program"`
	FirstSeen time.Time `json:"firstSeen"`
	LastSeen  time.Time `json:"lastSeen"`
}

type netWatcher struct {
	mu       sync.Mutex
	seen     map[string]*Conn // key: remote|program
	started  time.Time
	samples  int
	readable bool
}

var watcher = &netWatcher{seen: map[string]*Conn{}, started: time.Now()}

const maxSeen = 2000

func startNetWatch() {
	if strings.EqualFold(os.Getenv("ROUTER_NETWATCH"), "false") {
		return
	}
	go func() {
		for {
			watcher.sample(time.Now())
			time.Sleep(time.Second)
		}
	}()
}

func (w *netWatcher) sample(now time.Time) {
	var text string
	any := false
	for _, f := range []string{"/proc/net/tcp", "/proc/net/tcp6"} {
		if b, err := os.ReadFile(f); err == nil {
			text += string(b)
			any = true
		}
	}
	if !any {
		return
	}
	outs := outsideConns(text)
	var progs map[string]string
	if len(outs) > 0 {
		progs = socketPrograms()
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	w.readable = true
	w.samples++
	for _, o := range outs {
		prog := progs[o.inode]
		if prog == "" {
			prog = "unknown"
		}
		k := o.remote + "|" + prog
		if c, ok := w.seen[k]; ok {
			c.LastSeen = now
			continue
		}
		if len(w.seen) >= maxSeen {
			w.dropOldest()
		}
		w.seen[k] = &Conn{Remote: o.remote, Program: prog, FirstSeen: now, LastSeen: now}
	}
}

func (w *netWatcher) dropOldest() {
	var oldK string
	var old time.Time
	for k, c := range w.seen {
		if oldK == "" || c.LastSeen.Before(old) {
			oldK, old = k, c.LastSeen
		}
	}
	delete(w.seen, oldK)
}

type outConn struct{ remote, inode string }

// outsideConns returns the ESTABLISHED connections of a /proc/net/tcp(6) text
// whose remote address is outside the LAN / docker / VPN / loopback ranges.
func outsideConns(procText string) []outConn {
	var out []outConn
	for i, line := range strings.Split(procText, "\n") {
		f := strings.Fields(line)
		if i == 0 || len(f) < 10 || f[0] == "sl" || f[3] != "01" {
			continue
		}
		hp := strings.SplitN(f[2], ":", 2)
		if len(hp) != 2 {
			continue
		}
		ip := procIP(hp[0])
		if ip == nil || isLAN(ip) {
			continue
		}
		port, _ := strconv.ParseUint(hp[1], 16, 16)
		out = append(out, outConn{remote: net.JoinHostPort(ip.String(), strconv.Itoa(int(port))), inode: f[9]})
	}
	return out
}

// procIP decodes the hex address of /proc/net/tcp: 4 bytes (v4) or four
// 32-bit words (v6), each word in host (little-endian) order.
func procIP(h string) net.IP {
	b, err := hex.DecodeString(h)
	if err != nil || (len(b) != 4 && len(b) != 16) {
		return nil
	}
	ip := make(net.IP, len(b))
	for w := 0; w < len(b); w += 4 {
		ip[w], ip[w+1], ip[w+2], ip[w+3] = b[w+3], b[w+2], b[w+1], b[w]
	}
	if v4 := ip.To4(); v4 != nil {
		return v4
	}
	return ip
}

var lanNets = func() []*net.IPNet {
	var out []*net.IPNet
	for _, c := range []string{"10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.0/8", "0.0.0.0/8", "169.254.0.0/16", "100.64.0.0/10", "::1/128", "::/128", "fc00::/7", "fe80::/10"} {
		_, n, _ := net.ParseCIDR(c)
		out = append(out, n)
	}
	return out
}()

func isLAN(ip net.IP) bool {
	for _, n := range lanNets {
		if n.Contains(ip) {
			return true
		}
	}
	return false
}

// socketPrograms maps socket inodes to the program that holds them (best effort:
// it needs to read /proc/<pid>/fd, which works for processes of the same user).
func socketPrograms() map[string]string {
	out := map[string]string{}
	procs, _ := filepath.Glob("/proc/[0-9]*")
	for _, p := range procs {
		comm, err := os.ReadFile(filepath.Join(p, "comm"))
		if err != nil {
			continue
		}
		name := strings.TrimSpace(string(comm))
		fds, _ := os.ReadDir(filepath.Join(p, "fd"))
		for _, fd := range fds {
			l, err := os.Readlink(filepath.Join(p, "fd", fd.Name()))
			if err == nil && strings.HasPrefix(l, "socket:[") {
				out[strings.TrimSuffix(strings.TrimPrefix(l, "socket:["), "]")] = name
			}
		}
	}
	return out
}

// NetReport is the answer of GET /router/net.
type NetReport struct {
	Watching bool      `json:"watching"` // false: /proc/net/tcp not readable, or the watch is off
	Since    time.Time `json:"since"`
	Samples  int       `json:"samples"`
	Outside  []Conn    `json:"outside"`
}

func (w *netWatcher) report(since time.Time) NetReport {
	w.mu.Lock()
	defer w.mu.Unlock()
	if since.Before(w.started) {
		since = w.started
	}
	r := NetReport{Watching: w.readable, Since: since, Samples: w.samples, Outside: []Conn{}}
	for _, c := range w.seen {
		if !c.LastSeen.Before(since) {
			r.Outside = append(r.Outside, *c)
		}
	}
	return r
}

func serveNet(w http.ResponseWriter, r *http.Request) {
	var since time.Time
	if s := r.URL.Query().Get("since"); s != "" {
		t, err := time.Parse(time.RFC3339Nano, s)
		if err != nil {
			http.Error(w, fmt.Sprintf("since: %v", err), 400)
			return
		}
		since = t
	}
	w.Header().Set("content-type", "application/json")
	_ = json.NewEncoder(w).Encode(watcher.report(since))
}
