package main

import (
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"os"
	"strconv"
	"strings"
	"sync/atomic"
)

// pulls counts model downloads running now: a download is the one time Ollama
// is expected to talk to the internet.
var pulls atomic.Int64

// netStatus answers GET /router/net: the established TCP connections of this
// container (the router and every ollama serve share its network) that go to
// an address outside the LAN, Docker and VPN ranges. A privacy check can read
// it while a model runs to see whether anything leaves the machine.
func netStatus(w http.ResponseWriter) {
	outside := []string{}
	readable := false
	for _, f := range []string{"/proc/net/tcp", "/proc/net/tcp6"} {
		b, err := os.ReadFile(f)
		if err != nil {
			continue
		}
		readable = true
		outside = append(outside, outsideOf(string(b))...)
	}
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]any{"readable": readable, "outside": outside, "pulls": pulls.Load()})
}

// outsideOf lists "ip:port" of the ESTABLISHED remote ends in a /proc/net/tcp(6) text that are not private.
func outsideOf(text string) []string {
	var out []string
	lines := strings.Split(text, "\n")
	for _, l := range lines[1:] {
		f := strings.Fields(l)
		if len(f) < 4 || f[3] != "01" {
			continue
		}
		hp := strings.SplitN(f[2], ":", 2)
		if len(hp) != 2 {
			continue
		}
		ip := procIP(hp[0])
		port, _ := strconv.ParseUint(hp[1], 16, 16)
		if ip == nil || private(ip) {
			continue
		}
		out = append(out, fmt.Sprintf("%s:%d", ip, port))
	}
	return out
}

// procIP decodes the hex address of /proc/net/tcp (little-endian 32-bit words).
func procIP(h string) net.IP {
	if len(h) != 8 && len(h) != 32 {
		return nil
	}
	ip := make(net.IP, len(h)/2)
	for w := 0; w < len(h)/8; w++ {
		for i := 0; i < 4; i++ {
			v, err := strconv.ParseUint(h[w*8+(3-i)*2:w*8+(3-i)*2+2], 16, 8)
			if err != nil {
				return nil
			}
			ip[w*4+i] = byte(v)
		}
	}
	return ip
}

var cgnat = &net.IPNet{IP: net.IPv4(100, 64, 0, 0), Mask: net.CIDRMask(10, 32)}

func private(ip net.IP) bool {
	return ip.IsLoopback() || ip.IsPrivate() || ip.IsLinkLocalUnicast() || ip.IsUnspecified() || cgnat.Contains(ip)
}
