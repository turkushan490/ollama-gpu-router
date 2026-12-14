package main

import (
	"testing"
	"time"
)

// Two lines from a real /proc/net/tcp: 172.17.0.2 -> 192.168.1.10:11434 (LAN) and
// 172.17.0.2 -> 104.18.32.47:443 (outside), plus a LISTEN line that is ignored.
const procSample = `  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode
   0: 00000000:2CA2 00000000:0000 0A 00000000:00000000 00:00000000 00000000     0        0 1001 1 0000000000000000 100 0 0 10 0
   1: 020011AC:9C40 0A01A8C0:2CA2 01 00000000:00000000 00:00000000 00000000     0        0 1002 1 0000000000000000 20 4 30 10 -1
   2: 020011AC:9C41 2F201268:01BB 01 00000000:00000000 00:00000000 00000000     0        0 1003 1 0000000000000000 20 4 30 10 -1
`

func TestOutsideConns(t *testing.T) {
	got := outsideConns(procSample)
	if len(got) != 1 || got[0].remote != "104.18.32.47:443" || got[0].inode != "1003" {
		t.Fatalf("got %+v", got)
	}
}

func TestProcIPv6(t *testing.T) {
	// ::ffff:8.8.8.8 as /proc/net/tcp6 writes it.
	if ip := procIP("0000000000000000FFFF000008080808"); ip.String() != "8.8.8.8" {
		t.Fatalf("got %v", ip)
	}
	if ip := procIP("00000000000000000000000001000000"); !isLAN(ip) {
		t.Fatalf("::1 should be LAN, got %v", ip)
	}
}

func TestReportSince(t *testing.T) {
	w := &netWatcher{seen: map[string]*Conn{}, started: time.Now().Add(-time.Hour), readable: true}
	old := time.Now().Add(-10 * time.Minute)
	w.seen["a"] = &Conn{Remote: "1.1.1.1:443", Program: "ollama", FirstSeen: old, LastSeen: old}
	w.seen["b"] = &Conn{Remote: "8.8.8.8:443", Program: "ollama", FirstSeen: time.Now(), LastSeen: time.Now()}
	r := w.report(time.Now().Add(-time.Minute))
	if len(r.Outside) != 1 || r.Outside[0].Remote != "8.8.8.8:443" {
		t.Fatalf("got %+v", r.Outside)
	}
}
