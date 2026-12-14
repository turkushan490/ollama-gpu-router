package main

import "testing"

func TestOutsideOf(t *testing.T) {
	text := "  sl  local_address rem_address   st\n" +
		"   0: 0100007F:2CAB 0100007F:1F90 01 0\n" + // loopback
		"   1: 0600A8C0:2CAB 0700A8C0:1F90 01 0\n" + // 192.168.0.7
		"   2: 0600A8C0:2CAB 420A12AC:01BB 01 0\n" + // 172.18.10.66 docker
		"   3: 0600A8C0:2CAB 420A1268:01BB 01 0\n" + // 104.18.10.66:443
		"   4: 0600A8C0:2CAB 420A1268:01BB 0A 0\n" // LISTEN, skipped
	got := outsideOf(text)
	if len(got) != 1 || got[0] != "104.18.10.66:443" {
		t.Fatalf("got %v", got)
	}
	v6 := "  sl\n   0: 0:0 0000000000000000FFFF00004205128A:01BB 01 0\n" // ::ffff:138.18.5.66? decoded below
	if g := outsideOf(v6); len(g) != 1 {
		t.Fatalf("v6 got %v", g)
	}
}
