package main

import (
	"encoding/json"
	"log"
	"os"
	"path/filepath"
	"sync"
)

// The size a model really takes on a GPU, seen while it was loaded there in full. The
// guess (file size + 10 %) is too high for models that load smaller than their file (a
// vision part that is not loaded, a small context), and then a faster card with room
// for it is skipped. The biggest size seen counts, so a bigger context is covered.
// Kept in a file next to the models, so it also counts for the first load after a restart.

type measured struct {
	FileMB int `json:"file_mb"` // another file size = another version of the model: measured again
	MB     int `json:"mb"`
}

var seen = struct {
	sync.Mutex
	m      map[string]measured
	loaded bool
}{}

func measuredFile() string {
	dir := os.Getenv("OLLAMA_MODELS")
	if dir == "" {
		return ""
	}
	return filepath.Join(dir, ".router-sizes.json")
}

func loadSeen() { // under the lock
	if seen.loaded {
		return
	}
	seen.loaded = true
	seen.m = map[string]measured{}
	if f := measuredFile(); f != "" {
		if b, err := os.ReadFile(f); err == nil && json.Unmarshal(b, &seen.m) != nil {
			seen.m = map[string]measured{}
		}
	}
	if seen.m == nil {
		seen.m = map[string]measured{}
	}
}

// measure remembers the size of a model that is on the GPU in full. A size far below the
// file is listed wrong (see ownMem), and a mixture of experts has its own rule.
func measure(m psModel) {
	file, mb := modelMB(m.Name), int(m.SizeVRAM>>20)
	if file == 0 || m.SizeVRAM < m.Size || mb < file*3/4 {
		return
	}
	n := normName(m.Name)
	seen.Lock()
	loadSeen()
	old := seen.m[n]
	if old.FileMB == file && old.MB >= mb {
		seen.Unlock()
		return
	}
	seen.m[n] = measured{FileMB: file, MB: mb}
	b, _ := json.MarshalIndent(seen.m, "", " ")
	seen.Unlock()
	log.Printf("%s takes %d MB on a GPU (its file is %d MB)", m.Name, mb, file)
	if f := measuredFile(); f != "" {
		if os.WriteFile(f+".tmp", b, 0o644) == nil {
			_ = os.Rename(f+".tmp", f)
		}
	}
}

// measuredMB is what the model took before, 0 when it was never seen in full.
func measuredMB(model string) int {
	file := modelMB(model)
	seen.Lock()
	defer seen.Unlock()
	loadSeen()
	if v := seen.m[normName(model)]; v.FileMB == file && file > 0 {
		return v.MB
	}
	return 0
}
