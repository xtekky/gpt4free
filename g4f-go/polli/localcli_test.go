package polli

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

func TestLocalCLIPathWritesEmbeddedScript(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("G4F_SANDBOX_CLI_DIR", dir)
	path, err := localCLIPath()
	if err != nil {
		t.Fatal(err)
	}
	if path != filepath.Join(dir, "sandbox-cli") {
		t.Fatalf("path = %q", path)
	}
	data, err := os.ReadFile(path)
	if err != nil || !bytes.Equal(data, sandboxCLI) {
		t.Fatalf("script not written: %v", err)
	}
	if info, _ := os.Stat(path); info.Mode().Perm()&0o100 == 0 {
		t.Fatalf("script not executable: %v", info.Mode())
	}

	// A stale copy is replaced.
	if err := os.WriteFile(path, []byte("old"), 0o755); err != nil {
		t.Fatal(err)
	}
	if _, err := localCLIPath(); err != nil {
		t.Fatal(err)
	}
	if data, _ := os.ReadFile(path); !bytes.Equal(data, sandboxCLI) {
		t.Fatal("stale script was not replaced")
	}
}

func TestRunLocalCLIRunsCommands(t *testing.T) {
	if _, err := exec.LookPath("bash"); err != nil {
		t.Skip("bash not available")
	}
	dir := t.TempDir()
	t.Setenv("G4F_SANDBOX_CLI_DIR", dir)
	t.Setenv("HOME", dir)
	t.Setenv("SANDBOX_SYSTEM_BIN_DIR", dir)
	t.Setenv("G4F_SANDBOX_ENV", filepath.Join(dir, "settings.env"))
	if code := RunLocalCLI([]string{"true"}); code != 0 {
		t.Fatalf("sandbox-cli true exited %d", code)
	}
	if code := RunLocalCLI([]string{"false"}); code == 0 {
		t.Fatal("sandbox-cli false exited 0")
	}
}
