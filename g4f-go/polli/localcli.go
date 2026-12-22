package polli

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
)

// RunLocalCLI is the `g4f-go sandbox-cli` entry point: it runs the embedded
// sandbox-cli on this machine. `g4f-go sandbox cli` runs the copy in the
// desktop container instead.
func RunLocalCLI(args []string) int {
	path, err := localCLIPath()
	if err != nil {
		fmt.Fprintln(os.Stderr, "g4f-go sandbox-cli:", err)
		return 1
	}
	bash, err := exec.LookPath("bash")
	if err != nil {
		fmt.Fprintln(os.Stderr, "g4f-go sandbox-cli: bash is required to run sandbox-cli here;"+
			" run it in the desktop container with: g4f-go sandbox cli <args...>")
		return 1
	}

	cmd := exec.Command(bash, append([]string{path}, args...)...)
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	// Ctrl-C reaches the script (same process group); keep this process
	// alive until the script has handled it and exited.
	interrupts := make(chan os.Signal, 1)
	signal.Notify(interrupts, os.Interrupt)
	defer signal.Stop(interrupts)

	if err := cmd.Run(); err != nil {
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) {
			return exitErr.ExitCode()
		}
		fmt.Fprintln(os.Stderr, "g4f-go sandbox-cli:", err)
		return 1
	}
	return 0
}

// localCLIPath writes the embedded script to the user cache directory, only
// when it changed, and returns its path.
func localCLIPath() (string, error) {
	dir := os.Getenv("G4F_SANDBOX_CLI_DIR")
	if dir == "" {
		cache, err := os.UserCacheDir()
		if err != nil {
			return "", fmt.Errorf("no cache directory for sandbox-cli: %w", err)
		}
		dir = filepath.Join(cache, "g4f-go")
	}
	path := filepath.Join(dir, "sandbox-cli")
	if current, err := os.ReadFile(path); err == nil && bytes.Equal(current, sandboxCLI) {
		return path, nil
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	tmp, err := os.CreateTemp(dir, ".sandbox-cli-*")
	if err != nil {
		return "", err
	}
	defer os.Remove(tmp.Name())
	if _, err := tmp.Write(sandboxCLI); err != nil {
		tmp.Close()
		return "", err
	}
	if err := tmp.Close(); err != nil {
		return "", err
	}
	if err := os.Chmod(tmp.Name(), 0o755); err != nil {
		return "", err
	}
	if err := os.Rename(tmp.Name(), path); err != nil {
		return "", err
	}
	return path, nil
}
