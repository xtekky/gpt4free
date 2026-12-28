package main

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"testing"
	"time"
)

func TestIsWindowCommand(t *testing.T) {
	for _, c := range []struct {
		args []string
		want bool
	}{
		{[]string{"window"}, true},
		{[]string{"gui", "--window"}, true},
		{[]string{"gui", "-w", "--debug"}, true},
		{[]string{"gui"}, false},
		{[]string{"api", "--window"}, false},
		{nil, false},
	} {
		if got := isWindowCommand(c.args); got != c.want {
			t.Errorf("isWindowCommand(%v) = %v, want %v", c.args, got, c.want)
		}
	}
}

func TestParseWindowArgs(t *testing.T) {
	o, err := parseWindowArgs([]string{"gui", "--window", "--port=9000", "--host", "0.0.0.0", "--path", "apps/", "--debug"})
	if err != nil {
		t.Fatal(err)
	}
	if o.Port != 9000 || o.Path != "/apps/" || !reflect.DeepEqual(o.Rest, []string{"--debug"}) {
		t.Fatalf("unexpected options %+v", o)
	}
	o, err = parseWindowArgs([]string{"window"})
	if err != nil || o.Port != 0 || o.Path != "/chat/" {
		t.Fatalf("defaults: %+v %v", o, err)
	}
	if _, err := parseWindowArgs([]string{"window", "--port", "x"}); err == nil {
		t.Fatal("invalid port accepted")
	}
	if _, err := parseWindowArgs([]string{"window", "--port"}); err == nil {
		t.Fatal("missing port value accepted")
	}
}

func TestFindAppBrowser(t *testing.T) {
	noPath := func(string) (string, error) { return "", errors.New("missing") }
	none := func(string) bool { return false }
	if got := findAppBrowser("linux", "", noPath, none); got != "" {
		t.Fatalf("found %q with nothing installed", got)
	}
	onlyChromium := func(name string) (string, error) {
		if name == "chromium" {
			return "/usr/bin/chromium", nil
		}
		return "", errors.New("missing")
	}
	if got := findAppBrowser("linux", "", onlyChromium, none); got != "/usr/bin/chromium" {
		t.Fatalf("linux: got %q", got)
	}
	if got := findAppBrowser("linux", "/opt/x/brave", noPath, func(p string) bool { return p == "/opt/x/brave" }); got != "/opt/x/brave" {
		t.Fatalf("preferred: got %q", got)
	}
	t.Setenv("ProgramFiles(x86)", `C:\Program Files (x86)`)
	edge := func(p string) bool { return strings.HasSuffix(p, `Microsoft\Edge\Application\msedge.exe`) }
	if got := findAppBrowser("windows", "", noPath, edge); !strings.HasSuffix(got, "msedge.exe") {
		t.Fatalf("windows: got %q", got)
	}
}

func TestAppWindowArgs(t *testing.T) {
	args := appWindowArgs("http://127.0.0.1:1/chat/", "/tmp/p")
	if args[0] != "--app=http://127.0.0.1:1/chat/" || args[len(args)-1] != "--user-data-dir=/tmp/p" {
		t.Fatalf("args %v", args)
	}
}

// End to end with stand-ins: a "python" that serves HTTP on the requested
// port and a "browser" that fetches the --app URL and exits (= the user
// closed the window). The run must open the GUI URL and stop the server.
func TestRunWindowCommandStopsServerWhenWindowCloses(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("shell stand-ins")
	}
	python3, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 not installed")
	}
	dir := t.TempDir()
	fakePy := filepath.Join(dir, "python")
	// args: .../g4f_native.py gui --host 127.0.0.1 --port N
	script := "#!/bin/sh\nexec " + python3 + " -m http.server \"$6\" --bind 127.0.0.1 --directory " + dir + " >/dev/null 2>&1\n"
	if err := os.WriteFile(fakePy, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	opened := filepath.Join(dir, "opened")
	fakeBrowser := filepath.Join(dir, "browser")
	browserScript := "#!/bin/sh\nfor a; do case \"$a\" in --app=*) echo \"${a#--app=}\" > " + opened + ";; esac; done\n"
	if err := os.WriteFile(fakeBrowser, []byte(browserScript), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("XDG_CONFIG_HOME", dir)
	done := make(chan int, 1)
	go func() {
		done <- runWindowCommand(context.Background(), dir, fakePy,
			[]string{"window", "--browser", fakeBrowser, "--path", "/"}, nil)
	}()
	select {
	case code := <-done:
		if code != 0 {
			t.Fatalf("exit code %d", code)
		}
	case <-time.After(30 * time.Second):
		t.Fatal("window mode did not return after the window closed")
	}
	data, err := os.ReadFile(opened)
	if err != nil {
		t.Fatal("browser was not opened:", err)
	}
	if !strings.HasPrefix(string(data), "http://127.0.0.1:") {
		t.Fatalf("opened %q", data)
	}
}
