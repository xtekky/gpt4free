package main

// Window mode: `g4f-go window` (or `g4f-go gui --window`) starts the g4f web
// GUI on a free loopback port and opens it in its own native window instead
// of a browser tab. The window is an installed Chromium-family browser in app
// mode (--app: no tabs, no address bar) with a dedicated profile, so it runs
// as its own process: closing the window stops the GUI server.
//
// No webview library is linked: g4f-go stays a static, CGO-free binary. When
// no Chromium-family browser is found the GUI opens in the default browser
// and the server runs until Ctrl-C.

import (
	"context"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"
)

const windowStartTimeout = 90 * time.Second

// isWindowCommand reports whether args ask for window mode.
func isWindowCommand(args []string) bool {
	if len(args) == 0 {
		return false
	}
	if args[0] == "window" {
		return true
	}
	if args[0] == "gui" {
		for _, a := range args[1:] {
			if a == "--window" || a == "-w" {
				return true
			}
		}
	}
	return false
}

// windowOptions are the parsed window-mode flags; Rest goes to `g4f gui`.
type windowOptions struct {
	Port    int
	Path    string
	Browser string
	Rest    []string
}

func parseWindowArgs(args []string) (windowOptions, error) {
	o := windowOptions{Path: "/chat/", Browser: os.Getenv("G4F_WINDOW_BROWSER")}
	if len(args) > 0 && (args[0] == "window" || args[0] == "gui") {
		args = args[1:]
	}
	for i := 0; i < len(args); i++ {
		a := args[i]
		value := func() (string, error) {
			if j := strings.IndexByte(a, '='); j > 0 {
				return a[j+1:], nil
			}
			if i+1 >= len(args) {
				return "", fmt.Errorf("%s requires a value", a)
			}
			i++
			return args[i], nil
		}
		name := a
		if j := strings.IndexByte(a, '='); j > 0 {
			name = a[:j]
		}
		switch name {
		case "--window", "-w":
		case "--port", "-p":
			v, err := value()
			if err != nil {
				return o, err
			}
			port, err := strconv.Atoi(v)
			if err != nil || port < 1 || port > 65535 {
				return o, fmt.Errorf("invalid port %q", v)
			}
			o.Port = port
		case "--path":
			v, err := value()
			if err != nil {
				return o, err
			}
			if !strings.HasPrefix(v, "/") {
				v = "/" + v
			}
			o.Path = v
		case "--browser":
			v, err := value()
			if err != nil {
				return o, err
			}
			o.Browser = v
		case "--host":
			// Window mode always serves on loopback only.
			if _, err := value(); err != nil {
				return o, err
			}
		default:
			o.Rest = append(o.Rest, a)
		}
	}
	return o, nil
}

// runWindowCommand runs the GUI server and the app window until either ends.
func runWindowCommand(ctx context.Context, binDir, py string, args []string, extraEnv []string) int {
	o, err := parseWindowArgs(args)
	if err != nil {
		fmt.Fprintln(os.Stderr, "g4f-go window:", err)
		return 2
	}
	if o.Port == 0 {
		if o.Port, err = freeLoopbackPort(); err != nil {
			fmt.Fprintln(os.Stderr, "g4f-go window:", err)
			return 1
		}
	}
	base := fmt.Sprintf("http://127.0.0.1:%d", o.Port)

	pyArgs, err := nativeEntryArgs(binDir, append([]string{"gui",
		"--host", "127.0.0.1", "--port", strconv.Itoa(o.Port)}, o.Rest...))
	if err != nil {
		fmt.Fprintln(os.Stderr, "g4f-go window:", err)
		return 1
	}

	serverCtx, stopServer := context.WithCancel(ctx)
	defer stopServer()
	server := exec.CommandContext(serverCtx, py, pyArgs...)
	server.Stdout = os.Stdout
	server.Stderr = os.Stderr
	server.Env = pythonEnv(extraEnv...)
	if err := server.Start(); err != nil {
		fmt.Fprintln(os.Stderr, "g4f-go window: starting the GUI:", err)
		return 1
	}
	serverDone := make(chan error, 1)
	go func() { serverDone <- server.Wait() }()

	fmt.Fprintf(os.Stderr, "g4f-go window: starting the GUI on %s ...\n", base)
	if err := waitForHTTP(ctx, base+"/", windowStartTimeout, serverDone); err != nil {
		fmt.Fprintln(os.Stderr, "g4f-go window:", err)
		stopServer()
		return 1
	}

	window, err := openAppWindow(base+o.Path, o.Browser)
	if err != nil {
		fmt.Fprintln(os.Stderr, "g4f-go window:", err)
	}
	if window == nil {
		// Fallback: default browser; the server runs until Ctrl-C.
		fmt.Fprintln(os.Stderr, "g4f-go window: no Chromium-family browser found (Edge, Chrome, Chromium, Brave); opening the default browser. Press Ctrl-C to stop.")
		if err := openDefaultBrowser(base + o.Path); err != nil {
			fmt.Fprintf(os.Stderr, "g4f-go window: open %s%s yourself (%v)\n", base, o.Path, err)
		}
		return exitCode(<-serverDone, ctx)
	}

	windowDone := make(chan error, 1)
	go func() { windowDone <- window.Wait() }()
	select {
	case <-windowDone:
		// Window closed: stop the GUI server.
		stopServer()
		<-serverDone
		return 0
	case err := <-serverDone:
		if window.Process != nil {
			_ = window.Process.Kill()
		}
		return exitCode(err, ctx)
	case <-ctx.Done():
		if window.Process != nil {
			_ = window.Process.Kill()
		}
		stopServer()
		<-serverDone
		return 130
	}
}

func exitCode(err error, ctx context.Context) int {
	if err == nil {
		return 0
	}
	if ctx.Err() != nil {
		return 130
	}
	if ee, ok := err.(*exec.ExitError); ok {
		return ee.ExitCode()
	}
	return 1
}

func freeLoopbackPort() (int, error) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, fmt.Errorf("finding a free port: %w", err)
	}
	defer l.Close()
	return l.Addr().(*net.TCPAddr).Port, nil
}

// waitForHTTP polls url until it answers, the server exits, or timeout.
func waitForHTTP(ctx context.Context, url string, timeout time.Duration, serverDone <-chan error) error {
	client := &http.Client{Timeout: 2 * time.Second}
	deadline := time.Now().Add(timeout)
	for {
		resp, err := client.Get(url)
		if err == nil {
			resp.Body.Close()
			return nil
		}
		if time.Now().After(deadline) {
			return fmt.Errorf("the GUI did not start within %s", timeout)
		}
		select {
		case err := <-serverDone:
			if err == nil {
				return fmt.Errorf("the GUI server exited before it was ready")
			}
			return fmt.Errorf("the GUI server exited before it was ready: %v", err)
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(250 * time.Millisecond):
		}
	}
}

// openAppWindow starts a Chromium-family browser in app mode. It returns
// (nil, nil) when none is installed.
func openAppWindow(url, preferred string) (*exec.Cmd, error) {
	exe := findAppBrowser(runtime.GOOS, preferred, exec.LookPath, isRegularFile)
	if exe == "" {
		return nil, nil
	}
	cmd := exec.Command(exe, appWindowArgs(url, windowProfileDir())...)
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("starting %s: %w", exe, err)
	}
	return cmd, nil
}

// appWindowArgs: a separate profile makes the browser start its own process
// (instead of handing the URL to a running instance and exiting at once),
// so its lifetime is the window's lifetime.
func appWindowArgs(url, profile string) []string {
	args := []string{
		"--app=" + url,
		"--no-first-run",
		"--no-default-browser-check",
		"--window-size=1200,860",
		"--class=g4f",
	}
	if profile != "" {
		args = append(args, "--user-data-dir="+profile)
	}
	return args
}

func windowProfileDir() string {
	dir, err := os.UserConfigDir()
	if err != nil {
		return ""
	}
	profile := filepath.Join(dir, "g4f-go", "window-profile")
	if err := os.MkdirAll(profile, 0o700); err != nil {
		return ""
	}
	return profile
}

func isRegularFile(p string) bool {
	st, err := os.Stat(p)
	return err == nil && !st.IsDir()
}

// findAppBrowser looks for a browser that supports --app. lookPath and
// exists are injected for tests.
func findAppBrowser(goos, preferred string, lookPath func(string) (string, error), exists func(string) bool) string {
	if preferred != "" {
		if exists(preferred) {
			return preferred
		}
		if p, err := lookPath(preferred); err == nil {
			return p
		}
	}
	switch goos {
	case "windows":
		var roots []string
		for _, env := range []string{"ProgramFiles", "ProgramFiles(x86)", "LocalAppData"} {
			if v := os.Getenv(env); v != "" {
				roots = append(roots, v)
			}
		}
		// Edge ships with Windows, so it is the usual hit.
		for _, rel := range []string{
			`Microsoft\Edge\Application\msedge.exe`,
			`Google\Chrome\Application\chrome.exe`,
			`BraveSoftware\Brave-Browser\Application\brave.exe`,
			`Chromium\Application\chrome.exe`,
		} {
			for _, root := range roots {
				if p := root + `\` + rel; exists(p) {
					return p
				}
			}
		}
		for _, name := range []string{"msedge", "chrome"} {
			if p, err := lookPath(name); err == nil {
				return p
			}
		}
	case "darwin":
		home, _ := os.UserHomeDir()
		for _, app := range []string{"Google Chrome", "Microsoft Edge", "Chromium", "Brave Browser", "Vivaldi"} {
			for _, root := range []string{"/Applications", filepath.Join(home, "Applications")} {
				if p := filepath.Join(root, app+".app", "Contents", "MacOS", app); exists(p) {
					return p
				}
			}
		}
	default:
		for _, name := range []string{
			"google-chrome", "google-chrome-stable", "chromium", "chromium-browser",
			"microsoft-edge", "microsoft-edge-stable", "brave-browser", "vivaldi",
		} {
			if p, err := lookPath(name); err == nil {
				return p
			}
		}
	}
	return ""
}

// openDefaultBrowser opens url in the system's default browser.
func openDefaultBrowser(url string) error {
	var cmd *exec.Cmd
	switch runtime.GOOS {
	case "windows":
		cmd = exec.Command("rundll32", "url.dll,FileProtocolHandler", url)
	case "darwin":
		cmd = exec.Command("open", url)
	default:
		cmd = exec.Command("xdg-open", url)
	}
	if err := cmd.Start(); err != nil {
		return err
	}
	go func() { _ = cmd.Wait() }()
	return nil
}
