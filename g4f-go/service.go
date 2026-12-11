package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"os/user"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
)

const (
	defaultServiceName = "g4f"
	serviceConfigName  = "service.json"
)

// ServiceSettings configures how g4f-go is installed as a system service.
type ServiceSettings struct {
	Name        string            `json:"name,omitempty"`
	Command     []string          `json:"command,omitempty"`
	Args        []string          `json:"args,omitempty"` // deprecated alias for Command
	WorkDir     string            `json:"workdir,omitempty"`
	User        string            `json:"user,omitempty"`
	Group       string            `json:"group,omitempty"`
	Environment map[string]string `json:"environment,omitempty"`
	Restart     string            `json:"restart,omitempty"`
	RestartSec  int               `json:"restart_sec,omitempty"`
	Description string            `json:"description,omitempty"`
	UserService bool              `json:"user_service,omitempty"`
	Enable      bool              `json:"enable,omitempty"`
	Now         bool              `json:"now,omitempty"`
}

func (s *ServiceSettings) normalize() {
	s.Name = strings.TrimSpace(s.Name)
	if s.Name == "" {
		s.Name = defaultServiceName
	}
	if len(s.Command) == 0 && len(s.Args) > 0 {
		s.Command = append([]string{}, s.Args...)
	}
	s.Args = nil
	if len(s.Command) == 0 {
		s.Command = []string{"api"}
	}
	s.WorkDir = strings.TrimSpace(s.WorkDir)
	s.User = strings.TrimSpace(s.User)
	s.Group = strings.TrimSpace(s.Group)
	s.Restart = strings.TrimSpace(s.Restart)
	if s.Restart == "" {
		s.Restart = "on-failure"
	}
	if s.RestartSec <= 0 {
		s.RestartSec = 5
	}
	s.Description = strings.TrimSpace(s.Description)
	if s.Description == "" {
		s.Description = "g4f (gpt4free) service"
	}
	if s.Environment == nil {
		s.Environment = map[string]string{}
	}
	clean := map[string]string{}
	for k, v := range s.Environment {
		k = strings.TrimSpace(k)
		if k == "" {
			continue
		}
		clean[k] = v
	}
	s.Environment = clean
}

func (s ServiceSettings) commandArgs() []string {
	if len(s.Command) > 0 {
		return append([]string{}, s.Command...)
	}
	return []string{"api"}
}

func printServiceHelp() {
	fmt.Print(`g4f-go service - install g4f-go as a systemd service

Usage:
  g4f-go service install [options] [-- <g4f args...>]
  g4f-go service uninstall [options]
  g4f-go service status [options]
  g4f-go service show [options]
  g4f-go service start|stop|restart [options]

Install options:
  --name NAME           service name (default: g4f)
  --user-service        install as a systemd user service (~/.config/systemd/user)
  --system              install as a system service (/etc/systemd/system)
  --workdir DIR         working directory for the service
  --user USER           User= for system services (default: current user)
  --group GROUP         Group= for system services
  --env KEY=VALUE       environment variable (repeatable)
  --restart POLICY      Restart= policy (default: on-failure)
  --restart-sec N       RestartSec= seconds (default: 5)
  --description TEXT    systemd unit description
  --enable              enable the service
  --now                 start the service immediately
  --force               overwrite an existing unit
  --dry-run             print the unit/settings without writing

The g4f command run by the service defaults to "api". Pass custom arguments
after "--", for example:

  g4f-go service install --enable --now -- api --port 8080
  g4f-go service install --user-service -- --bind 127.0.0.1:1337 gui

Settings are saved to the g4f config directory (` + serviceConfigName + `) so
"g4f-go service show" and reinstalls can reuse them.
`)
}

func runServiceCommand(args []string) int {
	if len(args) == 0 || args[0] == "help" || args[0] == "--help" || args[0] == "-h" {
		printServiceHelp()
		return 0
	}
	switch args[0] {
	case "install":
		return runServiceInstall(args[1:])
	case "uninstall", "remove":
		return runServiceUninstall(args[1:])
	case "status":
		return runServiceStatus(args[1:])
	case "show", "settings":
		return runServiceShow(args[1:])
	case "start", "stop", "restart", "enable", "disable":
		return runServiceControl(args[0], args[1:])
	default:
		fmt.Fprintf(os.Stderr, "g4f-go: service: unknown subcommand %q\n", args[0])
		fmt.Fprintln(os.Stderr, "usage: g4f-go service install|uninstall|status|show|start|stop|restart")
		return 2
	}
}

type serviceCLIOptions struct {
	Settings ServiceSettings
	Force    bool
	DryRun   bool
}

func parseServiceArgs(args []string, allowCommand bool) (serviceCLIOptions, error) {
	opts := serviceCLIOptions{}
	// Load saved defaults first, then let flags override.
	if saved, err := loadServiceSettings(defaultServiceName); err == nil {
		opts.Settings = saved
	}
	seenCommand := false
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if arg == "--" {
			if !allowCommand {
				return opts, fmt.Errorf("unexpected arguments after --")
			}
			opts.Settings.Command = append([]string{}, args[i+1:]...)
			seenCommand = true
			break
		}
		switch {
		case arg == "--name":
			i++
			if i >= len(args) {
				return opts, fmt.Errorf("%s requires a value", arg)
			}
			opts.Settings.Name = args[i]
		case strings.HasPrefix(arg, "--name="):
			opts.Settings.Name = strings.TrimPrefix(arg, "--name=")
		case arg == "--user-service":
			opts.Settings.UserService = true
		case arg == "--system":
	if strings.HasPrefix(args[0], "-") {
		return true
	}
	return false
}

			opts.Settings.UserService = false
		case arg == "--workdir" || arg == "--dir":
			i++
			if i >= len(args) {
				return opts, fmt.Errorf("%s requires a value", arg)
			}
			opts.Settings.WorkDir = args[i]
		case strings.HasPrefix(arg, "--workdir="):
			opts.Settings.WorkDir = strings.TrimPrefix(arg, "--workdir=")
		case strings.HasPrefix(arg, "--dir="):
			opts.Settings.WorkDir = strings.TrimPrefix(arg, "--dir=")
		case arg == "--user":
			i++
			if i >= len(args) {
				return opts, fmt.Errorf("%s requires a value", arg)
			}
			opts.Settings.User = args[i]
		case strings.HasPrefix(arg, "--user="):
			opts.Settings.User = strings.TrimPrefix(arg, "--user=")
		case arg == "--group":
			i++
			if i >= len(args) {
				return opts, fmt.Errorf("%s requires a value", arg)
			}
			opts.Settings.Group = args[i]
		case strings.HasPrefix(arg, "--group="):
			opts.Settings.Group = strings.TrimPrefix(arg, "--group=")
		case arg == "--env":
			i++
			if i >= len(args) {
				return opts, fmt.Errorf("%s requires KEY=VALUE", arg)
			}
			if err := setServiceEnv(&opts.Settings, args[i]); err != nil {
				return opts, err
			}
		case strings.HasPrefix(arg, "--env="):
			if err := setServiceEnv(&opts.Settings, strings.TrimPrefix(arg, "--env=")); err != nil {
				return opts, err
			}
		case arg == "--restart":
			i++
			if i >= len(args) {
				return opts, fmt.Errorf("%s requires a value", arg)
			}
			opts.Settings.Restart = args[i]
		case strings.HasPrefix(arg, "--restart="):
			opts.Settings.Restart = strings.TrimPrefix(arg, "--restart=")
		case arg == "--restart-sec":
			i++
			if i >= len(args) {
				return opts, fmt.Errorf("%s requires a value", arg)
			}
			n, err := strconv.Atoi(args[i])
			if err != nil || n <= 0 {
				return opts, fmt.Errorf("--restart-sec must be a positive integer")
			}
			opts.Settings.RestartSec = n
		case strings.HasPrefix(arg, "--restart-sec="):
			n, err := strconv.Atoi(strings.TrimPrefix(arg, "--restart-sec="))
			if err != nil || n <= 0 {
				return opts, fmt.Errorf("--restart-sec must be a positive integer")
			}
			opts.Settings.RestartSec = n
		case arg == "--description":
			i++
			if i >= len(args) {
				return opts, fmt.Errorf("%s requires a value", arg)
			}
			opts.Settings.Description = args[i]
		case strings.HasPrefix(arg, "--description="):
			opts.Settings.Description = strings.TrimPrefix(arg, "--description=")
		case arg == "--enable":
			opts.Settings.Enable = true
		case arg == "--no-enable":
			opts.Settings.Enable = false
		case arg == "--now":
			opts.Settings.Now = true
		case arg == "--no-now":
			opts.Settings.Now = false
		case arg == "--force":
			opts.Force = true
		case arg == "--dry-run" || arg == "-n":
			opts.DryRun = true
		case arg == "help" || arg == "--help" || arg == "-h":
			printServiceHelp()
			return opts, errHelp
		default:
			if allowCommand && !strings.HasPrefix(arg, "-") {
				// Treat remaining positional args as the service command.
				opts.Settings.Command = append([]string{}, args[i:]...)
				seenCommand = true
				_ = seenCommand
				return opts, nil
			}
			return opts, fmt.Errorf("unknown option %q", arg)
		}
	}
	return opts, nil
}

var errHelp = errors.New("help")

func setServiceEnv(s *ServiceSettings, kv string) error {
	k, v, ok := strings.Cut(kv, "=")
	k = strings.TrimSpace(k)
	if !ok || k == "" {
		return fmt.Errorf("invalid --env %q (expected KEY=VALUE)", kv)
	}
	if s.Environment == nil {
		s.Environment = map[string]string{}
	}
	s.Environment[k] = v
	return nil
}

func runServiceInstall(args []string) int {
	if runtime.GOOS != "linux" {
		fmt.Fprintln(os.Stderr, "g4f-go: service install is currently supported on Linux (systemd) only")
		return 1
	}
	opts, err := parseServiceArgs(args, true)
	if err != nil {
		if errors.Is(err, errHelp) {
			return 0
		}
		fmt.Fprintln(os.Stderr, "g4f-go:", err)
		return 2
	}
	settings := opts.Settings
	settings.normalize()

	exe, err := os.Executable()
	if err != nil {
		fmt.Fprintln(os.Stderr, "g4f-go:", err)
		return 1
	}
	if resolved, rerr := filepath.EvalSymlinks(exe); rerr == nil {
		exe = resolved
	}
	if settings.WorkDir == "" {
		if home, herr := os.UserHomeDir(); herr == nil {
			settings.WorkDir = home
		} else {
			settings.WorkDir = "/"
		}
	}
	if !settings.UserService && settings.User == "" {
		if u, uerr := user.Current(); uerr == nil && u.Username != "" {
			settings.User = u.Username
		}
	}
	if settings.UserService {
		// User services must not set User=/Group=.
		settings.User = ""
		settings.Group = ""
	}

	unitPath, err := serviceUnitPath(settings)
	if err != nil {
		fmt.Fprintln(os.Stderr, "g4f-go:", err)
		return 1
	}
	unit := renderSystemdUnit(exe, settings)

	if opts.DryRun {
		fmt.Printf("# settings: %s\n", serviceSettingsPath(settings.Name))
		printServiceSettings(settings)
		fmt.Printf("\n# unit: %s\n%s", unitPath, unit)
		return 0
	}

	if !opts.Force {
		if _, err := os.Stat(unitPath); err == nil {
			fmt.Fprintf(os.Stderr, "g4f-go: service unit already exists: %s (use --force to overwrite)\n", unitPath)
			return 1
		}
	}

	if err := os.MkdirAll(filepath.Dir(unitPath), 0o755); err != nil {
		fmt.Fprintln(os.Stderr, "g4f-go:", err)
		return 1
	}
	if err := os.WriteFile(unitPath, []byte(unit), 0o644); err != nil {
		fmt.Fprintln(os.Stderr, "g4f-go:", err)
		return 1
	}
	if err := saveServiceSettings(settings); err != nil {
		fmt.Fprintln(os.Stderr, "g4f-go: warning: could not save service settings:", err)
	}

	fmt.Printf("service: wrote %s\n", unitPath)
	if err := systemctl(settings, "daemon-reload"); err != nil {
		fmt.Fprintln(os.Stderr, "g4f-go:", err)
		return 1
	}
	if settings.Enable {
		if err := systemctl(settings, "enable", settings.Name); err != nil {
			fmt.Fprintln(os.Stderr, "g4f-go:", err)
			return 1
		}
		fmt.Printf("service: enabled %s\n", settings.Name)
	}
	if settings.Now {
		action := "start"
		// If already active, restart to pick up new unit/settings.
		if err := systemctl(settings, "is-active", "--quiet", settings.Name); err == nil {
			action = "restart"
		}
		if err := systemctl(settings, action, settings.Name); err != nil {
			fmt.Fprintln(os.Stderr, "g4f-go:", err)
			return 1
		}
		fmt.Printf("service: %sed %s\n", strings.TrimSuffix(action, "p"), settings.Name)
	}
	fmt.Println("service: install complete")
	printServiceSettings(settings)
	return 0
}

func runServiceUninstall(args []string) int {
	if runtime.GOOS != "linux" {
		fmt.Fprintln(os.Stderr, "g4f-go: service uninstall is currently supported on Linux (systemd) only")
		return 1
	}
	opts, err := parseServiceArgs(args, false)
	if err != nil {
		if errors.Is(err, errHelp) {
			return 0
		}
		fmt.Fprintln(os.Stderr, "g4f-go:", err)
		return 2
	}
	settings := opts.Settings
	settings.normalize()

	unitPath, err := serviceUnitPath(settings)
	if err != nil {
		fmt.Fprintln(os.Stderr, "g4f-go:", err)
		return 1
	}
	if opts.DryRun {
		fmt.Printf("service: would remove %s\n", unitPath)
		fmt.Printf("service: would remove %s\n", serviceSettingsPath(settings.Name))
		return 0
	}

	// Best-effort stop/disable before removing the unit.
	_ = systemctl(settings, "stop", settings.Name)
	_ = systemctl(settings, "disable", settings.Name)

	if err := os.Remove(unitPath); err != nil {
		if os.IsNotExist(err) {
			fmt.Fprintf(os.Stderr, "g4f-go: service unit not found: %s\n", unitPath)
		} else {
			fmt.Fprintln(os.Stderr, "g4f-go:", err)
			return 1
		}
	} else {
		fmt.Printf("service: removed %s\n", unitPath)
	}

	if err := systemctl(settings, "daemon-reload"); err != nil {
		fmt.Fprintln(os.Stderr, "g4f-go: warning:", err)
	}
	if err := os.Remove(serviceSettingsPath(settings.Name)); err != nil && !os.IsNotExist(err) {
		fmt.Fprintln(os.Stderr, "g4f-go: warning: could not remove service settings:", err)
	} else if err == nil {
		fmt.Printf("service: removed %s\n", serviceSettingsPath(settings.Name))
	}
	fmt.Println("service: uninstall complete")
	return 0
}

func runServiceStatus(args []string) int {
	opts, err := parseServiceArgs(args, false)
	if err != nil {
		if errors.Is(err, errHelp) {
			return 0
		}
		fmt.Fprintln(os.Stderr, "g4f-go:", err)
		return 2
	}
	settings := opts.Settings
	settings.normalize()
	unitPath, _ := serviceUnitPath(settings)
	fmt.Printf("service: %s\n", settings.Name)
	fmt.Printf("unit:    %s\n", unitPath)
	fmt.Printf("config:  %s\n", serviceSettingsPath(settings.Name))
	// Show systemd status when available.
	cmd := systemctlCommand(settings, "status", "--no-pager", settings.Name)
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	if err := cmd.Run(); err != nil {
		// status returns non-zero for inactive services; still useful output.
		if ee, ok := err.(*exec.ExitError); ok {
			return ee.ExitCode()
		}
		fmt.Fprintln(os.Stderr, "g4f-go:", err)
		return 1
	}
	return 0
}

func runServiceShow(args []string) int {
	opts, err := parseServiceArgs(args, false)
	if err != nil {
		if errors.Is(err, errHelp) {
			return 0
		}
		fmt.Fprintln(os.Stderr, "g4f-go:", err)
		return 2
	}
	settings := opts.Settings
	// Prefer saved settings if present.
	if saved, err := loadServiceSettings(settings.Name); err == nil {
		settings = saved
	}
	settings.normalize()
	printServiceSettings(settings)
	unitPath, err := serviceUnitPath(settings)
	if err == nil {
		if data, err := os.ReadFile(unitPath); err == nil {
			fmt.Printf("\n# %s\n%s", unitPath, string(data))
		}
	}
	return 0
}

func runServiceControl(action string, args []string) int {
	opts, err := parseServiceArgs(args, false)
	if err != nil {
		if errors.Is(err, errHelp) {
			return 0
		}
		fmt.Fprintln(os.Stderr, "g4f-go:", err)
		return 2
	}
	settings := opts.Settings
	settings.normalize()
	if err := systemctl(settings, action, settings.Name); err != nil {
		fmt.Fprintln(os.Stderr, "g4f-go:", err)
		return 1
	}
	fmt.Printf("service: %s %s\n", action, settings.Name)
	return 0
}

func printServiceSettings(s ServiceSettings) {
	fmt.Printf("name:        %s\n", s.Name)
	fmt.Printf("command:     %s\n", strings.Join(s.commandArgs(), " "))
	fmt.Printf("workdir:     %s\n", s.WorkDir)
	fmt.Printf("user:        %s\n", s.User)
	fmt.Printf("group:       %s\n", s.Group)
	fmt.Printf("restart:     %s (sec=%d)\n", s.Restart, s.RestartSec)
	fmt.Printf("user_service:%v\n", s.UserService)
	if len(s.Environment) > 0 {
		keys := make([]string, 0, len(s.Environment))
		for k := range s.Environment {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			fmt.Printf("env:         %s=%s\n", k, s.Environment[k])
		}
	}
}

func serviceSettingsPath(name string) string {
	name = sanitizeServiceName(name)
	return filepath.Join(configDir(), "services", name+"."+serviceConfigName)
}

func loadServiceSettings(name string) (ServiceSettings, error) {
	name = sanitizeServiceName(name)
	path := serviceSettingsPath(name)
	data, err := os.ReadFile(path)
	if err != nil {
		return ServiceSettings{Name: name}, err
	}
	var s ServiceSettings
	if err := json.Unmarshal(data, &s); err != nil {
		return ServiceSettings{Name: name}, err
	}
	if s.Name == "" {
		s.Name = name
	}
	s.normalize()
	return s, nil
}

func saveServiceSettings(s ServiceSettings) error {
	s.normalize()
	path := serviceSettingsPath(s.Name)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	data, err := json.MarshalIndent(s, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	return os.WriteFile(path, data, 0o644)
}

func sanitizeServiceName(name string) string {
	name = strings.TrimSpace(name)
	if name == "" {
		return defaultServiceName
	}
	// keep simple safe chars
	var b strings.Builder
	for _, r := range name {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '-' || r == '_' || r == '.' {
			b.WriteRune(r)
		} else {
			b.WriteByte('-')
		}
	}
	out := strings.Trim(b.String(), "-.")
	if out == "" {
		return defaultServiceName
	}
	return out
}

func serviceUnitPath(s ServiceSettings) (string, error) {
	name := sanitizeServiceName(s.Name)
	if s.UserService {
		home, err := os.UserHomeDir()
		if err != nil {
			return "", err
		}
		return filepath.Join(home, ".config", "systemd", "user", name+".service"), nil
	}
	return filepath.Join("/etc/systemd/system", name+".service"), nil
}

func renderSystemdUnit(exe string, s ServiceSettings) string {
	s.normalize()
	var b strings.Builder
	b.WriteString("[Unit]\n")
	b.WriteString("Description=" + s.Description + "\n")
	b.WriteString("After=network-online.target\n")
	b.WriteString("Wants=network-online.target\n\n")

	b.WriteString("[Service]\n")
	b.WriteString("Type=simple\n")
	b.WriteString("ExecStart=" + systemdExecStart(exe, s.commandArgs()) + "\n")
	if s.WorkDir != "" {
		b.WriteString("WorkingDirectory=" + s.WorkDir + "\n")
	}
	if !s.UserService {
		if s.User != "" {
			b.WriteString("User=" + s.User + "\n")
		}
		if s.Group != "" {
			b.WriteString("Group=" + s.Group + "\n")
		}
	}
	b.WriteString("Restart=" + s.Restart + "\n")
	b.WriteString("RestartSec=" + strconv.Itoa(s.RestartSec) + "\n")
	b.WriteString("NoNewPrivileges=true\n")
	// Make sure common install locations are reachable.
	b.WriteString("Environment=PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\n")

	keys := make([]string, 0, len(s.Environment))
	for k := range s.Environment {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		b.WriteString("Environment=" + systemdQuoteEnv(k, s.Environment[k]) + "\n")
	}
	b.WriteString("\n[Install]\n")
	if s.UserService {
		b.WriteString("WantedBy=default.target\n")
	} else {
		b.WriteString("WantedBy=multi-user.target\n")
	}
	return b.String()
}

func systemdExecStart(exe string, args []string) string {
	parts := make([]string, 0, 1+len(args))
	parts = append(parts, systemdEscapeArg(exe))
	for _, a := range args {
		parts = append(parts, systemdEscapeArg(a))
	}
	return strings.Join(parts, " ")
}

func systemdEscapeArg(s string) string {
	if s == "" {
		return "\"\""
	}
	// systemd accepts simple quoting; keep it readable and safe.
	if strings.ContainsAny(s, " \t\n\"\\") {
		repl := strings.ReplaceAll(s, "\\", "\\\\")
		repl = strings.ReplaceAll(repl, "\"", "\\\"")
		return "\"" + repl + "\""
	}
	return s
}

func systemdQuoteEnv(k, v string) string {
	// Environment= values may need quoting when containing spaces or special chars.
	if v == "" {
		return k + "="
	}
	if strings.ContainsAny(v, " \t\n\"'\\") || strings.HasPrefix(v, "\"") {
		repl := strings.ReplaceAll(v, "\\", "\\\\")
		repl = strings.ReplaceAll(repl, "\"", "\\\"")
		return k + "=\"" + repl + "\""
	}
	return k + "=" + v
}

func systemctlCommand(s ServiceSettings, args ...string) *exec.Cmd {
	base := []string{}
	name := "systemctl"
	if s.UserService {
		base = append(base, "--user")
	}
	base = append(base, args...)
	cmd := exec.Command(name, base...)
	cmd.Env = os.Environ()
	return cmd
}

func systemctl(s ServiceSettings, args ...string) error {
	cmd := systemctlCommand(s, args...)
	var out bytes.Buffer
	cmd.Stdout = &out
	cmd.Stderr = &out
	if err := cmd.Run(); err != nil {
		msg := strings.TrimSpace(out.String())
		if msg != "" {
			return fmt.Errorf("systemctl %s: %w: %s", strings.Join(args, " "), err, msg)
		}
		return fmt.Errorf("systemctl %s: %w", strings.Join(args, " "), err)
	}
	return nil
}

func runSettingsCommand(args []string) int {
	name := defaultServiceName
	jsonOut := false
	for i := 0; i < len(args); i++ {
		arg := args[i]
		switch {
		case arg == "--json":
			jsonOut = true
		case arg == "--name":
			if i+1 >= len(args) {
				fmt.Fprintln(os.Stderr, "g4f-go: settings: --name requires a value")
				return 2
			}
			i++
			name = args[i]
		case strings.HasPrefix(arg, "--name="):
			name = strings.TrimPrefix(arg, "--name=")
		case arg == "help" || arg == "--help" || arg == "-h":
			fmt.Print(`g4f-go settings - show g4f-go configuration and service settings

Usage:
  g4f-go settings
  g4f-go settings --json
  g4f-go settings --name g4f

Shows paths used by g4f-go and the saved systemd service settings (if any).
`)
			return 0
		default:
			fmt.Fprintf(os.Stderr, "g4f-go: settings: unknown option %q\n", arg)
			return 2
		}
	}
	name = sanitizeServiceName(name)
	cfg := configDir()
	settingsPath := serviceSettingsPath(name)
	settings, settingsErr := loadServiceSettings(name)
	if settingsErr == nil {
		settings.normalize()
	} else {
		settings = ServiceSettings{Name: name}
		settings.normalize()
	}

	info := map[string]any{
		"config_dir":             cfg,
		"cache_dir":              pythonCacheDir(),
		"install_dir":            installDir(),
		"service_name":           name,
		"service_config_path":    settingsPath,
		"service_settings":       settings,
		"service_settings_found": settingsErr == nil,
	}
	if exe, err := os.Executable(); err == nil {
		if resolved, rerr := filepath.EvalSymlinks(exe); rerr == nil {
			exe = resolved
		}
		info["executable"] = exe
	}
	if home, err := os.UserHomeDir(); err == nil {
		info["home"] = home
	}
	if jsonOut {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(info); err != nil {
			fmt.Fprintln(os.Stderr, "g4f-go:", err)
			return 1
		}
		return 0
	}

	fmt.Printf("config dir:   %s\n", cfg)
	fmt.Printf("cache dir:    %s\n", pythonCacheDir())
	fmt.Printf("install dir:  %s\n", installDir())
	if exe, ok := info["executable"].(string); ok {
		fmt.Printf("executable:   %s\n", exe)
	}
	fmt.Printf("service name: %s\n", name)
	fmt.Printf("service conf: %s\n", settingsPath)
	if settingsErr != nil {
		fmt.Println("service:      (no saved settings; run `g4f-go service install` to create)")
		return 0
	}
	fmt.Println("service:")
	printServiceSettings(settings)
	return 0
}
