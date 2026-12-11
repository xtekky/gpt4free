package main

import (
	"bytes"
	"os"
	"strings"
	"testing"
)

func TestRenderLogoPlain(t *testing.T) {
	plain := RenderLogo(false)
	if !strings.Contains(plain, "██████╗") {
		t.Errorf("plain logo should contain block characters")
	}
	if strings.Contains(plain, "\x1b[") {
		t.Errorf("plain logo should not contain ANSI escape codes")
	}
	if !strings.Contains(plain, "Autonomous AI") {
		t.Errorf("plain logo should contain subtitle")
	}
}

func stripANSI(s string) string {
	var b strings.Builder
	inEsc := false
	for i := 0; i < len(s); i++ {
		if s[i] == 0x1b {
			inEsc = true
			continue
		}
		if inEsc {
			if s[i] == 'm' {
				inEsc = false
			}
			continue
		}
		b.WriteByte(s[i])
	}
	return b.String()
}

func TestRenderLogoColored(t *testing.T) {
	colored := RenderLogo(true)
	if !strings.Contains(colored, "\x1b[38;2;") {
		t.Errorf("colored logo should contain truecolor ANSI escapes")
	}
	if !strings.Contains(colored, "\x1b[0m") {
		t.Errorf("colored logo should reset ANSI styles")
	}
	stripped := stripANSI(colored)
	plain := RenderLogo(false)
	if stripped != plain {
		t.Errorf("stripped colored logo should match plain logo exactly")
	}
	if !strings.Contains(stripped, "Autonomous AI") {
		t.Errorf("colored logo should contain subtitle")
	}
}

func TestFprintLogo(t *testing.T) {
	var buf bytes.Buffer
	FprintLogo(&buf)
	if buf.Len() == 0 {
		t.Errorf("FprintLogo should write non-empty output")
	}
}

func TestRenderLogoWidthCompact(t *testing.T) {
	plain := RenderLogoWidth(false, 40)
	if strings.Contains(plain, "██████╗") {
		t.Errorf("compact logo should not contain full block banner")
	}
	if !strings.Contains(plain, "AI Reverse Engine") {
		t.Errorf("compact logo should contain compact subtitle")
	}
	if strings.Contains(plain, "\x1b[") {
		t.Errorf("compact plain logo should not contain ANSI escape codes")
	}
}

func TestRenderLogoWidthFull(t *testing.T) {
	plain := RenderLogoWidth(false, 80)
	if !strings.Contains(plain, "██████╗") {
		t.Errorf("wide logo should contain full block banner")
	}
	if !strings.Contains(plain, "Autonomous AI Reverse Engine") {
		t.Errorf("wide logo should contain full subtitle")
	}
}

func TestRenderLogoWidthCompactColored(t *testing.T) {
	colored := RenderLogoWidth(true, 40)
	if !strings.Contains(colored, "\x1b[38;2;") {
		t.Errorf("compact colored logo should contain ANSI escapes")
	}
	stripped := stripANSI(colored)
	plain := RenderLogoWidth(false, 40)
	if stripped != plain {
		t.Errorf("stripped compact colored logo should match plain compact logo")
	}
}

func TestColorEnabledNoColor(t *testing.T) {
	orig := os.Getenv("NO_COLOR")
	defer os.Setenv("NO_COLOR", orig)

	os.Setenv("NO_COLOR", "1")
	if colorEnabled(os.Stdout) {
		t.Errorf("colorEnabled should return false when NO_COLOR is set")
	}
}

func TestHasSubcommandLogo(t *testing.T) {
	if !hasSubcommand([]string{"logo"}) {
		t.Errorf("hasSubcommand should recognize 'logo'")
	}
}
