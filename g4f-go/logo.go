package main

import (
	"fmt"
	"io"
	"os"
	"strings"
)

// Raw lines of the shadow letterforms for "g4f-go".
var logoLines = []string{
	`  ██████╗  ██╗  ██╗ ███████╗            ██████╗   ██████╗ `,
	` ██╔════╝  ██║  ██║ ██╔════╝           ██╔════╝  ██╔═══██╗`,
	` ██║  ███╗ ███████║ █████╗    ██████╗  ██║  ███╗ ██║   ██║`,
	` ██║   ██║ ╚════██║ ██╔══╝    ╚═════╝  ██║   ██║ ██║   ██║`,
	` ╚██████╔╝      ██║ ██║                ╚██████╔╝ ╚██████╔╝`,
	`  ╚═════╝       ╚═╝ ╚═╝                 ╚═════╝   ╚═════╝ `,
}

const logoSubtitle = "      ⚡ Autonomous AI Reverse Engine • Native Go Runtime ⚡"

type rgbColor struct {
	r, g, b int
}

var logoGradient = []rgbColor{
	{0, 245, 255},   // electric cyan
	{110, 115, 255}, // neon indigo
	{200, 75, 250},  // purple-pink
	{255, 75, 160},  // hot magenta
	{0, 240, 195},   // emerald mint
}

var subGradient = []rgbColor{
	{90, 220, 255},  // soft cyan
	{175, 130, 255}, // lavender
	{255, 110, 195}, // pastel magenta
	{80, 235, 185},  // soft mint
}

func lerpColor(c1, c2 rgbColor, t float64) (int, int, int) {
	if t <= 0 {
		return c1.r, c1.g, c1.b
	}
	if t >= 1 {
		return c2.r, c2.g, c2.b
	}
	r := int(float64(c1.r) + float64(c2.r-c1.r)*t)
	g := int(float64(c1.g) + float64(c2.g-c1.g)*t)
	b := int(float64(c1.b) + float64(c2.b-c1.b)*t)
	return r, g, b
}

func sampleGradient(stops []rgbColor, t float64) (int, int, int) {
	if len(stops) == 0 {
		return 255, 255, 255
	}
	if len(stops) == 1 || t <= 0 {
		return stops[0].r, stops[0].g, stops[0].b
	}
	if t >= 1 {
		last := stops[len(stops)-1]
		return last.r, last.g, last.b
	}
	pos := t * float64(len(stops)-1)
	idx := int(pos)
	if idx >= len(stops)-1 {
		idx = len(stops) - 2
	}
	frac := pos - float64(idx)
	return lerpColor(stops[idx], stops[idx+1], frac)
}

// colorEnabled reports whether ANSI truecolor sequences should be emitted.
func colorEnabled(f *os.File) bool {
	// Explicit user override
	if force := os.Getenv("FORCE_COLOR"); force != "" && force != "0" {
		return true
	}
	if force := os.Getenv("G4F_COLOR"); force != "" && force != "0" {
		return true
	}

	// Standard NO_COLOR specification (https://no-color.org/)
	if os.Getenv("NO_COLOR") != "" {
		return false
	}

	// Dumb terminals do not support escape sequences
	if os.Getenv("TERM") == "dumb" {
		return false
	}

	// Check if f is a terminal
	if f == nil {
		return false
	}
	info, err := f.Stat()
	if err != nil {
		return false
	}
	return (info.Mode() & os.ModeCharDevice) != 0
}

// RenderLogo renders the ASCII art banner. If withColor is true, 24-bit truecolor
// ANSI sequences are applied across the gradient.
func RenderLogo(withColor bool) string {
	var b strings.Builder
	b.WriteString("\n")

	maxLen := 0
	for _, line := range logoLines {
		runes := []rune(line)
		if len(runes) > maxLen {
			maxLen = len(runes)
		}
	}
	if maxLen == 0 {
		maxLen = 1
	}

	for _, line := range logoLines {
		if !withColor {
			b.WriteString(line)
			b.WriteByte('\n')
			continue
		}

		runes := []rune(line)
		for x, r := range runes {
			if r == ' ' {
				b.WriteRune(' ')
				continue
			}
			t := float64(x) / float64(maxLen)
			cr, cg, cb := sampleGradient(logoGradient, t)
			fmt.Fprintf(&b, "\x1b[38;2;%d;%d;%dm%c\x1b[0m", cr, cg, cb, r)
		}
		b.WriteByte('\n')
	}

	// Subtitle
	b.WriteString("\n")
	if !withColor {
		b.WriteString(logoSubtitle)
		b.WriteString("\n\n")
		return b.String()
	}

	subRunes := []rune(logoSubtitle)
	subLen := len(subRunes)
	if subLen == 0 {
		subLen = 1
	}
	for x, r := range subRunes {
		if r == ' ' {
			b.WriteRune(' ')
			continue
		}
		t := float64(x) / float64(subLen)
		cr, cg, cb := sampleGradient(subGradient, t)
		fmt.Fprintf(&b, "\x1b[38;2;%d;%d;%dm%c\x1b[0m", cr, cg, cb, r)
	}
	b.WriteString("\n\n")
	return b.String()
}

// FprintLogo writes the logo to the given writer, rendering colors when appropriate.
func FprintLogo(w io.Writer) {
	colored := false
	if f, ok := w.(*os.File); ok {
		colored = colorEnabled(f)
	} else if os.Getenv("FORCE_COLOR") != "" && os.Getenv("FORCE_COLOR") != "0" {
		colored = true
	}
	fmt.Fprint(w, RenderLogo(colored))
}

// PrintLogo writes the logo to stdout.
func PrintLogo() {
	FprintLogo(os.Stdout)
}
