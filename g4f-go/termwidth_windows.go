//go:build windows

package main

import (
	"os"
	"strconv"

	"golang.org/x/sys/windows"
)

func terminalWidth(f *os.File) int {
	if f != nil {
		var info windows.ConsoleScreenBufferInfo
		if err := windows.GetConsoleScreenBufferInfo(windows.Handle(f.Fd()), &info); err == nil {
			w := int(info.Window.Right - info.Window.Left + 1)
			if w > 0 {
				return w
			}
		}
	}
	if cols := os.Getenv("COLUMNS"); cols != "" {
		if n, err := strconv.Atoi(cols); err == nil && n > 0 {
			return n
		}
	}
	return 0
}
