package sokoban

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"

	leveldata "sokoban-fruit-fly/data/levels"
)

const DefaultLevelsDir = "data/levels"

// Load reads a level by name (from data/levels/*.txt) or direct .txt file path.
func Load(name string) (Board, error) {
	return LoadFromDir("", name)
}

// LoadFromDir reads a level from dir/<name>.txt, or directly from name if name
// is a path to a .txt file. When dir is empty, it searches for data/levels on
// disk (walking up from the working directory) and falls back to the embedded
// data/levels/*.txt files.
func LoadFromDir(dir, name string) (Board, error) {
	name = strings.TrimSpace(name)
	if name == "" {
		return Board{}, fmt.Errorf("unknown level %q", name)
	}
	if isLevelFilePath(name) {
		raw, err := os.ReadFile(name)
		if err != nil {
			return Board{}, fmt.Errorf("read level %q: %w", name, err)
		}
		return Parse(string(raw))
	}

	fileName := name
	if !strings.HasSuffix(strings.ToLower(fileName), ".txt") {
		fileName += ".txt"
	}

	if dir != "" {
		path := filepath.Join(dir, fileName)
		raw, err := os.ReadFile(path)
		if err != nil {
			if errors.Is(err, os.ErrNotExist) {
				return Board{}, fmt.Errorf("unknown level %q in %q", name, dir)
			}
			return Board{}, fmt.Errorf("read level %q: %w", path, err)
		}
		return Parse(string(raw))
	}

	if resolved := findDefaultLevelsDir(); resolved != "" {
		path := filepath.Join(resolved, fileName)
		raw, err := os.ReadFile(path)
		if err == nil {
			return Parse(string(raw))
		}
		if !errors.Is(err, os.ErrNotExist) {
			return Board{}, fmt.Errorf("read level %q: %w", path, err)
		}
	}

	raw, err := leveldata.FS.ReadFile(fileName)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return Board{}, fmt.Errorf("unknown level %q", name)
		}
		return Board{}, fmt.Errorf("read level %q: %w", name, err)
	}
	return Parse(string(raw))
}

// LevelNames returns the sorted level names discovered in data/levels/*.txt.
func LevelNames() []string {
	names, err := LevelNamesInDir("")
	if err != nil {
		return nil
	}
	return names
}

// LevelNamesInDir returns sorted level names (without .txt) from dir. When dir
// is empty, it reads data/levels/*.txt from disk and falls back to the embedded
// data/levels/*.txt files.
func LevelNamesInDir(dir string) ([]string, error) {
	if dir != "" {
		entries, err := os.ReadDir(dir)
		if err != nil {
			return nil, fmt.Errorf("read levels dir %q: %w", dir, err)
		}
		return extractLevelNames(entries), nil
	}
	if resolved := findDefaultLevelsDir(); resolved != "" {
		entries, err := os.ReadDir(resolved)
		if err == nil {
			return extractLevelNames(entries), nil
		}
	}
	entries, err := fs.ReadDir(leveldata.FS, ".")
	if err != nil {
		return nil, fmt.Errorf("read embedded levels: %w", err)
	}
	return extractLevelNames(entries), nil
}

func extractLevelNames(entries []fs.DirEntry) []string {
	names := make([]string, 0, len(entries))
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		n := entry.Name()
		if strings.HasSuffix(strings.ToLower(n), ".txt") {
			names = append(names, n[:len(n)-4])
		}
	}
	sort.Strings(names)
	return names
}

func isLevelFilePath(name string) bool {
	if strings.HasSuffix(strings.ToLower(name), ".txt") ||
		strings.ContainsAny(name, `/\`) {
		return true
	}
	info, err := os.Stat(name)
	return err == nil && !info.IsDir()
}

func findDefaultLevelsDir() string {
	wd, err := os.Getwd()
	if err != nil {
		return ""
	}
	for {
		candidate := filepath.Join(wd, DefaultLevelsDir)
		if info, err := os.Stat(candidate); err == nil && info.IsDir() {
			return candidate
		}
		parent := filepath.Dir(wd)
		if parent == wd {
			return ""
		}
		wd = parent
	}
}
