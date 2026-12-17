package sokoban

import (
	"os"
	"path/filepath"
	"sokoban-fruit-fly/internal/game"
	"testing"
)

func TestParseAndPush(t *testing.T) {
	b, err := Parse("#####\n# @ #\n# $ #\n# . #\n#####")
	if err != nil {
		t.Fatal(err)
	}
	s := b.Start()
	if !b.Legal(s, game.Down) {
		t.Fatal("expected push to be legal")
	}
	s, moved, err := b.Step(s, game.Down)
	if err != nil || !moved {
		t.Fatalf("step: %v moved=%v", err, moved)
	}
	if !b.Won(s) {
		t.Fatal("box should be on target")
	}
}

func TestParsePlayerAtOriginAndBounds(t *testing.T) {
	b, err := Parse("@$.")
	if err != nil {
		t.Fatalf("player at (0,0) should be valid: %v", err)
	}
	if b.InitialPlayer != (game.Position{Row: 0, Col: 0}) {
		t.Fatalf("InitialPlayer = %+v, want {0 0}", b.InitialPlayer)
	}
	s := b.Start()
	if b.Legal(s, game.Up) || b.Legal(s, game.Left) {
		t.Fatal("expected out-of-bounds moves from (0,0) to be illegal")
	}
	if !b.Legal(s, game.Right) {
		t.Fatal("expected push right from (0,0) to be legal")
	}
	next, moved, err := b.Step(s, game.Right)
	if err != nil || !moved || !b.Won(next) {
		t.Fatalf("push right failed: err=%v moved=%v won=%v", err, moved, b.Won(next))
	}

	// Also verify '+' (player on target) at (0,0)
	b2, err := Parse("+ $")
	if err != nil {
		t.Fatalf("player-on-target '+' at (0,0) should be valid: %v", err)
	}
	if b2.InitialPlayer != (game.Position{Row: 0, Col: 0}) || !b2.Targets[game.Position{Row: 0, Col: 0}] {
		t.Fatalf("unexpected board for '+' at (0,0): %+v", b2)
	}
}

func TestParsePlayerValidation(t *testing.T) {
	if _, err := Parse("#####\n# $ #\n# . #\n#####"); err == nil {
		t.Fatal("expected error for level with no player")
	}
	if _, err := Parse("#####\n#@@ #\n# $ #\n# . #\n#####"); err == nil {
		t.Fatal("expected error for level with multiple players")
	}
}

func TestCornerDeadlock(t *testing.T) {
	b, err := Parse("####\n#@ #\n#$ #\n# .#\n####")
	if err != nil {
		t.Fatal(err)
	}
	s, moved, err := b.Step(b.Start(), game.Down)
	if err != nil || !moved {
		t.Fatal(err)
	}
	if !b.Deadlocked(s) {
		t.Fatal("expected corner deadlock")
	}
}

func TestBuiltInLevels(t *testing.T) {
	names := LevelNames()
	if len(names) != 12 {
		t.Fatalf("expected 12 levels from data/levels/*.txt, got %d (%v)", len(names), names)
	}
	for _, name := range names {
		b, err := Load(name)
		if err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		if len(b.InitialBoxes) == 0 {
			t.Errorf("%s: level has no boxes", name)
		}
		if len(b.Targets) == 0 {
			t.Errorf("%s: level has no targets", name)
		}
	}
}

func TestLoadFromDirAndTxtFile(t *testing.T) {
	dir := t.TempDir()
	customPath := filepath.Join(dir, "custom01.txt")
	if err := os.WriteFile(customPath, []byte("#####\n#@$.#\n#####\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	names, err := LevelNamesInDir(dir)
	if err != nil {
		t.Fatalf("LevelNamesInDir: %v", err)
	}
	if len(names) != 1 || names[0] != "custom01" {
		t.Fatalf("got names %v, want [custom01]", names)
	}

	b1, err := LoadFromDir(dir, "custom01")
	if err != nil {
		t.Fatalf("LoadFromDir: %v", err)
	}
	b2, err := Load(customPath)
	if err != nil {
		t.Fatalf("Load direct path: %v", err)
	}
	if b1.Width != 5 || b1.Height != 3 || b2.Width != 5 || b2.Height != 3 {
		t.Fatalf("unexpected dimensions: b1=%dx%d b2=%dx%d", b1.Width, b1.Height, b2.Width, b2.Height)
	}
}

func TestMinBoxTargetDistance(t *testing.T) {
	// 1-box level06: box at (2,3), target at (2,5) -> distance 2
	b, err := Load("level06")
	if err != nil {
		t.Fatal(err)
	}
	s := b.Start()
	if got := b.MinBoxTargetDistance(s); got != 2 {
		t.Fatalf("level06 start distance = %d, want 2", got)
	}
	s1, _, _ := b.Step(s, game.Right)
	if got := b.MinBoxTargetDistance(s1); got != 1 {
		t.Fatalf("level06 after 1 push distance = %d, want 1", got)
	}
	s2, _, _ := b.Step(s1, game.Right)
	if got := b.MinBoxTargetDistance(s2); got != 0 {
		t.Fatalf("level06 solved distance = %d, want 0", got)
	}

	// 2-box bipartite matching test: boxes at (1,1) and (1,2), targets at (1,1) and (1,5)
	// Optimal 1-to-1 matching is 0 + 3 = 3 (not greedy nearest sum 0 + 1 = 1)
	b2, err := Parse("#######\n#*$  .#\n#  @  #\n#######")
	if err != nil {
		t.Fatal(err)
	}
	if got := b2.MinBoxTargetDistance(b2.Start()); got != 3 {
		t.Fatalf("2-box optimal matching distance = %d, want 3", got)
	}
}
