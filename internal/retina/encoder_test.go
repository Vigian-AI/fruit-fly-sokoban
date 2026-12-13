package retina

import (
	"sokoban-fruit-fly/internal/games/sokoban"
	"testing"
)

func TestEncoderReadsBoardSizePerLevel(t *testing.T) {
	enc := New(1, 48)
	levelNames := []string{"level01", "level02", "level09"}
	for _, name := range levelNames {
		b, err := sokoban.Load(name)
		if err != nil {
			t.Fatalf("load %s: %v", name, err)
		}
		x, err := enc.Encode(b, b.Start())
		if err != nil {
			t.Fatalf("encode %s (%dx%d): %v", name, b.Width, b.Height, err)
		}
		if len(x) != 48 {
			t.Fatalf("%s: got %d features, want 48", name, len(x))
		}
	}
}
