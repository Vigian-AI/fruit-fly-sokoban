package sim

import "testing"

func TestFeaturesGridDynamicSizes(t *testing.T) {
	net := New(Config{Neurons: 32, Ticks: 8, Seed: 7})

	small := make([]float64, 5*5*4)
	small[0] = 1
	small[5*5*3+7] = 1

	large := make([]float64, 10*7*4)
	large[0] = 1
	large[10*7*3+25] = 1

	fSmall1, err := net.FeaturesGrid(5, 5, small)
	if err != nil {
		t.Fatalf("small grid failed: %v", err)
	}
	fLarge, err := net.FeaturesGrid(10, 7, large)
	if err != nil {
		t.Fatalf("large grid failed: %v", err)
	}
	fSmall2, err := net.FeaturesGrid(5, 5, small)
	if err != nil {
		t.Fatalf("second small grid call failed: %v", err)
	}

	if len(fSmall1) != 32 || len(fLarge) != 32 {
		t.Fatalf("unexpected feature lengths: small=%d large=%d", len(fSmall1), len(fLarge))
	}
	for i := range fSmall1 {
		if fSmall1[i] != fSmall2[i] {
			t.Fatalf("feature %d not deterministic across different board sizes: %v != %v", i, fSmall1[i], fSmall2[i])
		}
	}
}

func TestFeaturesGridValidation(t *testing.T) {
	net := New(Config{Neurons: 16, Seed: 1})
	if _, err := net.FeaturesGrid(0, 5, nil); err == nil {
		t.Fatal("expected error for zero width")
	}
	if _, err := net.FeaturesGrid(5, 5, make([]float64, 10)); err == nil {
		t.Fatal("expected error for mismatched input length")
	}
}
