package web

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"sokoban-fruit-fly/internal/config"
)

func TestWebServerEndpoints(t *testing.T) {
	outDir := t.TempDir()
	cfg := config.Config{
		NetworkMode: "lightweight",
		Neurons:     16,
		MaxSteps:    20,
		Gamma:       0.99,
		Seed:        1,
	}

	srv := NewServer(Options{
		Config:    cfg,
		OutputDir: outDir,
		Mode:      "lightweight",
	})
	h := srv.Handler()

	// 1. Static index page
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("GET / status = %d, want 200", rec.Code)
	}

	// 2. GET /api/levels
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/levels", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /api/levels status = %d, want 200", rec.Code)
	}
	var levelsResp struct {
		Levels []levelDTO `json:"levels"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &levelsResp); err != nil {
		t.Fatalf("decode levels: %v", err)
	}
	if len(levelsResp.Levels) != 12 {
		t.Fatalf("got %d levels, want 12", len(levelsResp.Levels))
	}

	// 3. POST /api/train on level01
	trainBody, _ := json.Marshal(map[string]any{
		"levels":        "level01",
		"mode":          "lightweight",
		"episodes":      10,
		"max_steps":     15,
		"learning_rate": 0.05,
	})
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/train", bytes.NewReader(trainBody)))
	if rec.Code != http.StatusOK {
		t.Fatalf("POST /api/train status = %d, body=%s", rec.Code, rec.Body.String())
	}

	// 4. POST /api/eval on level01 (seen) + level03 (unseen) to verify all 5 indicators
	evalBody, _ := json.Marshal(map[string]any{
		"levels":    "level01,level03",
		"mode":      "lightweight",
		"max_steps": 15,
	})
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/eval", bytes.NewReader(evalBody)))
	if rec.Code != http.StatusOK {
		t.Fatalf("POST /api/eval status = %d, body=%s", rec.Code, rec.Body.String())
	}
	var evalResp struct {
		SuccessRate           map[string]any `json:"success_rate"`
		StepEfficiency        map[string]any `json:"step_efficiency"`
		Convergence           map[string]any `json:"convergence"`
		TrainingEffectiveness map[string]any `json:"training_effectiveness"`
		Generalization        struct {
			Available   bool `json:"available"`
			SeenTotal   int  `json:"seen_total"`
			UnseenTotal int  `json:"unseen_total"`
		} `json:"generalization"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &evalResp); err != nil {
		t.Fatalf("decode eval: %v", err)
	}
	if evalResp.SuccessRate == nil || evalResp.StepEfficiency == nil || evalResp.Convergence == nil || evalResp.TrainingEffectiveness == nil {
		t.Fatalf("missing indicator sections in /api/eval response: %s", rec.Body.String())
	}
	if !evalResp.Generalization.Available || evalResp.Generalization.SeenTotal != 1 || evalResp.Generalization.UnseenTotal != 1 {
		t.Fatalf("unexpected generalization response: %+v", evalResp.Generalization)
	}

	// 5. POST /api/agent/step on level01
	stepBody, _ := json.Marshal(map[string]any{
		"level": "level01",
		"mode":  "lightweight",
	})
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/agent/step", bytes.NewReader(stepBody)))
	if rec.Code != http.StatusOK {
		t.Fatalf("POST /api/agent/step status = %d, body=%s", rec.Code, rec.Body.String())
	}
	var stepResp struct {
		Action string             `json:"action"`
		Probs  map[string]float64 `json:"probs"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &stepResp); err != nil {
		t.Fatalf("decode step: %v", err)
	}
	if stepResp.Action == "" || len(stepResp.Probs) != 4 {
		t.Fatalf("unexpected step response: %+v", stepResp)
	}
}
