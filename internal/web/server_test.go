package web

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sokoban-fruit-fly/internal/eval"
	"sokoban-fruit-fly/internal/games/sokoban"
	"strings"
	"testing"
)

func TestWebEndpoints(t *testing.T) {
	srv := NewServer(Config{
		GraphDir:  "../../data/connectome",
		OutputDir: t.TempDir(),
		Neurons:   64,
		Seed:      1,
	})
	h := srv.Handler()

	t.Run("static index.html", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodGet, "/", nil)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("GET / status = %d, want 200", rec.Code)
		}
		if !strings.Contains(rec.Body.String(), "Sokoban Fruit Fly") {
			t.Fatalf("GET / body missing title")
		}
	})

	t.Run("GET /api/status", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodGet, "/api/status", nil)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d, want 200", rec.Code)
		}
		var out map[string]any
		if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil {
			t.Fatalf("invalid json: %v", err)
		}
		if out["network_mode"] != "lightweight" {
			t.Fatalf("network_mode = %v, want lightweight", out["network_mode"])
		}
		if out["feature_dimension"] != float64(64) {
			t.Fatalf("feature_dimension = %v, want 64", out["feature_dimension"])
		}
	})

	t.Run("GET /api/levels", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodGet, "/api/levels", nil)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d, want 200", rec.Code)
		}
		var out struct {
			Levels []LevelInfo `json:"levels"`
		}
		if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil {
			t.Fatalf("invalid json: %v", err)
		}
		if len(out.Levels) != 12 {
			t.Fatalf("got %d levels, want 12", len(out.Levels))
		}
	})

	t.Run("POST /api/model/predict", func(t *testing.T) {
		body := bytes.NewBufferString(`{"level":"level01","network_mode":"lightweight"}`)
		req := httptest.NewRequest(http.MethodPost, "/api/model/predict", body)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d, body=%s", rec.Code, rec.Body.String())
		}
		var out map[string]any
		if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil {
			t.Fatalf("invalid json: %v", err)
		}
		if out["chosen_action"] == "" {
			t.Fatalf("expected non-empty chosen_action")
		}
	})

	t.Run("GET /api/train/stream", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodGet, "/api/train/stream?level=level01&network_mode=lightweight&episodes=5&max_steps=20&save=false", nil)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d, body=%s", rec.Code, rec.Body.String())
		}
		body := rec.Body.String()
		if !strings.Contains(body, "event: start") || !strings.Contains(body, "event: episode") || !strings.Contains(body, "event: done") {
			t.Fatalf("SSE stream missing expected events:\n%s", body)
		}
	})

	t.Run("GET /api/train/stream with shaping", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodGet, "/api/train/stream?level=level02&network_mode=lightweight&episodes=10&max_steps=30&lr=0.03&shaping=true&save=false", nil)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d, body=%s", rec.Code, rec.Body.String())
		}
		body := rec.Body.String()
		if !strings.Contains(body, `"shaping":true`) {
			t.Fatalf("expected shaping:true in start event:\n%s", body)
		}
		if !strings.Contains(body, "event: done") {
			t.Fatalf("SSE stream missing done event:\n%s", body)
		}
	})

	t.Run("POST /api/eval", func(t *testing.T) {
		body := bytes.NewBufferString(`{"network_mode":"lightweight","neurons":64,"levels":"level01,level02","max_steps":20,"random_episodes":3}`)
		req := httptest.NewRequest(http.MethodPost, "/api/eval", body)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d, body=%s", rec.Code, rec.Body.String())
		}
		var rep eval.Report
		if err := json.Unmarshal(rec.Body.Bytes(), &rep); err != nil {
			t.Fatalf("invalid eval report json: %v", err)
		}
		if rep.SuccessRate.TotalLevels != 2 || len(rep.Results) != 2 {
			t.Fatalf("unexpected eval report totals: %+v", rep.SuccessRate)
		}
		if rep.Results[0].RandomBaseline == nil || rep.Results[0].RandomBaseline.Episodes != 3 {
			t.Fatalf("expected random_baseline with 3 episodes, got %+v", rep.Results[0].RandomBaseline)
		}
	})
}

func TestTrainingConvergesLevel01AndLogsLevel02(t *testing.T) {
	for _, tc := range []struct {
		level string
		eps   int
		lr    string
	}{
		{"level01", 150, "0.08"},
		{"level02", 300, "0.08"},
	} {
		t.Run(tc.level, func(t *testing.T) {
			srv := NewServer(Config{
				GraphDir:  "../../data/connectome",
				OutputDir: t.TempDir(),
				Neurons:   64,
				Seed:      1,
			})
			h := srv.Handler()
			req := httptest.NewRequest(http.MethodGet, "/api/train/stream?level="+tc.level+"&network_mode=lightweight&episodes="+itoa(tc.eps)+"&max_steps=50&lr="+tc.lr+"&shaping=true&save=false", nil)
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, req)
			if rec.Code != http.StatusOK {
				t.Fatalf("status = %d", rec.Code)
			}
			b, err := sokoban.Load(tc.level)
			if err != nil {
				t.Fatal(err)
			}
			res, err := eval.Run(b, srv.activePolicy, srv.activeExtractor, 50)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("%s greedy eval after %d eps: success=%v steps=%d reward=%.1f", tc.level, tc.eps, res.Success, res.Steps, res.Reward)
			if tc.level == "level01" && !res.Success {
				t.Fatalf("expected level01 to be solved by greedy eval, got steps=%d reward=%.1f", res.Steps, res.Reward)
			}
		})
	}
}

func itoa(n int) string {
	b, _ := json.Marshal(n)
	return string(b)
}

func TestPerLevelCheckpointsDoNotOverwrite(t *testing.T) {
	outDir := t.TempDir()
	srv := NewServer(Config{
		GraphDir:  "../../data/connectome",
		OutputDir: outDir,
		Neurons:   64,
		Seed:      1,
	})
	h := srv.Handler()

	// Train level01 (100 eps with shaping) and save.
	req1 := httptest.NewRequest(http.MethodGet, "/api/train/stream?level=level01&network_mode=lightweight&episodes=100&max_steps=50&lr=0.08&shaping=true&save=true", nil)
	rec1 := httptest.NewRecorder()
	h.ServeHTTP(rec1, req1)
	if rec1.Code != http.StatusOK {
		t.Fatalf("train level01 status = %d", rec1.Code)
	}

	// Train level02 and save (must NOT overwrite level01 checkpoint).
	req2 := httptest.NewRequest(http.MethodGet, "/api/train/stream?level=level02&network_mode=lightweight&episodes=20&max_steps=30&lr=0.08&shaping=true&save=true", nil)
	rec2 := httptest.NewRecorder()
	h.ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusOK {
		t.Fatalf("train level02 status = %d", rec2.Code)
	}

	// Check /api/checkpoints lists both.
	reqC := httptest.NewRequest(http.MethodGet, "/api/checkpoints?network_mode=lightweight", nil)
	recC := httptest.NewRecorder()
	h.ServeHTTP(recC, reqC)
	if recC.Code != http.StatusOK {
		t.Fatalf("checkpoints status = %d", recC.Code)
	}
	var ckpts struct {
		Checkpoints []map[string]any `json:"checkpoints"`
	}
	if err := json.Unmarshal(recC.Body.Bytes(), &ckpts); err != nil {
		t.Fatalf("invalid json: %v", err)
	}
	if len(ckpts.Checkpoints) != 2 {
		t.Fatalf("expected 2 per-level checkpoints, got %d: %s", len(ckpts.Checkpoints), recC.Body.String())
	}

	// Fresh server instance should auto-load level01's saved checkpoint from disk and still solve it in 1 step!
	srv2 := NewServer(Config{
		GraphDir:  "../../data/connectome",
		OutputDir: outDir,
		Neurons:   64,
		Seed:      1,
	})
	h2 := srv2.Handler()
	reqP := httptest.NewRequest(http.MethodPost, "/api/model/predict", bytes.NewBufferString(`{"level":"level01","network_mode":"lightweight"}`))
	recP := httptest.NewRecorder()
	h2.ServeHTTP(recP, reqP)
	if recP.Code != http.StatusOK {
		t.Fatalf("predict level01 status = %d", recP.Code)
	}
	var pred map[string]any
	if err := json.Unmarshal(recP.Body.Bytes(), &pred); err != nil {
		t.Fatalf("invalid json: %v", err)
	}
	if pred["chosen_action"] != "DOWN" {
		t.Fatalf("expected level01 restored model to pick DOWN, got %v (source=%v)", pred["chosen_action"], pred["policy_source"])
	}

	// Resume training on level01 and verify SSE reports resumed:true and best_wins >= 1.
	reqR := httptest.NewRequest(http.MethodGet, "/api/train/stream?level=level01&network_mode=lightweight&episodes=15&max_steps=30&lr=0.05&shaping=true&resume=true&save=false", nil)
	recR := httptest.NewRecorder()
	h2.ServeHTTP(recR, reqR)
	if recR.Code != http.StatusOK {
		t.Fatalf("resume train status = %d", recR.Code)
	}
	rb := recR.Body.String()
	if !strings.Contains(rb, `"resumed":true`) {
		t.Fatalf("expected resumed:true in stream:\n%s", rb)
	}
	if !strings.Contains(rb, `"best_wins":1`) {
		t.Fatalf("expected best_wins:1 in done event:\n%s", rb)
	}
}

func TestGenerateRandomLevelWithWalls(t *testing.T) {
	srv := NewServer(Config{
		GraphDir:  "../../data/connectome",
		OutputDir: t.TempDir(),
		Neurons:   64,
		Seed:      1,
	})
	h := srv.Handler()

	req := httptest.NewRequest(http.MethodPost, "/api/levels/generate", bytes.NewBufferString(`{"width":8,"height":6,"boxes":1,"walls":5,"seed":42}`))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("generate status = %d, body=%s", rec.Code, rec.Body.String())
	}
	var out map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil {
		t.Fatalf("invalid json: %v", err)
	}
	name, _ := out["name"].(string)
	if name != "random01" {
		t.Fatalf("expected name random01, got %q", name)
	}
	raw, _ := out["raw"].(string)
	if !strings.Contains(raw, "#") || !strings.Contains(raw, "$") || !strings.Contains(raw, ".") || !strings.Contains(raw, "@") {
		t.Fatalf("invalid generated board:\n%s", raw)
	}
	minSteps, _ := out["min_steps"].(float64)
	if minSteps < 2 {
		t.Fatalf("expected min_steps >= 2, got %v", minSteps)
	}
	t.Logf("generated %s (min_steps=%v):\n%s", name, minSteps, raw)

	// Verify it appears in /api/levels and works in /api/model/predict.
	reqL := httptest.NewRequest(http.MethodGet, "/api/levels", nil)
	recL := httptest.NewRecorder()
	h.ServeHTTP(recL, reqL)
	if !strings.Contains(recL.Body.String(), `"name":"random01"`) {
		t.Fatalf("random01 missing from /api/levels")
	}

	reqP := httptest.NewRequest(http.MethodPost, "/api/model/predict", bytes.NewBufferString(`{"level":"random01","network_mode":"lightweight"}`))
	recP := httptest.NewRecorder()
	h.ServeHTTP(recP, reqP)
	if recP.Code != http.StatusOK {
		t.Fatalf("predict random01 status = %d, body=%s", recP.Code, recP.Body.String())
	}
}
