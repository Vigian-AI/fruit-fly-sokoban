package config

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
)

const DefaultPath = "configs/default.json"

type Config struct {
	Level              string  `json:"level"`
	LevelsDir          string  `json:"levels_dir,omitempty"`
	NetworkMode        string  `json:"network_mode"`
	RawDir             string  `json:"raw_dir"`
	GraphDir           string  `json:"graph_dir"`
	OutputDir          string  `json:"output_dir"`
	Episodes           int     `json:"episodes"`
	MaxSteps           int     `json:"max_steps"`
	MaxStateVisits     int     `json:"max_state_visits,omitempty"`
	LearningRate       float64 `json:"learning_rate"`
	Gamma              float64 `json:"gamma"`
	ShapingScale       float64 `json:"shaping_scale,omitempty"`
	NormalizeFeatures  bool    `json:"normalize_features,omitempty"`
	TopKFeatures       int     `json:"top_k_features,omitempty"`
	NormalizeAdvantage bool    `json:"normalize_advantage,omitempty"`
	BatchEpisodes      int     `json:"batch_episodes,omitempty"`
	EntropyCoef        float64 `json:"entropy_coef,omitempty"`
	TempStart          float64 `json:"temp_start,omitempty"`
	TempEnd            float64 `json:"temp_end,omitempty"`
	HiddenDim          int     `json:"hidden_dim,omitempty"`
	Seed               int64   `json:"seed"`
	Neurons            int     `json:"neurons"`
	ConnectomeTicks    int     `json:"connectome_ticks"`
	FeatureWindows     int     `json:"feature_windows,omitempty"`
	StimulusCurrent    float64 `json:"stimulus_current,omitempty"`
	NeuronThreshold    float64 `json:"neuron_threshold,omitempty"`
	MinSynapses        int64   `json:"min_synapses"`
	SynapticGain       float64 `json:"synaptic_gain"`
}

func Load(path string) (Config, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return Config{}, fmt.Errorf("read config %q: %w", path, err)
	}
	var cfg Config
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&cfg); err != nil {
		return Config{}, fmt.Errorf("parse config %q: %w", path, err)
	}
	return cfg, nil
}
