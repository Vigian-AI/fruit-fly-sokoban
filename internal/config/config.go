package config

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
)

const DefaultPath = "configs/default.json"

type Config struct {
	Level           string  `json:"level"`
	LevelsDir       string  `json:"levels_dir,omitempty"`
	NetworkMode     string  `json:"network_mode"`
	RawDir          string  `json:"raw_dir"`
	GraphDir        string  `json:"graph_dir"`
	OutputDir       string  `json:"output_dir"`
	Episodes        int     `json:"episodes"`
	MaxSteps        int     `json:"max_steps"`
	LearningRate    float64 `json:"learning_rate"`
	Gamma           float64 `json:"gamma"`
	Seed            int64   `json:"seed"`
	Neurons         int     `json:"neurons"`
	ConnectomeTicks int     `json:"connectome_ticks"`
	MinSynapses     int64   `json:"min_synapses"`
	SynapticGain    float64 `json:"synaptic_gain"`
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
