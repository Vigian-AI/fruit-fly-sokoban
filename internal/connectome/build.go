package connectome

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/apache/arrow-go/v18/arrow/array"
	"github.com/apache/arrow-go/v18/arrow/ipc"
	"sokoban-fruit-fly/internal/download"
)

type BuildConfig struct {
	RawDir           string
	OutDir           string
	MinSynapses      int64
	SynapticGain     float32
	DescendingCount  int
	VNCMotorCount    int
}

func DefaultBuildConfig(rawDir, outDir string) BuildConfig {
	return BuildConfig{
		RawDir:          rawDir,
		OutDir:          outDir,
		MinSynapses:     3,
		SynapticGain:    2.5,
		DescendingCount: 512,
		VNCMotorCount:   512,
	}
}

type neuronInfo struct {
	bodyID     int64
	superclass string
	cellType   string
	region     uint8
	hex1       float64
	hex2       float64
	hasHex     bool
	sign       float32
}

func Build(cfg BuildConfig) (*Graph, *Meta, error) {
	if cfg.MinSynapses <= 0 {
		cfg.MinSynapses = 1
	}
	if cfg.SynapticGain <= 0 {
		cfg.SynapticGain = 2.5
	}
	if cfg.DescendingCount <= 0 {
		cfg.DescendingCount = 512
	}
	if cfg.VNCMotorCount <= 0 {
		cfg.VNCMotorCount = 512
	}

	annPath := filepath.Join(cfg.RawDir, download.Annotations)
	ntPath := filepath.Join(cfg.RawDir, download.Neurotransmitters)
	wtPath := filepath.Join(cfg.RawDir, download.Weights)

	neurons, bodyToIdx, err := loadAnnotations(annPath)
	if err != nil {
		return nil, nil, err
	}
	if err := loadNeurotransmitters(ntPath, neurons, bodyToIdx); err != nil {
		return nil, nil, err
	}

	n := len(neurons)
	outDeg := make([]int64, n)
	inDeg := make([]float64, n)

	// Pass 1: count out-degrees and total incoming synaptic weights per neuron.
	totalEdges, err := scanWeights(wtPath, bodyToIdx, cfg.MinSynapses, func(pre, post int32, w int64) {
		outDeg[pre]++
		inDeg[post] += float64(w)
	})
	if err != nil {
		return nil, nil, err
	}

	start := make([]int64, n+1)
	for i := 0; i < n; i++ {
		start[i+1] = start[i] + outDeg[i]
	}

	target := make([]int32, totalEdges)
	weight := make([]float32, totalEdges)
	cursor := make([]int64, n)
	copy(cursor, start[:n])

	inDeg32 := make([]float32, n)
	for i, d := range inDeg {
		inDeg32[i] = float32(d)
	}

	// Pass 2: populate CSR edges with neurotransmitter-signed normalized weights.
	_, err = scanWeights(wtPath, bodyToIdx, cfg.MinSynapses, func(pre, post int32, w int64) {
		pos := cursor[pre]
		cursor[pre] = pos + 1
		target[pos] = post
		norm := float32(float64(w) / math.Max(inDeg[post], 1.0))
		weight[pos] = neurons[pre].sign * norm * cfg.SynapticGain
	})
	if err != nil {
		return nil, nil, err
	}

	region := make([]uint8, n)
	r16 := make([]int32, 0, 3500)
	r8 := make([]int32, 0, 1500)
	descCandidates := make([]int32, 0, 1500)
	motorCandidates := make([]int32, 0, 800)

	for i, info := range neurons {
		idx := int32(i)
		region[i] = info.region
		if info.cellType == "R1-R6" {
			r16 = append(r16, idx)
		} else if isR8Type(info.cellType) {
			r8 = append(r8, idx)
		}
		if info.superclass == "descending_neuron" {
			descCandidates = append(descCandidates, idx)
		} else if info.superclass == "vnc_motor" {
			motorCandidates = append(motorCandidates, idx)
		}
	}

	sortByOpticCoords := func(pool []int32) {
		sort.Slice(pool, func(i, j int) bool {
			a, b := neurons[pool[i]], neurons[pool[j]]
			if a.hasHex != b.hasHex {
				return a.hasHex
			}
			if a.hasHex {
				if a.hex1 != b.hex1 {
					return a.hex1 < b.hex1
				}
				if a.hex2 != b.hex2 {
					return a.hex2 < b.hex2
				}
			}
			return a.bodyID < b.bodyID
		})
	}
	sortByOpticCoords(r16)
	sortByOpticCoords(r8)

	if len(r16) == 0 || len(r8) == 0 {
		return nil, nil, fmt.Errorf("insufficient photoreceptor pools: R1-R6=%d R8=%d", len(r16), len(r8))
	}

	sortByInDegree := func(cands []int32) {
		sort.Slice(cands, func(i, j int) bool {
			di, dj := inDeg[cands[i]], inDeg[cands[j]]
			if di != dj {
				return di > dj
			}
			return neurons[cands[i]].bodyID < neurons[cands[j]].bodyID
		})
	}
	sortByInDegree(descCandidates)
	sortByInDegree(motorCandidates)

	if len(descCandidates) > cfg.DescendingCount {
		descCandidates = descCandidates[:cfg.DescendingCount]
	}
	if len(motorCandidates) > cfg.VNCMotorCount {
		motorCandidates = motorCandidates[:cfg.VNCMotorCount]
	}

	readout := make([]int32, 0, len(descCandidates)+len(motorCandidates))
	readout = append(readout, descCandidates...)
	readout = append(readout, motorCandidates...)

	meta := &Meta{
		Neurons:        n,
		Connections:    int(totalEdges),
		ReadoutClasses: make([]string, len(readout)),
		ReadoutTypes:   make([]string, len(readout)),
		ReadoutBodyIDs: make([]int64, len(readout)),
	}
	for i, idx := range readout {
		info := neurons[idx]
		meta.ReadoutClasses[i] = info.superclass
		meta.ReadoutTypes[i] = info.cellType
		meta.ReadoutBodyIDs[i] = info.bodyID
	}

	g := &Graph{
		N:           n,
		Start:       start,
		Target:      target,
		Weight:      weight,
		InDegree:    inDeg32,
		Region:      region,
		SensorPools: [][]int32{r16, r8},
		Readout:     readout,
	}

	if err := Save(cfg.OutDir, g, meta); err != nil {
		return nil, nil, err
	}
	return g, meta, nil
}

func Save(dir string, g *Graph, meta *Meta) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	tmpPath := filepath.Join(dir, "graph.bin.part")
	finalPath := filepath.Join(dir, "graph.bin")
	f, err := os.Create(tmpPath)
	if err != nil {
		return err
	}
	bw := bufio.NewWriterSize(f, 1<<20)
	var writeErr error
	put := func(v any) {
		if writeErr == nil {
			writeErr = binary.Write(bw, binary.LittleEndian, v)
		}
	}
	putLen := func(n int) {
		put(int64(n))
	}
	if _, err := bw.WriteString(graphMagic); err != nil {
		writeErr = err
	}
	put(int64(g.N))
	putLen(len(g.Start))
	put(g.Start)
	putLen(len(g.Target))
	put(g.Target)
	putLen(len(g.Weight))
	put(g.Weight)
	putLen(len(g.InDegree))
	put(g.InDegree)
	putLen(len(g.Region))
	put(g.Region)
	putLen(len(g.SensorPools))
	for _, pool := range g.SensorPools {
		putLen(len(pool))
		put(pool)
	}
	putLen(len(g.Readout))
	put(g.Readout)
	if writeErr == nil {
		writeErr = bw.Flush()
	}
	if closeErr := f.Close(); writeErr == nil {
		writeErr = closeErr
	}
	if writeErr != nil {
		_ = os.Remove(tmpPath)
		return fmt.Errorf("write graph.bin: %w", writeErr)
	}
	if err := os.Rename(tmpPath, finalPath); err != nil {
		_ = os.Remove(tmpPath)
		return err
	}

	mb, err := json.MarshalIndent(meta, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(dir, "meta.json"), mb, 0o644); err != nil {
		return err
	}
	return nil
}

func isR8Type(t string) bool {
	return t == "R8" || strings.HasPrefix(t, "R8")
}

func regionCode(superclass string) uint8 {
	switch superclass {
	case "ol_sensory", "ol_intrinsic", "visual_projection", "visual_centrifugal":
		return 1
	case "cb_intrinsic", "cb_sensory", "cb_motor", "cb_efferent", "cb_endocrine", "cb_sensory_tbc":
		return 2
	case "descending_neuron", "ascending_neuron", "sensory_ascending", "sensory_descending", "efferent_ascending", "efferent_descending":
		return 3
	case "vnc_intrinsic", "vnc_motor", "vnc_sensory", "vnc_efferent", "vnc_endocrine", "vnc_tbc", "vnc_sensory_tbc":
		return 4
	default:
		return 0
	}
}

func ntSign(nt string) float32 {
	switch strings.ToLower(strings.TrimSpace(nt)) {
	case "gaba", "glutamate":
		return -1.0
	default:
		// acetylcholine, histamine (photoreceptor drive in zero-baseline LIF),
		// dopamine, serotonin, octopamine, or unclear default to excitatory.
		return 1.0
	}
}

func loadAnnotations(path string) ([]neuronInfo, map[int64]int32, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, fmt.Errorf("open annotations: %w", err)
	}
	defer f.Close()
	r, err := ipc.NewFileReader(f)
	if err != nil {
		return nil, nil, fmt.Errorf("read annotations feather: %w", err)
	}
	defer r.Close()

	schema := r.Schema()
	colIdx := func(name string) (int, error) {
		idxs := schema.FieldIndices(name)
		if len(idxs) == 0 {
			return -1, fmt.Errorf("annotations missing column %q", name)
		}
		return idxs[0], nil
	}
	iBody, err := colIdx("bodyId")
	if err != nil {
		return nil, nil, err
	}
	iSuper, err := colIdx("superclass")
	if err != nil {
		return nil, nil, err
	}
	iType, err := colIdx("type")
	if err != nil {
		return nil, nil, err
	}
	iStatus, err := colIdx("status")
	if err != nil {
		return nil, nil, err
	}
	iHex1, err := colIdx("assignedOlHex1")
	if err != nil {
		return nil, nil, err
	}
	iHex2, err := colIdx("assignedOlHex2")
	if err != nil {
		return nil, nil, err
	}

	neurons := make([]neuronInfo, 0, 170000)
	bodyToIdx := make(map[int64]int32, 170000)

	for bi := 0; bi < r.NumRecords(); bi++ {
		rec, err := r.RecordBatchAt(bi)
		if err != nil {
			return nil, nil, fmt.Errorf("annotations batch %d: %w", bi, err)
		}
		cBody, ok := rec.Column(iBody).(*array.Int64)
		if !ok {
			rec.Release()
			return nil, nil, fmt.Errorf("annotations bodyId unexpected type %T", rec.Column(iBody))
		}
		cSuper, ok := rec.Column(iSuper).(*array.String)
		if !ok {
			rec.Release()
			return nil, nil, fmt.Errorf("annotations superclass unexpected type %T", rec.Column(iSuper))
		}
		cType, ok := rec.Column(iType).(*array.String)
		if !ok {
			rec.Release()
			return nil, nil, fmt.Errorf("annotations type unexpected type %T", rec.Column(iType))
		}
		cStatus, ok := rec.Column(iStatus).(*array.String)
		if !ok {
			rec.Release()
			return nil, nil, fmt.Errorf("annotations status unexpected type %T", rec.Column(iStatus))
		}
		cHex1, ok := rec.Column(iHex1).(*array.Float64)
		if !ok {
			rec.Release()
			return nil, nil, fmt.Errorf("annotations assignedOlHex1 unexpected type %T", rec.Column(iHex1))
		}
		cHex2, ok := rec.Column(iHex2).(*array.Float64)
		if !ok {
			rec.Release()
			return nil, nil, fmt.Errorf("annotations assignedOlHex2 unexpected type %T", rec.Column(iHex2))
		}

		rows := int(rec.NumRows())
		for row := 0; row < rows; row++ {
			if cBody.IsNull(row) {
				continue
			}
			status := ""
			if !cStatus.IsNull(row) {
				status = cStatus.Value(row)
			}
			if status != "Traced" {
				continue
			}
			sc := ""
			if !cSuper.IsNull(row) {
				sc = cSuper.Value(row)
			}
			if sc == "" {
				continue
			}
			bodyID := cBody.Value(row)
			if _, exists := bodyToIdx[bodyID]; exists {
				continue
			}
			tp := ""
			if !cType.IsNull(row) {
				tp = cType.Value(row)
			}
			hasHex := !cHex1.IsNull(row) && !cHex2.IsNull(row)
			var h1, h2 float64
			if hasHex {
				h1 = cHex1.Value(row)
				h2 = cHex2.Value(row)
				if math.IsNaN(h1) || math.IsNaN(h2) {
					hasHex = false
				}
			}
			idx := int32(len(neurons))
			bodyToIdx[bodyID] = idx
			neurons = append(neurons, neuronInfo{
				bodyID:     bodyID,
				superclass: sc,
				cellType:   tp,
				region:     regionCode(sc),
				hex1:       h1,
				hex2:       h2,
				hasHex:     hasHex,
				sign:       1.0,
			})
		}
		rec.Release()
	}
	if len(neurons) == 0 {
		return nil, nil, fmt.Errorf("no traced neurons found in %s", path)
	}
	return neurons, bodyToIdx, nil
}

func loadNeurotransmitters(path string, neurons []neuronInfo, bodyToIdx map[int64]int32) error {
	f, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("open neurotransmitters: %w", err)
	}
	defer f.Close()
	r, err := ipc.NewFileReader(f)
	if err != nil {
		return fmt.Errorf("read neurotransmitters feather: %w", err)
	}
	defer r.Close()

	schema := r.Schema()
	colIdx := func(name string) (int, error) {
		idxs := schema.FieldIndices(name)
		if len(idxs) == 0 {
			return -1, fmt.Errorf("neurotransmitters missing column %q", name)
		}
		return idxs[0], nil
	}
	iBody, err := colIdx("body")
	if err != nil {
		return err
	}
	iCons, err := colIdx("consensus_nt")
	if err != nil {
		return err
	}
	iPred, err := colIdx("predicted_nt")
	if err != nil {
		return err
	}

	for bi := 0; bi < r.NumRecords(); bi++ {
		rec, err := r.RecordBatchAt(bi)
		if err != nil {
			return fmt.Errorf("neurotransmitters batch %d: %w", bi, err)
		}
		cBody, ok := rec.Column(iBody).(*array.Int64)
		if !ok {
			rec.Release()
			return fmt.Errorf("neurotransmitters body unexpected type %T", rec.Column(iBody))
		}
		cCons, ok := rec.Column(iCons).(*array.String)
		if !ok {
			rec.Release()
			return fmt.Errorf("neurotransmitters consensus_nt unexpected type %T", rec.Column(iCons))
		}
		cPred, ok := rec.Column(iPred).(*array.String)
		if !ok {
			rec.Release()
			return fmt.Errorf("neurotransmitters predicted_nt unexpected type %T", rec.Column(iPred))
		}

		rows := int(rec.NumRows())
		for row := 0; row < rows; row++ {
			if cBody.IsNull(row) {
				continue
			}
			idx, ok := bodyToIdx[cBody.Value(row)]
			if !ok {
				continue
			}
			nt := ""
			if !cCons.IsNull(row) {
				nt = cCons.Value(row)
			}
			if (nt == "" || nt == "unclear") && !cPred.IsNull(row) {
				nt = cPred.Value(row)
			}
			neurons[idx].sign = ntSign(nt)
		}
		rec.Release()
	}
	return nil
}

func scanWeights(path string, bodyToIdx map[int64]int32, minSynapses int64, fn func(pre, post int32, w int64)) (int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, fmt.Errorf("open connectome weights: %w", err)
	}
	defer f.Close()
	r, err := ipc.NewFileReader(f)
	if err != nil {
		return 0, fmt.Errorf("read connectome weights feather: %w", err)
	}
	defer r.Close()

	schema := r.Schema()
	colIdx := func(name string) (int, error) {
		idxs := schema.FieldIndices(name)
		if len(idxs) == 0 {
			return -1, fmt.Errorf("weights missing column %q", name)
		}
		return idxs[0], nil
	}
	iPre, err := colIdx("body_pre")
	if err != nil {
		return 0, err
	}
	iPost, err := colIdx("body_post")
	if err != nil {
		return 0, err
	}
	iWeight, err := colIdx("weight")
	if err != nil {
		return 0, err
	}

	var count int64
	for bi := 0; bi < r.NumRecords(); bi++ {
		rec, err := r.RecordBatchAt(bi)
		if err != nil {
			return 0, fmt.Errorf("weights batch %d: %w", bi, err)
		}
		cPre, ok := rec.Column(iPre).(*array.Int64)
		if !ok {
			rec.Release()
			return 0, fmt.Errorf("weights body_pre unexpected type %T", rec.Column(iPre))
		}
		cPost, ok := rec.Column(iPost).(*array.Int64)
		if !ok {
			rec.Release()
			return 0, fmt.Errorf("weights body_post unexpected type %T", rec.Column(iPost))
		}
		cW, ok := rec.Column(iWeight).(*array.Int64)
		if !ok {
			rec.Release()
			return 0, fmt.Errorf("weights weight unexpected type %T", rec.Column(iWeight))
		}
		preVals := cPre.Int64Values()
		postVals := cPost.Int64Values()
		wVals := cW.Int64Values()
		hasNulls := cPre.NullN() > 0 || cPost.NullN() > 0 || cW.NullN() > 0

		rows := int(rec.NumRows())
		for row := 0; row < rows; row++ {
			if hasNulls && (cPre.IsNull(row) || cPost.IsNull(row) || cW.IsNull(row)) {
				continue
			}
			w := wVals[row]
			if w < minSynapses {
				continue
			}
			preIdx, ok := bodyToIdx[preVals[row]]
			if !ok {
				continue
			}
			postIdx, ok := bodyToIdx[postVals[row]]
			if !ok || preIdx == postIdx {
				continue
			}
			fn(preIdx, postIdx, w)
			count++
		}
		rec.Release()
	}
	return count, nil
}
