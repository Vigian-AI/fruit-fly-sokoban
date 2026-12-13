# Connectome-backed mode

The default `connectome` network mode consumes the `FLYGRAPH2` binary graph (`graph.bin`)
plus `meta.json` built from the official FlyEM MaleCNS v1.0 *Drosophila* connectome
(`gs://flyem-male-cns`). The graph contains the neurotransmitter-signed sparse synaptic edges,
in-degrees, R1-R6 and R8 photoreceptor sensor pools, and 1,024 readout neurons (512 descending
neurons plus 512 VNC motor neurons).

The Sokoban encoder maps walls and targets to the R1-R6 pool and boxes and the player to the
R8 pool. The wiring and synaptic weights remain frozen; only the four-action readout policy
and value baseline are trained.

Download the raw MaleCNS Feather tables and build `data/connectome/graph.bin` directly with
this repository:

```text
go run ./cmd/fly download -raw-dir data/raw
go run ./cmd/fly build -raw-dir data/raw -graph-dir data/connectome
go run ./cmd/fly features -level level01
go run ./cmd/fly train -level level01 -episodes 100 -output-dir results
go run ./cmd/fly eval -level level01 -output-dir results
```

To fall back to the seeded random spiking network without the biological connectome, pass
`-network-mode lightweight`. If `graph.bin` or `meta.json` is missing in `connectome` mode,
the command fails with an explicit error.
