package levels

import "embed"

// FS holds the canonical Sokoban level text files from data/levels/*.txt.
//
//go:embed *.txt
var FS embed.FS
