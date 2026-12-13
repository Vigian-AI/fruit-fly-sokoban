package sokoban

import (
	"fmt"
	"sort"
)

var Levels = map[string]string{
	"level01": "#####\n# @ #\n# $ #\n# . #\n#####",
	"level02": "######\n# .  #\n# $$ #\n# . @#\n######",
	"level03": "#######\n#     #\n#  @  #\n#  $  #\n#  .  #\n#######",
	"level04": "#########\n#       #\n# .$@$. #\n#       #\n#########",
	"level05": "########\n#   .  #\n#   $  #\n#  @   #\n#      #\n########",
	"level06": "########\n#      #\n# @$ . #\n#      #\n########",
	"level07": "#######\n#     #\n# ..  #\n# $$  #\n# @   #\n#     #\n#######",
	"level08": "#########\n#       #\n# . .   #\n# $ $   #\n# @     #\n#       #\n#########",
	"level09": "##########\n#        #\n# . . .  #\n# $ $ $  #\n# @      #\n#        #\n##########",
	"level10": "########\n#      #\n# . $@ #\n#      #\n########",
	"level11": "#########\n#       #\n# ..    #\n# $$    #\n#   @   #\n#       #\n#########",
	"level12": "#########\n#       #\n# .  .  #\n# $  $  #\n# @     #\n#       #\n#########",
}

func Load(name string) (Board, error) {
	text, ok := Levels[name]
	if !ok {
		return Board{}, fmt.Errorf("unknown level %q", name)
	}
	return Parse(text)
}

func LevelNames() []string {
	names := make([]string, 0, len(Levels))
	for name := range Levels {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}
