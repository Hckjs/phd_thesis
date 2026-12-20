# Shared paths and plotting settings

OUTDIR=build
SSDPPS_DIR?=$(CURDIR)/data/sandsnake_dpps
DATADIR=$(SSDPPS_DIR)/build

RESOURCES=$(SSDPPS_DIR)/resources

MATPLOTLIBRC=plots/matplotlibrc
MATPLOTLIB_DEPS=$(MATPLOTLIBRC) plots/header.tex commands.tex
PLOT_STYLE_DEPS=scripts/plotting.py $(MATPLOTLIB_DEPS)
export GAMMAPY_DATA=$(RESOURCES)/gammapy-data
EBL_FILES=$(wildcard $(GAMMAPY_DATA)/ebl/*)

PLOT_PYTHON=TEXINPUTS=$(CURDIR):$(CURDIR)/plots: MATPLOTLIBRC=$(MATPLOTLIBRC) python

FIGDIR=$(OUTDIR)/plots
TABLEDIR=$(OUTDIR)/tables
CONFIGDIR=$(OUTDIR)/configs

# Array configurations and labels

SUBARRAY_ORDER=full_array lst_4_mst_1 lst_4_mst_0 lst_3_mst_0 lst_2_mst_0
ARRAY_CONFIGS=$(SUBARRAY_ORDER)
SUBARRAY_LABELS="Full array" "4 LSTs + 1 MST" "4 LSTs" "3 LSTs" "2 LSTs"
POINTING_LABELS="North pointing" "South pointing"

# Output directories

$(OUTDIR) $(OUTDIR)/cv $(FIGDIR) $(TABLEDIR) $(CONFIGDIR):
	mkdir -p $@
