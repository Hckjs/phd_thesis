.DEFAULT_GOAL := all

include make/common.mk
include make/submodules.mk
include make/configs.mk
include make/gamma_ray_astronomy.mk
include make/data_analysis.mk
include make/stereo_combiner.mk
include make/rf_performance.mk
include make/cuts.mk
include make/irfs.mk
include make/fermi.mk
include make/cv.mk

THESIS_SOURCES=$(MAKEFILE_LIST) $(wildcard *.tex chapters/*.tex) \
	images/r0_dl2_dataflow_overview/ro_dl2_dataflow_overview.tex \
	references.bib latexmkrc
THESIS_STATIC_IMAGES=$(wildcard images/*.png images/*.jpg images/*.jpeg images/*.pdf)

all: ssdpps
	$(MAKE) thesis

ssdpps:
	conda run --no-capture-output -n ssdpps $(MAKE) -C "$(SSDPPS_DIR)" thesis

thesis:
	conda run --no-capture-output -n thesis $(MAKE) thesis-build

thesis-build: $(OUTDIR)/phd_jhackfeld.pdf $(FERMI_CANDIDATE_SED_STAMP)

plots: $(GENERATED_FIGURES) $(FERMI_CANDIDATE_SED_STAMP)
tables: $(GENERATED_TABLES)
configs: $(GENERATED_CONFIGS)

$(OUTDIR)/phd_jhackfeld.pdf: \
		$(THESIS_SOURCES) \
		$(THESIS_STATIC_IMAGES) \
		$(GENERATED_FIGURES) \
		$(GENERATED_TABLES) \
		$(GENERATED_CONFIGS) \
		$(THESIS_CV) \
		| $(OUTDIR)
	latexmk \
		--lualatex \
		--interaction=nonstopmode \
		--halt-on-error \
		--output-directory=$(OUTDIR) \
		phd_jhackfeld.tex

local: $(THESIS_CV)
	latexmk -g -lualatex -interaction=nonstopmode -halt-on-error phd_jhackfeld.tex

# --- Preview ---
preview: $(THESIS_SOURCES) $(GENERATED_FIGURES) $(GENERATED_TABLES) $(GENERATED_CONFIGS) $(THESIS_CV) FORCE
	latexmk \
		--lualatex \
		--interaction=nonstopmode \
		--halt-on-error \
		--output-directory=$(OUTDIR) \
		-pvc \
		phd_jhackfeld.tex

FORCE:

clean_build:
	rm -rf $(OUTDIR)

clean:
	rm -rf $(OUTDIR)
	$(MAKE) -C $(COSMIC_DIR) clean || true
	$(MAKE) -C $(MMMW_DIR) clean || true
	$(MAKE) -C $(EAS_DIR) clean || true
	rm -f $(MMMW_ENV_FLAG) $(MMMW_DATA_FLAG)

.PHONY: all ssdpps thesis thesis-build local cv clean clean_build preview FORCE plots tables configs print-simulation-metadata
