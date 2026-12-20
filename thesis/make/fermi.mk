FERMI_CATALOG_DIR=$(SSDPPS_DIR)/resources/FERMI_LAT

# === Fermi redshift distributions ===
FERMI_REDSHIFT_PRIORS=$(FIGDIR)/redshift_priors.pdf

# === Fermi source analysis tables ===
FERMI_TABLE_SCRIPT=scripts/fermi/make_fermi_summary_tables.py

FERMI_MERGED_FILES=$(foreach config,$(ARRAY_CONFIGS), \
	$(DATADIR)/$(config)/plugins/fermi/merged_source_catalogs.h5)

FERMI_TABLE_PREFIX=$(TABLEDIR)/fermi_summary

FERMI_TABLES=$(FERMI_TABLE_PREFIX)_composition.tex \
	$(FERMI_TABLE_PREFIX)_detectability.tex

# === Fermi source detectability plots ===
FERMI_OBSTIME_MAIN_CONFIGS=lst_2_mst_0 lst_4_mst_0 full_array
FERMI_OBSTIME_APPENDIX_CONFIGS=lst_3_mst_0 lst_4_mst_1
FERMI_OBSTIME_MAIN_FILES=$(foreach config,$(FERMI_OBSTIME_MAIN_CONFIGS), \
	$(DATADIR)/$(config)/plugins/fermi/merged_source_catalogs.h5)
FERMI_OBSTIME_APPENDIX_FILES=$(foreach config,$(FERMI_OBSTIME_APPENDIX_CONFIGS), \
	$(DATADIR)/$(config)/plugins/fermi/merged_source_catalogs.h5)
FERMI_OBSTIME_HISTOGRAMS=$(FIGDIR)/fermi_obstime_histograms.pdf \
	$(FIGDIR)/fermi_obstime_histograms_appendix.pdf

# === Fermi detectable-source sky maps ===
FERMI_SKYMAP_SCRIPT=scripts/fermi/plot_detectable_source_skymaps.py

FERMI_SKYMAP_HIERARCHY=lst_2_mst_0 lst_3_mst_0 lst_4_mst_0 lst_4_mst_1 full_array

FERMI_SKYMAPS=$(FIGDIR)/fermi_detectable_skymap_4fgl.pdf \
	$(FIGDIR)/fermi_detectable_skymap_3fhl.pdf \
	$(FIGDIR)/fermi_detectable_skymap_4fhl.pdf

# === Fermi source SED examples ===
FERMI_SOURCE_SED_SCRIPT=scripts/fermi/plot_fermi_source_sed.py
FERMI_SOURCE_ANALYSIS_DIR=$(DATADIR)/full_array
FERMI_SOURCE_MERGED=$(FERMI_SOURCE_ANALYSIS_DIR)/plugins/fermi/merged_source_catalogs.h5
FERMI_SOURCE_BENCHMARKS=$(wildcard $(FERMI_SOURCE_ANALYSIS_DIR)/irfs/zen_*/az_*/benchmarks_*.fits.gz)
FERMI_SOURCE_SEDS=$(FIGDIR)/fermi_4fgl_j0957_6p5523_sed.pdf \
	$(FIGDIR)/fermi_redshift_prior_sed.pdf

# === Fermi candidate table ===

FERMI_CANDIDATE_SCRIPT=scripts/fermi/make_candidate_table.py
FERMI_CANDIDATE_SED_SCRIPT=scripts/fermi/plot_candidate_source_seds.py

FERMI_CANDIDATE_ARRAY_CONFIGS=lst_2_mst_0 lst_3_mst_0 lst_4_mst_0 lst_4_mst_1 full_array
FERMI_CANDIDATE_ARRAY_LABELS="2 LSTs" "3 LSTs" "4 LSTs" "4 LSTs + 1 MST" "Full array"

FERMI_CANDIDATE_MERGED_FILES=$(foreach config,$(FERMI_CANDIDATE_ARRAY_CONFIGS), \
	$(DATADIR)/$(config)/plugins/fermi/merged_source_catalogs.h5)

FERMI_CANDIDATE_TABLE=$(TABLEDIR)/fermi_candidate_sources.tex
FERMI_EXCLUDED_TABLE=$(TABLEDIR)/fermi_excluded_sources.tex
FERMI_CANDIDATE_ECSV=$(TABLEDIR)/fermi_candidate_sources.ecsv
FERMI_CANDIDATE_COUNT=$(TABLEDIR)/fermi_candidate_count.tex
FERMI_CANDIDATE_SED_DIR=$(OUTDIR)/fermi_candidate_seds
FERMI_CANDIDATE_SED_STAMP=$(FERMI_CANDIDATE_SED_DIR)/.done

FERMI_PLOTS=$(FERMI_REDSHIFT_PRIORS) \
	$(FERMI_OBSTIME_HISTOGRAMS) \
	$(FERMI_SKYMAPS) \
	$(FERMI_SOURCE_SEDS)

FERMI_GENERATED_TABLES=$(FERMI_TABLES) \
	$(FERMI_CANDIDATE_TABLE) \
	$(FERMI_EXCLUDED_TABLE) \
	$(FERMI_CANDIDATE_ECSV) \
	$(FERMI_CANDIDATE_COUNT)

GENERATED_FIGURES += $(FERMI_PLOTS)
GENERATED_TABLES += $(FERMI_GENERATED_TABLES)

fermi: $(FERMI_PLOTS) $(FERMI_GENERATED_TABLES) $(FERMI_CANDIDATE_SED_STAMP)
.PHONY: fermi fermi-candidate-seds

# Redshift distributions for the Fermi catalogs
$(FERMI_REDSHIFT_PRIORS): \
		scripts/fermi/plot_redshift_distributions.py \
		scripts/fermi/redshift_distribution_plots.py \
		$(PLOT_STYLE_DEPS) \
		$(FERMI_CATALOG_DIR)/4LAC_DR3_merged.fits \
		$(FERMI_CATALOG_DIR)/3FHL.fit \
		$(FERMI_CATALOG_DIR)/4FHL.fit \
		| $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.fermi.plot_redshift_distributions \
		--lac $(FERMI_CATALOG_DIR)/4LAC_DR3_merged.fits \
		--fhl3 $(FERMI_CATALOG_DIR)/3FHL.fit \
		--fhl4 $(FERMI_CATALOG_DIR)/4FHL.fit \
		--output $@

# Fermi catalog composition and detectability tables
$(FERMI_TABLES) &: \
		$(FERMI_TABLE_SCRIPT) \
		scripts/fermi/latex_table_labels.py \
		$(FERMI_MERGED_FILES) \
		| $(TABLEDIR)
	python $(FERMI_TABLE_SCRIPT) \
		$(FERMI_MERGED_FILES) \
		--subarray-labels $(SUBARRAY_LABELS) \
		--catalog-label "4FGL=4FGL-DR4 + 4LAC" \
		--catalog-label "3FHL=3FHL" \
		--catalog-label "4FHL=4FHL" \
		--redshift-scenario med \
		--obstime 50 \
		--sigma-threshold 5 \
		--output-prefix $(FERMI_TABLE_PREFIX)

# Estimated 5-sigma observation-time distributions for the Fermi catalogs
$(FIGDIR)/fermi_obstime_histograms.pdf: \
		scripts/fermi/plot_obstime_histograms.py \
		$(PLOT_STYLE_DEPS) \
		$(FERMI_OBSTIME_MAIN_FILES) \
		| $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.fermi.plot_obstime_histograms \
		$(FERMI_OBSTIME_MAIN_FILES) \
		--output $@ \
		--labels "2 LSTs" "4 LSTs" "Full array" \
		--catalog-groups 4FGL 3FHL 4FHL \
		--catalog-labels "4FGL-DR4 + 4LAC" "3FHL" "4FHL" \
		--redshift-scenario med \
		--min-obstime 0.01 \
		--max-obstime 100 \
		--bins-per-decade 4

$(FIGDIR)/fermi_obstime_histograms_appendix.pdf: \
		scripts/fermi/plot_obstime_histograms.py \
		$(PLOT_STYLE_DEPS) \
		$(FERMI_OBSTIME_APPENDIX_FILES) \
		| $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.fermi.plot_obstime_histograms \
		$(FERMI_OBSTIME_APPENDIX_FILES) \
		--output $@ \
		--labels "3 LSTs" "4 LSTs + 1 MST" \
		--catalog-groups 4FGL 3FHL 4FHL \
		--catalog-labels "4FGL-DR4 + 4LAC" "3FHL" "4FHL" \
		--redshift-scenario med \
		--min-obstime 0.01 \
		--max-obstime 100 \
		--bins-per-decade 4

# Fermi sources detectable within 50 h for the different array configurations
$(FERMI_SKYMAPS) &: \
		$(FERMI_SKYMAP_SCRIPT) \
		scripts/skymaps.py \
		$(PLOT_STYLE_DEPS) \
		$(FERMI_MERGED_FILES) \
		| $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.fermi.plot_detectable_source_skymaps \
		--inputs $(FERMI_MERGED_FILES) \
		--array-configs $(ARRAY_CONFIGS) \
		--array-labels $(SUBARRAY_LABELS) \
		--hierarchy $(FERMI_SKYMAP_HIERARCHY) \
		--full-array full_array \
		--catalog-groups 4FGL 3FHL 4FHL \
		--catalog-labels "4FGL-DR4" "3FHL" "4FHL" \
		--outputs $(FERMI_SKYMAPS) \
		--redshift-scenario med \
		--max-obstime 50 \
		--site-latitude 28.761647 \
		--max-zenith 30

# Diagnostic Fermi-LAT source spectra used in the detectability chapter
$(FIGDIR)/fermi_4fgl_j0957_6p5523_sed.pdf: \
		$(FERMI_SOURCE_SED_SCRIPT) \
		scripts/irfs/sensitivity_plots.py \
		scripts/irfs/eventdisplay.py \
		$(PLOT_STYLE_DEPS) \
		$(SENSITIVITY_REFERENCE_FILES) \
		$(FERMI_SOURCE_BENCHMARKS) \
		$(EBL_FILES) \
		$(FERMI_SOURCE_MERGED) | $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.fermi.plot_fermi_source_sed \
		--catalog-source 4FGL '4FGL J0957.6+5523' \
		--analysis-dir $(FERMI_SOURCE_ANALYSIS_DIR) \
		--resources-dir $(RESOURCES) \
		--output $@

$(FIGDIR)/fermi_redshift_prior_sed.pdf: \
		$(FERMI_SOURCE_SED_SCRIPT) \
		scripts/irfs/sensitivity_plots.py \
		scripts/irfs/eventdisplay.py \
		$(PLOT_STYLE_DEPS) \
		$(SENSITIVITY_REFERENCE_FILES) \
		$(FERMI_SOURCE_BENCHMARKS) \
		$(EBL_FILES) \
		$(FERMI_SOURCE_MERGED) | $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.fermi.plot_fermi_source_sed \
		--catalog-source 4FGL '4FGL J1248.3+5820' \
		--analysis-dir $(FERMI_SOURCE_ANALYSIS_DIR) \
		--resources-dir $(RESOURCES) \
		--output $@

$(FERMI_CANDIDATE_TABLE) $(FERMI_EXCLUDED_TABLE) $(FERMI_CANDIDATE_ECSV) $(FERMI_CANDIDATE_COUNT) &: \
		$(FERMI_CANDIDATE_SCRIPT) \
		scripts/fermi/latex_table_labels.py \
		$(FERMI_CANDIDATE_MERGED_FILES) \
		$(TEVCAT_READER) \
		$(TEVCAT_HTML) \
		| $(TABLEDIR)
	python -m scripts.fermi.make_candidate_table \
		--inputs $(FERMI_CANDIDATE_MERGED_FILES) \
		--array-configs $(FERMI_CANDIDATE_ARRAY_CONFIGS) \
		--array-labels $(FERMI_CANDIDATE_ARRAY_LABELS) \
		--catalog-groups 4FGL 3FHL 4FHL \
		--catalog-labels "4FGL-DR4 + 4LAC" "3FHL" "4FHL" \
		--catalog-priority 4FHL 3FHL 4FGL \
		--display-catalog-priority 4FHL 4FGL 3FHL \
		--full-array full_array \
		--tevcat $(TEVCAT_HTML) \
		--redshift-scenario med \
		--max-obstime 50 \
		--output $(FERMI_CANDIDATE_TABLE) \
		--excluded-output $(FERMI_EXCLUDED_TABLE) \
		--ecsv-output $(FERMI_CANDIDATE_ECSV) \
		--count-output $(FERMI_CANDIDATE_COUNT)

fermi-candidate-seds: $(FERMI_CANDIDATE_SED_STAMP)

$(FERMI_CANDIDATE_SED_STAMP): \
		$(FERMI_CANDIDATE_SED_SCRIPT) \
		$(FERMI_SOURCE_SED_SCRIPT) \
		scripts/irfs/sensitivity_plots.py \
		scripts/irfs/eventdisplay.py \
		$(PLOT_STYLE_DEPS) \
		$(SENSITIVITY_REFERENCE_FILES) \
		$(FERMI_CANDIDATE_ECSV) \
		$(FERMI_SOURCE_MERGED) \
		$(FERMI_SOURCE_BENCHMARKS) \
		$(EBL_FILES)
	$(PLOT_PYTHON) -m scripts.fermi.plot_candidate_source_seds \
		--candidates $(FERMI_CANDIDATE_ECSV) \
		--analysis-dir $(FERMI_SOURCE_ANALYSIS_DIR) \
		--resources-dir $(RESOURCES) \
		--output-dir $(FERMI_CANDIDATE_SED_DIR)
	touch $@
