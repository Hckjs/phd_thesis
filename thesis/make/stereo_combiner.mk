# === Stereo combiner performance plots ===
# Preserve the original Sandsnake identifiers when constructing input filenames.
STEREO_COMBINERS=StereoMeanCombiner StereoDispCombiner \
	StereoDispCombinerAngCut StereoKMeansCombiner \
	StereoDBScanCombiner
STEREO_COMBINER_DIR=$(DATADIR)/full_array/plugins/stereo_combiner/mc/dl2/zen_20/az_180/gamma/test_irfs
STEREO_COMBINER_FILES=$(foreach combiner,$(STEREO_COMBINERS), \
	$(STEREO_COMBINER_DIR)/gamma_zen_20_az_180_test_irfs_comb_$(combiner).DL2.h5)
STEREO_RECONSTRUCTION_LABELS="Hillas Reconstructor" $(subst DBScan,DBSCAN,$(STEREO_COMBINERS))

GENERATED_FIGURES += $(FIGDIR)/stereo_mean_head_tail.pdf \
	$(FIGDIR)/stereo_disp_combinations.pdf \
	$(FIGDIR)/stereo_combiner_performances.pdf

# Stereo Mean Head Tail Illustrations
$(FIGDIR)/stereo_mean_head_tail.pdf: \
		scripts/stereo_combiner/stereo_mean_head_tail.py \
		scripts/stereo_combiner/stereo_combiner_illustration.py \
		$(PLOT_STYLE_DEPS) \
		| $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.stereo_combiner.stereo_mean_head_tail --output $@

# Stereo Disp Illustrations
$(FIGDIR)/stereo_disp_combinations.pdf: \
		scripts/stereo_combiner/stereo_disp_combinations.py \
		scripts/stereo_combiner/stereo_combiner_illustration.py \
		$(PLOT_STYLE_DEPS) \
		| $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.stereo_combiner.stereo_disp_combinations --output $@

# Stereo Combiner Performances
$(FIGDIR)/stereo_combiner_performances.pdf: \
		scripts/stereo_combiner/plot_stereo_combiner_performances.py \
		scripts/stereo_combiner/stereo_combiner_plots.py \
		scripts/reco_fov_plots.py \
		$(PLOT_STYLE_DEPS) \
		$(STEREO_COMBINER_FILES) \
		| $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.stereo_combiner.plot_stereo_combiner_performances \
		$(STEREO_COMBINER_FILES) \
		--hillas-prefix HillasReconstructor \
		--output $@
