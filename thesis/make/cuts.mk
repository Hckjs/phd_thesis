# === Optimized event-selection cuts ===
CUTS_ZENITH=20
CUTS_OBS_TIME=50
CUTS_FILENAME=cuts_zen_$(CUTS_ZENITH)_az_%_obs_$(CUTS_OBS_TIME)_hours.fits.gz
CUTS_SOUTH_FILES=$(foreach config,$(ARRAY_CONFIGS), \
	$(DATADIR)/$(config)/irfs/zen_$(CUTS_ZENITH)/az_180/$(subst %,180,$(CUTS_FILENAME)))
CUTS_AZIMUTH_FILES=$(foreach azimuth,0 180, \
	$(DATADIR)/full_array/irfs/zen_$(CUTS_ZENITH)/az_$(azimuth)/$(subst %,$(azimuth),$(CUTS_FILENAME)))
CUTS_PLOTS=$(FIGDIR)/cuts_azimuth_comparison.pdf \
	$(FIGDIR)/cuts_subarray_comparison.pdf

GENERATED_FIGURES += $(CUTS_PLOTS)

cuts: $(CUTS_PLOTS)
.PHONY: cuts

# Optimized cuts for north- and south-pointing observations
$(FIGDIR)/cuts_azimuth_comparison.pdf: \
		scripts/cuts/plot_cuts.py scripts/cuts/cuts_plots.py \
		$(PLOT_STYLE_DEPS) \
		$(CUTS_AZIMUTH_FILES) | $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.cuts.plot_cuts \
		--azimuths --labels $(POINTING_LABELS) \
		--output $@ $(CUTS_AZIMUTH_FILES)

# Optimized south-pointing cuts for all array configurations
$(FIGDIR)/cuts_subarray_comparison.pdf: \
		scripts/cuts/plot_cuts.py scripts/cuts/cuts_plots.py \
		$(PLOT_STYLE_DEPS) \
		$(CUTS_SOUTH_FILES) | $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.cuts.plot_cuts \
		--subarrays \
		--labels $(SUBARRAY_LABELS) \
		--output $@ $(CUTS_SOUTH_FILES)
