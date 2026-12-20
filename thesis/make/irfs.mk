# === IRFS ===
IRF_ZENITH=20
IRF_OBS_TIME=50
PROD6_EVENTDISPLAY_DIR=$(RESOURCES)/CTAO/PROD6/CTAO-Performance-Prod6-CTAO-North-20deg-dark-v1.0.ROOT
PROD6_NORTH_ROOT=$(PROD6_EVENTDISPLAY_DIR)/Prod6-CTAO-North-20deg-NorthAz-4LSTs09MSTs-dark-180000s-v1.0.root
PROD6_SOUTH_ROOT=$(PROD6_EVENTDISPLAY_DIR)/Prod6-CTAO-North-20deg-SouthAz-4LSTs09MSTs-dark-180000s-v1.0.root
SENSITIVITY_REFERENCE_FILES=\
	$(RESOURCES)/CTAO/CTA_Requirements/cta_requirements_North-50h.dat \
	$(RESOURCES)/VERITAS/VERITAS_V6_std_50hr_5sigma_VERITAS2014_DiffSens.dat \
	$(RESOURCES)/MAGIC/MAGIC_differential_sensitivity_50hr_2025.csv

# === Effective area plots ===
IRF_FILENAME=irfs_zen_$(IRF_ZENITH)_az_%_obs_$(IRF_OBS_TIME)_hours.fits.gz
IRF_SOUTH_FILES=$(foreach config,$(ARRAY_CONFIGS), \
	$(DATADIR)/$(config)/irfs/zen_$(IRF_ZENITH)/az_180/$(subst %,180,$(IRF_FILENAME)))
IRF_AZIMUTH_FILES=$(foreach azimuth,0 180, \
	$(DATADIR)/full_array/irfs/zen_$(IRF_ZENITH)/az_$(azimuth)/$(subst %,$(azimuth),$(IRF_FILENAME)))

EFFECTIVE_AREA_PLOTS=$(FIGDIR)/effective_area_azimuth_comparison.pdf \
	$(FIGDIR)/effective_area_subarray_comparison.pdf

# === Energy reco performance plots ===
ENERGY_RECO_PERFORMANCE_PLOTS=$(FIGDIR)/energy_reco_performances_azimuth_comparison.pdf \
	$(FIGDIR)/energy_reco_performances_subarray_comparison.pdf

# === Background rate plots ===
BACKGROUND_RATE_PLOTS=$(FIGDIR)/background_rate_azimuth_comparison.pdf \
	$(FIGDIR)/background_rate_subarray_comparison.pdf

# === Angular resolution plots ===
BENCHMARK_FILENAME=benchmarks_zen_$(IRF_ZENITH)_az_%_obs_$(IRF_OBS_TIME)_hours.fits.gz
BENCHMARK_SOUTH_FILES=$(foreach config,$(ARRAY_CONFIGS), \
	$(DATADIR)/$(config)/irfs/zen_$(IRF_ZENITH)/az_180/$(subst %,180,$(BENCHMARK_FILENAME)))
BENCHMARK_AZIMUTH_FILES=$(foreach azimuth,0 180, \
	$(DATADIR)/full_array/irfs/zen_$(IRF_ZENITH)/az_$(azimuth)/$(subst %,$(azimuth),$(BENCHMARK_FILENAME)))

STEREO_COMBINER_IRF_DIR=$(DATADIR)/full_array/plugins/stereo_combiner/irfs/zen_$(IRF_ZENITH)/az_180
STEREO_COMBINER_BENCHMARK_FILES=$(foreach combiner,$(STEREO_COMBINERS), \
	$(STEREO_COMBINER_IRF_DIR)/benchmarks_zen_$(IRF_ZENITH)_az_180_obs_$(IRF_OBS_TIME)_hours_comb_$(combiner).fits.gz)
HILLAS_RECONSTRUCTOR_IRF_DIR=$(DATADIR)/hillas_reconstructor/irfs/zen_$(IRF_ZENITH)/az_180
HILLAS_RECONSTRUCTOR_BENCHMARK_FILE=$(HILLAS_RECONSTRUCTOR_IRF_DIR)/benchmarks_zen_$(IRF_ZENITH)_az_180_obs_$(IRF_OBS_TIME)_hours.fits.gz
STEREO_RECONSTRUCTION_BENCHMARK_FILES=$(HILLAS_RECONSTRUCTOR_BENCHMARK_FILE) \
	$(STEREO_COMBINER_BENCHMARK_FILES)

ANGULAR_RESOLUTION_PLOTS=$(FIGDIR)/angular_resolution_azimuth_comparison.pdf \
	$(FIGDIR)/angular_resolution_subarray_comparison.pdf \
	$(FIGDIR)/angular_resolution_stereo_combiner_comparison.pdf

# === Sensitivity plots ===
IMAGE_CLEANING_LABELS="TailcutsImageCleaner" "NSBImageCleaner"
IMAGE_CLEANING_BENCHMARK_FILES=\
	$(DATADIR)/tailcuts_image_cleaning/irfs/zen_$(IRF_ZENITH)/az_180/$(subst %,180,$(BENCHMARK_FILENAME)) \
	$(DATADIR)/full_array/irfs/zen_$(IRF_ZENITH)/az_180/$(subst %,180,$(BENCHMARK_FILENAME))

SENSITIVITY_PLOTS=$(FIGDIR)/sensitivity_azimuth_comparison.pdf \
	$(FIGDIR)/sensitivity_subarray_comparison.pdf \
	$(FIGDIR)/sensitivity_stereo_combiner_comparison.pdf \
	$(FIGDIR)/sensitivity_image_cleaning_comparison.pdf

IRF_PLOTS=$(EFFECTIVE_AREA_PLOTS) \
	$(ENERGY_RECO_PERFORMANCE_PLOTS) \
	$(BACKGROUND_RATE_PLOTS) \
	$(ANGULAR_RESOLUTION_PLOTS) \
	$(SENSITIVITY_PLOTS)

GENERATED_FIGURES += $(IRF_PLOTS)

irfs: $(IRF_PLOTS)
.PHONY: irfs

# Effective area for north- and south-pointing observations
$(FIGDIR)/effective_area_azimuth_comparison.pdf: \
		scripts/irfs/plot_effective_area.py scripts/irfs/effective_area_plots.py \
		scripts/irfs/eventdisplay.py $(PLOT_STYLE_DEPS) \
		$(PROD6_NORTH_ROOT) $(PROD6_SOUTH_ROOT) \
		$(IRF_AZIMUTH_FILES) | $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.irfs.plot_effective_area \
		--azimuths --labels $(POINTING_LABELS) \
		--resources $(RESOURCES) \
		--output $@ $(IRF_AZIMUTH_FILES)

# Effective area for all array configurations with south pointing
$(FIGDIR)/effective_area_subarray_comparison.pdf: \
		scripts/irfs/plot_effective_area.py scripts/irfs/effective_area_plots.py \
		scripts/irfs/eventdisplay.py $(PLOT_STYLE_DEPS) \
		$(PROD6_SOUTH_ROOT) \
		$(IRF_SOUTH_FILES) | $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.irfs.plot_effective_area \
		--subarrays --labels $(SUBARRAY_LABELS) \
		--resources $(RESOURCES) \
		--output $@ $(IRF_SOUTH_FILES)

# Energy reconstruction performance for north- and south-pointing observations
$(FIGDIR)/energy_reco_performances_azimuth_comparison.pdf: \
		scripts/irfs/plot_energy_reco_performances.py \
		scripts/irfs/energy_reco_performance_plots.py \
		scripts/irfs/eventdisplay.py $(PLOT_STYLE_DEPS) \
		$(PROD6_NORTH_ROOT) $(PROD6_SOUTH_ROOT) \
		$(IRF_AZIMUTH_FILES) | $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.irfs.plot_energy_reco_performances \
		--azimuths --labels $(POINTING_LABELS) \
		--resources $(RESOURCES) \
		--output $@ $(IRF_AZIMUTH_FILES)

# Energy reconstruction performance for all array configurations with south pointing
$(FIGDIR)/energy_reco_performances_subarray_comparison.pdf: \
		scripts/irfs/plot_energy_reco_performances.py \
		scripts/irfs/energy_reco_performance_plots.py \
		scripts/irfs/eventdisplay.py $(PLOT_STYLE_DEPS) \
		$(PROD6_SOUTH_ROOT) \
		$(IRF_SOUTH_FILES) | $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.irfs.plot_energy_reco_performances \
		--subarrays --labels $(SUBARRAY_LABELS) \
		--resources $(RESOURCES) \
		--output $@ $(IRF_SOUTH_FILES)

# Background rate for north- and south-pointing observations
$(FIGDIR)/background_rate_azimuth_comparison.pdf: \
		scripts/irfs/plot_background_rate.py \
		scripts/irfs/background_rate_plots.py \
		scripts/irfs/eventdisplay.py $(PLOT_STYLE_DEPS) \
		$(PROD6_NORTH_ROOT) $(PROD6_SOUTH_ROOT) \
		$(IRF_AZIMUTH_FILES) | $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.irfs.plot_background_rate \
		--azimuths --labels $(POINTING_LABELS) \
		--resources $(RESOURCES) \
		--output $@ $(IRF_AZIMUTH_FILES)

# Background rate for all array configurations with south pointing
$(FIGDIR)/background_rate_subarray_comparison.pdf: \
		scripts/irfs/plot_background_rate.py \
		scripts/irfs/background_rate_plots.py \
		scripts/irfs/eventdisplay.py $(PLOT_STYLE_DEPS) \
		$(PROD6_SOUTH_ROOT) \
		$(IRF_SOUTH_FILES) | $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.irfs.plot_background_rate \
		--subarrays --labels $(SUBARRAY_LABELS) \
		--resources $(RESOURCES) \
		--output $@ $(IRF_SOUTH_FILES)

# Angular resolution for north- and south-pointing observations
$(FIGDIR)/angular_resolution_azimuth_comparison.pdf: \
		scripts/irfs/plot_angular_resolution.py \
		scripts/irfs/angular_resolution_plots.py \
		scripts/irfs/eventdisplay.py $(PLOT_STYLE_DEPS) \
		$(PROD6_NORTH_ROOT) $(PROD6_SOUTH_ROOT) \
		$(BENCHMARK_AZIMUTH_FILES) | $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.irfs.plot_angular_resolution \
		--azimuths --labels $(POINTING_LABELS) \
		--resources $(RESOURCES) \
		--output $@ $(BENCHMARK_AZIMUTH_FILES)

# Angular resolution for all array configurations with south pointing
$(FIGDIR)/angular_resolution_subarray_comparison.pdf: \
		scripts/irfs/plot_angular_resolution.py \
		scripts/irfs/angular_resolution_plots.py \
		scripts/irfs/eventdisplay.py $(PLOT_STYLE_DEPS) \
		$(PROD6_SOUTH_ROOT) \
		$(BENCHMARK_SOUTH_FILES) | $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.irfs.plot_angular_resolution \
		--subarrays --labels $(SUBARRAY_LABELS) \
		--resources $(RESOURCES) \
		--output $@ $(BENCHMARK_SOUTH_FILES)

# Angular resolution for the stereo reconstruction methods
$(FIGDIR)/angular_resolution_stereo_combiner_comparison.pdf: \
		scripts/irfs/plot_angular_resolution.py \
		scripts/irfs/angular_resolution_plots.py \
		$(PLOT_STYLE_DEPS) \
		$(STEREO_RECONSTRUCTION_BENCHMARK_FILES) | $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.irfs.plot_angular_resolution \
		--subarrays --labels $(STEREO_RECONSTRUCTION_LABELS) \
		--output $@ $(STEREO_RECONSTRUCTION_BENCHMARK_FILES)

# Differential sensitivity for north- and south-pointing observations
$(FIGDIR)/sensitivity_azimuth_comparison.pdf: \
		scripts/irfs/plot_sensitivity.py \
		scripts/irfs/sensitivity_plots.py \
		scripts/irfs/eventdisplay.py \
		$(PLOT_STYLE_DEPS) \
		$(PROD6_NORTH_ROOT) $(PROD6_SOUTH_ROOT) \
		$(SENSITIVITY_REFERENCE_FILES) \
		$(BENCHMARK_AZIMUTH_FILES) | $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.irfs.plot_sensitivity \
		--azimuths --labels $(POINTING_LABELS) \
		--resources $(RESOURCES) \
		--output $@ $(BENCHMARK_AZIMUTH_FILES)

# Differential sensitivity for all array configurations with south pointing
$(FIGDIR)/sensitivity_subarray_comparison.pdf: \
		scripts/irfs/plot_sensitivity.py \
		scripts/irfs/sensitivity_plots.py \
		scripts/irfs/eventdisplay.py \
		$(PLOT_STYLE_DEPS) \
		$(PROD6_SOUTH_ROOT) \
		$(SENSITIVITY_REFERENCE_FILES) \
		$(BENCHMARK_SOUTH_FILES) | $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.irfs.plot_sensitivity \
		--subarrays --labels $(SUBARRAY_LABELS) \
		--resources $(RESOURCES) \
		--output $@ $(BENCHMARK_SOUTH_FILES)

# Differential sensitivity for the stereo reconstruction methods
$(FIGDIR)/sensitivity_stereo_combiner_comparison.pdf: \
		scripts/irfs/plot_sensitivity.py \
		scripts/irfs/sensitivity_plots.py \
		scripts/irfs/eventdisplay.py \
		$(PLOT_STYLE_DEPS) \
		$(PROD6_SOUTH_ROOT) \
		$(SENSITIVITY_REFERENCE_FILES) \
		$(STEREO_RECONSTRUCTION_BENCHMARK_FILES) | $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.irfs.plot_sensitivity \
		--subarrays --labels $(STEREO_RECONSTRUCTION_LABELS) \
		--resources $(RESOURCES) \
		--output $@ $(STEREO_RECONSTRUCTION_BENCHMARK_FILES)

# Differential sensitivity for the two image-cleaning methods
$(FIGDIR)/sensitivity_image_cleaning_comparison.pdf: \
		scripts/irfs/plot_sensitivity.py \
		scripts/irfs/sensitivity_plots.py \
		scripts/irfs/eventdisplay.py \
		$(PLOT_STYLE_DEPS) \
		$(SENSITIVITY_REFERENCE_FILES) \
		$(IMAGE_CLEANING_BENCHMARK_FILES) \
		| $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.irfs.plot_sensitivity \
		--azimuths --labels $(IMAGE_CLEANING_LABELS) \
		--no-prod6 \
		--resources $(RESOURCES) \
		--output $@ $(IMAGE_CLEANING_BENCHMARK_FILES)
