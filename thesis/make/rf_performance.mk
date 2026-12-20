# Random-forest reconstruction performance

RF_ZENITH=20
RF_AZIMUTH=180
RF_NODE=zen_$(RF_ZENITH)/az_$(RF_AZIMUTH)
RF_NODE_SUFFIX=zen_$(RF_ZENITH)_az_$(RF_AZIMUTH)
RF_PERFORMANCE_PLOTS=$(foreach config,$(ARRAY_CONFIGS), \
	$(FIGDIR)/$(config)_disp_performances.pdf \
	$(FIGDIR)/$(config)_energy_performances.pdf \
	$(FIGDIR)/$(config)_particle_type_performances.pdf)

GENERATED_FIGURES += $(RF_PERFORMANCE_PLOTS)

rf-performance: $(RF_PERFORMANCE_PLOTS)
.PHONY: rf-performance

# RF reconstruction performances for all array configurations
# Disp
$(FIGDIR)/%_disp_performances.pdf: \
		scripts/rf_performance/plot_rf_disp_performances.py \
		scripts/rf_performance/rf_disp_plots.py \
		scripts/reco_fov_plots.py \
		$(PLOT_STYLE_DEPS) \
		$(DATADIR)/%/models/$(RF_NODE)/rf_geometry_reconstructor_$(RF_NODE_SUFFIX).pkl \
		$(DATADIR)/%/mc/dl2/$(RF_NODE)/gamma/test_irfs/gamma_$(RF_NODE_SUFFIX)_test_irfs.DL2.h5 \
		| $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.rf_performance.plot_rf_disp_performances \
		--gamma-file $(DATADIR)/$*/mc/dl2/$(RF_NODE)/gamma/test_irfs/gamma_$(RF_NODE_SUFFIX)_test_irfs.DL2.h5 \
		--disp-reconstructor $(DATADIR)/$*/models/$(RF_NODE)/rf_geometry_reconstructor_$(RF_NODE_SUFFIX).pkl \
		--output $@

# Energy
$(FIGDIR)/%_energy_performances.pdf: \
		scripts/rf_performance/plot_rf_energy_performances.py \
		scripts/rf_performance/rf_energy_plots.py \
		$(PLOT_STYLE_DEPS) \
		$(DATADIR)/%/models/$(RF_NODE)/rf_energy_regressor_$(RF_NODE_SUFFIX).pkl \
		$(DATADIR)/%/mc/dl2/$(RF_NODE)/gamma/test_irfs/gamma_$(RF_NODE_SUFFIX)_test_irfs.DL2.h5 \
		| $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.rf_performance.plot_rf_energy_performances \
		--gamma-file $(DATADIR)/$*/mc/dl2/$(RF_NODE)/gamma/test_irfs/gamma_$(RF_NODE_SUFFIX)_test_irfs.DL2.h5 \
		--energy-regressor $(DATADIR)/$*/models/$(RF_NODE)/rf_energy_regressor_$(RF_NODE_SUFFIX).pkl \
		--output $@

# Particle Type
$(FIGDIR)/%_particle_type_performances.pdf: \
		scripts/rf_performance/plot_rf_particle_type_performances.py \
		scripts/rf_performance/rf_particle_type_plots.py \
		$(PLOT_STYLE_DEPS) \
		$(DATADIR)/%/models/$(RF_NODE)/rf_particle_classifier_$(RF_NODE_SUFFIX).pkl \
		$(DATADIR)/%/mc/dl2/$(RF_NODE)/gamma/test_irfs/gamma_$(RF_NODE_SUFFIX)_test_irfs.DL2.h5 \
		$(DATADIR)/%/mc/dl2/$(RF_NODE)/proton/test_irfs/proton_$(RF_NODE_SUFFIX)_test_irfs.DL2.h5 \
		| $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.rf_performance.plot_rf_particle_type_performances \
		--gamma-file $(DATADIR)/$*/mc/dl2/$(RF_NODE)/gamma/test_irfs/gamma_$(RF_NODE_SUFFIX)_test_irfs.DL2.h5 \
		--proton-file $(DATADIR)/$*/mc/dl2/$(RF_NODE)/proton/test_irfs/proton_$(RF_NODE_SUFFIX)_test_irfs.DL2.h5 \
		--particle-classifier $(DATADIR)/$*/models/$(RF_NODE)/rf_particle_classifier_$(RF_NODE_SUFFIX).pkl \
		--output $@
