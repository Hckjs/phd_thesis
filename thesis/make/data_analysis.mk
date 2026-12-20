GENERATED_FIGURES += $(FIGDIR)/waveform_integration.pdf \
	$(FIGDIR)/pixel_waveforms.pdf \
	$(FIGDIR)/dataflow_camera_images.pdf \
	$(FIGDIR)/image_cleaning.pdf \
	$(FIGDIR)/cleaning_comparison.pdf \
	$(FIGDIR)/hillas_parametrization.pdf

# Simulation files parameters
print-simulation-metadata:
	@find "$(DATADIR)/full_array/mc/dl1_merged/" -type f -name "*.h5" \
		-exec python scripts/print_simulation_parameters.py {} +

# Illustrative R0, R1, and DL0 waveforms (one PDF page per data level)
$(FIGDIR)/pixel_waveforms.pdf: \
		scripts/data_analysis/plot_pixel_waveforms.py \
		$(PLOT_STYLE_DEPS) | $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.data_analysis.plot_pixel_waveforms --output $@

# Waveform Integration
$(FIGDIR)/waveform_integration.pdf: scripts/data_analysis/waveform_integration.py $(PLOT_STYLE_DEPS) | $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.data_analysis.waveform_integration --output $@

# Image Cleaning
$(FIGDIR)/image_cleaning.pdf: scripts/data_analysis/image_cleaning.py \
		scripts/data_analysis/toy_camera.py $(PLOT_STYLE_DEPS) | $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.data_analysis.image_cleaning --output $@

# Camera pairs before and after cleaning for the data-flow overview
$(FIGDIR)/dataflow_camera_images.pdf: \
		scripts/data_analysis/plot_dataflow_camera_images.py \
		scripts/data_analysis/toy_camera.py $(PLOT_STYLE_DEPS) | $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.data_analysis.plot_dataflow_camera_images --output $@

# Image-cleaning comparison for a selected simulated telescope image
$(FIGDIR)/cleaning_comparison.pdf: \
		scripts/image_processing/plot_cleaning_comparison.py \
		$(PLOT_STYLE_DEPS) \
		data/gamma_prod5_test_images.h5 | $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.image_processing.plot_cleaning_comparison \
		--input-file data/gamma_prod5_test_images.h5 \
		--event-id 5101 \
		--tel-id 124 \
		--output $@

# Hillas Parametrization
$(FIGDIR)/hillas_parametrization.pdf: scripts/data_analysis/hillas_parametrization.py $(PLOT_STYLE_DEPS) | $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.data_analysis.hillas_parametrization --output $@
