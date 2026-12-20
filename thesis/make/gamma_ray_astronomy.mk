# Gamma-ray astronomy figures and source catalogs

CATALOGDIR=data/catalogs
TEVCAT_HTML=$(CATALOGDIR)/tevcat.html
TEVCAT_READER=scripts/fermi/tevcat.py
TEVCAT_PLOT=$(FIGDIR)/tevcat_sources.pdf
TEVCAT_PLOT_COUNT=$(FIGDIR)/tevcat_source_count.tex

GENERATED_FIGURES += $(FIGDIR)/ebl_models.pdf \
	$(FIGDIR)/ssc_sed_sketch.pdf \
	$(TEVCAT_PLOT) \
	$(TEVCAT_PLOT_COUNT) \
	$(FIGDIR)/4fgl_sources.pdf

$(TEVCAT_HTML):
	python -m scripts.fermi.tevcat "$@"

# EBL Models
$(FIGDIR)/ebl_models.pdf: scripts/gamma_ray_astronomy/ebl_models.py $(PLOT_STYLE_DEPS) $(EBL_FILES) | $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.gamma_ray_astronomy.ebl_models --output $@

# SSC SED Sketch
$(FIGDIR)/ssc_sed_sketch.pdf: scripts/gamma_ray_astronomy/ssc_sed_sketch.py $(PLOT_STYLE_DEPS) | $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.gamma_ray_astronomy.ssc_sed_sketch --output $@

# TeVCat Sources
$(TEVCAT_PLOT) $(TEVCAT_PLOT_COUNT) &: \
		scripts/fermi/tevcat_sources.py \
		scripts/skymaps.py \
		$(TEVCAT_READER) \
		$(TEVCAT_HTML) \
		$(PLOT_STYLE_DEPS) | $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.fermi.tevcat_sources \
		--tevcat "$(TEVCAT_HTML)" \
		--output "$(TEVCAT_PLOT)" \
		--count-output "$(TEVCAT_PLOT_COUNT)"

# 4FGL Sources
$(FIGDIR)/4fgl_sources.pdf: \
		scripts/fermi/4fgl_sources.py \
		scripts/skymaps.py \
		$(PLOT_STYLE_DEPS) \
		data/fermi_4fgl_dr4.fit \
		| $(FIGDIR)
	$(PLOT_PYTHON) -m scripts.fermi.4fgl_sources --catalog data/fermi_4fgl_dr4.fit --output $@
