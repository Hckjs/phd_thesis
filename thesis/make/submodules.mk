# === SubModules ===
# git submodule update --init --recursive
COSMIC_DIR=images/anno_cosmic_messenger_1
COSMIC_PNG=$(COSMIC_DIR)/build/cm_overview_grav.png

MMMW_DIR=images/anno_cosmic_messenger_2
MMMW_PDF=$(MMMW_DIR)/build/multi_messenger.pdf
MMMW_DATA_FLAG=$(MMMW_DIR)/.data_downloaded
MMMW_ENV=multimessenger
MMMW_ENV_FLAG=$(MMMW_DIR)/.env_created

EAS_DIR=images/eas_tikz/airshowers
EAS_PDFS=$(EAS_DIR)/build/gamma.pdf \
	$(EAS_DIR)/build/cosmic_ray.pdf

GENERATED_FIGURES += $(COSMIC_PNG) $(MMMW_PDF) $(EAS_PDFS)

# Cosmic Messenger Origin
$(COSMIC_PNG): \
		$(COSMIC_DIR)/Makefile \
		$(COSMIC_DIR)/latexmkrc \
		$(wildcard $(COSMIC_DIR)/*.tex)
	$(MAKE) -C $(COSMIC_DIR) build/cm_overview_grav.png

# Multimessenger Milky Way
$(MMMW_ENV_FLAG): $(MMMW_DIR)/environment.yml
	mamba env list | grep -q "$(MMMW_ENV)" || mamba env create -f $(MMMW_DIR)/environment.yml
	touch $(MMMW_ENV_FLAG)

$(MMMW_DATA_FLAG): \
		$(MMMW_ENV_FLAG) \
		$(MMMW_DIR)/Makefile \
		$(MMMW_DIR)/download_files.py \
		$(MMMW_DIR)/url_list.txt
	mamba run -n $(MMMW_ENV) make -C $(MMMW_DIR) download
	touch $(MMMW_DATA_FLAG)

$(MMMW_PDF): \
		$(MMMW_ENV_FLAG) \
		$(MMMW_DATA_FLAG) \
		$(MMMW_DIR)/Makefile \
		$(MMMW_DIR)/multi_messenger.py \
		$(MMMW_DIR)/matplotlibrc \
		$(MMMW_DIR)/header-matplotlib.tex
	mamba run -n $(MMMW_ENV) make -C $(MMMW_DIR) build/multi_messenger.pdf

$(EAS_PDFS) &: \
		$(EAS_DIR)/Makefile \
		$(EAS_DIR)/header.tex \
		$(EAS_DIR)/fonts.tex \
		$(EAS_DIR)/gamma.tex \
		$(EAS_DIR)/cosmic_ray.tex
	$(MAKE) -C $(EAS_DIR) build/gamma.pdf build/cosmic_ray.pdf
