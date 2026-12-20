# === Configurations included in the appendix ===

CONFIG_STRIPPER=scripts/strip_yaml_comments.py
CENTRAL_PREPROCESSING_CONFIG_SOURCE=configs/central_prod6_dl1_preprocessing.yml
PROCESS_CONFIG_SOURCE=$(SSDPPS_DIR)/examples/thesis/configs/full_array/core/process.yml
TRAIN_MODELS_CONFIG_SOURCE=$(SSDPPS_DIR)/examples/thesis/configs/full_array/core/train_models.yml
OPTIMIZE_CUTS_CONFIG_SOURCE=$(SSDPPS_DIR)/sandsnake_dpps/workflow/core/configs/optimize_cuts.yml
COMPUTE_IRF_CONFIG_SOURCE=$(SSDPPS_DIR)/sandsnake_dpps/workflow/core/configs/compute_irf.yml
GENERATED_CONFIGS=$(CONFIGDIR)/central_prod6_dl1_preprocessing.yml \
	$(CONFIGDIR)/process.yml \
	$(CONFIGDIR)/train_models.yml \
	$(CONFIGDIR)/optimize_cuts.yml \
	$(CONFIGDIR)/compute_irf.yml

$(CONFIGDIR)/central_prod6_dl1_preprocessing.yml: $(CENTRAL_PREPROCESSING_CONFIG_SOURCE) $(CONFIG_STRIPPER)

$(CONFIGDIR)/process.yml: $(PROCESS_CONFIG_SOURCE) $(CONFIG_STRIPPER)

$(CONFIGDIR)/train_models.yml: $(TRAIN_MODELS_CONFIG_SOURCE) $(CONFIG_STRIPPER)

$(CONFIGDIR)/optimize_cuts.yml: $(OPTIMIZE_CUTS_CONFIG_SOURCE) $(CONFIG_STRIPPER)

$(CONFIGDIR)/compute_irf.yml: $(COMPUTE_IRF_CONFIG_SOURCE) $(CONFIG_STRIPPER)

$(GENERATED_CONFIGS): | $(CONFIGDIR)
	python $(CONFIG_STRIPPER) $< $@
