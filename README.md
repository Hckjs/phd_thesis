<h1 align="center">Performance Studies for the Northern Array of the Cherenkov Telescope Array Observatory</h1>

<p align="center"><strong>From Image Processing to Gamma-Ray Source Detectability</strong></p>
<p align="center">Doctoral dissertation by Jonas Hackfeld</p>

This repository contains the LaTeX source, analysis workflow, configurations,
and plotting scripts used to study the performance of CTAO-North and its
intermediate array configurations, and to assess the detectability of
Fermi-LAT sources.

## Reproducing this work

The following instructions follow the reproducibility section of the dissertation.
The Snakemake-based analysis pipeline,
[`sandsnake_dpps`](https://github.com/Hckjs/sandsnake_dpps/tree/phd_thesis_jhackfeld),
is included as a Git submodule pinned to the commit used for this work.

### Data and computing requirements

Reproducing the full analysis requires access to the centrally preprocessed
PROD6 DL1 simulation data on CephFS, mounted on
`vollmond.app.physik.tu-dortmund.de` and `phobos.app.physik.tu-dortmund.de`, at

```text
/cephfs/projects/cta/simulations/v0.23.1/PROD6/LaPalma/dl1
```

The default Snakemake profile and thesis configurations are set up for
`vollmond`. Paths and resource settings may need adjustment on other hosts.
The full analysis requires substantial computing and storage resources.

### Repository setup

Clone the repository recursively to include the analysis workflow, its data
submodule, and the figure subprojects.

```bash
git clone --recurse-submodules https://github.com/Hckjs/phd_thesis.git
cd phd_thesis
```

One of the figure submodules uses an SSH URL, so GitHub SSH access is required
when cloning with the default configuration.

For an existing checkout, initialize the submodules with

```bash
git submodule update --init --recursive
```

### Software environments

Install Conda and Mamba, for example via Miniconda on Linux (x86_64).

```bash
curl -LO https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p "$HOME/miniconda3"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda install -n base -c conda-forge mamba
```

From the repository root, create the thesis and Snakemake environments.

```bash
conda env create -f environment.yaml
conda env create -f thesis/data/sandsnake_dpps/environment.yml
```

The environments are named `thesis` and `ssdpps`, respectively. Snakemake
creates its rule-specific environments automatically. Document generation
also requires Mamba for the figure subprojects, GNU Make, and
[TeX Live 2025](https://www.tug.org/texlive/). Installation instructions are
available from the [PeP et al. Toolbox Workshop](https://toolbox.pep-dortmund.org/en/install/linux/).

### Running the analysis and building the dissertation

On a server with access to the required simulation data, run

```bash
cd thesis
make
```

The Makefile executes the complete analysis in the `ssdpps` environment,
then generates the figures and tables and compiles the dissertation using
LuaLaTeX in the `thesis` environment.

The two stages can also be executed separately.

```bash
make ssdpps  # Run the scientific analysis
make thesis  # Generate figures and tables and compile the PDF
```

If the required analysis outputs already exist, `make thesis` is sufficient
to rebuild the dissertation. Analysis outputs are stored in
`thesis/data/sandsnake_dpps/build/`, and the compiled PDF is generated at
`thesis/build/phd_jhackfeld.pdf` (paths relative to the repository root).

Individual figures can also be regenerated using their Makefile targets,
provided the required inputs are available. For example, from the `thesis/`
directory,

```bash
conda activate thesis
make build/plots/ssc_sed_sketch.pdf
```

## Supplementary data and plots

Supplementary analysis products and intermediate files are available on
Zenodo, together with the complete collection of diagnostic spectral plots
for all successfully modeled Fermi-LAT sources described in the dissertation.

Jonas Hackfeld (2026), *Supplementary Data for the Dissertation: Performance
Studies for the Northern Array of the Cherenkov Telescope Array Observatory*,
version 1.0.0.

**DOI:** [10.5281/zenodo.25307939](https://doi.org/10.5281/zenodo.25307939)

## Repository structure

- [`thesis/phd_jhackfeld.tex`](thesis/phd_jhackfeld.tex) — main LaTeX document.
- [`thesis/chapters/`](thesis/chapters/) — dissertation chapters and appendix.
- [`thesis/scripts/`](thesis/scripts/) — analysis and plotting scripts used to generate dissertation figures and tables.
- [`thesis/data/sandsnake_dpps/`](thesis/data/sandsnake_dpps/) — pinned scientific analysis pipeline, including the thesis configurations under `examples/thesis/configs/`.
- [`thesis/Makefile`](thesis/Makefile) and [`thesis/make/`](thesis/make/) — build workflow for the analysis and dissertation.
