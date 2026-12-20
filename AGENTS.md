
# Repository Guidelines

## Project Structure & Module Organization

This repository contains a doctoral thesis on CTAO performance and gamma-ray source detectability.

- `thesis/phd_jhackfeld.tex` is the main LaTeX document; chapter text lives in `thesis/chapters/`.
- `thesis/references.bib`, `thesis/acronyms.tex`, and `thesis/commands.tex` hold citations, glossary entries, and shared macros.
- `thesis/scripts/` contains Python analysis and plotting modules grouped by topic, including `irfs/`, `fermi/`, and `stereo_combiner/`.
- `thesis/images/` contains static illustrations and figure subprojects; `thesis/plots/` defines shared plotting styles.
- `thesis/data/` contains scientific inputs and the finalized analysis pipeline as a Git submodule at `thesis/data/sandsnake_dpps/`.
- `thesis/Makefile` and `thesis/make/*.mk` define the build workflow, including analysis execution and generation of figures, tables, configurations, and the thesis PDF. Generated thesis artifacts go into `thesis/build/`, and analysis results go into `thesis/data/sandsnake_dpps/build/`.
- The analysis submodule tracks the `phd_thesis_jhackfeld` branch and is pinned to a specific commit by the thesis repository. Its own Gammapy data submodule is located at `thesis/data/sandsnake_dpps/resources/gammapy-data/`.
- The separate local checkout `../sandsnake_dpps/` also exists alongside `phd_thesis/` and contains previously generated local analysis artifacts. The thesis Makefile uses the embedded submodule by default.

## Build, Test, and Development Commands

The repository root contains `environment.yaml`; invoke the build in `thesis/`, where the main Makefile is located. The commands below are relative to the `phd_thesis/` repository root. When compilation is needed, the assistant may compile only locally, provided the required inputs are available and the build does not trigger production analyses. The user runs builds that require Vollmond manually. Environment setup and self-contained plotting scripts may be executed locally when appropriate.

- `git submodule update --init --recursive`: initialize the analysis pipeline, external figure repositories, and nested data submodules.
- `conda env create -f environment.yaml`: create the `thesis` environment.
- `conda env create -f thesis/data/sandsnake_dpps/environment.yml`: create the `ssdpps` environment.
- `make -C thesis` (or `make` from `thesis/`): execute the complete analysis first, then generate the thesis assets and compile `thesis/build/phd_jhackfeld.pdf` using LuaLaTeX through `latexmk`. The user runs this manually on Vollmond.
- `make -C thesis ssdpps`: execute the full production analysis using the `thesis` target of the analysis submodule Makefile. The user runs this manually on Vollmond.
- `make -C thesis thesis`: generate assets and compile the thesis using existing analysis outputs. The user runs this manually on Vollmond when production inputs are required.
- `conda run --no-capture-output -n thesis make -C thesis preview`: start continuous compilation and PDF preview. The user runs this manually on Vollmond when production inputs are required.
- `conda run --no-capture-output -n thesis make -C thesis build/plots/ssc_sed_sketch.pdf`: rebuild an individual figure. Local execution is permitted if the target and its dependencies are self-contained and do not require substantial resources.

The `all`, `ssdpps`, and `thesis` targets use `conda run` to select the required environments automatically. Create the environments beforehand. Other targets, including `preview`, `plots`, `tables`, and individual figures, require the `thesis` environment to be selected by the caller. Install the required TeX packages, GNU Make, and Mamba for figure subprojects separately.

`SSDPPS_DIR` defaults to the absolute path of `thesis/data/sandsnake_dpps/`. Its `build/` and `resources/` directories provide the analysis outputs and resources needed by the thesis. An explicit `SSDPPS_DIR=/path/to/sandsnake_dpps` override can be used when building against an alternative checkout with the required production data.

Before running a Makefile target, inspect its dependencies to ensure that it does not trigger expensive analyses, require unavailable production data, or overwrite protected scientific results.

## Coding Style & Naming Conventions

- Follow nearby LaTeX formatting, using two spaces for nested environments.
- Reuse existing LaTeX macros, glossary commands, bibliography keys, and scientific notation.
- Use descriptive labels such as `sec:dataflow` and `tab:prod6_mc`.
- Use four-space indentation and `snake_case` for Python functions and files.
- Keep shared plotting behavior in `scripts/plotting.py` and style settings in `plots/`.
- Makefile recipes require tabs.
- No formatter or lint configuration is tracked.
- Prefer precise, concise scientific English and consistent terminology throughout the dissertation.

## Scientific Integrity

- Scientific correctness takes priority over stylistic improvements and code simplification.
- Never invent scientific results, references, citations, uncertainties, or numerical values.
- Preserve physical meaning, mathematical definitions, assumptions, and units.
- Do not silently change scientific methods, numerical parameters, selection criteria, statistical procedures, or scientific conclusions.
- Preserve consistency between the dissertation text, figures, tables, and underlying analysis results.
- When scientific inconsistencies or potential errors are identified, explain them rather than silently correcting them.
- For LaTeX editing, preserve existing equations, labels, citations, cross-references, and custom macros unless changes are explicitly required.
- Distinguish clearly between verified scientific results, assumptions, and interpretations.
- Do not alter established numerical results merely to simplify plotting, improve presentation, or resolve apparent inconsistencies.

## Finalized Analysis Pipeline

The `thesis/data/sandsnake_dpps/` Git submodule contains the finalized scientific analysis pipeline used to generate the results presented in this dissertation. Its commit is pinned in the thesis repository, and the `phd_thesis_jhackfeld` branch is configured in `.gitmodules`. The separate local checkout at `../sandsnake_dpps/` remains available for reference and existing local artifacts.

- Treat both the `sandsnake_dpps` submodule and the separate local checkout as read-only by default. Do not update the pinned submodule commit without explicit approval.
- Reading and inspecting its source code, configurations, workflows, and documentation for reference or verification is allowed.
- Do not modify its code, configuration, dependencies, workflows, tests, or analysis parameters without explicit approval.
- Do not refactor, optimize, or reformat its code.
- Important bug fixes and documentation or docstring corrections may be proposed, but require explicit user approval before implementation.
- If a potential bug could affect already generated scientific results, explain the implications and identify the affected results before proposing any correction.
- Changes that could affect scientific analysis behavior require separate, explicit authorization, even when they are intended as bug fixes.
- Never modify the pipeline merely to accommodate changes in the dissertation.
- Do not regenerate, overwrite, or modify existing scientific analysis results without explicit authorization.

## Execution Environment & Scientific Data

### Remote Execution

- All production scientific analyses are executed on a remote server with access to the complete simulation and analysis input datasets.
- The full input datasets are too large to be stored or processed locally.
- Do not attempt to connect to Vollmond. The user always connects to Vollmond manually.
- The user builds the thesis and plots on Vollmond when they require remotely stored production data or substantial RAM.
- Do not execute production analysis workflows locally, including `make -C thesis` and `make -C thesis ssdpps`.
- Do not assume that missing local data indicates a broken workflow, an incorrect file path, or an incomplete analysis.
- If execution or validation requires remote resources that are unavailable, report the limitation instead of attempting to reproduce production results locally.
- Do not modify code or file paths merely to work around missing local production data.

### Local Plot Generation

- Self-contained plotting scripts that do not require external scientific input data or production results may be executed locally.
- This includes schematic figures, illustrations, and plots generated entirely from analytical expressions or data defined within the scripts.
- Plots depending on production analysis results, large external datasets, or substantial RAM must be generated on the remote server, except when the required production data is explicitly available locally and the computation is sufficiently lightweight.
- Before executing a plotting script, inspect its dependencies, required input files, and expected outputs.
- Prefer rebuilding individual figures rather than executing the complete Makefile workflow.
- Never substitute local test results for missing production data.
- Regenerating figures in `thesis/build/` is permitted when requested and when their dependencies are available, but must not overwrite scientific input data or production analysis results.

### Local vs. Production Analysis Results

- The standard analysis output directory is `thesis/data/sandsnake_dpps/build/`. The separate local checkout at `../sandsnake_dpps/build/` contains primarily test results generated from a very small input sample. Paths in this section are relative to the `phd_thesis/` repository root.
- These local test results are NOT representative of the final scientific analysis and must not be used to derive, validate, or modify dissertation conclusions.
- The complete production results are generated and stored on the remote server.
- One explicitly known exception is the locally available production results file `../sandsnake_dpps/build/full_array/plugins/fermi/merged_source_catalogs.h5` in the separate checkout.
- This HDF5 file was copied from the remote server and contains actual production results.
- The local production HDF5 file may be read and used for plotting and validation, provided the operation does not modify the file or require substantial resources.
- Treat this HDF5 file as strictly read-only. Never modify, overwrite, or regenerate it without explicit authorization.
- Do not confuse local test outputs with production results or assume that files in either local analysis build directory contain production data unless their provenance has been verified.
- The workspace-level `../vollmond_build/` directory contains a manually copied, reasonably recent build from the remote server; generated artifacts are currently under `../vollmond_build/build/`. These paths are relative to the `phd_thesis/` repository root.
- This remote build snapshot is not always the latest build and may differ from the current local source code or other copied production results. State which snapshot or artifact supports a finding rather than assuming that all local copies are synchronized.
- Consult this snapshot for generated thesis PDFs, tables, plots, and other available remote build artifacts when investigating dissertation results.
- Treat the copied build artifacts as read-only unless explicitly authorized to modify or replace them.

## Change Scope & Reproducibility

- Prefer minimal, targeted changes over large refactorings.
- Preserve existing project structure, conventions, and dependencies whenever possible.
- Do not modify unrelated files or introduce unnecessary dependencies.
- Changes to plotting scripts are allowed, but must not silently change the underlying scientific data, analysis methods, or results.
- Prefer reproducible changes to plotting scripts over manually modifying generated figures.
- Do not overwrite scientific input data or production analysis outputs.
- Do not execute expensive or potentially destructive workflows without explicit approval.
- Do not create Git commits unless explicitly requested.
- Review the diff after modifications and report significant changes or potential implications.

## Validation Guidelines

- Prefer targeted validation of modified files over full builds.
- No repository-level automated test suite or coverage requirement is configured.
- For Python changes, run appropriate lightweight checks when feasible.
- For LaTeX changes, check syntax, equations, labels, citations, and cross-references.
- For plotting changes, verify axis labels, physical units, numerical consistency, and output formatting.
- If local compilation is needed, use the narrowest build that meets the validation goal. If it requires Vollmond, report the limitation so the user can run the build manually.
- Do not automatically execute the full Makefile workflow (`make` or `make ssdpps` from `thesis/`), which triggers production analyses. For thesis generation, use `make thesis` only when the required production data are available locally and the computation is sufficiently lightweight.
- Do not alter scientific code merely to make it work with the limited local test dataset.
- Clearly report which validation steps were performed and which could not be completed.

## Commit & Pull Request Guidelines

History uses short, informal action-oriented subjects, such as `Add pixel waveforms script`; no enforced prefix convention is evident.

- Prefer specific commit subjects describing one coherent change.
- Pull requests should explain the change, list validation performed and external data requirements, and include page or figure previews for visual changes.
- Keep generated build files out of commits unless explicitly requested.

