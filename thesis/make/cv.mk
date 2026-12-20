CV_SOURCES=$(wildcard cv/*.* cv/cv/*.tex cv/fonts/*)
THESIS_CV=$(OUTDIR)/cv/cv_jhackfeld_thesis.pdf

cv: | $(OUTDIR)/cv
	cd cv && latexmk \
		-xelatex \
		-interaction=nonstopmode \
		-halt-on-error \
		-output-directory=$(abspath $(OUTDIR)/cv) \
		-jobname=cv_jhackfeld \
		cv.tex

$(THESIS_CV): $(CV_SOURCES) | $(OUTDIR)/cv
	cd cv && latexmk \
		-xelatex \
		-interaction=nonstopmode \
		-halt-on-error \
		-output-directory=$(abspath $(OUTDIR)/cv) \
		-jobname=cv_jhackfeld_thesis \
		-usepretex='\def\cvpagenumber{}' \
		cv.tex
