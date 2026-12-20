PYTHON ?= python3
.PHONY: test train-step1 train-step2 train-step3 train-step4 quantize benchmark
test:
	$(PYTHON) -m unittest discover -s tests -v
# Étapes 1 à 3 : scripts réels du groupe (écrivent artifacts/ et figures/).
train-step1:
	$(PYTHON) src/perceptron/1-Generalisation/perceptron.py
train-step2:
	$(PYTHON) src/perceptron/2-Separation_deux_classes/widrow_hoff.py
train-step3:
	$(PYTHON) src/perceptron/3-Separation_dix_classes/dix_classes.py
# À implémenter (étape 4 et bloc final).
train-step4:
	$(PYTHON) src/train_step4.py
quantize:
	$(PYTHON) src/quantize.py
benchmark:
	$(PYTHON) src/benchmark.py
