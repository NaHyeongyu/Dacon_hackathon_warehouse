.PHONY: check-data validation-baseline feature-baseline queue-ratio objective-comparison blending seed-ensemble seed-ensemble-context seed-ensemble-core15 scenario-context time-context-ablation submission submission-queue submission-l1 submission-context submission-blend

check-data:
	python3 -B scripts/check_data.py

validation-baseline:
	python3 -B scripts/validation_baselines.py

feature-baseline:
	MPLCONFIGDIR=/tmp/matplotlib-cache ./.venv/bin/python -u -B scripts/feature_baseline.py

queue-ratio:
	MPLCONFIGDIR=/tmp/matplotlib-cache ./.venv/bin/python -u -B scripts/queue_ratio_experiment.py

objective-comparison:
	MPLCONFIGDIR=/tmp/matplotlib-cache ./.venv/bin/python -u -B scripts/objective_comparison.py

blending:
	MPLCONFIGDIR=/tmp/matplotlib-cache ./.venv/bin/python -u -B scripts/blending_experiment.py

seed-ensemble:
	MPLCONFIGDIR=/tmp/matplotlib-cache ./.venv/bin/python -u -B scripts/seed_ensemble_experiment.py

seed-ensemble-context:
	FEATURE_SET=fs04 MPLCONFIGDIR=/tmp/matplotlib-cache ./.venv/bin/python -u -B scripts/seed_ensemble_experiment.py

seed-ensemble-core15:
	FEATURE_SET=fs04_core15 MPLCONFIGDIR=/tmp/matplotlib-cache ./.venv/bin/python -u -B scripts/seed_ensemble_experiment.py

scenario-context:
	MPLCONFIGDIR=/tmp/matplotlib-cache ./.venv/bin/python -u -B scripts/scenario_context_experiment.py

time-context-ablation:
	MPLCONFIGDIR=/tmp/matplotlib-cache ./.venv/bin/python -u -B scripts/time_context_ablation.py

submission:
	MPLCONFIGDIR=/tmp/matplotlib-cache ./.venv/bin/python -u -B scripts/make_submission.py

submission-queue:
	FEATURE_SET=fs03 MPLCONFIGDIR=/tmp/matplotlib-cache ./.venv/bin/python -u -B scripts/make_submission.py

submission-l1:
	FEATURE_SET=fs03 OBJECTIVE_KEY=regression_l1 MPLCONFIGDIR=/tmp/matplotlib-cache ./.venv/bin/python -u -B scripts/make_submission.py

submission-context:
	FEATURE_SET=fs04 OBJECTIVE_KEY=regression_l1 MPLCONFIGDIR=/tmp/matplotlib-cache ./.venv/bin/python -u -B scripts/make_submission.py

submission-blend:
	BLEND_WEIGHT=0.10 ./.venv/bin/python -u -B scripts/make_blend_submission.py
