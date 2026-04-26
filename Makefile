.PHONY: check-data validation-baseline feature-baseline queue-ratio objective-comparison blending seed-ensemble seed-ensemble-context seed-ensemble-core15 scenario-context time-context-ablation error-diagnostics tail-aware selective-tail-gate refined-selective-tail-gate bin-residual-calibration residual-stacking refined-residual-stacking selective-aggressive-booster segment-wise-scaling risk-reduced-scaling submission submission-queue submission-l1 submission-context submission-blend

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

error-diagnostics:
	MPLCONFIGDIR=/tmp/matplotlib-cache ./.venv/bin/python -u -B scripts/error_diagnostics.py

tail-aware:
	MPLCONFIGDIR=/tmp/matplotlib-cache ./.venv/bin/python -u -B scripts/tail_aware_experiment.py

selective-tail-gate:
	MPLCONFIGDIR=/tmp/matplotlib-cache ./.venv/bin/python -u -B scripts/selective_tail_gate_experiment.py

refined-selective-tail-gate:
	MPLCONFIGDIR=/tmp/matplotlib-cache ./.venv/bin/python -u -B scripts/refined_selective_tail_gate_experiment.py

bin-residual-calibration:
	MPLCONFIGDIR=/tmp/matplotlib-cache ./.venv/bin/python -u -B scripts/bin_residual_calibration_experiment.py

residual-stacking:
	MPLCONFIGDIR=/tmp/matplotlib-cache ./.venv/bin/python -u -B scripts/residual_stacking_experiment.py

refined-residual-stacking:
	MPLCONFIGDIR=/tmp/matplotlib-cache ./.venv/bin/python -u -B scripts/refined_residual_stacking_experiment.py

selective-aggressive-booster:
	MPLCONFIGDIR=/tmp/matplotlib-cache ./.venv/bin/python -u -B scripts/selective_aggressive_residual_booster_experiment.py

segment-wise-scaling:
	MPLCONFIGDIR=/tmp/matplotlib-cache ./.venv/bin/python -u -B scripts/segment_wise_residual_scaling_experiment.py

risk-reduced-scaling:
	MPLCONFIGDIR=/tmp/matplotlib-cache ./.venv/bin/python -u -B scripts/risk_reduced_segment_scaling_experiment.py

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
