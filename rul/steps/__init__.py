"""Ordered notebook pipeline steps."""

from __future__ import annotations

from rul.steps.intro import notebook_step_001, pip_install_mord_quiet_jupyter_only, ar_1_latent_process
from rul.steps.macro import download_from_fred_via_pandas_datareader_or_use, replace_this_with_your_actual_fred_api_key, download_consumer_sentiment_index_from_fred, notebook_step_009, notebook_step_010, step_1_load_and_clean_the_data, step_1_load_data, notebook_step_013, notebook_step_014, notebook_step_015, notebook_step_016, notebook_step_017, this_works_for_categoricalhmm_from_hmmlearn_0_3, notebook_step_019
from rul.steps.fd003 import load_fd003_dataset, notebook_step_021, load_fd003_dataset_2, load_and_preprocess, ordinal_health_state_prediction_fd003_benchmark, load_and_preprocess_fd003, lstm_based_predictor, notebook_step_029, load_fd003_and_process
from rul.steps.models_eval import assumes_coral_model_is_trained_and_available, load_trained_models_coral_model_corn_model_mse_m, load_and_preprocess_2, notebook_step_034, notebook_step_035, rerun_cleanly_without_re_importing_torch_already, notebook_step_039, notebook_step_041, notebook_step_042
from rul.steps.policy_simulation import compute_average_transition_deltas_across_all_eng, simulate_a_policy_evaluation_using_real_healthst, compute_a_no_action_baseline_where_all_predictio, simulate_health_states_0_healthy_1_warning_2_dis
from rul.steps.ensemble import load_and_preprocess_fd003_2, load_and_preprocess_fd003_3, load_fd003_dataset_3, full_ensemble_pipeline_for_ordered_health_state, full_ensemble_pipeline_for_ordered_health_state_2, load_and_preprocess_fd003_4, load_fd003_data, load_fd003
from rul.steps.survival import use_previously_created_df_labeled, group_by_rms_or_any_other_feature, notebook_step_055, load_and_preprocess_fd003_5, prepare_data, recalculate_per_cycle_features_from_sensor_value, prepare_data_2, notebook_step_060, load_fd003_dataset_4, pick_test_samples_to_visualize_you_can_customize, inspect_the_signature_of_labtransdiscretetime_to, load_and_preprocess_fd003_6, create_deep_net, set_sample_index, sample_index, set_up_tufte_inspired_minimalist_style

PIPELINE = [
    notebook_step_001,
    pip_install_mord_quiet_jupyter_only,
    ar_1_latent_process,
    download_from_fred_via_pandas_datareader_or_use,
    replace_this_with_your_actual_fred_api_key,
    download_consumer_sentiment_index_from_fred,
    notebook_step_009,
    notebook_step_010,
    step_1_load_and_clean_the_data,
    step_1_load_data,
    notebook_step_013,
    notebook_step_014,
    notebook_step_015,
    notebook_step_016,
    notebook_step_017,
    this_works_for_categoricalhmm_from_hmmlearn_0_3,
    notebook_step_019,
    load_fd003_dataset,
    notebook_step_021,
    load_fd003_dataset_2,
    load_and_preprocess,
    ordinal_health_state_prediction_fd003_benchmark,
    load_and_preprocess_fd003,
    lstm_based_predictor,
    notebook_step_029,
    load_fd003_and_process,
    assumes_coral_model_is_trained_and_available,
    load_trained_models_coral_model_corn_model_mse_m,
    load_and_preprocess_2,
    notebook_step_034,
    notebook_step_035,
    compute_average_transition_deltas_across_all_eng,
    simulate_a_policy_evaluation_using_real_healthst,
    rerun_cleanly_without_re_importing_torch_already,
    notebook_step_039,
    compute_a_no_action_baseline_where_all_predictio,
    notebook_step_041,
    notebook_step_042,
    simulate_health_states_0_healthy_1_warning_2_dis,
    load_and_preprocess_fd003_2,
    load_and_preprocess_fd003_3,
    load_fd003_dataset_3,
    full_ensemble_pipeline_for_ordered_health_state,
    full_ensemble_pipeline_for_ordered_health_state_2,
    load_and_preprocess_fd003_4,
    load_fd003_data,
    load_fd003,
    use_previously_created_df_labeled,
    group_by_rms_or_any_other_feature,
    notebook_step_055,
    load_and_preprocess_fd003_5,
    prepare_data,
    recalculate_per_cycle_features_from_sensor_value,
    prepare_data_2,
    notebook_step_060,
    load_fd003_dataset_4,
    pick_test_samples_to_visualize_you_can_customize,
    inspect_the_signature_of_labtransdiscretetime_to,
    load_and_preprocess_fd003_6,
    create_deep_net,
    set_sample_index,
    sample_index,
    set_up_tufte_inspired_minimalist_style
]
