# What the identifiers mean

Every name in this repository states what it is. This file records the mapping, what was deliberately not renamed,
and the four places where a *string* spells an attribute name and had to move with it.

The rename was mechanical: `tests/test_rename_preserves_structure.py` proves that the parsed tree of every file is
identical to `tests/rename_structure_before.json` once every identifier is replaced by one placeholder. Nothing but
names changed: no default, no constant, no argument order, no expression, no docstring.

## What was kept, and why

| kept | why |
| --- | --- |
| `B, N, T, d, C, H` | tensor-shape letters. Every docstring in `model/` defines them at first use (`x: (B, N, T, d)`), so renaming the parameter would leave the documentation describing a name that no longer exists. |
| `H, L, J, K`, `w_t, w_n, w_s, w_e`, `core` | the paper's own notation for the temporal graph's Tucker factors (Section 4.2.2, Eq. 4). A reader holding the paper has to be able to match the code to it. |
| `x` | the model input, defined the same way in every docstring in `model/`. |
| `x_week`, `lagged`, `slot`, `adjacency`, `trust` | documented in the docstrings that introduce them, and `x_week`/`lagged` are also the keys `util.model_batch` passes as keyword arguments, so the model's signature and the batch builder name them the same way. |
| `self`, `cls`, `_` | Python conventions; `_` is a throwaway loop variable. |
| `np`, `nn`, `os`, `sys`, `json` | standard import aliases, the same in every repository. |
| `std`, `mean`, `index`, `loss`, `train`, `eval`, `modules`, `close` | `state_dict`/`nn.Module` names or standard statistical names. Renaming `mean`/`std` would break `normal_(std=...)`; `modules`, `train` and `eval` are `nn.Module` methods this code calls on its own submodules, and an attribute rename would have rewritten those calls. |
| `wants_week`, `wants_lagged`, `wants_origins` | the arm-capability protocol `util` reads with `getattr`; the names are already the sentence. |
| arm names (`base`, `rewind`, `rewind_blind`, `rewind_sim`) and config keys | these are a public interface: command-line values, run-directory names and JSON keys. A rename there would change what a user types and what an old run directory contains. |

## The four strings that spell an attribute name

`getattr`/`hasattr` reach these attributes by string, so the string moved with the attribute:

| file | before | after |
| --- | --- | --- |
| `model/REWIND.py` | `getattr(base, "cfg", None)` | `getattr(backbone, "config", None)` |
| `model/REWIND.py` | `register_buffer("fitted", ...)` | `register_buffer("buffers_fitted", ...)` |
| `model/REWIND.py` | `register_buffer("recent_rate", ...)` and the freeze list in `REWIND.prepare` | `"recent_match_rate"` in both |
| `train.py` | `getattr(model, "last", {})` | `getattr(model, "last_diagnostics", {})` |

The checker normalises exactly these four spellings together with the attribute names they stand for, and nothing
else; every other string literal in the repository, including every docstring, is compared verbatim.

## The table

# Identifier map

Every identifier that changed, per file, grouped by kind. Generated from the rename maps.

| file | kind | before | after |
| `artifacts.py` | attribute | `_history` | `_history_file` |
| `artifacts.py` | attribute | `dir` | `directory` |
| `artifacts.py` | attribute | `meta` | `metadata` |
| `artifacts.py` | attribute | `started` | `started_at` |
| `artifacts.py` | local variable | `h` | `hasher` |
| `artifacts.py` | local variable | `block` | `chunk_bytes` |
| `artifacts.py` | local variable | `f` | `file_handle` |
| `artifacts.py` | local variable | `out` | `result` |
| `artifacts.py` | local variable | `out` | `result` |
| `artifacts.py` | parameter | `base` | `base_directory` |
| `artifacts.py` | local variable | `n` | `suffix` |
| `artifacts.py` | local variable | `alt` | `alternative` |
| `artifacts.py` | parameter | `cfg` | `config` |
| `artifacts.py` | parameter | `extra` | `extra_fields` |
| `artifacts.py` | parameter | `obj` | `payload` |
| `artifacts.py` | local variable | `info` | `extra_fields` |
| `artifacts.py` | parameter | `index` | `epoch_index` |
| `artifacts.py` | parameter | `loss` | `batch_loss` |
| `artifacts.py` | parameter | `val_mae` | `validation_mae` |
| `artifacts.py` | parameter | `obj` | `payload` |
| `artifacts.py` | local variable | `path` | `receipt_path` |
| `artifacts.py` | local variable | `info` | `extra_fields` |
| `artifacts.py` | parameter | `run_dir` | `run_directory` |
| `artifacts.py` | local variable | `status` | `status_file` |
| `artifacts.py` | local variable | `meta_path` | `metadata_path` |
| `artifacts.py` | local variable | `meta` | `metadata` |
| `engine.py` | attribute | `clip` | `gradient_clip` |
| `engine.py` | class | `trainer` | `Trainer` |
| `engine.py` | local variable | `base` | `backbone` |
| `model/DSTFGCN.py` | attribute | `cfg` | `config` |
| `model/DSTFGCN.py` | attribute | `diffusion` | `diffusion_conv` |
| `model/DSTFGCN.py` | attribute | `drop` | `dropout` |
| `model/DSTFGCN.py` | attribute | `dynamic` | `dynamic_graph_conv` |
| `model/DSTFGCN.py` | attribute | `head` | `output_projection` |
| `model/DSTFGCN.py` | attribute | `head_conv1` | `head_convolution` |
| `model/DSTFGCN.py` | attribute | `independent` | `independent_blocks` |
| `model/DSTFGCN.py` | attribute | `input_proj` | `input_projection` |
| `model/DSTFGCN.py` | attribute | `layer_norms` | `layer_normalisations` |
| `model/DSTFGCN.py` | attribute | `linear` | `linear_block` |
| `model/DSTFGCN.py` | attribute | `residual_convs` | `unused_residual_convs` |
| `model/DSTFGCN.py` | attribute | `result_fuse` | `fusion_layers` |
| `model/DSTFGCN.py` | attribute | `shared` | `shared_block` |
| `model/DSTFGCN.py` | attribute | `skip_channels` | `skip_projection_width` |
| `model/DSTFGCN.py` | attribute | `skip_proj` | `skip_projections` |
| `model/DSTFGCN.py` | attribute | `tcn` | `temporal_conv` |
| `model/DSTFGCN.py` | attribute | `temporal_conv` | `temporal_graph_conv` |
| `model/DSTFGCN.py` | class attribute | `n_nodes` | `node_count` |
| `model/DSTFGCN.py` | class attribute | `seq_x` | `input_length` |
| `model/DSTFGCN.py` | class attribute | `horizon` | `forecast_horizon` |
| `model/DSTFGCN.py` | class attribute | `in_channels` | `input_channels` |
| `model/DSTFGCN.py` | class attribute | `channels` | `feature_width` |
| `model/DSTFGCN.py` | class attribute | `layers` | `layer_count` |
| `model/DSTFGCN.py` | class attribute | `n_slots` | `slot_count` |
| `model/DSTFGCN.py` | class attribute | `rank` | `tucker_rank` |
| `model/DSTFGCN.py` | class attribute | `embed_dim` | `embedding_width` |
| `model/DSTFGCN.py` | class attribute | `graph_generator_input` | `generator_input_source` |
| `model/DSTFGCN.py` | parameter | `cfg` | `config` |
| `model/DSTFGCN.py` | local variable | `h` | `hidden_state` |
| `model/DSTFGCN.py` | local variable | `z_tem` | `temporal_output` |
| `model/DSTFGCN.py` | local variable | `z_dif` | `diffusion_output` |
| `model/DSTFGCN.py` | local variable | `z_spa` | `spatial_output` |
| `model/DSTFGCN.py` | local variable | `z_lin` | `linear_output` |
| `model/DSTFGCN.py` | parameter | `cfg` | `config` |
| `model/DSTFGCN.py` | local variable | `d` | `width` |
| `model/DSTFGCN.py` | local variable | `h` | `hidden_state` |
| `model/DSTFGCN.py` | local variable | `skips` | `layer_outputs` |
| `model/DSTFGCN.py` | local variable | `layer` | `layer_index` |
| `model/DSTFGCN.py` | local variable | `h_ind` | `independent_output` |
| `model/DSTFGCN.py` | local variable | `h_sha` | `shared_output` |
| `model/DSTFGCN.py` | local variable | `fused` | `fused_output` |
| `model/DSTFGCN.py` | local variable | `layer_out` | `layer_output` |
| `model/DSTFGCN.py` | local variable | `proj` | `projection` |
| `model/DSTFGCN.py` | local variable | `combined` | `combined_skip` |
| `model/DSTFGCN.py` | local variable | `out` | `conv_output` |
| `model/DSTFGCN.py` | local variable | `flat` | `flattened` |
| `model/DSTFGCN.py` | local variable | `d` | `width` |
| `model/DSTFGCN.py` | local variable | `h` | `hidden_state` |
| `model/DSTFGCN.py` | local variable | `skips` | `layer_outputs` |
| `model/DSTFGCN.py` | local variable | `layer` | `layer_index` |
| `model/DSTFGCN.py` | local variable | `h_ind` | `independent_output` |
| `model/DSTFGCN.py` | local variable | `h_sha` | `shared_output` |
| `model/DSTFGCN.py` | local variable | `fused` | `fused_output` |
| `model/DSTFGCN.py` | local variable | `layer_out` | `layer_output` |
| `model/DSTFGCN.py` | local variable | `proj` | `projection` |
| `model/DSTFGCN.py` | local variable | `combined` | `combined_skip` |
| `model/DSTFGCN.py` | local variable | `out` | `conv_output` |
| `model/DSTFGCN.py` | local variable | `p` | `parameter` |
| `model/REWIND.py` | attribute | `_epoch` | `current_epoch` |
| `model/REWIND.py` | attribute | `bias` | `readout_bias` |
| `model/REWIND.py` | attribute | `decision_weight` | `decision_loss_weight` |
| `model/REWIND.py` | attribute | `diss` | `disagreement_coefficients` |
| `model/REWIND.py` | attribute | `enc` | `encoder` |
| `model/REWIND.py` | attribute | `evidence` | `repeat_evidence` |
| `model/REWIND.py` | attribute | `fitted` | `buffers_fitted` |
| `model/REWIND.py` | attribute | `head` | `gate_head` |
| `model/REWIND.py` | attribute | `horizon` | `forecast_horizon` |
| `model/REWIND.py` | attribute | `l2` | `ridge_weight` |
| `model/REWIND.py` | attribute | `lag` | `lag_steps` |
| `model/REWIND.py` | attribute | `last` | `last_diagnostics` |
| `model/REWIND.py` | attribute | `n_nodes` | `node_count` |
| `model/REWIND.py` | attribute | `out` | `readout_weights` |
| `model/REWIND.py` | attribute | `ramp` | `ramp_epochs` |
| `model/REWIND.py` | attribute | `recent_rate` | `recent_match_rate` |
| `model/REWIND.py` | attribute | `recent_window` | `recent_window_steps` |
| `model/REWIND.py` | attribute | `tol` | `match_tolerance` |
| `model/REWIND.py` | attribute | `warmup` | `warmup_epochs` |
| `model/REWIND.py` | attribute | `weight` | `blend_weight` |
| `model/REWIND.py` | parameter | `n_nodes` | `node_count` |
| `model/REWIND.py` | parameter | `lag` | `lag_steps` |
| `model/REWIND.py` | parameter | `recent_window` | `recent_window_steps` |
| `model/REWIND.py` | parameter | `tol` | `match_tolerance` |
| `model/REWIND.py` | parameter | `sp` | `splits` |
| `model/REWIND.py` | parameter | `seq_x` | `input_length` |
| `model/REWIND.py` | parameter | `lag` | `lag_steps` |
| `model/REWIND.py` | parameter | `mean_flow` | `flow_mean` |
| `model/REWIND.py` | parameter | `std_flow` | `flow_std` |
| `model/REWIND.py` | local variable | `steps` | `origin_steps` |
| `model/REWIND.py` | local variable | `train` | `training_rows` |
| `model/REWIND.py` | local variable | `win` | `windows` |
| `model/REWIND.py` | local variable | `match` | `matches` |
| `model/REWIND.py` | local variable | `cum` | `cumulative_matches` |
| `model/REWIND.py` | local variable | `rate` | `recent_match_table` |
| `model/REWIND.py` | local variable | `o` | `origin` |
| `model/REWIND.py` | local variable | `a` | `window_start` |
| `model/REWIND.py` | local variable | `hi` | `upper_index` |
| `model/REWIND.py` | local variable | `lo` | `lower_index` |
| `model/REWIND.py` | local variable | `origin_a` | `window_starts` |
| `model/REWIND.py` | local variable | `valid` | `has_start` |
| `model/REWIND.py` | local variable | `scale` | `node_scale_values` |
| `model/REWIND.py` | local variable | `dev` | `absolute_deviation` |
| `model/REWIND.py` | local variable | `eq` | `step_matches` |
| `model/REWIND.py` | local variable | `match_frac` | `match_fraction` |
| `model/REWIND.py` | local variable | `exact` | `exact_match` |
| `model/REWIND.py` | local variable | `n_match` | `matching_step_count` |
| `model/REWIND.py` | local variable | `mean_dev` | `mean_deviation` |
| `model/REWIND.py` | local variable | `max_dev` | `max_deviation` |
| `model/REWIND.py` | local variable | `lag_std` | `lagged_dispersion` |
| `model/REWIND.py` | local variable | `stuck` | `stuck_fraction` |
| `model/REWIND.py` | local variable | `prop` | `copy_propensity_values` |
| `model/REWIND.py` | local variable | `rate` | `recent_match_rates` |
| `model/REWIND.py` | local variable | `same` | `identical_pairs` |
| `model/REWIND.py` | function | `_stuck_share` | `_stuck_fraction` |
| `model/REWIND.py` | local variable | `table` | `recent_match_table` |
| `model/REWIND.py` | local variable | `idx` | `origin_indices` |
| `model/REWIND.py` | function | `_recent` | `_recent_match_rates` |
| `model/REWIND.py` | parameter | `n_features` | `feature_count` |
| `model/REWIND.py` | parameter | `hidden` | `hidden_width` |
| `model/REWIND.py` | parameter | `horizon` | `forecast_horizon` |
| `model/REWIND.py` | parameter | `use_disagreement` | `uses_disagreement` |
| `model/REWIND.py` | parameter | `f` | `features` |
| `model/REWIND.py` | parameter | `disagree` | `disagreement` |
| `model/REWIND.py` | parameter | `f` | `features` |
| `model/REWIND.py` | parameter | `disagree` | `disagreement` |
| `model/REWIND.py` | local variable | `e` | `encoded` |
| `model/REWIND.py` | local variable | `z` | `gate_logit` |
| `model/REWIND.py` | parameter | `f` | `features` |
| `model/REWIND.py` | parameter | `disagree` | `disagreement` |
| `model/REWIND.py` | parameter | `base` | `backbone` |
| `model/REWIND.py` | parameter | `n_slots` | `slot_count` |
| `model/REWIND.py` | parameter | `lag` | `lag_steps` |
| `model/REWIND.py` | parameter | `hidden` | `hidden_width` |
| `model/REWIND.py` | parameter | `use_disagreement` | `uses_disagreement` |
| `model/REWIND.py` | parameter | `warmup` | `warmup_epochs` |
| `model/REWIND.py` | parameter | `ramp` | `ramp_epochs` |
| `model/REWIND.py` | parameter | `tol` | `match_tolerance` |
| `model/REWIND.py` | parameter | `l2` | `ridge_weight` |
| `model/REWIND.py` | parameter | `decision_weight` | `decision_loss_weight` |
| `model/REWIND.py` | local variable | `cfg` | `config` |
| `model/REWIND.py` | parameter | `epoch` | `epoch_number` |
| `model/REWIND.py` | parameter | `sp` | `splits` |
| `model/REWIND.py` | parameter | `mean_flow` | `flow_mean` |
| `model/REWIND.py` | parameter | `std_flow` | `flow_std` |
| `model/REWIND.py` | parameter | `seq_x` | `input_length` |
| `model/REWIND.py` | parameter | `slots` | `slot_count` |
| `model/REWIND.py` | local variable | `y` | `backbone_forecast` |
| `model/REWIND.py` | parameter | `f` | `features` |
| `model/REWIND.py` | local variable | `scale` | `node_scale_values` |
| `model/REWIND.py` | parameter | `disagree` | `disagreement` |
| `model/REWIND.py` | local variable | `z` | `gate_logit` |
| `model/REWIND.py` | local variable | `w` | `blend_weight` |
| `model/REWIND.py` | local variable | `missing` | `missing_lagged` |
| `model/REWIND.py` | local variable | `out` | `blended_forecast` |
| `model/REWIND.py` | parameter | `pred` | `predictions` |
| `model/REWIND.py` | parameter | `target` | `targets` |
| `model/REWIND.py` | local variable | `base` | `backbone_loss` |
| `model/REWIND.py` | local variable | `z` | `gate_logit` |
| `model/REWIND.py` | local variable | `y` | `forecast` |
| `model/REWIND.py` | local variable | `v` | `lagged_values` |
| `model/REWIND.py` | local variable | `m` | `scored_cells` |
| `model/REWIND.py` | local variable | `better` | `lagged_is_closer` |
| `model/REWIND.py` | local variable | `decision` | `decision_loss` |
| `model/REWIND.py` | function | `_stuck_share` | `_stuck_fraction` |
| `model/REWIND.py` | function | `_recent` | `_recent_match_rates` |
| `model/REWIND.py` | function | `weight` | `blend_weight` |
| `model/linear_block.py` | attribute | `fc` | `projection` |
| `model/linear_block.py` | parameter | `channels` | `feature_width` |
| `model/spatial_block.py` | attribute | `_cache` | `_transition_cache` |
| `model/spatial_block.py` | attribute | `generator_input` | `generator_input_source` |
| `model/spatial_block.py` | attribute | `include_identity` | `include_identity_term` |
| `model/spatial_block.py` | attribute | `orders` | `diffusion_orders` |
| `model/spatial_block.py` | attribute | `proj` | `embedding_projection` |
| `model/spatial_block.py` | attribute | `scale` | `similarity_scale` |
| `model/spatial_block.py` | parameter | `orders` | `diffusion_orders` |
| `model/spatial_block.py` | parameter | `include_identity` | `include_identity_term` |
| `model/spatial_block.py` | local variable | `key` | `cache_key` |
| `model/spatial_block.py` | local variable | `cached` | `cached_transition` |
| `model/spatial_block.py` | local variable | `n` | `node_count` |
| `model/spatial_block.py` | local variable | `a_hat` | `adjacency_with_self_loops` |
| `model/spatial_block.py` | local variable | `transition` | `normalised_transition` |
| `model/spatial_block.py` | local variable | `transition` | `normalised_transition` |
| `model/spatial_block.py` | local variable | `out` | `diffused_output` |
| `model/spatial_block.py` | local variable | `power` | `current_power` |
| `model/spatial_block.py` | local variable | `a` | `topology` |
| `model/spatial_block.py` | local variable | `t` | `sample_trust` |
| `model/spatial_block.py` | local variable | `row` | `source_row_sums` |
| `model/spatial_block.py` | local variable | `s` | `row_scale` |
| `model/spatial_block.py` | local variable | `scaled` | `scaled_input` |
| `model/spatial_block.py` | local variable | `out` | `diffused_output` |
| `model/spatial_block.py` | parameter | `channels` | `feature_width` |
| `model/spatial_block.py` | parameter | `embed_dim` | `embedding_width` |
| `model/spatial_block.py` | parameter | `generator_input` | `generator_input_source` |
| `model/spatial_block.py` | parameter | `z_dif` | `diffused_features` |
| `model/spatial_block.py` | parameter | `z_dif` | `diffused_features` |
| `model/spatial_block.py` | local variable | `gen` | `generator_source` |
| `model/spatial_block.py` | local variable | `u` | `time_weights` |
| `model/spatial_block.py` | local variable | `s` | `node_embeddings` |
| `model/spatial_block.py` | local variable | `s32` | `node_embeddings_float32` |
| `model/spatial_block.py` | local variable | `logits` | `similarity_logits` |
| `model/spatial_block.py` | local variable | `a_s` | `graph_attention` |
| `model/temporal_block.py` | attribute | `filter` | `filter_conv` |
| `model/temporal_block.py` | attribute | `gate` | `gate_conv` |
| `model/temporal_block.py` | parameter | `channels` | `feature_width` |
| `model/temporal_block.py` | parameter | `n_nodes` | `node_count` |
| `model/temporal_block.py` | parameter | `n_steps` | `step_count` |
| `model/temporal_block.py` | parameter | `n_slots` | `slot_count` |
| `model/temporal_block.py` | parameter | `rank` | `tucker_rank` |
| `model/temporal_block.py` | parameter | `init_std` | `initial_std` |
| `model/temporal_block.py` | local variable | `wt` | `time_factors` |
| `oracle_tilt.py` | attribute | `_originals` | `_original_logits` |
| `oracle_tilt.py` | local variable | `out` | `directions` |
| `oracle_tilt.py` | local variable | `lag` | `step_offsets` |
| `oracle_tilt.py` | local variable | `tau` | `time_constant` |
| `oracle_tilt.py` | local variable | `m` | `module` |
| `oracle_tilt.py` | local variable | `out` | `directions` |
| `oracle_tilt.py` | local variable | `lag` | `step_offsets` |
| `oracle_tilt.py` | local variable | `tau` | `time_constant` |
| `oracle_tilt.py` | local variable | `m` | `module` |
| `oracle_tilt.py` | function | `directions` | `tilt_directions` |
| `oracle_tilt.py` | function | `temporal_graphs` | `find_temporal_graphs` |
| `oracle_tilt.py` | local variable | `m` | `module` |
| `oracle_tilt.py` | local variable | `out` | `logits` |
| `oracle_tilt.py` | local variable | `m` | `module` |
| `oracle_tilt.py` | local variable | `m` | `module` |
| `oracle_tilt.py` | local variable | `batch` | `batch_size` |
| `oracle_tilt.py` | local variable | `adj` | `adjacency` |
| `oracle_tilt.py` | local variable | `out` | `per_window_errors` |
| `oracle_tilt.py` | local variable | `i` | `start` |
| `oracle_tilt.py` | local variable | `idx` | `batch_indices` |
| `oracle_tilt.py` | local variable | `p` | `prediction` |
| `oracle_tilt.py` | local variable | `err` | `absolute_error` |
| `oracle_tilt.py` | local variable | `mask` | `scored_mask` |
| `oracle_tilt.py` | local variable | `y` | `targets` |
| `oracle_tilt.py` | local variable | `slot` | `slots` |
| `oracle_tilt.py` | local variable | `kw` | `extra_inputs` |
| `oracle_tilt.py` | local variable | `x` | `inputs` |
| `oracle_tilt.py` | local variable | `ap` | `parser` |
| `oracle_tilt.py` | local variable | `a` | `args` |
| `oracle_tilt.py` | local variable | `ckpt` | `checkpoint_path` |
| `oracle_tilt.py` | local variable | `base` | `baseline_mae` |
| `oracle_tilt.py` | local variable | `grid` | `strength_grid` |
| `oracle_tilt.py` | local variable | `best` | `best_mae` |
| `oracle_tilt.py` | local variable | `best_dir` | `best_direction` |
| `oracle_tilt.py` | local variable | `started` | `started_at` |
| `oracle_tilt.py` | local variable | `name` | `direction_name` |
| `oracle_tilt.py` | local variable | `d` | `direction_matrix` |
| `oracle_tilt.py` | local variable | `row` | `mean_by_strength` |
| `oracle_tilt.py` | local variable | `s` | `strength_value` |
| `oracle_tilt.py` | local variable | `m` | `per_window_errors` |
| `oracle_tilt.py` | local variable | `better` | `improved` |
| `oracle_tilt.py` | local variable | `blocks` | `day_block_index` |
| `oracle_tilt.py` | local variable | `report` | `report_body` |
| `oracle_tilt.py` | local variable | `out` | `out_path` |
| `oracle_tilt.py` | local variable | `raw` | `raw_array` |
| `pre_process_data.py` | local variable | `first` | `first_target_step` |
| `pre_process_data.py` | local variable | `last` | `last_target_step` |
| `pre_process_data.py` | local variable | `index` | `target_steps` |
| `pre_process_data.py` | local variable | `x` | `windows_inputs` |
| `pre_process_data.py` | local variable | `y` | `windows_targets` |
| `pre_process_data.py` | local variable | `first` | `first_target_step` |
| `pre_process_data.py` | local variable | `last` | `last_target_step` |
| `pre_process_data.py` | local variable | `index` | `target_steps` |
| `pre_process_data.py` | local variable | `x` | `windows_inputs` |
| `pre_process_data.py` | local variable | `y` | `windows_targets` |
| `pre_process_data.py` | function | `windows` | `build_windows` |
| `pre_process_data.py` | local variable | `ap` | `parser` |
| `pre_process_data.py` | local variable | `a` | `args` |
| `pre_process_data.py` | local variable | `cfg` | `config` |
| `pre_process_data.py` | local variable | `raw_path` | `array_path` |
| `pre_process_data.py` | local variable | `adj_path` | `adjacency_path` |
| `pre_process_data.py` | local variable | `raw` | `raw_array` |
| `pre_process_data.py` | local variable | `T` | `step_count` |
| `pre_process_data.py` | local variable | `name` | `split_name` |
| `pre_process_data.py` | local variable | `lo` | `low_fraction` |
| `pre_process_data.py` | local variable | `hi` | `high_fraction` |
| `pre_process_data.py` | local variable | `x` | `inputs` |
| `pre_process_data.py` | local variable | `y` | `targets` |
| `pre_process_data.py` | local variable | `index` | `target_steps` |
| `pre_process_data.py` | local variable | `f` | `file_handle` |
| `report.py` | local variable | `m` | `cell_mask` |
| `report.py` | local variable | `a` | `mean_a` |
| `report.py` | local variable | `b` | `mean_b` |
| `report.py` | local variable | `bs` | `bootstrap` |
| `report.py` | parameter | `reps` | `bootstrap_reps` |
| `report.py` | local variable | `seen` | `first_column_for_series` |
| `report.py` | local variable | `keep` | `kept_columns` |
| `report.py` | local variable | `j` | `sensor_index` |
| `report.py` | local variable | `h` | `series_bytes` |
| `report.py` | local variable | `reps` | `bootstrap_reps` |
| `report.py` | local variable | `m` | `cell_mask` |
| `report.py` | local variable | `a` | `mean_a` |
| `report.py` | local variable | `b` | `mean_b` |
| `report.py` | local variable | `bs` | `bootstrap` |
| `report.py` | local variable | `seen` | `first_column_for_series` |
| `report.py` | local variable | `keep` | `kept_columns` |
| `report.py` | local variable | `j` | `sensor_index` |
| `report.py` | local variable | `h` | `series_bytes` |
| `report.py` | function | `compare` | `compare_on_mask` |
| `report.py` | function | `distinct_columns` | `distinct_sensor_columns` |
| `report.py` | local variable | `cfg` | `run_config` |
| `report.py` | local variable | `z` | `prediction_file` |
| `report.py` | local variable | `key` | `required_key` |
| `report.py` | parameter | `seq_x` | `input_length` |
| `report.py` | parameter | `lag` | `lag_steps` |
| `report.py` | parameter | `horizon` | `forecast_horizon` |
| `report.py` | local variable | `o` | `origin_steps` |
| `report.py` | local variable | `idx_x` | `input_indices` |
| `report.py` | local variable | `idx_w` | `week_indices` |
| `report.py` | local variable | `eq` | `step_matches` |
| `report.py` | local variable | `exact` | `exact_match` |
| `report.py` | local variable | `match_frac` | `match_fraction` |
| `report.py` | local variable | `steps` | `target_steps` |
| `report.py` | local variable | `lagged` | `lagged_values` |
| `report.py` | local variable | `ap` | `parser` |
| `report.py` | local variable | `a` | `args` |
| `report.py` | local variable | `arm` | `arm_run` |
| `report.py` | local variable | `base` | `base_run` |
| `report.py` | local variable | `seq_x` | `input_length` |
| `report.py` | local variable | `horizon` | `forecast_horizon` |
| `report.py` | local variable | `lag` | `lag_steps` |
| `report.py` | local variable | `y` | `targets` |
| `report.py` | local variable | `p_arm` | `arm_predictions` |
| `report.py` | local variable | `p_base` | `base_predictions` |
| `report.py` | local variable | `exact` | `exact_match` |
| `report.py` | local variable | `match_frac` | `match_fraction` |
| `report.py` | local variable | `lagged` | `lagged_values` |
| `report.py` | local variable | `scored` | `scored_cells` |
| `report.py` | local variable | `fire` | `rule_fires` |
| `report.py` | local variable | `nonfire` | `rule_silent` |
| `report.py` | local variable | `p_rule` | `rule_predictions` |
| `report.py` | local variable | `err_arm` | `arm_error` |
| `report.py` | local variable | `err_base` | `base_error` |
| `report.py` | local variable | `err_rule` | `rule_error` |
| `report.py` | local variable | `blocks` | `day_block_index` |
| `report.py` | local variable | `report` | `report_body` |
| `report.py` | local variable | `kept` | `kept_strata` |
| `report.py` | local variable | `name` | `stratum_name` |
| `report.py` | local variable | `cell` | `stratum_cells` |
| `report.py` | local variable | `w` | `gate_weights` |
| `report.py` | local variable | `fire_arm` | `gate_fires` |
| `report.py` | local variable | `blind` | `blind_run_data` |
| `report.py` | local variable | `err_blind` | `blind_error` |
| `report.py` | local variable | `keep` | `distinct_sensors` |
| `report.py` | local variable | `c` | `by_name` |
| `report.py` | local variable | `f1` | `f1_result` |
| `report.py` | local variable | `f2` | `f2_result` |
| `report.py` | local variable | `f3` | `f3_result` |
| `report.py` | local variable | `f4` | `f4_result` |
| `report.py` | local variable | `f1_pass` | `f1_passes` |
| `report.py` | local variable | `f2_pass` | `f2_passes` |
| `report.py` | local variable | `f3_pass` | `f3_passes` |
| `report.py` | local variable | `f4_pass` | `f4_passes` |
| `report.py` | local variable | `out` | `out_path` |
| `report.py` | local variable | `x` | `comparison` |
| `report.py` | local variable | `m` | `stratum_mask` |
| `tests/conftest.py` | parameter | `steps` | `step_count` |
| `tests/conftest.py` | parameter | `n` | `sensor_count` |
| `tests/conftest.py` | parameter | `repeat` | `repeating_sensors` |
| `tests/conftest.py` | local variable | `rng` | `generator` |
| `tests/conftest.py` | local variable | `t` | `step_index` |
| `tests/conftest.py` | local variable | `cycle` | `seasonal_cycle` |
| `tests/conftest.py` | local variable | `raw` | `array` |
| `tests/conftest.py` | local variable | `j` | `sensor` |
| `tests/conftest.py` | local variable | `step` | `step_index` |
| `tests/conftest.py` | local variable | `steps` | `step_count` |
| `tests/conftest.py` | local variable | `n` | `sensor_count` |
| `tests/conftest.py` | local variable | `repeat` | `repeating_sensors` |
| `tests/conftest.py` | local variable | `rng` | `generator` |
| `tests/conftest.py` | local variable | `t` | `step_index` |
| `tests/conftest.py` | local variable | `cycle` | `seasonal_cycle` |
| `tests/conftest.py` | local variable | `raw` | `array` |
| `tests/conftest.py` | local variable | `j` | `sensor` |
| `tests/conftest.py` | local variable | `step` | `step_index` |
| `tests/conftest.py` | function | `planted` | `planted_array` |
| `tests/conftest.py` | local variable | `parts` | `rendered` |
| `tests/conftest.py` | parameter | `n` | `sensor_count` |
| `tests/conftest.py` | local variable | `g` | `generator` |
| `tests/conftest.py` | local variable | `a` | `adjacency` |
| `tests/test_causality.py` | attribute | `evidence` | `repeat_evidence` |
| `tests/test_causality.py` | local variable | `sp` | `splits` |
| `tests/test_causality.py` | local variable | `tr` | `training_steps` |
| `tests/test_causality.py` | local variable | `mean` | `flow_mean` |
| `tests/test_causality.py` | local variable | `std` | `flow_std` |
| `tests/test_causality.py` | local variable | `base` | `backbone` |
| `tests/test_causality.py` | local variable | `rng` | `generator` |
| `tests/test_causality.py` | local variable | `ok` | `all_unchanged` |
| `tests/test_causality.py` | local variable | `s` | `origin` |
| `tests/test_causality.py` | local variable | `spoiled` | `spoiled_array` |
| `tests/test_causality.py` | local variable | `outs` | `outputs` |
| `tests/test_causality.py` | local variable | `arr` | `array` |
| `tests/test_causality.py` | local variable | `same` | `unchanged` |
| `tests/test_causality.py` | local variable | `x` | `inputs` |
| `tests/test_causality.py` | local variable | `xw` | `week_earlier_window` |
| `tests/test_causality.py` | local variable | `lagged` | `lagged_values` |
| `tests/test_causality.py` | local variable | `y` | `targets` |
| `tests/test_causality.py` | local variable | `slot` | `slots` |
| `tests/test_causality.py` | local variable | `f` | `features` |
| `tests/test_causality.py` | local variable | `p` | `forecast` |
| `tests/test_causality.py` | local variable | `planted` | `planted_array` |
| `tests/test_evidence.py` | local variable | `sp` | `splits` |
| `tests/test_evidence.py` | local variable | `tr` | `training_steps` |
| `tests/test_evidence.py` | local variable | `ev` | `evidence` |
| `tests/test_evidence.py` | local variable | `o` | `origin` |
| `tests/test_evidence.py` | local variable | `f` | `features` |
| `tests/test_evidence.py` | local variable | `i` | `feature_index` |
| `tests/test_evidence.py` | local variable | `near` | `near_repeat` |
| `tests/test_evidence.py` | local variable | `mean` | `flow_mean` |
| `tests/test_evidence.py` | local variable | `std` | `flow_std` |
| `tests/test_evidence.py` | local variable | `x` | `inputs` |
| `tests/test_evidence.py` | local variable | `xw` | `week_earlier_window` |
| `tests/test_evidence.py` | local variable | `planted` | `planted_array` |
| `tests/test_identity.py` | attribute | `last` | `last_diagnostics` |
| `tests/test_identity.py` | parameter | `n` | `sensor_count` |
| `tests/test_identity.py` | parameter | `slots` | `slot_count` |
| `tests/test_identity.py` | parameter | `channels` | `feature_width` |
| `tests/test_identity.py` | parameter | `layers` | `layer_count` |
| `tests/test_identity.py` | local variable | `sp` | `splits` |
| `tests/test_identity.py` | local variable | `tr` | `training_steps` |
| `tests/test_identity.py` | local variable | `mean` | `flow_mean` |
| `tests/test_identity.py` | local variable | `std` | `flow_std` |
| `tests/test_identity.py` | local variable | `n` | `sensor_count` |
| `tests/test_identity.py` | local variable | `slots` | `slot_count` |
| `tests/test_identity.py` | local variable | `channels` | `feature_width` |
| `tests/test_identity.py` | local variable | `layers` | `layer_count` |
| `tests/test_identity.py` | local variable | `sp` | `splits` |
| `tests/test_identity.py` | local variable | `tr` | `training_steps` |
| `tests/test_identity.py` | local variable | `mean` | `flow_mean` |
| `tests/test_identity.py` | local variable | `std` | `flow_std` |
| `tests/test_identity.py` | function | `trunk` | `tiny_backbone` |
| `tests/test_identity.py` | function | `prepared` | `prepared_splits` |
| `tests/test_identity.py` | local variable | `planted` | `planted_array` |
| `tests/test_identity.py` | local variable | `sp` | `splits` |
| `tests/test_identity.py` | local variable | `mean` | `flow_mean` |
| `tests/test_identity.py` | local variable | `std` | `flow_std` |
| `tests/test_identity.py` | local variable | `base` | `backbone` |
| `tests/test_identity.py` | local variable | `steps` | `origins` |
| `tests/test_identity.py` | local variable | `x` | `inputs` |
| `tests/test_identity.py` | local variable | `xw` | `week_earlier_window` |
| `tests/test_identity.py` | local variable | `lagged` | `lagged_values` |
| `tests/test_identity.py` | local variable | `y` | `targets` |
| `tests/test_identity.py` | local variable | `slot` | `slots` |
| `tests/test_identity.py` | local variable | `a` | `arm_forecast` |
| `tests/test_identity.py` | local variable | `b` | `backbone_forecast` |
| `tests/test_learning.py` | local variable | `raw` | `array` |
| `tests/test_learning.py` | local variable | `folder` | `dataset_folder` |
| `tests/test_learning.py` | local variable | `g` | `generator` |
| `tests/test_learning.py` | local variable | `a` | `adjacency` |
| `tests/test_learning.py` | local variable | `adj` | `adjacency_path` |
| `tests/test_learning.py` | local variable | `cfg` | `config` |
| `tests/test_learning.py` | local variable | `path` | `config_path` |
| `tests/test_learning.py` | local variable | `f` | `file_handle` |
| `tests/test_learning.py` | parameter | `cfg_path` | `config_path` |
| `tests/test_learning.py` | local variable | `cfg` | `config` |
| `tests/test_learning.py` | local variable | `save` | `save_directory` |
| `tests/test_learning.py` | local variable | `runs` | `run_directories` |
| `tests/test_learning.py` | local variable | `z` | `prediction_file` |
| `tests/test_learning.py` | local variable | `raw` | `array` |
| `tests/test_learning.py` | local variable | `folder` | `dataset_folder` |
| `tests/test_learning.py` | local variable | `g` | `generator` |
| `tests/test_learning.py` | local variable | `a` | `adjacency` |
| `tests/test_learning.py` | local variable | `adj` | `adjacency_path` |
| `tests/test_learning.py` | local variable | `cfg` | `config` |
| `tests/test_learning.py` | local variable | `path` | `config_path` |
| `tests/test_learning.py` | local variable | `f` | `file_handle` |
| `tests/test_learning.py` | local variable | `cfg_path` | `config_path` |
| `tests/test_learning.py` | local variable | `cfg` | `config` |
| `tests/test_learning.py` | local variable | `save` | `save_directory` |
| `tests/test_learning.py` | local variable | `runs` | `run_directories` |
| `tests/test_learning.py` | local variable | `z` | `prediction_file` |
| `tests/test_learning.py` | function | `_dataset` | `synthetic_dataset` |
| `tests/test_learning.py` | function | `_train` | `train_arm` |
| `tests/test_learning.py` | function | `_weights` | `saved_gate_weights` |
| `tests/test_learning.py` | local variable | `planted` | `planted_array` |
| `tests/test_learning.py` | local variable | `cfg` | `config_path` |
| `tests/test_learning.py` | local variable | `raw` | `array` |
| `tests/test_learning.py` | local variable | `base` | `base_run` |
| `tests/test_learning.py` | local variable | `arm` | `arm_run` |
| `tests/test_learning.py` | local variable | `w` | `weights` |
| `tests/test_learning.py` | local variable | `repeat_w` | `weight_on_repeating` |
| `tests/test_learning.py` | local variable | `other_w` | `weight_on_ordinary` |
| `tests/test_learning.py` | local variable | `m_arm` | `arm_mae` |
| `tests/test_learning.py` | local variable | `m_base` | `base_mae` |
| `tests/test_learning.py` | local variable | `j` | `sensor` |
| `tests/test_learning.py` | local variable | `cfg` | `config_path` |
| `tests/test_learning.py` | local variable | `raw` | `array` |
| `tests/test_learning.py` | local variable | `shipped` | `shipped_run` |
| `tests/test_learning.py` | local variable | `bare` | `bare_run` |
| `tests/test_learning.py` | local variable | `other` | `ordinary_sensors` |
| `tests/test_learning.py` | local variable | `w_ship` | `shipped_weight` |
| `tests/test_learning.py` | local variable | `w_bare` | `bare_weight` |
| `tests/test_learning.py` | local variable | `j` | `sensor` |
| `tests/test_no_borrowed_code.py` | local variable | `a` | `alias` |
| `tests/test_no_borrowed_code.py` | local variable | `name` | `module_name` |
| `tests/test_no_borrowed_code.py` | local variable | `line` | `line_number` |
| `tests/test_no_borrowed_code.py` | local variable | `a` | `alias` |
| `tests/test_no_borrowed_code.py` | local variable | `name` | `module_name` |
| `tests/test_no_borrowed_code.py` | local variable | `line` | `line_number` |
| `tests/test_no_borrowed_code.py` | function | `_imports` | `module_imports` |
| `tests/test_no_borrowed_code.py` | local variable | `found` | `found_directories` |
| `tests/test_no_borrowed_code.py` | local variable | `p` | `path` |
| `tests/test_no_borrowed_code.py` | local variable | `name` | `module_name` |
| `tests/test_no_borrowed_code.py` | local variable | `line` | `line_number` |
| `tests/test_no_borrowed_code.py` | local variable | `needles` | `forbidden_references` |
| `tests/test_no_borrowed_code.py` | local variable | `text` | `contents` |
| `tests/test_no_borrowed_code.py` | local variable | `needle` | `reference` |
| `tests/test_oracle_tilt.py` | local variable | `_dataset` | `synthetic_dataset` |
| `tests/test_oracle_tilt.py` | local variable | `_train` | `train_arm` |
| `tests/test_oracle_tilt.py` | local variable | `cfg` | `config_path` |
| `tests/test_oracle_tilt.py` | local variable | `raw` | `array` |
| `tests/test_oracle_tilt.py` | local variable | `base` | `base_run` |
| `tests/test_oracle_tilt.py` | local variable | `out` | `out_path` |
| `tests/test_oracle_tilt.py` | local variable | `rep` | `report_body` |
| `tests/test_oracle_tilt.py` | local variable | `key` | `required_key` |
| `tests/test_oracle_tilt.py` | local variable | `empty` | `empty_run` |
| `tests/test_report.py` | parameter | `n` | `window_count` |
| `tests/test_report.py` | local variable | `n` | `window_count` |
| `tests/test_report.py` | local variable | `compare` | `compare_on_mask` |
| `tests/test_report.py` | local variable | `distinct_columns` | `distinct_sensor_columns` |
| `tests/test_report.py` | function | `_blocks` | `block_index` |
| `tests/test_report.py` | local variable | `y` | `targets` |
| `tests/test_report.py` | local variable | `good` | `perfect_predictions` |
| `tests/test_report.py` | local variable | `bad` | `offset_predictions` |
| `tests/test_report.py` | local variable | `mask` | `cell_mask` |
| `tests/test_report.py` | local variable | `c` | `comparison` |
| `tests/test_report.py` | local variable | `c2` | `second_comparison` |
| `tests/test_report.py` | local variable | `L` | `series_length` |
| `tests/test_report.py` | local variable | `o` | `origin` |
| `tests/test_report.py` | local variable | `raw` | `array` |
| `tests/test_report.py` | local variable | `step` | `step_index` |
| `tests/test_report.py` | local variable | `exact` | `exact_match` |
| `tests/test_report.py` | local variable | `frac` | `match_fraction` |
| `tests/test_report.py` | local variable | `lagged` | `lagged_values` |
| `tests/test_report.py` | local variable | `raw` | `array` |
| `tests/test_report.py` | local variable | `keep` | `kept_columns` |
| `tests/test_report_matches_run.py` | local variable | `_dataset` | `synthetic_dataset` |
| `tests/test_report_matches_run.py` | local variable | `_train` | `train_arm` |
| `tests/test_report_matches_run.py` | local variable | `cfg` | `config_path` |
| `tests/test_report_matches_run.py` | local variable | `raw` | `array` |
| `tests/test_report_matches_run.py` | local variable | `base` | `base_run` |
| `tests/test_report_matches_run.py` | local variable | `arm` | `arm_run` |
| `tests/test_report_matches_run.py` | local variable | `blind` | `blind_run` |
| `tests/test_report_matches_run.py` | local variable | `out` | `out_path` |
| `tests/test_report_matches_run.py` | local variable | `rep` | `report_body` |
| `tests/test_report_matches_run.py` | local variable | `metrics` | `recorded_metrics` |
| `tests/test_report_matches_run.py` | local variable | `saved` | `saved_predictions` |
| `tests/test_report_matches_run.py` | local variable | `overall` | `overall_comparison` |
| `tests/test_report_matches_run.py` | local variable | `c` | `comparison` |
| `tests/test_util_batches.py` | parameter | `n` | `window_count` |
| `tests/test_util_batches.py` | local variable | `n` | `window_count` |
| `tests/test_util_batches.py` | function | `_origins` | `window_origins` |
| `tests/test_util_batches.py` | local variable | `planted` | `planted_array` |
| `tests/test_util_batches.py` | local variable | `raw` | `array` |
| `tests/test_util_batches.py` | local variable | `mean` | `flow_mean` |
| `tests/test_util_batches.py` | local variable | `std` | `flow_std` |
| `tests/test_util_batches.py` | local variable | `x` | `inputs` |
| `tests/test_util_batches.py` | local variable | `y` | `targets` |
| `tests/test_util_batches.py` | local variable | `slot` | `slots` |
| `tests/test_util_batches.py` | local variable | `x_week` | `week_inputs` |
| `tests/test_util_batches.py` | local variable | `week` | `week_earlier_window` |
| `tests/test_util_batches.py` | local variable | `lagged` | `lagged_values` |
| `tests/test_util_batches.py` | local variable | `y_week` | `week_targets` |
| `tests/test_util_batches.py` | local variable | `slot_week` | `week_slots` |
| `tests/test_util_batches.py` | local variable | `raw` | `array` |
| `tests/test_util_batches.py` | local variable | `mean` | `flow_mean` |
| `tests/test_util_batches.py` | local variable | `std` | `flow_std` |
| `tests/test_util_batches.py` | local variable | `x` | `inputs` |
| `tests/test_util_batches.py` | local variable | `y` | `targets` |
| `tests/test_util_batches.py` | local variable | `slot` | `slots` |
| `tests/test_util_batches.py` | local variable | `extra` | `extra_inputs` |
| `train.py` | attribute | `dir` | `directory` |
| `train.py` | attribute | `last` | `last_diagnostics` |
| `train.py` | local variable | `z` | `split_file` |
| `train.py` | local variable | `adj` | `adjacency` |
| `train.py` | local variable | `preds` | `predictions` |
| `train.py` | local variable | `reals` | `target_values` |
| `train.py` | local variable | `weights` | `gate_weights` |
| `train.py` | local variable | `i` | `start` |
| `train.py` | local variable | `p` | `prediction` |
| `train.py` | local variable | `r` | `reference_targets` |
| `train.py` | local variable | `w` | `gate_weight` |
| `train.py` | local variable | `m` | `scored_mask` |
| `train.py` | local variable | `out` | `result` |
| `train.py` | local variable | `kw` | `extra_inputs` |
| `train.py` | local variable | `x` | `batch_inputs` |
| `train.py` | local variable | `y` | `batch_targets` |
| `train.py` | local variable | `slot` | `slots` |
| `train.py` | local variable | `was` | `was_training` |
| `train.py` | local variable | `kw` | `extra_inputs` |
| `train.py` | local variable | `y` | `targets` |
| `train.py` | local variable | `slot` | `slots` |
| `train.py` | local variable | `ap` | `parser` |
| `train.py` | local variable | `a` | `args` |
| `train.py` | local variable | `eng` | `engine` |
| `train.py` | local variable | `last` | `last_checkpoint_path` |
| `train.py` | local variable | `ck` | `checkpoint` |
| `train.py` | local variable | `order` | `visit_order` |
| `train.py` | local variable | `val` | `validation` |
| `train.py` | local variable | `gate` | `gate_diagnostics` |
| `train.py` | local variable | `i` | `start` |
| `train.py` | local variable | `idx` | `batch_indices` |
| `train.py` | local variable | `x` | `inputs` |
| `train.py` | local variable | `y` | `targets` |
| `train.py` | local variable | `slot` | `slots` |
| `train.py` | local variable | `kw` | `extra_inputs` |
| `train.py` | local variable | `run` | `run_artifacts` |
| `train.py` | local variable | `trainer` | `Trainer` |
| `util.py` | attribute | `order` | `visit_order` |
| `util.py` | parameter | `seq_x` | `input_length` |
| `util.py` | parameter | `horizon` | `forecast_horizon` |
| `util.py` | parameter | `bounds` | `split_fractions` |
| `util.py` | local variable | `edges` | `split_edges` |
| `util.py` | local variable | `out` | `splits` |
| `util.py` | local variable | `name` | `split_name` |
| `util.py` | local variable | `a` | `start_step` |
| `util.py` | local variable | `b` | `end_step` |
| `util.py` | local variable | `n` | `window_count` |
| `util.py` | parameter | `sp` | `splits` |
| `util.py` | parameter | `seq_x` | `input_length` |
| `util.py` | parameter | `horizon` | `forecast_horizon` |
| `util.py` | local variable | `val_last_target` | `last_validation_target` |
| `util.py` | local variable | `test_first_target` | `first_test_target` |
| `util.py` | function | `disjoint` | `splits_are_disjoint` |
| `util.py` | parameter | `mean_flow` | `flow_mean` |
| `util.py` | parameter | `std_flow` | `flow_std` |
| `util.py` | parameter | `seq_x` | `input_length` |
| `util.py` | parameter | `horizon` | `forecast_horizon` |
| `util.py` | parameter | `slots` | `slot_count` |
| `util.py` | parameter | `lag` | `lag_steps` |
| `util.py` | local variable | `o` | `origin_steps` |
| `util.py` | local variable | `idx_x` | `input_indices` |
| `util.py` | local variable | `idx_w` | `week_indices` |
| `util.py` | local variable | `idx_y` | `target_indices` |
| `util.py` | local variable | `xw` | `week_earlier_window` |
| `util.py` | local variable | `y` | `targets` |
| `util.py` | local variable | `slot` | `slots` |
| `util.py` | parameter | `mean_flow` | `flow_mean` |
| `util.py` | parameter | `std_flow` | `flow_std` |
| `util.py` | parameter | `seq_x` | `input_length` |
| `util.py` | parameter | `horizon` | `forecast_horizon` |
| `util.py` | parameter | `slots` | `slot_count` |
| `util.py` | parameter | `lag` | `lag_steps` |
| `util.py` | local variable | `o` | `origin_steps` |
| `util.py` | local variable | `idx_x` | `input_indices` |
| `util.py` | local variable | `idx_w` | `week_indices` |
| `util.py` | local variable | `idx_y` | `target_indices` |
| `util.py` | local variable | `xw` | `week_earlier_window` |
| `util.py` | local variable | `lagged` | `lagged_values` |
| `util.py` | local variable | `y` | `targets` |
| `util.py` | local variable | `slot` | `slots` |
| `util.py` | parameter | `mean_flow` | `flow_mean` |
| `util.py` | parameter | `std_flow` | `flow_std` |
| `util.py` | parameter | `seq_x` | `input_length` |
| `util.py` | parameter | `horizon` | `forecast_horizon` |
| `util.py` | parameter | `slots` | `slot_count` |
| `util.py` | local variable | `o` | `origin_steps` |
| `util.py` | local variable | `idx_x` | `input_indices` |
| `util.py` | local variable | `idx_y` | `target_indices` |
| `util.py` | local variable | `y` | `targets` |
| `util.py` | local variable | `slot` | `slots` |
| `util.py` | parameter | `mean_flow` | `flow_mean` |
| `util.py` | parameter | `std_flow` | `flow_std` |
| `util.py` | parameter | `seq_x` | `input_length` |
| `util.py` | parameter | `horizon` | `forecast_horizon` |
| `util.py` | parameter | `slots` | `slot_count` |
| `util.py` | parameter | `lag` | `lag_steps` |
| `util.py` | local variable | `o` | `origin_steps` |
| `util.py` | local variable | `s` | `slots` |
| `util.py` | local variable | `kw` | `extra_inputs` |
| `util.py` | local variable | `x_week` | `week_earlier_window` |
| `util.py` | parameter | `sp` | `splits` |
| `util.py` | parameter | `mean_flow` | `flow_mean` |
| `util.py` | parameter | `std_flow` | `flow_std` |
| `util.py` | parameter | `adj` | `adjacency` |
| `util.py` | parameter | `seq_x` | `input_length` |
| `util.py` | parameter | `horizon` | `forecast_horizon` |
| `util.py` | parameter | `slots` | `slot_count` |
| `util.py` | local variable | `steps` | `origin_steps` |
| `util.py` | local variable | `s` | `slots` |
| `util.py` | local variable | `kw` | `extra_inputs` |
| `util.py` | parameter | `pred` | `predictions` |
| `util.py` | parameter | `real` | `targets` |
| `util.py` | parameter | `floor` | `mape_floor` |
| `util.py` | local variable | `mask` | `scored_mask` |
| `util.py` | local variable | `term` | `percentage_error` |
| `util.py` | parameter | `pred` | `predictions` |
| `util.py` | parameter | `real` | `targets` |
| `util.py` | parameter | `lag` | `lag_steps` |
| `util.py` | local variable | `steps` | `target_steps` |
| `util.py` | parameter | `pred` | `predictions` |
| `util.py` | parameter | `real` | `targets` |
| `util.py` | parameter | `copy` | `copy_mask` |
| `util.py` | parameter | `per_horizon` | `keep_per_horizon` |
| `util.py` | local variable | `mask` | `scored_mask` |
| `util.py` | local variable | `out` | `results` |
| `util.py` | function | `mae` | `mean_absolute_error` |
| `util.py` | local variable | `p` | `prediction` |
| `util.py` | local variable | `m` | `cell_mask` |
| `util.py` | local variable | `r` | `reference` |
| `util.py` | parameter | `fire` | `gate_fires` |
| `util.py` | parameter | `copy` | `copy_mask` |
| `util.py` | parameter | `real` | `targets` |
| `util.py` | local variable | `mask` | `scored_mask` |
| `util.py` | local variable | `tp` | `true_positives` |
| `util.py` | local variable | `fp` | `false_positives` |
| `util.py` | local variable | `fn` | `false_negatives` |
| `util.py` | parameter | `per_day` | `steps_per_day` |
| `util.py` | parameter | `err_a` | `error_a` |
| `util.py` | parameter | `err_b` | `error_b` |
| `util.py` | parameter | `mask` | `cell_mask` |
| `util.py` | parameter | `blocks` | `day_block_index` |
| `util.py` | parameter | `reps` | `bootstrap_reps` |
| `util.py` | local variable | `ud` | `unique_blocks` |
| `util.py` | local variable | `idx` | `block_index` |
| `util.py` | local variable | `sum_a` | `error_sum_a` |
| `util.py` | local variable | `sum_b` | `error_sum_b` |
| `util.py` | local variable | `cells` | `cell_counts` |
| `util.py` | local variable | `point` | `point_estimate` |
| `util.py` | local variable | `rng` | `generator` |
| `util.py` | local variable | `pick` | `draws` |
| `util.py` | local variable | `num` | `numerator` |
| `util.py` | local variable | `den` | `denominator` |
| `util.py` | local variable | `bs` | `bootstrap_changes` |
| `util.py` | local variable | `lo` | `lower_bound` |
| `util.py` | local variable | `hi` | `upper_bound` |
| `util.py` | parameter | `x` | `values` |
| `util.py` | parameter | `x` | `values` |
| `util.py` | local variable | `z` | `split_file` |
| `util.py` | local variable | `order` | `visit_order` |
| `util.py` | function | `shuffle_` | `reshuffle` |
| `util.py` | function | `shuffle_` | `reshuffle` |
| `util.py` | local variable | `i` | `start` |
| `util.py` | local variable | `idx` | `batch_indices` |
| `util.py` | parameter | `dataset_dir` | `data_directory` |
| `util.py` | local variable | `loaders` | `splits` |
| `util.py` | local variable | `tr` | `training_split` |
| `util.py` | parameter | `preds` | `predictions` |
| `util.py` | parameter | `labels` | `targets` |
| `util.py` | parameter | `null_val` | `null_value` |
| `util.py` | local variable | `mask` | `scored_mask` |
| `util.py` | parameter | `preds` | `predictions` |
| `util.py` | parameter | `labels` | `targets` |
| `util.py` | parameter | `null_val` | `null_value` |
| `util.py` | local variable | `mask` | `scored_mask` |
| `util.py` | local variable | `lag` | `lag_steps` |
| `util.py` | local variable | `T` | `input_length` |
| `util.py` | local variable | `H` | `forecast_horizon` |
| `util.py` | local variable | `t` | `origin_steps` |
| `util.py` | local variable | `kw` | `extra_inputs` |
| `util.py` | local variable | `idx_x` | `input_indices` |
| `util.py` | parameter | `preds` | `predictions` |
| `util.py` | parameter | `labels` | `targets` |
| `util.py` | parameter | `null_val` | `null_value` |
| `util.py` | parameter | `rho` | `huber_delta` |
| `util.py` | local variable | `mask` | `scored_mask` |
| `util.py` | local variable | `e` | `absolute_error` |
| `util.py` | local variable | `sp` | `splits` |
| `util.py` | local variable | `seq_x` | `input_length` |
| `util.py` | local variable | `horizon` | `forecast_horizon` |
| `util.py` | local variable | `val_last_target` | `last_validation_target` |
| `util.py` | local variable | `test_first_target` | `first_test_target` |
