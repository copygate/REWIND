# What the identifiers mean

Every name in this repository states what it is. This file records the mapping, what was deliberately not renamed,
and the four places where a *string* spells an attribute name and had to move with it.

The rename was mechanical, and the proof is anchored to the commit rather than to the working tree:
`tests/test_rename_preserves_structure.py` reads both trees out of git — `011a75c^` and `011a75c` — and checks that the
parsed tree of every file present on both sides is identical once every identifier is replaced by one placeholder. It
therefore proves what that commit did, and it does not freeze later edits. Nothing but names changed: no default, no
constant, no argument order, no expression, no docstring.

## What was kept, and why

| kept | why |
| --- | --- |
| `B, N, T, d, C, H` | tensor-shape letters. Every docstring in `src/module/` defines them at first use (`x: (B, N, T, d)`), so renaming the parameter would leave the documentation describing a name that no longer exists. |
| `H, L, J, K`, `w_t, w_n, w_s, w_e`, `core` | the paper's own notation for the temporal graph's Tucker factors (Section 4.2.2, Eq. 4). A reader holding the paper has to be able to match the code to it. |
| `x` | the model input, defined the same way in every docstring in `src/module/`. |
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
| `src/module/REWIND.py` | `getattr(base, "cfg", None)` | `getattr(backbone, "config", None)` |
| `src/module/REWIND.py` | `register_buffer("fitted", ...)` | `register_buffer("buffers_fitted", ...)` |
| `src/module/REWIND.py` | `register_buffer("recent_rate", ...)` and the freeze list in `REWIND.prepare` | `"recent_match_rate"` in both |
| `src/main.py` | `getattr(model, "last", {})` | `getattr(model, "last_diagnostics", {})` |

The checker normalises exactly these four spellings together with the attribute names they stand for, and nothing
else; every other string literal in the repository, including every docstring, is compared verbatim.

## The table

# Identifier map

Every identifier that changed, per file, grouped by kind. Generated from the rename maps.

| file | kind | before | after |
| `src/utils/artifacts.py` | attribute | `_history` | `_history_file` |
| `src/utils/artifacts.py` | attribute | `dir` | `directory` |
| `src/utils/artifacts.py` | attribute | `meta` | `metadata` |
| `src/utils/artifacts.py` | attribute | `started` | `started_at` |
| `src/utils/artifacts.py` | local variable | `h` | `hasher` |
| `src/utils/artifacts.py` | local variable | `block` | `chunk_bytes` |
| `src/utils/artifacts.py` | local variable | `f` | `file_handle` |
| `src/utils/artifacts.py` | local variable | `out` | `result` |
| `src/utils/artifacts.py` | local variable | `out` | `result` |
| `src/utils/artifacts.py` | parameter | `base` | `base_directory` |
| `src/utils/artifacts.py` | local variable | `n` | `suffix` |
| `src/utils/artifacts.py` | local variable | `alt` | `alternative` |
| `src/utils/artifacts.py` | parameter | `cfg` | `config` |
| `src/utils/artifacts.py` | parameter | `extra` | `extra_fields` |
| `src/utils/artifacts.py` | parameter | `obj` | `payload` |
| `src/utils/artifacts.py` | local variable | `info` | `extra_fields` |
| `src/utils/artifacts.py` | parameter | `index` | `epoch_index` |
| `src/utils/artifacts.py` | parameter | `loss` | `batch_loss` |
| `src/utils/artifacts.py` | parameter | `val_mae` | `validation_mae` |
| `src/utils/artifacts.py` | parameter | `obj` | `payload` |
| `src/utils/artifacts.py` | local variable | `path` | `receipt_path` |
| `src/utils/artifacts.py` | local variable | `info` | `extra_fields` |
| `src/utils/artifacts.py` | parameter | `run_dir` | `run_directory` |
| `src/utils/artifacts.py` | local variable | `status` | `status_file` |
| `src/utils/artifacts.py` | local variable | `meta_path` | `metadata_path` |
| `src/utils/artifacts.py` | local variable | `meta` | `metadata` |
| `src/utils/engine.py` | attribute | `clip` | `gradient_clip` |
| `src/utils/engine.py` | class | `trainer` | `Trainer` |
| `src/utils/engine.py` | local variable | `base` | `backbone` |
| `src/module/DSTFGCN.py` | attribute | `cfg` | `config` |
| `src/module/DSTFGCN.py` | attribute | `diffusion` | `diffusion_conv` |
| `src/module/DSTFGCN.py` | attribute | `drop` | `dropout` |
| `src/module/DSTFGCN.py` | attribute | `dynamic` | `dynamic_graph_conv` |
| `src/module/DSTFGCN.py` | attribute | `head` | `output_projection` |
| `src/module/DSTFGCN.py` | attribute | `head_conv1` | `head_convolution` |
| `src/module/DSTFGCN.py` | attribute | `independent` | `independent_blocks` |
| `src/module/DSTFGCN.py` | attribute | `input_proj` | `input_projection` |
| `src/module/DSTFGCN.py` | attribute | `layer_norms` | `layer_normalisations` |
| `src/module/DSTFGCN.py` | attribute | `linear` | `linear_block` |
| `src/module/DSTFGCN.py` | attribute | `residual_convs` | `unused_residual_convs` |
| `src/module/DSTFGCN.py` | attribute | `result_fuse` | `fusion_layers` |
| `src/module/DSTFGCN.py` | attribute | `shared` | `shared_block` |
| `src/module/DSTFGCN.py` | attribute | `skip_channels` | `skip_projection_width` |
| `src/module/DSTFGCN.py` | attribute | `skip_proj` | `skip_projections` |
| `src/module/DSTFGCN.py` | attribute | `tcn` | `temporal_conv` |
| `src/module/DSTFGCN.py` | attribute | `temporal_conv` | `temporal_graph_conv` |
| `src/module/DSTFGCN.py` | class attribute | `n_nodes` | `node_count` |
| `src/module/DSTFGCN.py` | class attribute | `seq_x` | `input_length` |
| `src/module/DSTFGCN.py` | class attribute | `horizon` | `forecast_horizon` |
| `src/module/DSTFGCN.py` | class attribute | `in_channels` | `input_channels` |
| `src/module/DSTFGCN.py` | class attribute | `channels` | `feature_width` |
| `src/module/DSTFGCN.py` | class attribute | `layers` | `layer_count` |
| `src/module/DSTFGCN.py` | class attribute | `n_slots` | `slot_count` |
| `src/module/DSTFGCN.py` | class attribute | `rank` | `tucker_rank` |
| `src/module/DSTFGCN.py` | class attribute | `embed_dim` | `embedding_width` |
| `src/module/DSTFGCN.py` | class attribute | `graph_generator_input` | `generator_input_source` |
| `src/module/DSTFGCN.py` | parameter | `cfg` | `config` |
| `src/module/DSTFGCN.py` | local variable | `h` | `hidden_state` |
| `src/module/DSTFGCN.py` | local variable | `z_tem` | `temporal_output` |
| `src/module/DSTFGCN.py` | local variable | `z_dif` | `diffusion_output` |
| `src/module/DSTFGCN.py` | local variable | `z_spa` | `spatial_output` |
| `src/module/DSTFGCN.py` | local variable | `z_lin` | `linear_output` |
| `src/module/DSTFGCN.py` | parameter | `cfg` | `config` |
| `src/module/DSTFGCN.py` | local variable | `d` | `width` |
| `src/module/DSTFGCN.py` | local variable | `h` | `hidden_state` |
| `src/module/DSTFGCN.py` | local variable | `skips` | `layer_outputs` |
| `src/module/DSTFGCN.py` | local variable | `layer` | `layer_index` |
| `src/module/DSTFGCN.py` | local variable | `h_ind` | `independent_output` |
| `src/module/DSTFGCN.py` | local variable | `h_sha` | `shared_output` |
| `src/module/DSTFGCN.py` | local variable | `fused` | `fused_output` |
| `src/module/DSTFGCN.py` | local variable | `layer_out` | `layer_output` |
| `src/module/DSTFGCN.py` | local variable | `proj` | `projection` |
| `src/module/DSTFGCN.py` | local variable | `combined` | `combined_skip` |
| `src/module/DSTFGCN.py` | local variable | `out` | `conv_output` |
| `src/module/DSTFGCN.py` | local variable | `flat` | `flattened` |
| `src/module/DSTFGCN.py` | local variable | `d` | `width` |
| `src/module/DSTFGCN.py` | local variable | `h` | `hidden_state` |
| `src/module/DSTFGCN.py` | local variable | `skips` | `layer_outputs` |
| `src/module/DSTFGCN.py` | local variable | `layer` | `layer_index` |
| `src/module/DSTFGCN.py` | local variable | `h_ind` | `independent_output` |
| `src/module/DSTFGCN.py` | local variable | `h_sha` | `shared_output` |
| `src/module/DSTFGCN.py` | local variable | `fused` | `fused_output` |
| `src/module/DSTFGCN.py` | local variable | `layer_out` | `layer_output` |
| `src/module/DSTFGCN.py` | local variable | `proj` | `projection` |
| `src/module/DSTFGCN.py` | local variable | `combined` | `combined_skip` |
| `src/module/DSTFGCN.py` | local variable | `out` | `conv_output` |
| `src/module/DSTFGCN.py` | local variable | `p` | `parameter` |
| `src/module/REWIND.py` | attribute | `_epoch` | `current_epoch` |
| `src/module/REWIND.py` | attribute | `bias` | `readout_bias` |
| `src/module/REWIND.py` | attribute | `decision_weight` | `decision_loss_weight` |
| `src/module/REWIND.py` | attribute | `diss` | `disagreement_coefficients` |
| `src/module/REWIND.py` | attribute | `enc` | `encoder` |
| `src/module/REWIND.py` | attribute | `evidence` | `repeat_evidence` |
| `src/module/REWIND.py` | attribute | `fitted` | `buffers_fitted` |
| `src/module/REWIND.py` | attribute | `head` | `gate_head` |
| `src/module/REWIND.py` | attribute | `horizon` | `forecast_horizon` |
| `src/module/REWIND.py` | attribute | `l2` | `ridge_weight` |
| `src/module/REWIND.py` | attribute | `lag` | `lag_steps` |
| `src/module/REWIND.py` | attribute | `last` | `last_diagnostics` |
| `src/module/REWIND.py` | attribute | `n_nodes` | `node_count` |
| `src/module/REWIND.py` | attribute | `out` | `readout_weights` |
| `src/module/REWIND.py` | attribute | `ramp` | `ramp_epochs` |
| `src/module/REWIND.py` | attribute | `recent_rate` | `recent_match_rate` |
| `src/module/REWIND.py` | attribute | `recent_window` | `recent_window_steps` |
| `src/module/REWIND.py` | attribute | `tol` | `match_tolerance` |
| `src/module/REWIND.py` | attribute | `warmup` | `warmup_epochs` |
| `src/module/REWIND.py` | attribute | `weight` | `blend_weight` |
| `src/module/REWIND.py` | parameter | `n_nodes` | `node_count` |
| `src/module/REWIND.py` | parameter | `lag` | `lag_steps` |
| `src/module/REWIND.py` | parameter | `recent_window` | `recent_window_steps` |
| `src/module/REWIND.py` | parameter | `tol` | `match_tolerance` |
| `src/module/REWIND.py` | parameter | `sp` | `splits` |
| `src/module/REWIND.py` | parameter | `seq_x` | `input_length` |
| `src/module/REWIND.py` | parameter | `lag` | `lag_steps` |
| `src/module/REWIND.py` | parameter | `mean_flow` | `flow_mean` |
| `src/module/REWIND.py` | parameter | `std_flow` | `flow_std` |
| `src/module/REWIND.py` | local variable | `steps` | `origin_steps` |
| `src/module/REWIND.py` | local variable | `train` | `training_rows` |
| `src/module/REWIND.py` | local variable | `win` | `windows` |
| `src/module/REWIND.py` | local variable | `match` | `matches` |
| `src/module/REWIND.py` | local variable | `cum` | `cumulative_matches` |
| `src/module/REWIND.py` | local variable | `rate` | `recent_match_table` |
| `src/module/REWIND.py` | local variable | `o` | `origin` |
| `src/module/REWIND.py` | local variable | `a` | `window_start` |
| `src/module/REWIND.py` | local variable | `hi` | `upper_index` |
| `src/module/REWIND.py` | local variable | `lo` | `lower_index` |
| `src/module/REWIND.py` | local variable | `origin_a` | `window_starts` |
| `src/module/REWIND.py` | local variable | `valid` | `has_start` |
| `src/module/REWIND.py` | local variable | `scale` | `node_scale_values` |
| `src/module/REWIND.py` | local variable | `dev` | `absolute_deviation` |
| `src/module/REWIND.py` | local variable | `eq` | `step_matches` |
| `src/module/REWIND.py` | local variable | `match_frac` | `match_fraction` |
| `src/module/REWIND.py` | local variable | `exact` | `exact_match` |
| `src/module/REWIND.py` | local variable | `n_match` | `matching_step_count` |
| `src/module/REWIND.py` | local variable | `mean_dev` | `mean_deviation` |
| `src/module/REWIND.py` | local variable | `max_dev` | `max_deviation` |
| `src/module/REWIND.py` | local variable | `lag_std` | `lagged_dispersion` |
| `src/module/REWIND.py` | local variable | `stuck` | `stuck_fraction` |
| `src/module/REWIND.py` | local variable | `prop` | `copy_propensity_values` |
| `src/module/REWIND.py` | local variable | `rate` | `recent_match_rates` |
| `src/module/REWIND.py` | local variable | `same` | `identical_pairs` |
| `src/module/REWIND.py` | function | `_stuck_share` | `_stuck_fraction` |
| `src/module/REWIND.py` | local variable | `table` | `recent_match_table` |
| `src/module/REWIND.py` | local variable | `idx` | `origin_indices` |
| `src/module/REWIND.py` | function | `_recent` | `_recent_match_rates` |
| `src/module/REWIND.py` | parameter | `n_features` | `feature_count` |
| `src/module/REWIND.py` | parameter | `hidden` | `hidden_width` |
| `src/module/REWIND.py` | parameter | `horizon` | `forecast_horizon` |
| `src/module/REWIND.py` | parameter | `use_disagreement` | `uses_disagreement` |
| `src/module/REWIND.py` | parameter | `f` | `features` |
| `src/module/REWIND.py` | parameter | `disagree` | `disagreement` |
| `src/module/REWIND.py` | parameter | `f` | `features` |
| `src/module/REWIND.py` | parameter | `disagree` | `disagreement` |
| `src/module/REWIND.py` | local variable | `e` | `encoded` |
| `src/module/REWIND.py` | local variable | `z` | `gate_logit` |
| `src/module/REWIND.py` | parameter | `f` | `features` |
| `src/module/REWIND.py` | parameter | `disagree` | `disagreement` |
| `src/module/REWIND.py` | parameter | `base` | `backbone` |
| `src/module/REWIND.py` | parameter | `n_slots` | `slot_count` |
| `src/module/REWIND.py` | parameter | `lag` | `lag_steps` |
| `src/module/REWIND.py` | parameter | `hidden` | `hidden_width` |
| `src/module/REWIND.py` | parameter | `use_disagreement` | `uses_disagreement` |
| `src/module/REWIND.py` | parameter | `warmup` | `warmup_epochs` |
| `src/module/REWIND.py` | parameter | `ramp` | `ramp_epochs` |
| `src/module/REWIND.py` | parameter | `tol` | `match_tolerance` |
| `src/module/REWIND.py` | parameter | `l2` | `ridge_weight` |
| `src/module/REWIND.py` | parameter | `decision_weight` | `decision_loss_weight` |
| `src/module/REWIND.py` | local variable | `cfg` | `config` |
| `src/module/REWIND.py` | parameter | `epoch` | `epoch_number` |
| `src/module/REWIND.py` | parameter | `sp` | `splits` |
| `src/module/REWIND.py` | parameter | `mean_flow` | `flow_mean` |
| `src/module/REWIND.py` | parameter | `std_flow` | `flow_std` |
| `src/module/REWIND.py` | parameter | `seq_x` | `input_length` |
| `src/module/REWIND.py` | parameter | `slots` | `slot_count` |
| `src/module/REWIND.py` | local variable | `y` | `backbone_forecast` |
| `src/module/REWIND.py` | parameter | `f` | `features` |
| `src/module/REWIND.py` | local variable | `scale` | `node_scale_values` |
| `src/module/REWIND.py` | parameter | `disagree` | `disagreement` |
| `src/module/REWIND.py` | local variable | `z` | `gate_logit` |
| `src/module/REWIND.py` | local variable | `w` | `blend_weight` |
| `src/module/REWIND.py` | local variable | `missing` | `missing_lagged` |
| `src/module/REWIND.py` | local variable | `out` | `blended_forecast` |
| `src/module/REWIND.py` | parameter | `pred` | `predictions` |
| `src/module/REWIND.py` | parameter | `target` | `targets` |
| `src/module/REWIND.py` | local variable | `base` | `backbone_loss` |
| `src/module/REWIND.py` | local variable | `z` | `gate_logit` |
| `src/module/REWIND.py` | local variable | `y` | `forecast` |
| `src/module/REWIND.py` | local variable | `v` | `lagged_values` |
| `src/module/REWIND.py` | local variable | `m` | `scored_cells` |
| `src/module/REWIND.py` | local variable | `better` | `lagged_is_closer` |
| `src/module/REWIND.py` | local variable | `decision` | `decision_loss` |
| `src/module/REWIND.py` | function | `_stuck_share` | `_stuck_fraction` |
| `src/module/REWIND.py` | function | `_recent` | `_recent_match_rates` |
| `src/module/REWIND.py` | function | `weight` | `blend_weight` |
| `src/module/linear_block.py` | attribute | `fc` | `projection` |
| `src/module/linear_block.py` | parameter | `channels` | `feature_width` |
| `src/module/spatial_block.py` | attribute | `_cache` | `_transition_cache` |
| `src/module/spatial_block.py` | attribute | `generator_input` | `generator_input_source` |
| `src/module/spatial_block.py` | attribute | `include_identity` | `include_identity_term` |
| `src/module/spatial_block.py` | attribute | `orders` | `diffusion_orders` |
| `src/module/spatial_block.py` | attribute | `proj` | `embedding_projection` |
| `src/module/spatial_block.py` | attribute | `scale` | `similarity_scale` |
| `src/module/spatial_block.py` | parameter | `orders` | `diffusion_orders` |
| `src/module/spatial_block.py` | parameter | `include_identity` | `include_identity_term` |
| `src/module/spatial_block.py` | local variable | `key` | `cache_key` |
| `src/module/spatial_block.py` | local variable | `cached` | `cached_transition` |
| `src/module/spatial_block.py` | local variable | `n` | `node_count` |
| `src/module/spatial_block.py` | local variable | `a_hat` | `adjacency_with_self_loops` |
| `src/module/spatial_block.py` | local variable | `transition` | `normalised_transition` |
| `src/module/spatial_block.py` | local variable | `transition` | `normalised_transition` |
| `src/module/spatial_block.py` | local variable | `out` | `diffused_output` |
| `src/module/spatial_block.py` | local variable | `power` | `current_power` |
| `src/module/spatial_block.py` | local variable | `a` | `topology` |
| `src/module/spatial_block.py` | local variable | `t` | `sample_trust` |
| `src/module/spatial_block.py` | local variable | `row` | `source_row_sums` |
| `src/module/spatial_block.py` | local variable | `s` | `row_scale` |
| `src/module/spatial_block.py` | local variable | `scaled` | `scaled_input` |
| `src/module/spatial_block.py` | local variable | `out` | `diffused_output` |
| `src/module/spatial_block.py` | parameter | `channels` | `feature_width` |
| `src/module/spatial_block.py` | parameter | `embed_dim` | `embedding_width` |
| `src/module/spatial_block.py` | parameter | `generator_input` | `generator_input_source` |
| `src/module/spatial_block.py` | parameter | `z_dif` | `diffused_features` |
| `src/module/spatial_block.py` | parameter | `z_dif` | `diffused_features` |
| `src/module/spatial_block.py` | local variable | `gen` | `generator_source` |
| `src/module/spatial_block.py` | local variable | `u` | `time_weights` |
| `src/module/spatial_block.py` | local variable | `s` | `node_embeddings` |
| `src/module/spatial_block.py` | local variable | `s32` | `node_embeddings_float32` |
| `src/module/spatial_block.py` | local variable | `logits` | `similarity_logits` |
| `src/module/spatial_block.py` | local variable | `a_s` | `graph_attention` |
| `src/module/temporal_block.py` | attribute | `filter` | `filter_conv` |
| `src/module/temporal_block.py` | attribute | `gate` | `gate_conv` |
| `src/module/temporal_block.py` | parameter | `channels` | `feature_width` |
| `src/module/temporal_block.py` | parameter | `n_nodes` | `node_count` |
| `src/module/temporal_block.py` | parameter | `n_steps` | `step_count` |
| `src/module/temporal_block.py` | parameter | `n_slots` | `slot_count` |
| `src/module/temporal_block.py` | parameter | `rank` | `tucker_rank` |
| `src/module/temporal_block.py` | parameter | `init_std` | `initial_std` |
| `src/module/temporal_block.py` | local variable | `wt` | `time_factors` |
| `src/utils/oracle_tilt.py` | attribute | `_originals` | `_original_logits` |
| `src/utils/oracle_tilt.py` | local variable | `out` | `directions` |
| `src/utils/oracle_tilt.py` | local variable | `lag` | `step_offsets` |
| `src/utils/oracle_tilt.py` | local variable | `tau` | `time_constant` |
| `src/utils/oracle_tilt.py` | local variable | `m` | `module` |
| `src/utils/oracle_tilt.py` | local variable | `out` | `directions` |
| `src/utils/oracle_tilt.py` | local variable | `lag` | `step_offsets` |
| `src/utils/oracle_tilt.py` | local variable | `tau` | `time_constant` |
| `src/utils/oracle_tilt.py` | local variable | `m` | `module` |
| `src/utils/oracle_tilt.py` | function | `directions` | `tilt_directions` |
| `src/utils/oracle_tilt.py` | function | `temporal_graphs` | `find_temporal_graphs` |
| `src/utils/oracle_tilt.py` | local variable | `m` | `module` |
| `src/utils/oracle_tilt.py` | local variable | `out` | `logits` |
| `src/utils/oracle_tilt.py` | local variable | `m` | `module` |
| `src/utils/oracle_tilt.py` | local variable | `m` | `module` |
| `src/utils/oracle_tilt.py` | local variable | `batch` | `batch_size` |
| `src/utils/oracle_tilt.py` | local variable | `adj` | `adjacency` |
| `src/utils/oracle_tilt.py` | local variable | `out` | `per_window_errors` |
| `src/utils/oracle_tilt.py` | local variable | `i` | `start` |
| `src/utils/oracle_tilt.py` | local variable | `idx` | `batch_indices` |
| `src/utils/oracle_tilt.py` | local variable | `p` | `prediction` |
| `src/utils/oracle_tilt.py` | local variable | `err` | `absolute_error` |
| `src/utils/oracle_tilt.py` | local variable | `mask` | `scored_mask` |
| `src/utils/oracle_tilt.py` | local variable | `y` | `targets` |
| `src/utils/oracle_tilt.py` | local variable | `slot` | `slots` |
| `src/utils/oracle_tilt.py` | local variable | `kw` | `extra_inputs` |
| `src/utils/oracle_tilt.py` | local variable | `x` | `inputs` |
| `src/utils/oracle_tilt.py` | local variable | `ap` | `parser` |
| `src/utils/oracle_tilt.py` | local variable | `a` | `args` |
| `src/utils/oracle_tilt.py` | local variable | `ckpt` | `checkpoint_path` |
| `src/utils/oracle_tilt.py` | local variable | `base` | `baseline_mae` |
| `src/utils/oracle_tilt.py` | local variable | `grid` | `strength_grid` |
| `src/utils/oracle_tilt.py` | local variable | `best` | `best_mae` |
| `src/utils/oracle_tilt.py` | local variable | `best_dir` | `best_direction` |
| `src/utils/oracle_tilt.py` | local variable | `started` | `started_at` |
| `src/utils/oracle_tilt.py` | local variable | `name` | `direction_name` |
| `src/utils/oracle_tilt.py` | local variable | `d` | `direction_matrix` |
| `src/utils/oracle_tilt.py` | local variable | `row` | `mean_by_strength` |
| `src/utils/oracle_tilt.py` | local variable | `s` | `strength_value` |
| `src/utils/oracle_tilt.py` | local variable | `m` | `per_window_errors` |
| `src/utils/oracle_tilt.py` | local variable | `better` | `improved` |
| `src/utils/oracle_tilt.py` | local variable | `blocks` | `day_block_index` |
| `src/utils/oracle_tilt.py` | local variable | `report` | `report_body` |
| `src/utils/oracle_tilt.py` | local variable | `out` | `out_path` |
| `src/utils/oracle_tilt.py` | local variable | `raw` | `raw_array` |
| `src/utils/pre_process_data.py` | local variable | `first` | `first_target_step` |
| `src/utils/pre_process_data.py` | local variable | `last` | `last_target_step` |
| `src/utils/pre_process_data.py` | local variable | `index` | `target_steps` |
| `src/utils/pre_process_data.py` | local variable | `x` | `windows_inputs` |
| `src/utils/pre_process_data.py` | local variable | `y` | `windows_targets` |
| `src/utils/pre_process_data.py` | local variable | `first` | `first_target_step` |
| `src/utils/pre_process_data.py` | local variable | `last` | `last_target_step` |
| `src/utils/pre_process_data.py` | local variable | `index` | `target_steps` |
| `src/utils/pre_process_data.py` | local variable | `x` | `windows_inputs` |
| `src/utils/pre_process_data.py` | local variable | `y` | `windows_targets` |
| `src/utils/pre_process_data.py` | function | `windows` | `build_windows` |
| `src/utils/pre_process_data.py` | local variable | `ap` | `parser` |
| `src/utils/pre_process_data.py` | local variable | `a` | `args` |
| `src/utils/pre_process_data.py` | local variable | `cfg` | `config` |
| `src/utils/pre_process_data.py` | local variable | `raw_path` | `array_path` |
| `src/utils/pre_process_data.py` | local variable | `adj_path` | `adjacency_path` |
| `src/utils/pre_process_data.py` | local variable | `raw` | `raw_array` |
| `src/utils/pre_process_data.py` | local variable | `T` | `step_count` |
| `src/utils/pre_process_data.py` | local variable | `name` | `split_name` |
| `src/utils/pre_process_data.py` | local variable | `lo` | `low_fraction` |
| `src/utils/pre_process_data.py` | local variable | `hi` | `high_fraction` |
| `src/utils/pre_process_data.py` | local variable | `x` | `inputs` |
| `src/utils/pre_process_data.py` | local variable | `y` | `targets` |
| `src/utils/pre_process_data.py` | local variable | `index` | `target_steps` |
| `src/utils/pre_process_data.py` | local variable | `f` | `file_handle` |
| `src/utils/report.py` | local variable | `m` | `cell_mask` |
| `src/utils/report.py` | local variable | `a` | `mean_a` |
| `src/utils/report.py` | local variable | `b` | `mean_b` |
| `src/utils/report.py` | local variable | `bs` | `bootstrap` |
| `src/utils/report.py` | parameter | `reps` | `bootstrap_reps` |
| `src/utils/report.py` | local variable | `seen` | `first_column_for_series` |
| `src/utils/report.py` | local variable | `keep` | `kept_columns` |
| `src/utils/report.py` | local variable | `j` | `sensor_index` |
| `src/utils/report.py` | local variable | `h` | `series_bytes` |
| `src/utils/report.py` | local variable | `reps` | `bootstrap_reps` |
| `src/utils/report.py` | local variable | `m` | `cell_mask` |
| `src/utils/report.py` | local variable | `a` | `mean_a` |
| `src/utils/report.py` | local variable | `b` | `mean_b` |
| `src/utils/report.py` | local variable | `bs` | `bootstrap` |
| `src/utils/report.py` | local variable | `seen` | `first_column_for_series` |
| `src/utils/report.py` | local variable | `keep` | `kept_columns` |
| `src/utils/report.py` | local variable | `j` | `sensor_index` |
| `src/utils/report.py` | local variable | `h` | `series_bytes` |
| `src/utils/report.py` | function | `compare` | `compare_on_mask` |
| `src/utils/report.py` | function | `distinct_columns` | `distinct_sensor_columns` |
| `src/utils/report.py` | local variable | `cfg` | `run_config` |
| `src/utils/report.py` | local variable | `z` | `prediction_file` |
| `src/utils/report.py` | local variable | `key` | `required_key` |
| `src/utils/report.py` | parameter | `seq_x` | `input_length` |
| `src/utils/report.py` | parameter | `lag` | `lag_steps` |
| `src/utils/report.py` | parameter | `horizon` | `forecast_horizon` |
| `src/utils/report.py` | local variable | `o` | `origin_steps` |
| `src/utils/report.py` | local variable | `idx_x` | `input_indices` |
| `src/utils/report.py` | local variable | `idx_w` | `week_indices` |
| `src/utils/report.py` | local variable | `eq` | `step_matches` |
| `src/utils/report.py` | local variable | `exact` | `exact_match` |
| `src/utils/report.py` | local variable | `match_frac` | `match_fraction` |
| `src/utils/report.py` | local variable | `steps` | `target_steps` |
| `src/utils/report.py` | local variable | `lagged` | `lagged_values` |
| `src/utils/report.py` | local variable | `ap` | `parser` |
| `src/utils/report.py` | local variable | `a` | `args` |
| `src/utils/report.py` | local variable | `arm` | `arm_run` |
| `src/utils/report.py` | local variable | `base` | `base_run` |
| `src/utils/report.py` | local variable | `seq_x` | `input_length` |
| `src/utils/report.py` | local variable | `horizon` | `forecast_horizon` |
| `src/utils/report.py` | local variable | `lag` | `lag_steps` |
| `src/utils/report.py` | local variable | `y` | `targets` |
| `src/utils/report.py` | local variable | `p_arm` | `arm_predictions` |
| `src/utils/report.py` | local variable | `p_base` | `base_predictions` |
| `src/utils/report.py` | local variable | `exact` | `exact_match` |
| `src/utils/report.py` | local variable | `match_frac` | `match_fraction` |
| `src/utils/report.py` | local variable | `lagged` | `lagged_values` |
| `src/utils/report.py` | local variable | `scored` | `scored_cells` |
| `src/utils/report.py` | local variable | `fire` | `rule_fires` |
| `src/utils/report.py` | local variable | `nonfire` | `rule_silent` |
| `src/utils/report.py` | local variable | `p_rule` | `rule_predictions` |
| `src/utils/report.py` | local variable | `err_arm` | `arm_error` |
| `src/utils/report.py` | local variable | `err_base` | `base_error` |
| `src/utils/report.py` | local variable | `err_rule` | `rule_error` |
| `src/utils/report.py` | local variable | `blocks` | `day_block_index` |
| `src/utils/report.py` | local variable | `report` | `report_body` |
| `src/utils/report.py` | local variable | `kept` | `kept_strata` |
| `src/utils/report.py` | local variable | `name` | `stratum_name` |
| `src/utils/report.py` | local variable | `cell` | `stratum_cells` |
| `src/utils/report.py` | local variable | `w` | `gate_weights` |
| `src/utils/report.py` | local variable | `fire_arm` | `gate_fires` |
| `src/utils/report.py` | local variable | `blind` | `blind_run_data` |
| `src/utils/report.py` | local variable | `err_blind` | `blind_error` |
| `src/utils/report.py` | local variable | `keep` | `distinct_sensors` |
| `src/utils/report.py` | local variable | `c` | `by_name` |
| `src/utils/report.py` | local variable | `f1` | `f1_result` |
| `src/utils/report.py` | local variable | `f2` | `f2_result` |
| `src/utils/report.py` | local variable | `f3` | `f3_result` |
| `src/utils/report.py` | local variable | `f4` | `f4_result` |
| `src/utils/report.py` | local variable | `f1_pass` | `f1_passes` |
| `src/utils/report.py` | local variable | `f2_pass` | `f2_passes` |
| `src/utils/report.py` | local variable | `f3_pass` | `f3_passes` |
| `src/utils/report.py` | local variable | `f4_pass` | `f4_passes` |
| `src/utils/report.py` | local variable | `out` | `out_path` |
| `src/utils/report.py` | local variable | `x` | `comparison` |
| `src/utils/report.py` | local variable | `m` | `stratum_mask` |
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
| `src/main.py` | attribute | `dir` | `directory` |
| `src/main.py` | attribute | `last` | `last_diagnostics` |
| `src/main.py` | local variable | `z` | `split_file` |
| `src/main.py` | local variable | `adj` | `adjacency` |
| `src/main.py` | local variable | `preds` | `predictions` |
| `src/main.py` | local variable | `reals` | `target_values` |
| `src/main.py` | local variable | `weights` | `gate_weights` |
| `src/main.py` | local variable | `i` | `start` |
| `src/main.py` | local variable | `p` | `prediction` |
| `src/main.py` | local variable | `r` | `reference_targets` |
| `src/main.py` | local variable | `w` | `gate_weight` |
| `src/main.py` | local variable | `m` | `scored_mask` |
| `src/main.py` | local variable | `out` | `result` |
| `src/main.py` | local variable | `kw` | `extra_inputs` |
| `src/main.py` | local variable | `x` | `batch_inputs` |
| `src/main.py` | local variable | `y` | `batch_targets` |
| `src/main.py` | local variable | `slot` | `slots` |
| `src/main.py` | local variable | `was` | `was_training` |
| `src/main.py` | local variable | `kw` | `extra_inputs` |
| `src/main.py` | local variable | `y` | `targets` |
| `src/main.py` | local variable | `slot` | `slots` |
| `src/main.py` | local variable | `ap` | `parser` |
| `src/main.py` | local variable | `a` | `args` |
| `src/main.py` | local variable | `eng` | `engine` |
| `src/main.py` | local variable | `last` | `last_checkpoint_path` |
| `src/main.py` | local variable | `ck` | `checkpoint` |
| `src/main.py` | local variable | `order` | `visit_order` |
| `src/main.py` | local variable | `val` | `validation` |
| `src/main.py` | local variable | `gate` | `gate_diagnostics` |
| `src/main.py` | local variable | `i` | `start` |
| `src/main.py` | local variable | `idx` | `batch_indices` |
| `src/main.py` | local variable | `x` | `inputs` |
| `src/main.py` | local variable | `y` | `targets` |
| `src/main.py` | local variable | `slot` | `slots` |
| `src/main.py` | local variable | `kw` | `extra_inputs` |
| `src/main.py` | local variable | `run` | `run_artifacts` |
| `src/main.py` | local variable | `trainer` | `Trainer` |
| `src/utils/util.py` | attribute | `order` | `visit_order` |
| `src/utils/util.py` | parameter | `seq_x` | `input_length` |
| `src/utils/util.py` | parameter | `horizon` | `forecast_horizon` |
| `src/utils/util.py` | parameter | `bounds` | `split_fractions` |
| `src/utils/util.py` | local variable | `edges` | `split_edges` |
| `src/utils/util.py` | local variable | `out` | `splits` |
| `src/utils/util.py` | local variable | `name` | `split_name` |
| `src/utils/util.py` | local variable | `a` | `start_step` |
| `src/utils/util.py` | local variable | `b` | `end_step` |
| `src/utils/util.py` | local variable | `n` | `window_count` |
| `src/utils/util.py` | parameter | `sp` | `splits` |
| `src/utils/util.py` | parameter | `seq_x` | `input_length` |
| `src/utils/util.py` | parameter | `horizon` | `forecast_horizon` |
| `src/utils/util.py` | local variable | `val_last_target` | `last_validation_target` |
| `src/utils/util.py` | local variable | `test_first_target` | `first_test_target` |
| `src/utils/util.py` | function | `disjoint` | `splits_are_disjoint` |
| `src/utils/util.py` | parameter | `mean_flow` | `flow_mean` |
| `src/utils/util.py` | parameter | `std_flow` | `flow_std` |
| `src/utils/util.py` | parameter | `seq_x` | `input_length` |
| `src/utils/util.py` | parameter | `horizon` | `forecast_horizon` |
| `src/utils/util.py` | parameter | `slots` | `slot_count` |
| `src/utils/util.py` | parameter | `lag` | `lag_steps` |
| `src/utils/util.py` | local variable | `o` | `origin_steps` |
| `src/utils/util.py` | local variable | `idx_x` | `input_indices` |
| `src/utils/util.py` | local variable | `idx_w` | `week_indices` |
| `src/utils/util.py` | local variable | `idx_y` | `target_indices` |
| `src/utils/util.py` | local variable | `xw` | `week_earlier_window` |
| `src/utils/util.py` | local variable | `y` | `targets` |
| `src/utils/util.py` | local variable | `slot` | `slots` |
| `src/utils/util.py` | parameter | `mean_flow` | `flow_mean` |
| `src/utils/util.py` | parameter | `std_flow` | `flow_std` |
| `src/utils/util.py` | parameter | `seq_x` | `input_length` |
| `src/utils/util.py` | parameter | `horizon` | `forecast_horizon` |
| `src/utils/util.py` | parameter | `slots` | `slot_count` |
| `src/utils/util.py` | parameter | `lag` | `lag_steps` |
| `src/utils/util.py` | local variable | `o` | `origin_steps` |
| `src/utils/util.py` | local variable | `idx_x` | `input_indices` |
| `src/utils/util.py` | local variable | `idx_w` | `week_indices` |
| `src/utils/util.py` | local variable | `idx_y` | `target_indices` |
| `src/utils/util.py` | local variable | `xw` | `week_earlier_window` |
| `src/utils/util.py` | local variable | `lagged` | `lagged_values` |
| `src/utils/util.py` | local variable | `y` | `targets` |
| `src/utils/util.py` | local variable | `slot` | `slots` |
| `src/utils/util.py` | parameter | `mean_flow` | `flow_mean` |
| `src/utils/util.py` | parameter | `std_flow` | `flow_std` |
| `src/utils/util.py` | parameter | `seq_x` | `input_length` |
| `src/utils/util.py` | parameter | `horizon` | `forecast_horizon` |
| `src/utils/util.py` | parameter | `slots` | `slot_count` |
| `src/utils/util.py` | local variable | `o` | `origin_steps` |
| `src/utils/util.py` | local variable | `idx_x` | `input_indices` |
| `src/utils/util.py` | local variable | `idx_y` | `target_indices` |
| `src/utils/util.py` | local variable | `y` | `targets` |
| `src/utils/util.py` | local variable | `slot` | `slots` |
| `src/utils/util.py` | parameter | `mean_flow` | `flow_mean` |
| `src/utils/util.py` | parameter | `std_flow` | `flow_std` |
| `src/utils/util.py` | parameter | `seq_x` | `input_length` |
| `src/utils/util.py` | parameter | `horizon` | `forecast_horizon` |
| `src/utils/util.py` | parameter | `slots` | `slot_count` |
| `src/utils/util.py` | parameter | `lag` | `lag_steps` |
| `src/utils/util.py` | local variable | `o` | `origin_steps` |
| `src/utils/util.py` | local variable | `s` | `slots` |
| `src/utils/util.py` | local variable | `kw` | `extra_inputs` |
| `src/utils/util.py` | local variable | `x_week` | `week_earlier_window` |
| `src/utils/util.py` | parameter | `sp` | `splits` |
| `src/utils/util.py` | parameter | `mean_flow` | `flow_mean` |
| `src/utils/util.py` | parameter | `std_flow` | `flow_std` |
| `src/utils/util.py` | parameter | `adj` | `adjacency` |
| `src/utils/util.py` | parameter | `seq_x` | `input_length` |
| `src/utils/util.py` | parameter | `horizon` | `forecast_horizon` |
| `src/utils/util.py` | parameter | `slots` | `slot_count` |
| `src/utils/util.py` | local variable | `steps` | `origin_steps` |
| `src/utils/util.py` | local variable | `s` | `slots` |
| `src/utils/util.py` | local variable | `kw` | `extra_inputs` |
| `src/utils/util.py` | parameter | `pred` | `predictions` |
| `src/utils/util.py` | parameter | `real` | `targets` |
| `src/utils/util.py` | parameter | `floor` | `mape_floor` |
| `src/utils/util.py` | local variable | `mask` | `scored_mask` |
| `src/utils/util.py` | local variable | `term` | `percentage_error` |
| `src/utils/util.py` | parameter | `pred` | `predictions` |
| `src/utils/util.py` | parameter | `real` | `targets` |
| `src/utils/util.py` | parameter | `lag` | `lag_steps` |
| `src/utils/util.py` | local variable | `steps` | `target_steps` |
| `src/utils/util.py` | parameter | `pred` | `predictions` |
| `src/utils/util.py` | parameter | `real` | `targets` |
| `src/utils/util.py` | parameter | `copy` | `copy_mask` |
| `src/utils/util.py` | parameter | `per_horizon` | `keep_per_horizon` |
| `src/utils/util.py` | local variable | `mask` | `scored_mask` |
| `src/utils/util.py` | local variable | `out` | `results` |
| `src/utils/util.py` | function | `mae` | `mean_absolute_error` |
| `src/utils/util.py` | local variable | `p` | `prediction` |
| `src/utils/util.py` | local variable | `m` | `cell_mask` |
| `src/utils/util.py` | local variable | `r` | `reference` |
| `src/utils/util.py` | parameter | `fire` | `gate_fires` |
| `src/utils/util.py` | parameter | `copy` | `copy_mask` |
| `src/utils/util.py` | parameter | `real` | `targets` |
| `src/utils/util.py` | local variable | `mask` | `scored_mask` |
| `src/utils/util.py` | local variable | `tp` | `true_positives` |
| `src/utils/util.py` | local variable | `fp` | `false_positives` |
| `src/utils/util.py` | local variable | `fn` | `false_negatives` |
| `src/utils/util.py` | parameter | `per_day` | `steps_per_day` |
| `src/utils/util.py` | parameter | `err_a` | `error_a` |
| `src/utils/util.py` | parameter | `err_b` | `error_b` |
| `src/utils/util.py` | parameter | `mask` | `cell_mask` |
| `src/utils/util.py` | parameter | `blocks` | `day_block_index` |
| `src/utils/util.py` | parameter | `reps` | `bootstrap_reps` |
| `src/utils/util.py` | local variable | `ud` | `unique_blocks` |
| `src/utils/util.py` | local variable | `idx` | `block_index` |
| `src/utils/util.py` | local variable | `sum_a` | `error_sum_a` |
| `src/utils/util.py` | local variable | `sum_b` | `error_sum_b` |
| `src/utils/util.py` | local variable | `cells` | `cell_counts` |
| `src/utils/util.py` | local variable | `point` | `point_estimate` |
| `src/utils/util.py` | local variable | `rng` | `generator` |
| `src/utils/util.py` | local variable | `pick` | `draws` |
| `src/utils/util.py` | local variable | `num` | `numerator` |
| `src/utils/util.py` | local variable | `den` | `denominator` |
| `src/utils/util.py` | local variable | `bs` | `bootstrap_changes` |
| `src/utils/util.py` | local variable | `lo` | `lower_bound` |
| `src/utils/util.py` | local variable | `hi` | `upper_bound` |
| `src/utils/util.py` | parameter | `x` | `values` |
| `src/utils/util.py` | parameter | `x` | `values` |
| `src/utils/util.py` | local variable | `z` | `split_file` |
| `src/utils/util.py` | local variable | `order` | `visit_order` |
| `src/utils/util.py` | function | `shuffle_` | `reshuffle` |
| `src/utils/util.py` | function | `shuffle_` | `reshuffle` |
| `src/utils/util.py` | local variable | `i` | `start` |
| `src/utils/util.py` | local variable | `idx` | `batch_indices` |
| `src/utils/util.py` | parameter | `dataset_dir` | `data_directory` |
| `src/utils/util.py` | local variable | `loaders` | `splits` |
| `src/utils/util.py` | local variable | `tr` | `training_split` |
| `src/utils/util.py` | parameter | `preds` | `predictions` |
| `src/utils/util.py` | parameter | `labels` | `targets` |
| `src/utils/util.py` | parameter | `null_val` | `null_value` |
| `src/utils/util.py` | local variable | `mask` | `scored_mask` |
| `src/utils/util.py` | parameter | `preds` | `predictions` |
| `src/utils/util.py` | parameter | `labels` | `targets` |
| `src/utils/util.py` | parameter | `null_val` | `null_value` |
| `src/utils/util.py` | local variable | `mask` | `scored_mask` |
| `src/utils/util.py` | local variable | `lag` | `lag_steps` |
| `src/utils/util.py` | local variable | `T` | `input_length` |
| `src/utils/util.py` | local variable | `H` | `forecast_horizon` |
| `src/utils/util.py` | local variable | `t` | `origin_steps` |
| `src/utils/util.py` | local variable | `kw` | `extra_inputs` |
| `src/utils/util.py` | local variable | `idx_x` | `input_indices` |
| `src/utils/util.py` | parameter | `preds` | `predictions` |
| `src/utils/util.py` | parameter | `labels` | `targets` |
| `src/utils/util.py` | parameter | `null_val` | `null_value` |
| `src/utils/util.py` | parameter | `rho` | `huber_delta` |
| `src/utils/util.py` | local variable | `mask` | `scored_mask` |
| `src/utils/util.py` | local variable | `e` | `absolute_error` |
| `src/utils/util.py` | local variable | `sp` | `splits` |
| `src/utils/util.py` | local variable | `seq_x` | `input_length` |
| `src/utils/util.py` | local variable | `horizon` | `forecast_horizon` |
| `src/utils/util.py` | local variable | `val_last_target` | `last_validation_target` |
| `src/utils/util.py` | local variable | `test_first_target` | `first_test_target` |

## The tree moved into `src/`, and what that did to this proof

A later commit moved the code into the layout of the repository this one is organised like: `src/main.py` (the entry
point, formerly `train.py`), `src/module/` (the model, formerly `model/`) and `src/utils/` (the loader, the trainer,
the evaluator, the tools). The paths in the tables above are the paths the files have now, not the paths they had when
they were renamed.

Two things follow for `tests/test_rename_preserves_structure.py`, and both are written in the test rather than hidden
in a regenerated baseline.

**It matches a baseline entry by basename.** The baseline is the pre-rename tree, keyed by path, and those paths no
longer exist. A file's content does not depend on where it sits, so each entry is matched to the file that now carries
its basename; the one file the move also renamed (`train.py` to `src/main.py`) is declared in `RENAMED_BY_THE_MOVE`.
The mapping is only sound while basenames are unique, so the test fails if two files ever share one. That is why
`src/utils/` is a namespace package with no `__init__.py`: a second `__init__.py` would make the mapping ambiguous,
and Python 3 does not need one.

**It takes the move back out before comparing.** A move into packages cannot leave the files byte-identical: an import
of `util` becomes an import of `utils.util`, `from model.X import Y` becomes `from module.X import Y`, and the usage
lines inside docstrings name the file's new path. Those edits are declared in the test as a short list of patterns
(`UNDO_THE_MOVE`) plus, per file, the lines the move added (`ADDED_BY_THE_MOVE`: the two-line path bootstrap the
runnable modules in `src/utils/` carry, and the line that widens the import whitelist by the two packages). The test
applies them backwards and then compares. Anything else the move changed still fails it, and a pattern that matches
nothing fails it too, so the list cannot go stale without the suite saying so.

It prints 23 of 23 identical, as it did before the move.
