# Graph Report - pelmesha  (2026-12-01)

## Corpus Check
- 19 files · ~72,945 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 8 file(s) not represented in the graph (top: .ipynb 4, .lock 2, (none) 1)

## Summary
- 1291 nodes · 2177 edges · 69 communities (19 shown, 50 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 88 edges (avg confidence: 0.91)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `46d7db4c`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- utensils.py
- TestProcessingSteps
- DataSource
- KDE-based m/z Correction
- Aligner
- DataSet
- PreparedDataSource
- MultiProcessorManager
- Indexator
- with
- cookbook.py
- publish-to-pypi
- conftest.py
- test_peakpicking.py
- TestFeatureMatrix
- BaseLoader
- Pipeline
- serving.py
- steps
- MultiProcessorManager
- AdaptiveParameter
- Configs
- loader_cdf
- PipelineConfigurator
- loader_imzml
- loader_imzml_rust
- ._escape_html
- LinkedList
- _make_datasource
- .replace_config
- TestSplitIdxsInputNormalization
- ndarray
- _assert_count
- _callable_fallback
- _inspect_defaults
- _BarPool
- _assert_covers
- TestSplitIdxsBudgetParams
- orhun/git-cliff-action@v4
- _flat_batches
- TestSplitIdxsDiscontinuous
- DataManager
- pelmesha
- JobState
- AbsoluteFormatter

## God Nodes (most connected - your core abstractions)
1. `DataSet` - 60 edges
2. `Configs` - 51 edges
3. `Indexator` - 51 edges
4. `PreparedDataSource` - 48 edges
5. `DataSource` - 43 edges
6. `PipelineConfigurator` - 34 edges
7. `MultiProcessorManager` - 30 edges
8. `_make_datasource()` - 27 edges
9. `KDEConfigs` - 24 edges
10. `Pipeline` - 23 edges

## Surprising Connections (you probably didn't know these)
- `ds_kde()` --calls--> `DataSet`  [INFERRED]
  tests/conftest.py → src/pelmesha/serving.py
- `Configs` --semantically_similar_to--> `Configs`  [INFERRED] [semantically similar]
  README.md → plans/Architecture_diagramm.md
- `DataSet` --semantically_similar_to--> `DataSet`  [INFERRED] [semantically similar]
  README.md → plans/Architecture_diagramm.md
- `Feature Matrix` --semantically_similar_to--> `feature_matrix()`  [INFERRED] [semantically similar]
  README.md → plans/Architecture_diagramm.md
- `Reference Peaks` --semantically_similar_to--> `get_reference_peaks()`  [INFERRED] [semantically similar]
  README.md → plans/Architecture_diagramm.md

## Import Cycles
- 3-file cycle: `src/pelmesha/__init__.py -> src/pelmesha/cookbook.py -> src/pelmesha/kneading.py -> src/pelmesha/__init__.py`
- 3-file cycle: `src/pelmesha/__init__.py -> src/pelmesha/serving.py -> src/pelmesha/kneading.py -> src/pelmesha/__init__.py`
- 4-file cycle: `src/pelmesha/__init__.py -> src/pelmesha/serving.py -> src/pelmesha/cookbook.py -> src/pelmesha/kneading.py -> src/pelmesha/__init__.py`

## Hyperedges (group relationships)
- **KDE-based Feature Matrix Construction Flow** — plans_architecture_diagramm_peakpick, plans_architecture_diagramm_estimate_peak_density_kde, plans_architecture_diagramm_summerize_kde_mz, plans_architecture_diagramm_apply_kde_mzcorrection, plans_architecture_diagramm_feature_matrix, plans_architecture_diagramm_filter_consensus_peaks [EXTRACTED 1.00]
- **MSI Data Loading and Metadata Preparation Flow** — plans_architecture_diagramm_dataloader, plans_architecture_diagramm_loader_imzml, plans_architecture_diagramm_loader_cdf, plans_architecture_diagramm_baseloader, plans_architecture_diagramm_per_roi_metadata, plans_architecture_diagramm_datasource [EXTRACTED 1.00]
- **Tag-Driven Changelog Automation** — _github_workflows_changelog_update_changelog, _github_workflows_changelog_git_cliff_action, _github_workflows_changelog_cliff_toml, _github_workflows_changelog_changelog_md, _github_workflows_changelog_commit_and_push [EXTRACTED 1.00]
- **Continuous Pool Processing Pipeline** — plans_multiprocessing_manager_plan_multiprocessormanager, plans_multiprocessing_manager_plan_free_ids_queue, plans_multiprocessing_manager_plan_batcher_thread, plans_multiprocessing_manager_plan_batches_queue, plans_multiprocessing_manager_plan_batch_generator, plans_multiprocessing_manager_plan_process_pool, plans_multiprocessing_manager_plan_meta_dict, plans_multiprocessing_manager_plan_writer_thread [EXTRACTED 1.00]
- **KDE Streaming Batch Pipeline** — plans_multiprocessing_manager_plan_compute_kde, plans_multiprocessing_manager_plan_sample_extraction_thread, plans_multiprocessing_manager_plan_peaklist, plans_multiprocessing_manager_plan_sigma_gap_split, plans_multiprocessing_manager_plan_process_pool_kde, plans_multiprocessing_manager_plan_kde_plots, plans_multiprocessing_manager_plan_hdf5 [INFERRED 0.85]

## Communities (69 total, 50 thin omitted)

### Community 0 - "utensils.py"
Cohesion: 0.06
Nodes (15): check_xy(), chunking_datasets(), convert_peak_values_to_index(), del_hdf5(), find_nearest_index(), format_time(), generate_function(), _index_to_segment() (+7 more)

### Community 1 - "TestProcessingSteps"
Cohesion: 0.05
Nodes (21): add_zero_points_to_peaks(), _build_headers(), crop_spectrum(), _gaussian_filter(), modify_raw_spectrum(), _movaver(), msalign(), peakpicker() (+13 more)

### Community 3 - "KDE-based m/z Correction"
Cohesion: 0.08
Nodes (44): Apache License 2.0, apply_kde_mzcorrection, Pelmesha Architecture Diagram, BaseLoader (ABC), Configs, Custom User Processing, DataManager.get_loader, DataSet (+36 more)

### Community 8 - "Indexator"
Cohesion: 0.07
Nodes (4): Indexator, SliceIndexator, Drawer, apply_kde_mzcorrection()

### Community 9 - "with"
Cohesion: 0.07
Nodes (29): name, runs-on, steps, name, url, jobs, build, publish-to-testpypi (+21 more)

### Community 10 - "cookbook.py"
Cohesion: 0.10
Nodes (8): _detect_doc_style(), _numpy_array(), _parse_docstring(), _split_google(), _split_numpy(), _split_rst(), preprocess_configuration_base(), resample_mz_scale()

### Community 11 - "publish-to-pypi"
Cohesion: 0.08
Nodes (28): name, runs-on, steps, name, url, jobs, build, publish-to-pypi (+20 more)

### Community 12 - "conftest.py"
Cohesion: 0.11
Nodes (16): apply_test_hooks(), counting_in_out(), wrapper(), date_seed(), wrapper(), ds(), ds_kde(), kde_params() (+8 more)

### Community 13 - "test_peakpicking.py"
Cohesion: 0.09
Nodes (9): draw_fig(), SuspiciousSpectraCountWarning, assert_kde_compute(), test_missing_peaks_density_raises(), TestProcessing_full, test_building_metadata(), test_config_changes_prepared_datasource(), test_displaying_dataset() (+1 more)

### Community 14 - "TestFeatureMatrix"
Cohesion: 0.07
Nodes (6): ds_fm(), ds_peak(), kde_recipe_path(), TestFeatureMatrix, TestKDEEstimate, _total_peaklist_rows()

### Community 16 - "BaseLoader"
Cohesion: 0.08
Nodes (3): BaseLoader, loader_hdf5, loader_mzxml

### Community 18 - "Pipeline"
Cohesion: 0.12
Nodes (4): ProgressConfig, _run_with_file_ids(), _skipped_roi_marker(), Pipeline

### Community 19 - "serving.py"
Cohesion: 0.07
Nodes (11): _compute_KDE(), _compute_KDE_old(), _get_kde_func(), _merge_kde_segments(), _prepare_kde_segments(), segment_probability_distribution(), _consensing_peaks(), _consensus_peaks_summary() (+3 more)

### Community 20 - "steps"
Cohesion: 0.10
Nodes (20): runs-on, steps, GITHUB_REPO, OUTPUT, jobs, changelog, name, on (+12 more)

### Community 21 - "MultiProcessorManager"
Cohesion: 0.14
Nodes (21): Bandwidth Computations, batch_function, Batch Generator from Queue, Batcher Thread (THR_Batcher), batches Queue, _compute_kde, DataSet, estimate_peak_density_kde (+13 more)

### Community 37 - "ndarray"
Cohesion: 0.13
Nodes (13): _align_kde_mz_grids(), _append(), _compute_max(), _compute_max_with_ext_correction(), _fwhm_interp(), _fwhm_interp_old(), mspeaks_KD(), _peakpicker_core() (+5 more)

### Community 42 - "_callable_fallback"
Cohesion: 0.28
Nodes (3): _callable_fallback(), _callable_to_yaml(), _yaml_to_callable()

### Community 45 - "_BarPool"
Cohesion: 0.06
Nodes (5): _BarPool, _in_jupyter(), PartState, _resolve_bar_factory(), _tqdm_is_notebook()

### Community 51 - "orhun/git-cliff-action@v4"
Cohesion: 0.40
Nodes (6): actions/checkout@v4, CHANGELOG.md, cliff.toml Configuration, Commit and Push Step, orhun/git-cliff-action@v4, Update CHANGELOG Workflow

## Knowledge Gaps
- **55 isolated node(s):** `pelmesha`, `name`, `runs-on`, `name`, `url` (+50 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 602 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **50 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Indexator` connect `Indexator` to `TestProcessingSteps`, `DataSource`, `DataSet`, `PreparedDataSource`, `cookbook.py`, `conftest.py`, `test_peakpicking.py`, `BaseLoader`, `Pipeline`, `serving.py`, `loader_cdf`, `loader_imzml`, `loader_imzml_rust`, `.get_mz_discretion_coeffs`, `_make_datasource`, `TestSplitIdxsInputNormalization`, `kneading.py`, `_assert_count`, `_BarPool`, `TestSplitIdxsBudgetParams`, `.get_metadata`?**
  _High betweenness centrality (0.150) - this node is a cross-community bridge._
- **Why does `DataSet` connect `DataSet` to `TestProcessingSteps`, `DataSource`, `._add_single_source`, `PreparedDataSource`, `Indexator`, `conftest.py`, `test_peakpicking.py`, `TestFeatureMatrix`, `.reference_config`, `serving.py`, `._resolve_sample_rois_map`, `Pipeline`, `Configs`, `PipelineConfigurator`?**
  _High betweenness centrality (0.123) - this node is a cross-community bridge._
- **Why does `DataSource` connect `DataSource` to `kneading.py`, `._default_save_path`, `._add_single_source`, `DataSet`, `PreparedDataSource`, `Indexator`, `cookbook.py`, `conftest.py`, `test_peakpicking.py`, `Pipeline`, `serving.py`, `DataManager`, `_make_datasource`?**
  _High betweenness centrality (0.115) - this node is a cross-community bridge._
- **Are the 8 inferred relationships involving `DataSet` (e.g. with `Configs` and `KDEConfigs`) actually correct?**
  _`DataSet` has 8 INFERRED edges - model-reasoned connections that need verification._
- **Are the 2 inferred relationships involving `Configs` (e.g. with `DataSet` and `test_method_swap_and_disable_class()`) actually correct?**
  _`Configs` has 2 INFERRED edges - model-reasoned connections that need verification._
- **Are the 17 inferred relationships involving `Indexator` (e.g. with `PreparedDataSource` and `BaseLoader`) actually correct?**
  _`Indexator` has 17 INFERRED edges - model-reasoned connections that need verification._
- **Are the 7 inferred relationships involving `PreparedDataSource` (e.g. with `Indexator` and `SliceIndexator`) actually correct?**
  _`PreparedDataSource` has 7 INFERRED edges - model-reasoned connections that need verification._