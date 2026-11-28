# Graph Report - pelmesha  (2026-11-27)

## Corpus Check
- 23 files · ~66,739 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 1135 nodes · 2022 edges · 64 communities (19 shown, 45 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 87 edges (avg confidence: 0.91)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Spectrum Preprocessing & Peak Picking
- KDE Integration Tests
- BaseLoader Spectrum Interface
- Drawing & Mass-Difference Plots
- KDE Config Models
- DataSource API & Config Paths
- AdaptiveParameter Arithmetic
- Config Display & Docs Links
- CDF Loader
- Pipeline Function Config Builder
- imzML Loader
- Rust imzML Loader
- LinkedArray Sync
- Split-Index Continuous Tests
- Split-Index Input Normalization
- Indexator Classes
- Split-Index Rebalancing Tests
- Retention-Time Aligner
- Processing Tests & Warnings
- Split-Index Budget Params Tests
- DataSet Container API
- Split-Index Discontinuous Tests
- PreparedDataSource Access
- Multiprocessing Manager
- Pipeline Processing Steps
- KDE Alignment & Utilities
- Test Suite & Cookbook Helpers
- Test Fixtures & Helpers
- Legacy KDE Algorithms
- Batch Runner & KDE Helpers
- Config HTML Rendering
- Config Load & Replace
- Package Init & Filling Internals
- Feature Matrix & Mass Diff
- Docstring Parsing
- YAML Object Serialization
- Parameter Inspection & Setting
- HDF5 Metafile & Loaders
- Split-Index Test Helpers
- Batch Flattening Tests
- PyPI Publish Workflow
- Changelog Workflow
- Package Root
- TestPyPI Publish Workflow
- Architecture Docs & Core Concepts
- Multiprocessing Architecture Plan
- CHANGELOG Automation

## God Nodes (most connected - your core abstractions)
1. `DataSet` - 60 edges
2. `Configs` - 51 edges
3. `Indexator` - 51 edges
4. `PreparedDataSource` - 48 edges
5. `DataSource` - 42 edges
6. `PipelineConfigurator` - 33 edges
7. `MultiProcessorManager` - 29 edges
8. `_make_datasource()` - 27 edges
9. `KDEConfigs` - 24 edges
10. `BaseLoader` - 22 edges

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
- 3-file cycle: `src/pelmesha/__init__.py -> src/pelmesha/serving.py -> src/pelmesha/kneading.py -> src/pelmesha/__init__.py`
- 3-file cycle: `src/pelmesha/__init__.py -> src/pelmesha/cookbook.py -> src/pelmesha/kneading.py -> src/pelmesha/__init__.py`
- 4-file cycle: `src/pelmesha/__init__.py -> src/pelmesha/serving.py -> src/pelmesha/cookbook.py -> src/pelmesha/kneading.py -> src/pelmesha/__init__.py`

## Hyperedges (group relationships)
- **KDE-based Feature Matrix Construction Flow** — plans_architecture_diagramm_peakpick, plans_architecture_diagramm_estimate_peak_density_kde, plans_architecture_diagramm_summerize_kde_mz, plans_architecture_diagramm_apply_kde_mzcorrection, plans_architecture_diagramm_feature_matrix, plans_architecture_diagramm_filter_consensus_peaks [EXTRACTED 1.00]
- **MSI Data Loading and Metadata Preparation Flow** — plans_architecture_diagramm_dataloader, plans_architecture_diagramm_loader_imzml, plans_architecture_diagramm_loader_cdf, plans_architecture_diagramm_baseloader, plans_architecture_diagramm_per_roi_metadata, plans_architecture_diagramm_datasource [EXTRACTED 1.00]
- **Tag-Driven Changelog Automation** — _github_workflows_changelog_update_changelog, _github_workflows_changelog_git_cliff_action, _github_workflows_changelog_cliff_toml, _github_workflows_changelog_changelog_md, _github_workflows_changelog_commit_and_push [EXTRACTED 1.00]
- **Continuous Pool Processing Pipeline** — plans_multiprocessing_manager_plan_multiprocessormanager, plans_multiprocessing_manager_plan_free_ids_queue, plans_multiprocessing_manager_plan_batcher_thread, plans_multiprocessing_manager_plan_batches_queue, plans_multiprocessing_manager_plan_batch_generator, plans_multiprocessing_manager_plan_process_pool, plans_multiprocessing_manager_plan_meta_dict, plans_multiprocessing_manager_plan_writer_thread [EXTRACTED 1.00]
- **KDE Streaming Batch Pipeline** — plans_multiprocessing_manager_plan_compute_kde, plans_multiprocessing_manager_plan_sample_extraction_thread, plans_multiprocessing_manager_plan_peaklist, plans_multiprocessing_manager_plan_sigma_gap_split, plans_multiprocessing_manager_plan_process_pool_kde, plans_multiprocessing_manager_plan_kde_plots, plans_multiprocessing_manager_plan_hdf5 [INFERRED 0.85]

## Communities (64 total, 45 thin omitted)

### Community 1 - "Spectrum Preprocessing & Peak Picking"
Cohesion: 0.07
Nodes (15): TestPeakpicker, TestProcessingSteps, add_zero_points_to_peaks(), _build_headers(), crop_spectrum(), modify_raw_spectrum(), peakpicker(), preprocess_configuration_base() (+7 more)

### Community 14 - "KDE Integration Tests"
Cohesion: 0.07
Nodes (6): TestFeatureMatrix, TestKDEEstimate, ds_fm(), ds_peak(), kde_recipe_path(), _total_peaklist_rows()

### Community 16 - "BaseLoader Spectrum Interface"
Cohesion: 0.08
Nodes (3): BaseLoader, loader_hdf5, loader_mzxml

### Community 4 - "Retention-Time Aligner"
Cohesion: 0.07
Nodes (5): Aligner, msalign(), format_time(), generate_function(), time_loop()

### Community 45 - "Processing Tests & Warnings"
Cohesion: 0.22
Nodes (4): SuspiciousSpectraCountWarning, TestProcessing_full, TestAudit_Processing, draw_fig()

### Community 7 - "Multiprocessing Manager"
Cohesion: 0.07
Nodes (3): JobState, MultiProcessorManager, PartState

### Community 0 - "KDE Alignment & Utilities"
Cohesion: 0.06
Nodes (26): _align_kde_mz_grids(), _append(), apply_kde_mzcorrection(), check_xy(), chunking_datasets(), _compute_max(), _compute_max_with_ext_correction(), _consensing_peaks() (+18 more)

### Community 10 - "Test Suite & Cookbook Helpers"
Cohesion: 0.10
Nodes (5): assert_kde_compute(), _in_segments_mask(), test_building_metadata(), test_config_changes_prepared_datasource(), test_displaying_dataset()

### Community 12 - "Test Fixtures & Helpers"
Cohesion: 0.11
Nodes (16): apply_test_hooks(), counting_in_out(), wrapper(), date_seed(), wrapper(), ds(), ds_kde(), kde_params() (+8 more)

### Community 13 - "Legacy KDE Algorithms"
Cohesion: 0.11
Nodes (13): _compute_KDE(), _compute_KDE_old(), _gaussian_filter(), _merge_kde_segments(), _movaver(), peakpicker_legacy(), peakpicking_base(), _prepare_kde_segments() (+5 more)

### Community 19 - "Batch Runner & KDE Helpers"
Cohesion: 0.13
Nodes (3): _run_with_file_ids(), _skipped_roi_marker(), _get_kde_func()

### Community 40 - "Docstring Parsing"
Cohesion: 0.20
Nodes (5): _detect_doc_style(), _parse_docstring(), _split_google(), _split_numpy(), _split_rst()

### Community 42 - "YAML Object Serialization"
Cohesion: 0.28
Nodes (3): _callable_fallback(), _callable_to_yaml(), _yaml_to_callable()

### Community 11 - "PyPI Publish Workflow"
Cohesion: 0.08
Nodes (28): name, runs-on, steps, name, url, jobs, build, publish-to-pypi (+20 more)

### Community 20 - "Changelog Workflow"
Cohesion: 0.10
Nodes (20): runs-on, steps, GITHUB_REPO, OUTPUT, jobs, changelog, name, on (+12 more)

### Community 9 - "TestPyPI Publish Workflow"
Cohesion: 0.07
Nodes (29): name, runs-on, steps, name, url, jobs, build, publish-to-testpypi (+21 more)

### Community 3 - "Architecture Docs & Core Concepts"
Cohesion: 0.08
Nodes (44): apply_kde_mzcorrection, BaseLoader (ABC), Configs, DataManager.get_loader, DataSet, DataSource, estimate_peak_density_kde(), feature_matrix() (+36 more)

### Community 21 - "Multiprocessing Architecture Plan"
Cohesion: 0.14
Nodes (21): Bandwidth Computations, batch_function, Batch Generator from Queue, Batcher Thread (THR_Batcher), batches Queue, _compute_kde, DataSet, estimate_peak_density_kde (+13 more)

### Community 51 - "CHANGELOG Automation"
Cohesion: 0.40
Nodes (6): actions/checkout@v4, cliff.toml Configuration, Commit and Push Step, orhun/git-cliff-action@v4, CHANGELOG.md, Update CHANGELOG Workflow

## Knowledge Gaps
- **55 isolated node(s):** `name`, `runs-on`, `name`, `url`, `name` (+50 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 501 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **45 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Indexator` connect `Indexator Classes` to `Spectrum Preprocessing & Peak Picking`, `DataSource API & Config Paths`, `DataSet Container API`, `PreparedDataSource Access`, `Multiprocessing Manager`, `Pipeline Processing Steps`, `Test Suite & Cookbook Helpers`, `Test Fixtures & Helpers`, `BaseLoader Spectrum Interface`, `Drawing & Mass-Difference Plots`, `Batch Runner & KDE Helpers`, `CDF Loader`, `imzML Loader`, `Rust imzML Loader`, `Loader Metadata Queries`, `Split-Index Continuous Tests`, `Split-Index Input Normalization`, `Package Init & Filling Internals`, `DataSet HTML Repr`, `Feature Matrix & Mass Diff`, `Split-Index Rebalancing Tests`, `Processing Tests & Warnings`, `Split-Index Budget Params Tests`?**
  _High betweenness centrality (0.161) - this node is a cross-community bridge._
- **Why does `DataSet` connect `DataSet Container API` to `Spectrum Preprocessing & Peak Picking`, `Package Init & Filling Internals`, `Indexator Classes`, `DataSource API & Config Paths`, `DataSet Source Adding`, `PreparedDataSource Access`, `DataSet HTML Repr`, `Pipeline Processing Steps`, `Feature Matrix & Mass Diff`, `Test Suite & Cookbook Helpers`, `Test Fixtures & Helpers`, `KDE Integration Tests`, `Drawing & Mass-Difference Plots`, `KDE Config Models`, `Batch Runner & KDE Helpers`, `Reference Peaks Config`, `Config Display & Docs Links`, `Pipeline Function Config Builder`?**
  _High betweenness centrality (0.138) - this node is a cross-community bridge._
- **Why does `Configs` connect `Config Display & Docs Links` to `Config Load & Replace`, `DataSet Container API`, `Test Suite & Cookbook Helpers`, `Parameter Inspection & Setting`, `Legacy KDE Algorithms`, `Docstring Style Setting`, `PipelineConfigurator Updates`, `Batch Runner & KDE Helpers`, `Config Parameter Lookup`, `Method Swap & Class Disable`, `Flat Config Deletion`, `Config HTML Rendering`, `Pipeline Function Config Builder`?**
  _High betweenness centrality (0.120) - this node is a cross-community bridge._
- **Are the 8 inferred relationships involving `DataSet` (e.g. with `Configs` and `KDEConfigs`) actually correct?**
  _`DataSet` has 8 INFERRED edges - model-reasoned connections that need verification._
- **Are the 2 inferred relationships involving `Configs` (e.g. with `DataSet` and `test_method_swap_and_disable_class()`) actually correct?**
  _`Configs` has 2 INFERRED edges - model-reasoned connections that need verification._
- **Are the 17 inferred relationships involving `Indexator` (e.g. with `PreparedDataSource` and `BaseLoader`) actually correct?**
  _`Indexator` has 17 INFERRED edges - model-reasoned connections that need verification._
- **Are the 7 inferred relationships involving `PreparedDataSource` (e.g. with `Indexator` and `SliceIndexator`) actually correct?**
  _`PreparedDataSource` has 7 INFERRED edges - model-reasoned connections that need verification._