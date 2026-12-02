from pelmesha.cookbook import Configs, PreparedDataSource, PipelineConfigurator, KDEConfigs
from pelmesha.filling import DataSource
from pelmesha.dough import Indexator, SliceIndexator, _run_with_file_ids, _skipped_roi_marker, MultiProcessorManager, ProgressConfig
from pelmesha.kneading import _compute_KDE, FWHM_TO_SIGMA_FACTOR, _get_kde_func, _prepare_kde_segments, _merge_kde_segments, segment_probability_distribution
from pelmesha.utensils import _summerize_kde_mz, _consensing_peaks, apply_kde_mzcorrection, _frequency_filtration, _consensus_peaks_summary, show_df, _nunique_summary, _index_to_segment, mspeaks_KD
from sklearn.preprocessing import normalize
from itertools import pairwise
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import Normalize, to_rgb, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
import numbers
import os
import yaml
import warnings
from functools import partial
from typing import Callable
from multiprocessing import cpu_count
from tqdm.auto import tqdm
from h5py import File
from urllib.parse import quote
from typing import Literal, Callable


ProcessType = Literal["process", "peakpick", "alldata"]


class DataSet:
    # TODO:
    # 1. Add a way to delete all already-processed data of the datasets added
    #    to a DataSet instance at once, with a yes/no confirmation prompt
    #    (ideally without requiring new dependencies).
    # 2. Consider showing, for an m/z-correction result, which datasets were
    #    used to build it, likely by loading the native Parquet data so the
    #    processing that happened can be fully reconstructed.
 
    """
    Central class for managing multiple mass spectrometry data sources.

    Each registered source is wrapped in a :class:`PreparedDataSource` and
    stored in ``self.sources`` keyed by its sample name. The class provides
    source discovery and addition, per-source processing and peak picking,
    KDE-based peak-density estimation, aggregation of several sources into a
    unified feature matrix, reference-peak handling, and coordinate
    collection.

    Key capabilities:
    1. Discovers and registers data sources from a list of paths or
       directories.
    2. Prevents sample-name conflicts and duplicate file additions.
    3. Manages processing and KDE configurations for every source, saving
       them next to each source file.
    4. Runs the processing/peak-picking pipeline for selected samples and
       ROIs.
    5. Aggregates the peak lists of all requested samples/ROIs into a single
       feature matrix, with optional m/z correction, filtering, pivoting,
       and coordinate merging.
    6. Supports generating a reference peak list from a reference source and
       using it to align the remaining samples.

    Parameters
    ----------
    sources : list, dict, or None, optional
        Optional initial sources. Can be:
        - A list of file paths (configs are loaded from disk if available).
        - A dict ``{path: config_or_None}`` where ``config`` is a config or
          a path to a YAML file.
        - ``None`` (empty DataSet; add sources later).
    RamGb_limit_usage : int or float, optional
        RAM limit in GB used for batch processing. Default ``2``.
    """
    _EXCLUDED_EXTENSIONS = {'ingredients.hdf5', 'specdata.hdf5', 'peaklists.hdf5',"peaks_density.hdf5"}

    def __init__(self,
                 sources = None,
                 configs = None,
                 kde_configs: dict[str,KDEConfigs] | KDEConfigs | str = None,
                 RamGb_limit_usage: float = 2,
                 rebuild_metadata: bool = False,
                 draw_mz_discretization: bool = False,
                 **kwargs):
        """
        Initialize a DataSet instance.

        Creates an empty ``sources`` dictionary, stores the RAM usage limit,
        and (optionally) adds the provided initial sources. If ``sources`` is
        not ``None``, they are passed to :meth:`add_sources`.

        Parameters
        ----------
        sources : list | dict | None, optional
            Initial sources to add. See :meth:`add_sources` for accepted formats.
            Default ``None``.
        configs : dict | str | PipelineConfigurator | None, optional
            Processing config to apply to the added sources. Default ``None``.
        kde_configs : KDEConfigs | dict | None, optional
            KDE configs to apply to the added sources. Default ``None``.
        RamGb_limit_usage : int | float, optional
            RAM limit in GB used for batch processing. Default ``2``.
        rebuild_metadata : bool, optional
            Force re-creation of the metadata files even if they already exist. Default ``False``.
        draw_mz_discretization : bool, optional
            Whether to draw the interpolation result of the m/z scale
            discretization while (re)building metadata. Default ``False``.
        """
        self.sources = {}
        self.RamGb_limit_usage = RamGb_limit_usage
        self.draw_mz_discretization = draw_mz_discretization
        self._reference_file_path = None
        self.reference_source: PreparedDataSource = None
        self._reference_peaks = None
        self._reference_peaks_weights = None

        if sources is not None:
            self.add_sources(sources, configs, kde_configs, rebuild_metadata=rebuild_metadata,
                             draw_mz_discretization=draw_mz_discretization, **kwargs)

        elif sources is None and (configs is not None or kde_configs is not None or kwargs):
            warnings.warn("No sources provided. Configs or KDE configs are skipped. Use add_sources to add sources with configs.")

        print(f"DataSet is initialized. Current data samples:")
        print(self)
    
    #################################################################
    # Reference file methods                                        #
    #################################################################
    def set_reference_source(self,
                             source: DataSource | PreparedDataSource | str,
                             configs: PipelineConfigurator | dict[str, PipelineConfigurator] | None = None,
                             kde_configs: KDEConfigs | dict[str, KDEConfigs] | None = None,
                             rebuild_metadata: bool = False,
                             draw_mz_discretization: bool = False,
                             **kwargs):
        """
        Set the reference source used to generate the reference peak list.

        If *source* is a raw :class:`DataSource`, it is wrapped into a
        :class:`PreparedDataSource`. If it is already prepared, its configs
        and KDE configs are (re)loaded or updated from the provided values.

        Parameters
        ----------
        source : DataSource | PreparedDataSource
            The data source to use as a reference.
        configs : PipelineConfigurator | dict[str, PipelineConfigurator] | None, optional
            Processing configs to apply. Default ``None``.
        kde_configs : KDEConfigs | dict[str, KDEConfigs] | None, optional
            KDE configs to apply. Default ``None``.
        rebuild_metadata : bool, optional
            Force re-creation of the reference metadata even if it already
            exists. Default ``False``.
        draw_mz_discretization : bool, optional
            Whether to draw the interpolation result of the m/z scale
            discretization while (re)building metadata. Default ``False``.
        **kwargs
            Additional keyword arguments forwarded to config resolution.
        """
        if isinstance(source, PreparedDataSource):
            KDEkwargs, Configkwargs = source._resolve_kwargs(kwargs)
            if configs is not None:
                source._load(configs, **Configkwargs)
            else:
                source.update(**Configkwargs)
            if kde_configs is not None:
                source._load_kde_configs(kde_configs, **KDEkwargs)
            else:
                source.update_kde(**KDEkwargs)
            if rebuild_metadata:
                source._datasource.create_metafile(rebuild_metadata=True, draw=draw_mz_discretization)
                source._datasource.reload_metadata()
        else:
            if isinstance(source, (DataSource, str)):
                source = PreparedDataSource(source, configs, kde_configs, rebuild_metadata = rebuild_metadata,
                                            draw_mz_discretization=draw_mz_discretization, **kwargs)

        self.reference_source = source

    def save_all_reference_configs(self):
        """
        Save the current configs for source to its ``processed_pelmesha/REFERENCE_<sample_name>_processing_recipe.yaml`` and ``processed_pelmesha/REFERENCE_<sample_name>_kde_recipe.yaml`` file.
        """
        pathsave_base = self.reference_source._default_save_path(prefix="REFERENCE")
        self.reference_source.dump(pathsave_base+"_processing_recipe.yaml")
        self.reference_source.dump_kde_configs(pathsave_base+"_kde_recipe.yaml")

    def get_reference_peaks(self,
                            roi: str | list[str] | None = None,
                            step: int = 500,
                            num_peaks_per_step: int = 5,
                            min_occurence: float = 0.1,
                            return_weight: bool = True,
                            return_width: bool = True,
                            pdf_fwhm_merge_factor: float = 0.85,
                            allowed_indices: np.ndarray | None = None,
                            allowed_coords: list[dict]| dict | None = None,
                            free_cpus: int = 1,
                            Ram_GB_limit: float = 2,
                            dtypeconv: np.dtype | str | None = None):
        """
        Get reference peaks for a given ROI.

        Runs peak picking and KDE density estimation for the reference
        source, corrects m/z values, and selects the most common peaks
        within each m/z step. Optionally stores their occurrence weights.

        Parameters
        ----------
        roi : str | list[str] | None, optional
            ROI name or list of ROI names (default ``None`` - all ROIs).
        step : int, optional
            Width of the m/z window used to collect candidate peaks (default ``500``).
        num_peaks_per_step : int, optional
            Number of most common peaks kept per m/z step (default ``5``).
        min_occurence : float, optional
            Minimum normalized occurrence weight a peak must have to be kept
            (default ``0.1``).
        return_weight : bool, optional
            Whether to store the occurrence weights of selected peaks
            (default ``True``).
        return_width : bool, optional
            Whether to store the width (FWHM) of the selected peaks
            (default ``True``).
        pdf_fwhm_merge_factor : float, optional
            Merge factor applied to the FWHM when building the peak density
            and selecting reference peaks (default ``0.85``).
        allowed_indices : np.ndarray | None, optional
            Restrict peak picking to these ROI index segments (default ``None``).
        allowed_coords : list[dict] | dict | None, optional
            Restrict peak picking to these coordinates (default ``None``).
        free_cpus : int, optional
            Number of CPUs to reserve for other tasks (default ``1``).
        Ram_GB_limit : float, optional
            RAM limit in GB for batch processing (default ``2``).
        dtypeconv : np.dtype | str | None, optional
            Data type conversion for processing (default ``None``).

        Returns
        -------
        None
            Populates ``_reference_peaks`` (the selected m/z list) and, if
            ``return_weight``, ``_reference_peaks_weights`` (their occurrence
            weights) attributes in place.
        """
        ref_source = self.reference_source
        if ref_source is None:
            raise ValueError(
                "Reference source is not set. Call `set_reference_source` "
                "before requesting reference peaks."
            )

        if step <= 0:
            raise ValueError(f"`step` must be positive, got {step}.")
        if num_peaks_per_step <= 0:
            raise ValueError(
                f"`num_peaks_per_step` must be positive, got {num_peaks_per_step}."
            )
        if not 0 < min_occurence <= 1:
            raise ValueError(
                f"`min_occurence` must be in the (0, 1] range, got {min_occurence}."
            )
        if free_cpus < 0:
            raise ValueError(f"`free_cpus` cannot be negative, got {free_cpus}.")

        sample = ref_source.sample_name
        cpu_num = max(1, cpu_count() - free_cpus)
        roi_metadata = ref_source.roi_metadata
        dtypeconv = np.dtype(
            dtypeconv
            if dtypeconv is not None
            else ref_source._datasource.metadata.iloc[0]["dtype_raw"]
        )

        # Normalize the ROI selection to a list of ROI names.
        if roi is None:
            roi = list(roi_metadata.index)
        elif isinstance(roi, str):
            roi = [roi]
        missing = [r for r in roi if r not in roi_metadata.index]
        if missing:
            raise ValueError(
                f"Unknown ROI(s) for the reference source: {missing}. "
                f"Available ROIs: {list(roi_metadata.index)}."
            )

        print(f"Processing REFERENCE SAMPLE {sample}...")

        sample_peaks: dict[str, pd.DataFrame] = {}
        kde_mz_list: list[np.ndarray] = []
        kde_density_list: list[np.ndarray] = []
        multiindex_keys: list[tuple[str, str]] = []

        for r in roi:
            idxs = pipeline._filter_roi_segments(r,
                                    allowed_indices = allowed_indices,
                                    allowed_coords = allowed_coords)
            _, headers_list, partial_pickpeaker = Pipeline._prepare_roi_worker(prepdata= ref_source,
                                                                               roi= r,
                                                                               process_wrapper= Pipeline._peakpick_wrapper,
                                                                               process_wrapperType= 'peakpick',
                                                                               dtypeconv= dtypeconv)
            dict_peak = {}
            with Pool(cpu_num) as p:
                for n, peaklists in enumerate(p.imap_unordered(partial_pickpeaker, idxs)):
                    dict_peak[n] = peaklists
            if not dict_peak:
                raise RuntimeError(
                    f"Peak picking produced no data for ROI '{r}' of sample "
                    f"'{sample}'."
                )

            roi_peaklists = pd.DataFrame(np.vstack(tuple(dict_peak.values())), columns = headers_list).loc[:,['spectra_ind','mz','FWHM']].astype({"spectra_ind": int})
            sample_peaks[r] = roi_peaklists

            discret_coeffs = roi_metadata.loc[r, "discret_coeffs"]
            X_plot, Y_plot = _compute_KDE(
                roi_peaklists,
                discret_coeffs,
                cpu_num,
                **ref_source.roi_kde_configs[r].to_dict,
            )
            if X_plot.size == 0:
                continue
            # Normalize the probability distribution.
            Y_plot = normalize(Y_plot.reshape(1, -1), norm="l1").squeeze()
            kde_mz_list.append(X_plot)
            kde_density_list.append(Y_plot)
        if len(kde_mz_list) == 0:
            warnings.warn(
                f"No peaks PDF produced for sample '{sample}'."
                f"Reference peaklist are not generated"
            )
            return
        kde_mz, kde_density = _summerize_kde_mz(kde_mz_list, kde_density_list)

        if len(sample_peaks) > 1:
            feature_matrix = pd.concat(
                sample_peaks.values(),
                keys=multiindex_keys,
                names=["sample", "roi"],
            )
        else:
            feature_matrix = sample_peaks[r]

        feature_matrix = apply_kde_mzcorrection(
            feature_matrix, kde_mz, kde_density, pdf_fwhm_merge_factor, cpu_num
        )

        # Occurrence weights per corrected m/z across all spectra.
        weights = (
            feature_matrix["spectra_ind"]
            .groupby(feature_matrix["mz"], observed=True)
            .size()
            .astype(float)
        )

        widths = (
            feature_matrix['FWHM'].
            groupby(feature_matrix["mz"], observed=True)
            .median()
            .astype(float)
        )
        if weights.empty:
            raise RuntimeError(
                "No peaks remained after m/z correction for the reference "
                f"sample '{sample}'."
            )
        weights = weights / weights.max()

        selected_mz = list(weights[weights > min_occurence].index)
        if not selected_mz:
            raise RuntimeError(
                "No reference peaks passed the `min_occurence` threshold "
                f"({min_occurence}) for sample '{sample}'."
            )

        # Collect the most common peaks within each m/z window.
        align_list: list[float] = []
        window_edges = list(
            pairwise(
                np.arange(min(selected_mz), max(selected_mz) + step + 1, step)
            )
        )
        for low, high in window_edges:
            in_window = weights[(weights.index >= low) & (weights.index < high)]
            align_list.extend(
                list(
                    in_window.sort_values(ascending=False)
                    .head(num_peaks_per_step)
                    .index
                )
            )

        if not align_list:
            raise RuntimeError(
                f"No peaks selected for any m/z window for sample '{sample}'."
            )
        print(f'Resulted number of reference peaks: {len(align_list)}')
        if return_weight:
            self._reference_peaks_weights = weights.loc[align_list].to_list()
        if return_width:
            self._reference_peaks_width = (widths.loc[align_list].median()/FWHM_TO_SIGMA_FACTOR).item()
            print(f'Resulted reference peaks width: {self._reference_peaks_width:.3g}')
        self._reference_peaks = align_list


    def set_align_peaks_from_ref(self,
                                samples: list[str] | None = None,
                                rois: str | list[str] = None,
                                sample_rois_map: dict[str, list[str]] | None = None,
                                set_weights: bool = True,
                                set_width: bool = True):
        """
        Assign the stored reference peaks (and optionally their weights) to
        the selected samples/ROIs as alignment targets.

        Builds the ``{sample: [roi, ...]}`` selection via
        :func:`pelmesha.utensils._resolve_sample_rois_map`, then updates each
        matching data source so its ROIs align against ``self._reference_peaks``.
        Finally, saves the updated reference configs to disk.

        Parameters
        ----------
        samples : list[str] | None, optional
            Sample names to align. Default ``None`` (all samples).
        rois : str | list[str] | None, optional
            ROI name(s) to align for the selected samples. Default ``None``
            (all ROIs of each sample).
        sample_rois_map : dict[str, list[str]], optional
            Explicit ``{sample_name: [roi_name, ...]}`` selection. Takes
            precedence over *samples*/*rois* when provided. Default ``{}``.
        set_weights : bool, optional
            Whether to also assign the reference peak weights. Default
            ``True``.

        Notes
        -----
        If no reference peaks have been computed yet
        (``self._reference_peaks is None``), a warning is emitted and the
        method returns without doing anything.
        """
        
        if self._reference_peaks is None:
            warnings.warn(f"No reference peaks are set. Please get reference peaks first by calling `get_reference_peaks`.")
            return
        sample_rois_map = self._resolve_sample_rois_map(samples, rois, sample_rois_map)
        if not sample_rois_map:
            warnings.warn(f"No samples selected. Skipping.")
            return
            
        for sample, rois in sample_rois_map.items():
            datasource = self.sources[sample]
            datasource.update(rois = rois, align_peaks = self._reference_peaks)
            if set_weights and self._reference_peaks_weights is not None:
                datasource.update(rois = rois, align_pweights = self._reference_peaks_weights)
            if set_width and self._reference_peaks_width is not None:
                datasource.update(rois = rois, align_width = self._reference_peaks_width)
        self.save_all_reference_configs()

    @property
    def reference_file_path(self): 
        """Path to the reference data file used for reference peak list generation."""
        return self._reference_file_path

    @reference_file_path.setter
    def reference_file_path(self, path): 
        """Set reference file path. Resets reference peaks if config changes."""
        if path != self._reference_file_path:
            self._reference_file_path = path
            self._reference_peaks = None
            self._reference_peaks_weights = None

    @property
    def reference_config(self):
        """Config dict for reference file processing (may differ from analysis config)."""
        return self._reference_config

    @reference_config.setter
    def reference_config(self, config):
        """Set reference config. Resets cached reference peaks."""
        self._reference_config = config
        self._reference_peaks = None
        self._reference_peaks_weights = None

    #################################################
    # Sources methods                               #
    #################################################
    def add_sources(self, source, config = None, kde_configs = None, extensions = None, rebuild_metadata = False,
                    draw_mz_discretization: bool = False, **kwargs):
        """
        Add one or more data sources to the DataSet.

        Accepts a single file path, a list of paths, a directory, or a dict
        mapping paths to per-source configs. Directories are searched for
        supported data files using :meth:`add_sources_from_paths`.

        Parameters
        ----------
        source : str | list | tuple | dict
            A single file path, a list/tuple of paths, or a dict
            ``{path: config_or_None}``. Dict entries may also be directories.
        config : dict | str | None, optional
            Config dict or path to a YAML file. Ignored for dict ``source``.
            If ``None``, attempts to load a saved config from the source directory.
        kde_configs : KDEConfigs | dict | None, optional
            KDE configs to apply to the added sources. Default ``None``.
        extensions : list[str] | None, optional
            File extensions to search for when *source* is a directory.
            If ``None``, uses the module default supported extensions.
        rebuild_metadata : bool, optional
            Force re-creation of the metadata files even if they already exist. Default ``False``.
        draw_mz_discretization : bool, optional
            Whether to draw the interpolation result of the m/z scale
            discretization while (re)building metadata. Default ``False``.

        Raises
        ------
        FileNotFoundError
            If a source path does not exist.
        ValueError
            If a source path has already been added.
        TypeError
            If ``source`` is not of a supported type.
        """
        if isinstance(source, dict):
            for path, cfg in source.items():
                if os.path.isdir(path):
                    self.add_sources_from_paths([path], extensions, cfg, rebuild_metadata=rebuild_metadata,
                                                draw_mz_discretization=draw_mz_discretization)
                else:
                    self._add_single_source(path, cfg, rebuild_metadata=rebuild_metadata,
                                            draw_mz_discretization=draw_mz_discretization)
        elif isinstance(source, (list, tuple)):
            self.add_sources_from_paths(source,extensions,config, kde_configs, rebuild_metadata,
                                        draw_mz_discretization=draw_mz_discretization, **kwargs)
        elif isinstance(source, str):
            if os.path.isdir(source):
                self.add_sources_from_paths([source],extensions,config, kde_configs, rebuild_metadata,
                                            draw_mz_discretization=draw_mz_discretization, **kwargs)
            else:
                self._add_single_source(source, config, kde_configs, rebuild_metadata,
                                        draw_mz_discretization=draw_mz_discretization, **kwargs)
        else:
            raise TypeError(f"Unsupported source type: {type(source)}")

    def __call__(self, source, config = None, kde_configs = None, extensions = None):
        """
        Callable interface — same as :meth:`add_source`.

        Usage: ``dataset(path, config)`` or ``dataset({path: config})``.
        """
        self.add_sources(source, config, kde_configs, extensions)
        return self

    def _add_single_source(self, path, config = None, kde_configs = None, rebuild_metadata = False,
                           draw_mz_discretization: bool = False, **kwargs):
        """Internal: add a single source with duplicate protection.

        Parameters
        ----------
        path : str
            Path to the data file to add.
        config : dict | str | PipelineConfigurator | None, optional
            Processing config for the new source. Default ``None``.
        kde_configs : KDEConfigs | dict | None, optional
            KDE configs for the new source. Default ``None``.
        rebuild_metadata : bool, optional
            Force re-creation of the metadata file. Default ``False``.
        draw_mz_discretization : bool, optional
            Whether to draw the m/z discretization diagnostic plots while
            (re)building metadata. Default ``False``.
        **kwargs
            Additional overrides forwarded to the ``PreparedDataSource``.

        Raises
        ------
        FileNotFoundError
            If *path* does not exist.
        ValueError
            If a sample with the same derived name already exists.
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Source path does not exist: {path}")
        sample_name = os.path.splitext(os.path.basename(path))[0]
        folder_name = os.path.basename(os.path.dirname(os.path.abspath(path)))
        if folder_name != sample_name:
            sample_name = folder_name + "_" + sample_name

        source = DataSource(path, rebuild_metadata=rebuild_metadata, RamGb_limit_usage = self.RamGb_limit_usage,
                            draw_mz_discretization=draw_mz_discretization)
        if any(ds.file_path == source.file_path for ds in self.sources.values()):
            warnings.warn(f"File '{source.file_path}' has already been added to DataSet. Source re-adding with configs")
        elif sample_name in self.sources:
            raise ValueError(
                f"Sample '{sample_name}' (from {path}) already exists in DataSet. "
                f"Existing path: {self.sources[sample_name].file_path}. "
                f"Please, rename file name '{sample_name}' or folder '{folder_name}'"
            )
        resolved_config = self._resolve_config(config)
        source = PreparedDataSource(source, resolved_config, kde_configs,
                                    draw_mz_discretization=draw_mz_discretization, **kwargs)
        self.sources[sample_name] = source

    @staticmethod
    def _resolve_config(config):
        """
        Resolve the processing config for a given source path.

        1. If ``config`` is a dict — use it in ``Configs``.
        2. If ``config`` is a str path to a YAML — load it.
        3. If ``config`` is ``None`` — load the default from ``Base_configs.yaml``.
        4. If ``config`` is instance ``Congigs`` use it directly 
        :param path: Path to the data source file.
        :param config: User-provided config (dict, str, or None).

        :type path: str
        :type config: dict or str or None

        :return: Resolved config dictionary.
        :rtype: dict
        """
        if isinstance(config, dict):
            return PipelineConfigurator(config)
        if isinstance(config, str):
            if os.path.exists(config):
                return PipelineConfigurator(config)
            else:
                raise FileNotFoundError(f"Config file not found: {config}")
        if isinstance(config, (PipelineConfigurator, Configs)):
            return config
        return {}

    def add_sources_from_paths(self, path_list, extensions = None, config = None, kde_configs = None,
                               rebuild_metadata = False, draw_mz_discretization: bool = False, **kwargs):
        """
        Search directories for data files with given extensions and add them as sources.

        Automatically excludes files with processed-data extensions (``.hdf5``, etc.).

        :param path_list: List of directories or file paths to search.
        :param extensions: List of file extensions to look for (e.g. ``['.imzML', '.mzXML']``).
            If ``None``, uses ``['.imzML', '.mzXML', '.cdf']``.
        :param config: Config to apply to all discovered sources. If ``None``, each source
            will try to load its own saved config.
        :param kde_configs: KDE configs to apply to all discovered sources.
        :param rebuild_metadata: Force re-creation of the metadata files even
            if they already exist. Default ``False``.
        :param draw_mz_discretization: Whether to draw the m/z discretization
            diagnostic plots while (re)building metadata. Default ``False``.
        :param kwargs: Additional overrides forwarded to the sources.

        :type path_list: list
        :type extensions: list or None
        :type config: dict or str or None
        :type kde_configs: KDEConfigs or dict or None
        :type rebuild_metadata: bool
        :type draw_mz_discretization: bool
        """
        if extensions is None:
            from pelmesha.filling import SUPPORTED_FILE_EXTENSIONS
            extensions = SUPPORTED_FILE_EXTENSIONS

        found_paths = []
        for entry in path_list:
            if os.path.isfile(entry):
                ext = os.path.splitext(entry)[1].lower()
                if ext in extensions:
                    found_paths.append(entry)
            elif os.path.isdir(entry):
                for root, _, files in os.walk(entry):
                    for f in files:
                        ext = os.path.splitext(f)[1].lower()
                        if ext in extensions:
                            full_path = os.path.join(root, f)
                            if not any(excl in full_path.lower() for excl in self._EXCLUDED_EXTENSIONS):
                                found_paths.append(full_path)

        for path in found_paths:
            try:
                self._add_single_source(path, config, kde_configs, rebuild_metadata=rebuild_metadata,
                                        draw_mz_discretization=draw_mz_discretization, **kwargs)
            except (ValueError, FileNotFoundError) as e:
                warnings.warn(f"Skipping {path}: {type(e).__name__} {e}")

    
    def _ensure_not_empty(self) -> None:
        """Raise if no data sources have been added to the DataSet."""
        if not self.sources:
            raise RuntimeError(
                "DataSet is empty: no data sources have been added. "
                "Use DataSet.add_sources(...) to add sources before running data processing."
            )

    def save_configs(self): 
        """
        Save the current config for each source to its ``processed_pelmesha/<sample_name>_processing_recipe.yaml`` file.
        """
        for ds in self.sources.values():
            ds.save()
    def save_kde_configs(self): 
        """
        Save the current config for each source to its ``processed_pelmesha/<sample_name>_kde_recipe.yaml`` file.
        """
        for ds in self.sources.values():
            ds.dump_kde_configs()
    def check_config_changes(self): 
        """
        Compare current configs with saved configs for each source.

        :return: Dict mapping sample names to change info:
            ``{"sample_name": {"status": "unchanged"|"changed"|"new", "old": dict|None, "new": dict}}``
        :rtype: dict
        """
        changes = {}
        for sample_name, ds in self.sources.items():
            saved_config_path = os.path.join(os.path.dirname(ds.file_path), 'raw_pelmesha', 'config.yaml')
            current_config = getattr(ds, 'config', {})

            if os.path.exists(saved_config_path):
                with open(saved_config_path, 'r') as f:
                    saved_config = yaml.safe_load(f) or {}
                if saved_config == current_config:
                    changes[sample_name] = {"status": "unchanged", "old": saved_config, "new": current_config}
                else:
                    changes[sample_name] = {"status": "changed", "old": saved_config, "new": current_config}
            else:
                changes[sample_name] = {"status": "new", "old": None, "new": current_config}
        return changes
    
    ###############################################################################
    # Processing methods                                                          #
    ###############################################################################       
    def process(self,
                sample_name: list | str | None = None,
                free_cpus: int = 1, 
                draw: bool = True, 
                draw_mz_range: tuple[float, float] | None = None,
                draw_spectrum_idx: int | None = None,
                Ram_GB_limit: float = 2,
                h5chunk_size_MB: int = 10,
                dtypeconv: np.dtype | str | None = None,
                **kwargs) -> None:
        """
        Process all sources in the dataset through the Pipeline.
        
        For each source in the dataset, creates a Pipeline instance and
        runs processing. See Pipeline.process for detailed parameter docs.
        
        Parameters
        ----------
        sample_name : list | str | None, optional
            Sample name(s) to process. ``None`` processes all sources.
        free_cpus : int, optional
            Number of CPUs to leave free (default 1).
        draw : bool, optional
            Whether to draw processing results (default True).
        draw_mz_range : tuple[float, float] | None, optional
            m/z range for drawing (default None).
        draw_spectrum_idx : int | None, optional
            Spectrum index for drawing (default None).
        Ram_GB_limit : float, optional
            RAM limit in GB (default 2).
        h5chunk_size_MB : int, optional
            HDF5 chunk size in MB (default 10).
        dtypeconv : np.dtype | str | None, optional
            Data type conversion (default None).
        **kwargs
            Additional arguments forwarded to Pipeline.process.
        
        See Also
        --------
        Pipeline.process : The underlying processing method.
        """
        self._ensure_not_empty()

        Pipeline(self).process(
                sample_name = sample_name,
                free_cpus=free_cpus,
                draw=draw,
                draw_mz_range=draw_mz_range,
                draw_spectrum_idx=draw_spectrum_idx,
                Ram_GB_limit=Ram_GB_limit,
                h5chunk_size_MB=h5chunk_size_MB,
                dtypeconv=dtypeconv,
                **kwargs,
            )

    def peakpick(self,
                sample_name: list | str | None = None,
                allowed_indices: np.ndarray | None = None,
                allowed_coords: np.ndarray | None = None,
                free_cpus: int = 1, 
                draw: bool = True, 
                draw_mz_range: tuple[float, float] | None = None,
                draw_spectrum_idx: int | None = None,
                draw_max_sources: int| None = 10,
                Ram_GB_limit: float = 2,
                h5chunk_size_MB: int = 1,
                dtypeconv: np.dtype | str | None = None,
                **kwargs) -> None:
        """
        Run peak picking on all sources in the dataset through the Pipeline.
        
        For each source in the dataset, creates a Pipeline instance and
        runs peak picking. See Pipeline.peakpick for detailed parameter docs.
        
        Parameters
        ----------
        sample_name : list | str | None, optional
            Sample name(s) to process. ``None`` processes all sources.
        allowed_indices : np.ndarray | None, optional
            Restrict peak picking to these ROI index segments (default None).
        allowed_coords : np.ndarray | None, optional
            Restrict peak picking to these coordinates (default None).
        free_cpus : int, optional
            Number of CPUs to leave free (default 1).
        draw : bool, optional
            Whether to draw processing results (default True).
        draw_mz_range : tuple[float, float] | None, optional
            m/z range for drawing (default None).
        draw_spectrum_idx : int | None, optional
            Spectrum index for drawing (default None).
        draw_max_sources : int | None, optional
            Maximum number of sources to draw (default 10).
        Ram_GB_limit : float, optional
            RAM limit in GB (default 2).
        h5chunk_size_MB : int, optional
            HDF5 chunk size in MB (default 1).
        dtypeconv : np.dtype | str | None, optional
            Data type conversion (default None).
        **kwargs
            Additional arguments forwarded to Pipeline.peakpick.
        
        See Also
        --------
        Pipeline.peakpick : The underlying peak-picking method.
        """
        self._ensure_not_empty()
        Pipeline(self).peakpick(sample_name = sample_name,
                                allowed_indices = allowed_indices,
                                allowed_coords = allowed_coords,
                                free_cpus=free_cpus,
                                draw=draw,
                                draw_mz_range=draw_mz_range,
                                draw_spectrum_idx=draw_spectrum_idx,
                                draw_max_sources=draw_max_sources,
                                Ram_GB_limit=Ram_GB_limit,
                                h5chunk_size_MB=h5chunk_size_MB,
                                dtypeconv=dtypeconv,
                                **kwargs
                            )
    def estimate_peak_density_kde(self, 
                                  sample_name: list | str | None = None,
                                  free_cpus: int = 1,
                                  max_processing_batches_order: int = 3,
                                  max_secondary_pbars: int = 3,
                                  draw: bool = True,
                                  draw_borders: float = 1.5) -> None:
        """
        Estimate peak density using KDE.
        
        Parameters
        ----------
        sample_name : list | str | None, optional
            Sample name(s) to process. ``None`` processes all sources.
        free_cpus : int, optional
            Number of CPUs to leave free (default 1).
        max_processing_batches_order : int, optional
            Maximum number of batches buffered for processing (default 3).
        max_secondary_pbars : int, optional
            Maximum number of secondary progress bars (default 3).
        draw : bool, optional
            Whether to draw the peak-density results (default True).
        draw_borders : float, optional
            Border width (in m/z) used when drawing a randomly chosen peak
            (default 1.5).
        
        See Also
        --------
        Pipeline.estimate_peak_density_kde : The underlying method.
        """
        self._ensure_not_empty()
        if sample_name is None:
            sample_name = list(self.sources.keys())
        elif isinstance(sample_name, str):
            sample_name = [sample_name]

        Pipeline(self).estimate_peak_density_kde(sample_name=sample_name,
                                                free_cpus=free_cpus,
                                                max_processing_batches_order=max_processing_batches_order,
                                                max_secondary_pbars=max_secondary_pbars,
                                                draw=draw,
                                                draw_borders=draw_borders)
    
    def feature_matrix(self,
                        samples: list[str] | None = None,
                        rois: str | list[str] | None = None,
                        sample_rois_map: dict[str, list[str]] | None = None,
                        countf: int = 10,
                        countf_rel: float | None = None,
                        pdf_fwhm_merge_factor: float = 0.85,
                        duplicates_drop: bool = True,
                        pivot_values: str | list[str] | None = None,  # 'Intensity', ['Intensity', 'Area']
                        fill_values = 0.0,
                        free_cpus: int = 1,
                        draw_borders: float| tuple[float, float] = 1.5,
                        draw: bool = True,
                        show_stats: bool = True,
                        save_path: str = None,
                        save_binning_rule: bool = False,
                        binning_rule_save_path: str | None = None,
                        local_roi_idx: bool = False,
                        merge_with_coords: bool = False) -> pd.DataFrame:
        # TODO перейти на hvlplot для big data отрисовки точек вместо plt, после замены с работой в поларс
        """
        Generate feature matrix from peak lists.
        
        Parameters
        ----------
        samples : list[str] | None, optional
            Sample name(s) to include. ``None`` includes all samples.
        rois : str | list[str] | None, optional
            ROI name(s) to include. ``None`` includes all ROIs.
        sample_rois_map : dict[str, list[str]] | None, optional
            Explicit mapping of sample name to the list of ROI names to use.
        countf : int, optional
            Number of features to keep (default 10).
        countf_rel : float, optional
            Number of features to keep as a fraction of the total number of features (default None).
        pdf_fwhm_merge_factor : float, optional
            This factor controls the merging of bins that are produced after
            constructing the global probability density function (PDF) (default 0.85). 
            It addresses rare edge-case behavior in the algorithm where a single logical bin
            can be split into two adjacent bins due to numerical or discretization artifacts.
        duplicates_drop : bool, optional
            Whether to drop duplicates (default True).
        pivot_values : str | list[str], optional
            Values to pivot on (default None).
        fill_values : float, optional
            Value to fill missing values with (default 0.0).
        draw_borders : float, optional
            Defines the border width to draw around a selected range.

            - If a fixed range is provided (as a tuple of floats), borders are drawn exactly around that range.
            - If a single float is given (default: 1.5), it specifies ± value around a randomly chosen peak.

            This parameter is primarily used for visualization (e.g., highlighting regions of interest on spectra or KDE density plots).
        free_cpus : int, optional
            Number of CPUs to leave free (default 1).
        save_path : str, optional
            Path to save feature matrix (default None). When coordinates are
            not merged into the matrix, ``<dataset_stem>_coordinates.parquet``
            containing only the rows present in the final dataset is saved
            next to it.
        save_binning_rule : bool, optional
            Whether to save the binning-rule table (``peak_mz``,
            ``bin_left_edge``, ``bin_right_edge``, ``pdf_y``) next to the
            feature matrix file (default False). Only applies when
            ``save_path`` is given.
        binning_rule_save_path : str | None, optional
            Explicit path for the binning-rule table. When ``None``, it is
            derived from ``save_path`` as
            ``<dataset_stem>_binning_rule.parquet`` in the same directory
            (default None).
        show_stats : bool, optional
            Whether to print feature-matrix statistics (default True).
        local_roi_idx : bool, optional
            If ``True``, spectrum indices are stored per ROI (local); if
            ``False`` (default), they are global spectrum indices.
        merge_with_coords : bool, optional
            Whether to merge pixel coordinates into the feature matrix
            (default False).
        
        Returns
        -------
        pd.DataFrame
            Feature matrix.
        """
        self._ensure_not_empty()
        
        return Pipeline.feature_matrix(self,
                                       samples = samples,
                                       rois = rois,
                                       sample_rois_map = sample_rois_map,
                                       countf = countf,
                                       countf_rel = countf_rel,
                                       pdf_fwhm_merge_factor = pdf_fwhm_merge_factor,
                                       duplicates_drop = duplicates_drop,
                                       pivot_values = pivot_values,
                                       fill_values = fill_values,
                                       free_cpus = free_cpus,
                                       draw_borders = draw_borders,
                                       draw = draw,
                                       show_stats = show_stats,
                                       save_path = save_path,
                                       save_binning_rule = save_binning_rule,
                                       binning_rule_save_path = binning_rule_save_path,
                                       local_roi_idx = local_roi_idx,
                                       merge_with_coords = merge_with_coords)

    ##################################################################
    # QoL methods                                                    #
    ##################################################################

    def _resolve_sample_rois_map(self,
                                 samples: list[str],
                                 rois: str | list[str],
                                 sample_rois_map: dict[str, list[str]] | None = None) -> dict[str, list[str]]:
        '''
        Resolve sample_rois_map from samples and rois.
        
        Parameters
        ----------
        samples : list[str]
            List of samples.
        rois : str | list[str]
            ROI or list of ROIs.
        sample_rois_map : dict[str, list[str]]
            Sample-ROI map.
        
        Returns
        -------
        dict[str, list[str]]
            Sample-ROI map.
        '''
        if isinstance(rois, str):
            rois = [rois]
        if sample_rois_map is None:
            sample_rois_map = {}
        if not sample_rois_map:
            if samples is None:
                samples = list(self.sources.keys())
            for sample in samples:
                if rois is None:
                    sample_rois_map[sample] = self.sources[sample].rois
                else:
                    sample_rois_map[sample] = []
                    for roi in rois:
                        if roi in self.sources[sample].rois:
                            sample_rois_map[sample].append(roi)
                        else:
                            warnings.warn(f"ROI '{roi}' not found in sample '{sample}'. Skipping.")
                    if not sample_rois_map[sample]:
                        del sample_rois_map[sample]
                        warnings.warn(f"No ROIs selected for sample '{sample}'. Skipping")
        else:
            if samples is not None:
                warnings.warn(f"Both samples and sample_rois_map are specified. Using sample_rois_map.")
            if rois is not None:
                warnings.warn(f"Both rois and sample_rois_map are specified. Using sample_rois_map.")
            sample_list = list(sample_rois_map.keys())    
            for sample in sample_list:
                if sample not in self.sources:
                    warnings.warn(f"Sample '{sample}' not found in DataSet. Skipping.")
                    del sample_rois_map[sample]
                else:
                    datasource = self.sources[sample]
                    ds_rois = datasource.rois
                    filtered_rois = []
                    for roi in ds_rois:
                        if roi in sample_rois_map[sample]:
                            filtered_rois.append(roi)
                    for roi in sample_rois_map[sample]:
                        if roi not in filtered_rois:
                            warnings.warn(f"ROI '{roi}' not found in sample '{sample}'. Skipping.")
                    sample_rois_map[sample] = filtered_rois
                    if not sample_rois_map[sample]:
                        del sample_rois_map[sample]
                        warnings.warn(f"No ROIs selected for sample '{sample}'. Skipping")

        if not sample_rois_map:
            warnings.warn("No samples or ROIs are setted. Returning empty map.")
        return sample_rois_map

    def coordinates(self,
                    samples: list[str] = None,
                    rois: str | list[str] = None, 
                    sample_rois_map: dict[str, list[str]] | None = None,
                    local_roi_idx: bool = True):
        """
        Collect spatial coordinates for all requested samples/ROIs.

        Gathers the coordinates of every (sample, ROI) pair into a single
        concatenated :class:`pandas.DataFrame` with a ``('sample', 'roi')``
        MultiIndex.

        Parameters
        ----------
        rois : dict[str, list[str]], optional
            Mapping of ``{sample_name: [roi_name, ...]}``. Samples not present
            in the dict use all of their ROIs. Default ``{}``.
        local_roi_idx : bool, optional
            If ``True``, re-index each ROI's coordinates locally (0-based per
            ROI) instead of using the global spectrum indices. Default ``True``.

        Returns
        -------
        pandas.DataFrame
            Concatenated coordinates table indexed by ``('sample', 'roi')``.
        """
        multiindex_keys = []
        coords = []
        sample_rois_map = self._resolve_sample_rois_map(samples, rois, sample_rois_map)
    
        for sample, rois in sample_rois_map.items():
            datasource = self.sources[sample]
            for roi in rois:
                multiindex_keys.append((sample, roi))
                coords.append(datasource.get_coords(roi))
                if local_roi_idx:
                    roi_coords = coords[-1].reset_index(drop=True)
                    roi_coords.index.name = coords[-1].index.name        
                    coords[-1] = roi_coords
                    
        return pd.concat(coords, keys=multiindex_keys, names = ['sample', 'roi'])

    def __getitem__(self, sample):
        """
        Return the prepared data source for *sample*.

        Enables ``dataset['sample_name']`` access.

        Parameters
        ----------
        sample : str
            Sample name.

        Returns
        -------
        PreparedDataSource
            The prepared data source registered under *sample*.
        """
        return self.sources[sample]

    def __getattr__(self, sample):
        """
        Attribute access fallback that resolves sample names as attributes.

        Enables ``dataset.sample_name`` as shorthand for
        ``dataset['sample_name']``. Names starting with an underscore are
        never treated as samples.

        Parameters
        ----------
        sample : str
            Attribute name / sample name.

        Returns
        -------
        PreparedDataSource
            The prepared data source for *sample*.

        Raises
        ------
        AttributeError
            If *sample* starts with ``'_'`` or is not a registered source.
        """
        if sample.startswith('_'):
            raise AttributeError(sample)
        if sample in self.sources:
            return self.sources[sample]
        raise AttributeError(f"DataSet has no source '{sample}'")

    def __iter__(self):
        """
        Iterate over all prepared data sources.

        Yields
        ------
        PreparedDataSource
            Each registered data source.
        """
        return iter(self.sources.values())

    def __len__(self):
        """
        Return the number of registered data sources.

        Returns
        -------
        int
            Number of sources in the DataSet.
        """
        return len(self.sources)

    def __contains__(self, item):
        """
        Check whether *item* is a registered sample name.

        Parameters
        ----------
        item : str
            Sample name to test.

        Returns
        -------
        bool
            ``True`` if the sample is registered in the DataSet.
        """
        return item in self.sources

    def audit_processing(self,
                        sources: str | list[str] | None = None,
                        roi: str | list[str] | None = None,
                        draw_mz_range: tuple[float, float] | None = None,
                        draw_spectrum_idx: int | None = None,
                        dtypeconv: np.dtype | None = None):
        """Audit the processing of the data source.

        Parameters
        ----------
        sources : str or list, optional
            The data source to audit. If None, all sources are audited.
        roi : str or list, optional
            The ROI to audit. If None, all ROIs are audited.
        draw_mz_range : tuple of float, optional
            If not None, draw a spectrum within the given m/z range.
        draw_spectrum_idx : int, optional
            If not None, draw the spectrum at the given index.
        dtypeconv : numpy.dtype, optional
            If not None, convert the data to the given dtype.
        """
        self._ensure_not_empty()
        if sources is None:
            sources = list(self.sources.keys())
        if isinstance(sources, str):
            sources = [sources]
        for source in sources:
            Drawer(self.sources[source]).audit_processing(roi, draw_mz_range, draw_spectrum_idx, dtypeconv)

    def draw_mass_difference_map(self,
                            sources: str | list[str] | None = None,
                            roi: str | list[str] | None = None,
                            draw_mz_range: tuple[float, float] | None = None,
                            y_axis: str = 'spectra_ind',
                            **kwargs):
        """
        Draw the mass difference map.

        Parameters
        ----------
        sources : str or list, optional
            The data source to audit. If None, all sources are audited.
        roi : str or list, optional
            The ROI to audit. If None, all ROIs are audited.
        draw_mz_range : tuple of float, optional
            If not None, draw a spectrum within the given m/z range.
        y_axis : str, optional
            The y-axis to use as category for spectrum on the y axis. Default is 'spectra_ind'.
        **kwargs
            Additional keyword arguments forwarded to _draw_mass_difference_map (e.g. draw_mz_borders, y_axis, cmap).
        """
        if sources is None:
            sources = list(self.sources.keys())
        if isinstance(sources, str):
            sources = [sources]
        for source in sources:
            Drawer(self.sources[source]).draw_mass_difference_map(roi,draw_mz_borders = draw_mz_range, y_axis = y_axis, **kwargs)
    
    # ------------------------------------------------------------------ #
    #  Table representations (__repr__ / _repr_html_)                    #
    #  Single Source of Truth: _generate_table_data()                    #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _file_url(path):
        """
        Convert a local filesystem path to a ``file:///`` URL that opens
        in the OS file manager (Explorer / Finder / Dolphin).

        Uses ``urllib.parse.quote`` to safely encode spaces, Unicode, and
        other special characters.

        Parameters
        ----------
        path : str
            Absolute filesystem path (e.g. ``C:\\Data\\my sample\\``).

        Returns
        -------
        str
            Properly encoded ``file:///`` URL.
        """
        # Normalise backslashes → forward slashes, then URL-encode
        return "file:///" + quote(path.replace("\\", "/"), safe="/:")

    @staticmethod
    def _escape_html(text):
        """
        Escape HTML special characters (&, <, >, ', ") in *text*.

        Parameters
        ----------
        text : str
            Raw string to escape.

        Returns
        -------
        str
            HTML-safe string.
        """
        table = {
            "&": "&",
            '"': '"',
            "'": "'",
            ">": ">",
            "<": "<",
        }
        return "".join(table.get(c, c) for c in text)

    def _generate_table_data(self):
        """
        Generate structured table data — the **single source of truth**
        for both ``__repr__`` and ``_repr_html_``.

        Column definitions live here only; changing a header label, adding,
        or removing a column automatically updates both representations.

        Returns
        -------
        tuple
            ``(headers, rows, alignments)`` where:

            - **headers** : list of str — column header labels.
            - **rows** : list of list of str — one sub-list per data source,
              each containing the string representation of every column.
            - **alignments** : list of {'left', 'right'} — per-column
              text alignment hint.
        """
        # (header_label,  alignment)
        column_defs = [
            ("Sample name",             "left"),
            ("Mass spectra number",     "right"),
            ("Continious",              "left"),
            ("Peaklists",               "left"),
            ("Processed mass spectra",  "left"),
            ("Peaks density",           "left"),
            ("Directory",               "left"),
            ("Previous configs",        "left")
        ]

        headers = [col[0] for col in column_defs]
        alignments = [col[1] for col in column_defs]

        rows = []
        for sample, source in self.sources.items():
            dir_path = os.path.dirname(source.file_path)
            config_file = os.path.join(dir_path, 'processed_pelmesha', f'{sample}_processing_recipe.yaml')
            row = [
                    sample,                                                                                                                 #Sample name
                    Indexator(np.vstack(source.roi_metadata['idxroi'].to_numpy())).count,                                                   #Mass spectra number
                    source._datasource.dcont,                                                                                               #Continuous
                    os.path.exists(os.path.join(dir_path,'processed_pelmesha', f'{sample}_peaklists.hdf5')),                                #Peaklists
                    os.path.exists(os.path.join(dir_path,'processed_pelmesha', f'{sample}_processed_spectra.hdf5')),                        #Processed mass spectra
                    os.path.exists(source._datasource.peaks_density_path) if source._datasource.peaks_density_path is not None else "No",  #Peaks density
                    dir_path,                                                                                                               #Directory
                    config_file if os.path.exists(config_file) else "—",                                                                    #Previous configs
                    ]
            for i, cell in enumerate(row):
                if isinstance(cell, bool):
                    row[i] = "Yes" if cell else "No"
                elif not isinstance(cell, str):
                    row[i] = str(cell)
            rows.append(row)
        return headers, rows, alignments

    def _summary(self) -> str:
        """
        One-line summary of the DataSet contents.

        Reports the total number of registered files (sources) and the
        total number of ROIs summed across all of them.

        Returns
        -------
        str
            E.g. ``"DataSet: 3 files, 11 ROIs"``.
        """
        self._total_rois = sum(len(source.rois) for source in self.sources.values())
        return f"DataSet: {len(self.sources)} files, {self._total_rois} ROIs"

    def __repr__(self):
        """
        Text-table representation of the DataSet for the console.

        Columns are dynamically sized; text is left-aligned and numeric
        columns are right-aligned.  Uses ``_generate_table_data()`` as
        the single source of truth.

        Returns
        -------
        str
            A plain-text table with ``|`` separators.
        """
        if not self.sources:
            return "DataSet (empty): 0 files, 0 ROIs"

        headers, rows, alignments = self._generate_table_data()

        # --- dynamic column widths ----------------------------------- #
        col_widths = [len(h) for h in headers]
        for row in rows:
            for i, cell in enumerate(row):
                col_widths[i] = max(col_widths[i], len(cell))

        # --- separator line ------------------------------------------ #
        sep = " | ".join("-" * w for w in col_widths)

        # --- header line --------------------------------------------- #
        header_parts = []
        for i, header in enumerate(headers):
            if alignments[i] == "right":
                header_parts.append(header.rjust(col_widths[i]))
            else:
                header_parts.append(header.ljust(col_widths[i]))
        header_line = " | ".join(header_parts)

        # --- data lines ---------------------------------------------- #
        lines = [header_line, sep]
        for row in rows:
            parts = []
            for i, cell in enumerate(row):
                if alignments[i] == "right":
                    parts.append(cell.rjust(col_widths[i]))
                else:
                    parts.append(cell.ljust(col_widths[i]))
            lines.append(" | ".join(parts))

        return f"{self._summary()}\n\n" + "\n".join(lines)

    def _repr_html_(self):
        """
        HTML-table representation of the DataSet for Jupyter Notebook.

        Uses ``_generate_table_data()`` as the single source of truth.
        Features:

        - Inline CSS for borders, padding, and a dark header.
        - Zebra-stripe alternating row colours.
        - Monospace font for the numeric "Mass spectra number" column.
        - Hyperlinks for the "Directory" and "Previous configs" columns.

        Returns
        -------
        str
            A valid HTML ``<table>`` element as a single string.
        """
        if not self.sources:
            return "<i>DataSet (empty): 0 files, 0 ROIs</i>"

        headers, rows, alignments = self._generate_table_data()

        # Locate special columns by header label (avoids hard-coding indices)
        col_map = {h: i for i, h in enumerate(headers)}
        path_idx = col_map.get("Directory")
        cfg_idx  = col_map.get("Previous configs")
        num_idx  = col_map.get("Mass spectra number")

        html = [
            '<div style="font-family: sans-serif; font-size: 13px; '
            'margin-bottom: 6px;">'
            f'{self._escape_html(self._summary())}</div>',
            '<table style="border-collapse: collapse; '
            'font-family: sans-serif; font-size: 13px;">'
        ]

        # --- thead --------------------------------------------------- #
        html.append("  <thead>")
        html.append("    <tr>")
        for header in headers:
            html.append(
                '      <th style="border: 1px solid #999; padding: 6px 10px; '
                'background-color: #4a4a4a; color: #fff; font-weight: bold; '
                'text-align: left; white-space: nowrap;">'
                f'{self._escape_html(header)}</th>'
            )
        html.append("    </tr>")
        html.append("  </thead>")

        # --- tbody --------------------------------------------------- #
        html.append("  <tbody>")
        for row_idx, row in enumerate(rows):
            bg = "#777B7F" if row_idx % 2 == 0 else "#868E96"
            html.append(f'    <tr style="background-color: {bg};">')

            for col_idx, cell in enumerate(row):
                # -- base style --------------------------------------- #
                style = (
                    "border: 1px solid #ccc; padding: 4px 10px; "
                    "white-space: nowrap;"
                )
                if col_idx == num_idx:
                    style += " font-family: monospace; text-align: right;"
                else:
                    style += " text-align: left;"

                # -- cell content ------------------------------------- #
                if cell == "—":
                    content = "—"
                elif col_idx == path_idx:
                    content = (
                        f'<a href="{self._file_url(cell)}" target="_blank" '
                        f'style="color: #1a73e8; text-decoration: none;">'
                        f'{self._escape_html(cell)}</a>'
                    )
                elif col_idx == cfg_idx:
                    if cell != "—":
                        content = (
                            f'<a href="{self._file_url(cell)}" target="_blank" '
                            f'style="color: #1a73e8; text-decoration: none;">'
                            f'{"Open"}</a>'
                        )
                    else:
                        content = self._escape_html(cell)
                else:
                    content = self._escape_html(cell)

                html.append(f'      <td style="{style}">{content}</td>')

            html.append("    </tr>")
        html.append("  </tbody>")
        html.append("</table>")

        return "\n".join(html)

    def keys(self):
        """
        Return the keys (sample names) of the internal sources dict.

        Returns
        -------
        dict_keys
            View of the sample names.
        """
        return self.sources.keys()

    def values(self):
        """
        Return the values (prepared data sources) of the internal dict.

        Returns
        -------
        dict_values
            View of the prepared data sources.
        """
        return self.sources.values()

    def items(self):
        """
        Return (sample_name, prepared data source) pairs.

        Returns
        -------
        dict_items
            View of the ``(sample_name, data source)`` pairs.
        """
        return self.sources.items()

    def close(self, samples = None):
        """
        Close one or all data sources.

        :param samples: Sample name or list of sample names to close.
            If ``None``, closes all sources.
        :type samples: str or list or None
        """
        if samples is not None:
            if isinstance(samples, list):
                for s in samples:
                    if s in self.sources:
                        self.sources[s]._datasource.close()
            else:
                if samples in self.sources:
                    self.sources[samples]._datasource.close()
        else:
            for s in self.sources.values():
                s._datasource.close()
    
class Drawer():
    """Rendering helpers for raw, processed, peak-density and KDE-correction plots.

    A :class:`Drawer` wraps a single data source (raw or prepared) and exposes
    methods that draw its spectra, detected peaks, peak-density maps and
    m/z-correction diagnostics, either on a new figure or on supplied axes.
    """

    def __init__(self, datasource: "str | DataSource | PreparedDataSource"):
        """
        Initialize a Drawer for a single data source.

        Accepts a raw :class:`DataSource`, a file path string, or an already
        prepared :class:`PreparedDataSource`. If a raw source with a known
        ``configs_path`` is given, a :class:`PreparedDataSource` is created
        for processing; otherwise only raw-data drawing is possible.

        Parameters
        ----------
        datasource : str | DataSource | PreparedDataSource
            Path to the source file, a raw data source, or a prepared data
            source.

        Raises
        ------
        ValueError
            If no processed spectra, peaklists, or configs can be found for a
            raw data source.
        """
        if isinstance(datasource, (DataSource, str)):
            if isinstance(datasource, str):
                datasource = DataSource(datasource)
            self.datasource = datasource
            if datasource.configs_path is not None:
                self.prepdata = PreparedDataSource(datasource, datasource.configs_path)
            else:
                self.prepdata = None
                if self.processed_spectra_path is None and self.peaklists_path is None:
                    raise ValueError("No processed spectra, peaklist or configs found. Only raw datasource")
        elif isinstance(datasource, PreparedDataSource):
            self.prepdata = datasource
            self.datasource = datasource._datasource
        self.peaks_density_path = self.datasource.peaks_density_path
        self.processed_spectra_path = self.datasource.processed_spectra_path
        self.peaklists_path = self.datasource.peaklists_path

    def _draw_raw(self,
                  roi: str | None = None,
                  mz_range: tuple[float, float] | None = None,
                  spectrum_idx: int | None = None,
                  axes: plt.Axes | None = None):
        """Plot the raw (unprocessed) mass spectrum of a single spectrum.

        Parameters
        ----------
        roi : str, optional
            ROI name used for the plot title; inferred from *spectrum_idx* when
            omitted.
        mz_range : tuple of float, optional
            ``(min_mz, max_mz)`` window to display. ``None`` shows the full
            spectrum.
        spectrum_idx : int, optional
            Index of the spectrum to draw.
        axes : plt.Axes, optional
            Axes to draw on. When ``None``, a new wide figure is created.
        """
        datasource = self.datasource
        if axes is None:    
            plt.figure().set_figwidth(25)
            plt.gcf().set_figheight(5)
            axes = plt.gca()
            plt.xlabel("m/z")
            plt.ylabel("Intensity")
            plt.minorticks_on()
            plt.grid(visible=True,which="both")
            if roi is None:
                roi = datasource._get_roi(spectrum_idx)
            plt.title(f"Sample: {datasource.sample_name}, roi: {roi}")
        else:
            plt.sca(axes)
        diapcalc = lambda mz, plot_mz_range: (np.array(mz>plot_mz_range[0]) & np.array(mz<plot_mz_range[1])) if plot_mz_range is not None else range(len(mz))

        # Draw raw
        mz_raw, intens_raw = datasource.get_spectrum(spectrum_idx)

        diap_raw = diapcalc(mz_raw, mz_range)
        plt.plot(mz_raw[diap_raw], intens_raw[diap_raw],alpha=0.75, label = f"Raw mass spectrum N{spectrum_idx}")
        # plt.legend()
        plt.xlim(mz_range)
        
    def _draw(self,
              mz: np.ndarray,
              intens: np.ndarray,
              peaklist: np.ndarray | None = None,
              headers: list[str] | None = None,
              roi: str | None = None,
              mz_range: tuple[float, float] | None = None,
              spectrum_idx: int | None = None,
              axes: plt.Axes | None = None,
              draw_raw: bool = True):
        """
        Draw raw and processed mass spectra on a single figure.

        Overlays the raw spectrum, the processed spectrum, and (optionally)
        the detected peaks together with their left/right peak bases within
        the requested m/z window. Draws on *axes* if provided, otherwise on a
        new figure.

        Parameters
        ----------
        mz : numpy.ndarray
            m/z values of the processed spectrum.
        intens : numpy.ndarray
            Intensity values of the processed spectrum.
        peaklist : numpy.ndarray | None, optional
            Peak list; an array of rows with ``headers`` or a DataFrame.
            Default ``None``.
        headers : list[str] | None, optional
            Column headers for a raw peaklist array. Default ``None``.
        roi : str | None, optional
            ROI name, used for the plot title. Default ``None``.
        mz_range : tuple[float, float] | None, optional
            m/z window to display. Default ``None`` (full range).
        spectrum_idx : int | None, optional
            Spectrum index, used for the plot title and peak queries.
            Default ``None``.
        axes : matplotlib.axes.Axes | None, optional
            Axes to draw on. If ``None``, a new figure is created.
            Default ``None``.
        """
        datasource = self.datasource
        if axes is None:    
            plt.figure().set_figwidth(25)
            plt.gcf().set_figheight(5)
            axes = plt.gca()
            plt.xlabel("m/z")
            plt.ylabel("Intensity")
            plt.minorticks_on()
            plt.grid(visible=True,which="both")
            plt.title(f"Sample: {datasource.sample_name}, roi: {roi}")
        else:
            plt.sca(axes)
        diapcalc = lambda mz, plot_mz_range: (np.array(mz>plot_mz_range[0]) & np.array(mz<plot_mz_range[1])) if plot_mz_range is not None else range(len(mz))

        # Draw raw
        if draw_raw:
            self._draw_raw(roi = roi, spectrum_idx = spectrum_idx, axes = axes, mz_range = mz_range)
        
        mz_raw, _ = datasource.get_spectrum(spectrum_idx)

        if mz is None:
            mz = mz_raw
        if mz_range is None:
            mz_range = (mz[0], mz[-1])

        # Draw processed
        diap = diapcalc(mz, mz_range)
        plt.plot(mz[diap], intens[diap],alpha=0.75, label = f"Processed mass spectrum N{spectrum_idx}")
        
        # Draw peaklist
        if peaklist is not None:
            if isinstance(peaklist, np.ndarray):
                peaklist = pd.DataFrame(peaklist, columns = headers)
            peaklist = peaklist.astype({"spectra_ind": int})
            # .plot(x="mz", y="Intensity",ax = plt.gca(),)
            plt.plot(*peaklist.query("mz>@mz_range[0] and mz<@mz_range[1] and spectra_ind == @spectrum_idx").loc[:,['mz','Intensity']].values.T, "o", markersize=9, fillstyle='none', mew = 1.25, color = "k", label = "Peaks")
            left_intens=[]
            for left_base in peaklist.query("PextL>@mz_range[0] and PextL<@mz_range[1] and spectra_ind == @spectrum_idx")['PextL']:
                left_intens.append(intens[mz>=left_base][0])
            right_intens = []
            for right_base in peaklist.query("PextR>@mz_range[0] and PextR<@mz_range[1] and spectra_ind == @spectrum_idx")['PextR']:
                right_intens.append(intens[mz<=right_base][-1])
            plt.plot(peaklist.query("PextL>@mz_range[0] and PextL<@mz_range[1] and spectra_ind == @spectrum_idx")['PextL'],
            left_intens,'^', color = 'g', label = 'Left peak base')
            plt.plot(peaklist.query("PextR>@mz_range[0] and PextR<@mz_range[1] and spectra_ind == @spectrum_idx")['PextR'],
            right_intens,'v', color = 'r', label = 'Right peak base')
        old_legend = axes.get_legend()
        if old_legend:
            old_handles = old_legend.legend_handles
            old_labels = [text.get_text() for text in old_legend.get_texts()]
        else:
            old_handles, old_labels = [], []
        handles, labels = axes.get_legend_handles_labels()
        old_handles += handles 
        old_labels += labels
         
        axes.legend(old_handles, old_labels)
        plt.xlim(mz_range)

    def audit_processing(self,
                         roi: str | list | None = None,
                         draw_mz_range: tuple[float, float] | None = None,
                         draw_spectrum_idx: int | None = None,
                         dtypeconv: np.dtype | None = None,
                         axes: plt.Axes | None = None,
                         configs_path: str | None = None,
                         draw_raw: bool = True):
        """
        Audit the processing of the data source by re-running the pipeline.

        Re-processes the requested spectrum (or a randomly chosen one per ROI)
        and draws the raw vs processed result to visually verify the effect of
        the processing configuration.

        Parameters
        ----------
        roi : str | list | None, optional
            ROI name or list of ROI names. Default ``None`` (all ROIs).
        draw_mz_range : tuple[float, float] | None, optional
            m/z range for drawing. Default ``None``.
        draw_spectrum_idx : int | None, optional
            Spectrum index to audit. Default ``None`` (random per ROI).
        dtypeconv : numpy.dtype | None, optional
            Data type conversion for processing. Default ``None``.
        axes : matplotlib.axes.Axes | None, optional
            Axes to draw on. Default ``None``.
        configs_path : str | None, optional
            Path to configs to use instead of the stored ones. Default ``None``.
        draw_raw : bool, optional
            Whether to overlay the raw (unprocessed) spectrum in addition to
            the processed one. Default ``True``.
        """
        if roi is None:
            roi = list(self.datasource.roi_metadata.index)
        elif isinstance(roi, str):
            roi = [roi]
        elif isinstance(roi, list):
            pass
        else:
            raise ValueError("Invalid roi")
        if configs_path:
            prepdata = PreparedDataSource(self.datasource, configs_source= configs_path)
        else:
            prepdata = self.prepdata
        # pipeline = Pipeline(prepdata)
        datasource = self.datasource
        roi_metadata = datasource.roi_metadata
        for r in roi:
            if draw_spectrum_idx is None:
                rmeta = roi_metadata.loc[r]
                idxs = Indexator(rmeta["idxroi"])
                spectrum_idx = list(idxs)[np.random.randint(0,idxs.count)]
            else:
                spectrum_idx = draw_spectrum_idx
            _, headers, partial_procfunc = Pipeline._prepare_roi_worker(prepdata= prepdata, 
                                                                         roi=r,
                                                                         process_wrapper= Pipeline._alldata_wrapper, 
                                                                         process_wrapperType="alldata",
                                                                         dtypeconv=dtypeconv)
            mz_dict, intensity_dict, peaklist = partial_procfunc(spectrum_idx)

            # processing_stream = pipeline._multistream_pipeline(Pipeline._alldata_wrapper, r, idxs = spectrum_idx, dtypeconv=dtypeconv)
            # _, headers = next(processing_stream)
            # mz_dict, intensity_dict, peaklist = next(processing_stream)
            mz = mz_dict[spectrum_idx]
            mz_crop_range  = prepdata[r]["modify_raw_spectrum"]["mz_crop_range"]
            if mz_crop_range is not None and draw_mz_range is None:
                low_mz, high_mz = mz_crop_range
                if low_mz is None:
                    low_mz = mz.min()
                if high_mz is None:
                    high_mz = mz.max()
                roi_draw_mz_range = (low_mz, high_mz)
            else:
                roi_draw_mz_range = draw_mz_range
            self._draw(mz_dict[spectrum_idx], intensity_dict[spectrum_idx].squeeze(), peaklist, headers, r, roi_draw_mz_range, spectrum_idx, axes, draw_raw)

    def draw_processed_data(self,
                            roi: str | list | None = None,
                            draw_mz_range: tuple[float, float] | None = None,
                            draw_spectrum_idx: int | None = None,
                            axes: plt.Axes | None = None):
        """
        Draw processed spectra (and peaklists if available) for the ROIs.

        Loads processed spectra from the stored HDF5 files, or re-processes
        them on the fly if the files are missing, and draws each requested
        spectrum via :meth:`_draw`.

        Parameters
        ----------
        roi : str | list | None, optional
            ROI name or list of ROI names. Default ``None`` (all ROIs).
        draw_mz_range : tuple[float, float] | None, optional
            m/z range for drawing. Default ``None``.
        draw_spectrum_idx : int | None, optional
            Spectrum index to draw. Default ``None`` (random per ROI).
        axes : matplotlib.axes.Axes | None, optional
            Axes to draw on. Default ``None``.

        Raises
        ------
        ValueError
            If no processed spectra file or configs are available.
        """
        if roi is None:
            roi = list(self.prepdata.roi_metadata.index)
        elif isinstance(roi, str):
            roi = [roi]
        elif isinstance(roi, list):
            pass
        else:
            raise ValueError("Invalid roi")
        datasource = self.datasource
        peaklists_bool = os.path.exists(self.peaklists_path)
        for r in roi:
            headers = None
            if draw_spectrum_idx is None:
                if peaklists_bool:
                    peaklist = self.datasource.peaklists(r)
                    spec_list = peaklist['spectra_ind'].unique().tolist()
                    spectrum_idx = np.random.choice(spec_list)
                else:
                    rmeta = datasource.roi_metadata.loc[r]
                    idxs = Indexator(rmeta["idxroi"])
                    spectrum_idx = np.random.choice(idxs)
            else:
                spectrum_idx = draw_spectrum_idx
            
            if os.path.exists(self.processed_spectra_path):
                with File(self.processed_spectra_path, "r") as hdf5:
                    data_int = hdf5[r]["int"][datasource._get_local_roi_idx(spectrum_idx), :]
                    mz = hdf5[r]["mz"][:]
                    roi_draw_mz_range = (mz.min(), mz.max())
            else:
                if self.prepdata is None:
                    raise ValueError("No processed spectra path or configs to get processed spectrum")
                else:
                    mz, headers, worker = Pipeline._prepare_roi_worker(self.prepdata, r, Pipeline._alldata_wrapper, 'alldata')
                    mz_dict, intensity_dict, peaklist_streamed = worker(spectrum_idx)
                    
                    mz = mz_dict[spectrum_idx]
                    data_int = intensity_dict[spectrum_idx].squeeze()
                    mz_crop_range  = self.prepdata[r]["modify_raw_spectrum"]["mz_crop_range"]
                    if mz_crop_range is not None and draw_mz_range is None:
                        low_mz, high_mz = mz_crop_range
                        if low_mz is None:
                            low_mz = mz.min()
                        if high_mz is None:
                            high_mz = mz.max()
                        roi_draw_mz_range = (low_mz, high_mz)
                    else:
                        roi_draw_mz_range = draw_mz_range
            if not peaklists_bool:
                peaklist = peaklist_streamed


            self._draw(mz, data_int, peaklist, headers, r, roi_draw_mz_range, spectrum_idx, axes)
            plt.show()
    def draw_peak_density(self,
                           roi: str | list | None = None,
                           draw_mz_borders: tuple[float, float] | None = None,
                           pdf_fwhm_merge_factor: float = 0.85):
        """
        Draw the KDE peak density around a randomly chosen peak.

        Loads the KDE m/z and density from the peaks-density HDF5 file,
        applies the m/z correction to the peaklist within the borders around
        a random peak, and plots the probability density function together
        with the corrected peaks and the mean spectrum.

        Parameters
        ----------
        roi : str | list | None, optional
            ROI name or list of ROI names. Default ``None`` (all ROIs).
        draw_mz_borders : tuple[float, float] | None, optional
            m/z window (in m/z units) around the random peak to display.
        """
        if roi is None:
            roi = self.prepdata.rois
        if isinstance(roi, str):
            roi = [roi]
        sample_name = self.datasource.sample_name
        formatter = AbsoluteFormatter(useMathText=True)
        formatter.set_scientific(True)
        formatter.set_powerlimits((-3, 3))
        for r in roi:
            with File(self.peaks_density_path, "r") as hdf5:
                kde_mz = hdf5[r]["mz"][:]
                kde_density = hdf5[r]["peaks_density"][:]
                if kde_density.size == 0:
                    continue
                kde_density = normalize( kde_density.reshape(1, -1), norm='l1' ).squeeze()
            peaklists = self.datasource.peaklists(r)
            rand_num = np.random.randint(0,peaklists.shape[0])
            peak_mz = peaklists.at[rand_num, "mz"]

            rand_spec = peaklists.at[rand_num, "spectra_ind"]
            mz_borders = (peak_mz-draw_mz_borders,peak_mz+draw_mz_borders)

            dots_bord = (np.array(kde_mz)>=mz_borders[0]) & (np.array(kde_mz)<=mz_borders[1])
            local_kde_mz = np.array(kde_mz)[dots_bord]
            local_kde_density = np.array(kde_density)[dots_bord]
            plt.figure(figsize=(25, 6), dpi=600)
            kde_line, = plt.plot(local_kde_mz, local_kde_density*(-1), color="k",alpha=0.85)
            graphs = [kde_line]
            leg = ["Probability density function"]
            plt.xlim(mz_borders)
            
            queried_peaklists = peaklists.query("mz>=@mz_borders[0] and mz<=@mz_borders[1]")
            queried_peaklists['uncor_mz'] = queried_peaklists['mz'].copy()

            corrected_peaklists = apply_kde_mzcorrection(queried_peaklists,
                                                        kde_mz, 
                                                        kde_density, 
                                                        pdf_fwhm_merge_factor)
            
            Peaks_list=corrected_peaklists["mz"].sort_values().unique()
            for peak in Peaks_list:
                temp_query = corrected_peaklists.query("mz == @peak")
                color = plt.gca()._get_lines.get_next_color()
                peak_dot, = plt.plot([peak],[0],'|', markersize=12,alpha=1, color = color, mew =3)
                graphs+=[peak_dot]
                leg+=[f"Peak {peak:.3f} m/z: On adjust/Original"]
                plt.plot(temp_query['uncor_mz'], [0]*temp_query.shape[0],'|', markersize=6,alpha=0.33, color = color)
            plt.xlabel('m/z')
            plt.ylabel("Probability Density")
            plt.gca().set_title(f"Probability density by KDE around {peak_mz:.3f} m/z. Sample: {sample_name}. roi: {r}.")
            plt.minorticks_on()
            plt.grid(visible=True,which="both")
            axes_prob = plt.gca()
            axes_prob.yaxis.set_major_formatter(formatter)
            ylim_min, ylim_max = axes_prob.get_ylim() 
            axes_prob.set_ylim((-max((abs(ylim_min), ylim_max)), max((abs(ylim_min), ylim_max))) )
            axes = plt.gca().twinx()
            legend1 = axes.legend(graphs, leg, loc = 'upper left',framealpha=0.95)
            axes.plot(*self.datasource.get_mean_spectrum(roi = r, mz_range = mz_borders), color="r",alpha=0.85)
            leg_twin=[f'Mean spectrum. Sample: {sample_name}, ROI: {r}']
            axes.set_ylabel("Intensity")
            axes.add_artist(legend1)
            axes.legend(leg_twin, loc = 'upper right')
            self.audit_processing(r,mz_borders, rand_spec, axes = axes, configs_path = self.datasource.configs_path)
            ylim_min, ylim_max = axes.get_ylim() 
            limit = max(abs(ylim_min), abs(ylim_max))
            axes.set_ylim( (-limit, limit) )
            
            plt.show()

    @staticmethod
    def draw_mzcorrection(feature_matrix: pd.DataFrame,
                            kde_mz: np.ndarray,
                            kde_density: np.ndarray,
                            countf_rel: float | None = None,
                            countf: int | None = None,
                            filter_mz_mask: np.ndarray[bool] = None,
                            draw_mz_borders = None,
                            flipped_kde_density: bool = False,
                            axes: plt.Axes | None = None) -> plt.Axes:
        """Draw a KDE density and the corresponding m/z-correction diagnostics.

        Renders the KDE density over the m/z axis and overlays the feature
        matrix points/peak bins so that the applied m/z correction can be
        inspected visually.

        Parameters
        ----------
        feature_matrix : pd.DataFrame
            Feature matrix containing the peak m/z values to display.
        kde_mz : np.ndarray
            m/z grid on which *kde_density* was evaluated.
        kde_density : np.ndarray
            KDE density values aligned with *kde_mz*.
        countf_rel : float, optional
            Relative count filter used for the plot annotation.
        countf : int, optional
            Absolute count filter used for the plot annotation.
        filter_mz_mask : np.ndarray of bool, optional
            Mask selecting which m/z values to include.
        draw_mz_borders : tuple of float, optional
            ``(min_mz, max_mz)`` window to draw. Defaults to the full KDE range.
        flipped_kde_density : bool, optional
            Whether to flip the KDE density vertically.
        axes : plt.Axes, optional
            Axes to draw on. When ``None``, a new figure is created.

        Returns
        -------
        plt.Axes
            The axes containing the plot.
        """
        formatter = AbsoluteFormatter(useMathText=True)
        formatter.set_scientific(True)
        formatter.set_powerlimits((-3, 3))
        
        if draw_mz_borders is None:
            draw_mz_borders = (kde_mz.min(), kde_mz.max())
            local_kde_density = kde_density
            local_kde_mz = kde_mz
        else:
            kde_borders_mask = (kde_mz >= draw_mz_borders[0]) & (kde_mz <= draw_mz_borders[1])
            local_kde_mz = kde_mz[kde_borders_mask]
            local_kde_density = kde_density[kde_borders_mask]
        # Create the figure.
        if axes is None:    
            plt.figure(figsize=(25, 6), dpi=600)
            plt.xlim(draw_mz_borders)
        else:
            plt.sca(axes)

        # Draw the KDE curve.
        kde_line, = plt.plot(local_kde_mz, local_kde_density*(-1 if flipped_kde_density else 1), color="k",alpha=0.85)
        graphs = [kde_line]
        leg = ["Probability density function"]
        
        if filter_mz_mask is None:
            if countf_rel or countf:
                filter_mz_mask = _peaks_filtration(feature_matrix['mz'], countf_rel, countf)
            else:
                filter_mz_mask = np.ones(len(feature_matrix['mz']), dtype=bool)
        
        # Identify the columns holding the uncorrected peaks: those that
        # contain 'mz' but are not the corrected 'mz' column itself.
        probably_uncor_cols = [col for col in feature_matrix.columns if 'mz' in col and col != 'mz']
        if len(probably_uncor_cols) > 0:
            # Use the first such column as a simple safeguard.
            uncor_col = probably_uncor_cols[0]
        # feature_matrix.loc[filter_mz_mask, ["mz",uncor_col]]
        
        # Markers for the peak positions on the m/z axis.
        uncor_legend, = plt.plot([], [], '|', markersize=6, alpha=0.55, color = 'grey')  # Empty plot used only for the legend.
        graphs.append(uncor_legend)
        leg += [uncor_col] 

        Peaks_list = feature_matrix.loc[
        filter_mz_mask & feature_matrix["mz"].between(draw_mz_borders[0], draw_mz_borders[1]), 
        "mz"].sort_values().unique()
        for peak in Peaks_list:
             
            temp_query = feature_matrix.query("mz == @peak")
            color = plt.gca()._get_lines.get_next_color()
            peak_dot, = plt.plot([peak],[0],'|', markersize=12,alpha=1, color = color, mew =3)
            graphs+=[peak_dot]
            leg+=[f"{peak:.3f} m/z"]
            plt.plot(temp_query[uncor_col], [0]*temp_query.shape[0],'|', markersize=6,alpha=0.33, color = color)

        Excluded_peaks=feature_matrix.loc[~filter_mz_mask, ["mz",uncor_col]]
        Excluded_peaks_list = Excluded_peaks['mz'].sort_values().unique()
        excl_dots, = plt.plot(Excluded_peaks_list, [0]*len(Excluded_peaks_list),'x', markersize=12,alpha=1, color = 'k', mew=3)
        graphs+=[excl_dots]
        leg+=[f"Excluded peaks"]
        plt.plot(Excluded_peaks[uncor_col], [0]*Excluded_peaks.shape[0],'x', markersize=6,alpha=0.5, color = 'k')
        
        plt.xlabel('m/z')
        plt.ylabel("Probability Density")
        plt.gca().set_title(f"Dataset m/z correction results in range {draw_mz_borders[0]:.3f} - {draw_mz_borders[1]:.3f} m/z.")
        plt.legend(graphs, leg, loc = 'upper left')
        plt.minorticks_on()
        plt.grid(visible=True,which="both")
        axes_prob = plt.gca()
        axes_prob.yaxis.set_major_formatter(formatter)
        if flipped_kde_density:
            ylim_min, ylim_max = axes_prob.get_ylim()
            limit = max(abs(ylim_min), abs(ylim_max))
            axes_prob.set_ylim((-limit, limit))
        axes_prob.legend(graphs, leg, loc = 'upper left')
        return axes_prob

    def draw_mass_difference_map(self,
                                 roi: str | list | None = None,
                                 uncor_col: str = "uncorrected_mz",
                                 y_axis: str = 'spectra_ind',
                                 **kwargs) -> plt.Axes | None:
        """
        Draw the mass difference map of one or several ROIs.

        For every detected peak the deviation between the uncorrected and the
        KDE-corrected m/z (in ppm) is rendered as a coloured band on a
        ``(spectral characteristic x m/z)`` image. The per-ROI peak lists
        (containing the *uncorrected* m/z) and the peaks-density KDE are loaded
        from disk, the KDE m/z correction is applied on the fly (keeping the
        original values in ``uncor_col``), and the resulting map is drawn by
        :meth:`_draw_mass_difference_map`.

        Parameters
        ----------
        roi : str | list | None, optional
            ROI name or list of ROI names. Default ``None`` (all ROIs).
        uncor_col : str, optional
            Column name that will hold the uncorrected m/z values before the
            KDE correction. Default ``"uncorrected_mz"``.
        **kwargs
            Additional keyword arguments forwarded to
            :meth:`_draw_mass_difference_map` (e.g. ``draw_mz_borders``,
            ``y_axis``, ``cmap``).

        Returns
        -------
        plt.Axes | None
            The axes of the last drawn map, or ``None`` if no ROI had data.
        """
        if self.prepdata is not None and getattr(self.prepdata, "rois", None):
            rois = self.prepdata.rois if roi is None else roi
        else:
            rois = list(self.datasource.roi_metadata.index) if roi is None else roi
        if isinstance(rois, str):
            rois = [rois]
        if not os.path.exists(self.peaks_density_path):
            raise FileNotFoundError(
                f"Peaks density file {self.peaks_density_path} does not exist. "
                "Please run `estimate_peak_density_kde` first"
            )
        if not os.path.exists(self.peaklists_path):
            raise FileNotFoundError(
                f"Peaklists file {self.peaklists_path} does not exist. "
                "Please run `peakpick` first"
            )
        axes = None
        for r in rois:
            with File(self.peaks_density_path, "r") as hdf5:
                kde_mz = hdf5[r]["mz"][:]
                kde_density = hdf5[r]["peaks_density"][:]
                if kde_density.size == 0:
                    warnings.warn(f"No peaks-density data for roi = {r}. Skipping.")
                    continue
                # kde_density = normalize(kde_density.reshape(1, -1), norm='l1').squeeze()

            peaklists = self.datasource.peaklists(r)
            peaklists[uncor_col] = peaklists["mz"].copy()
            peaklists = apply_kde_mzcorrection(peaklists, 
                                               kde_mz, 
                                               kde_density, 
                                               pdf_fwhm_merge_factor = kwargs.get("pdf_fwhm_merge_factor", 0.85))
            if kwargs.get("draw_mz_borders", False):
                draw_mz_borders = kwargs.get("draw_mz_borders")
                peaklists = peaklists.loc[(peaklists["mz"] >= draw_mz_borders[0]) & (peaklists["mz"] <= draw_mz_borders[1])]
                kde_bool = (kde_mz >= draw_mz_borders[0]) & (kde_mz <= draw_mz_borders[1])
                kde_mz = kde_mz[kde_bool]
                kde_density = kde_density[kde_bool]
            
            if y_axis == 'coords':
                coords = self.datasource.get_coords(idxs = r)
                peaklists = peaklists.merge(coords, how = "left", left_on="spectra_ind", right_index=True)
                peaklists.set_index(list(coords.columns), inplace=True)
            else:
                peaklists.set_index("spectra_ind", inplace=True)
            axes = self._draw_mass_difference_map(
                peaklists, kde_mz, kde_density, uncor_col=uncor_col, **kwargs)
        return axes

    @staticmethod
    def _draw_mass_difference_map(feature_matrix: pd.DataFrame,
                                  kde_mz: np.ndarray,
                                  kde_density: np.ndarray,
                                  pdf_fwhm_merge_factor: float = 0.85,
                                  uncor_col: str | None = None,
                                  left_pext_col: str = "PextL",
                                  right_pext_col: str = "PextR",
                                  countf_rel: float | None = None,
                                  countf: int | None = None,
                                  filter_mz_mask: np.ndarray[bool] | None = None,
                                  draw_mz_borders: tuple[float, float] | None = None,
                                  y_axis: str | None = None,
                                  ppm_vmin: float | None = None,
                                  ppm_vmax: float | None = None,
                                  cmap: str | None = None,
                                  axes: plt.Axes | None = None) -> plt.Axes:
        """
        Draw the mass difference map: corrected vs uncorrected m/z (ppm).

        Every peak of ``feature_matrix`` is rendered as a coloured band along
        the m/z axis: the band spans the peak base extent
        (``left_pext_col`` → ``right_pext_col``) and its colour encodes the
        deviation (in ppm) between the uncorrected m/z (``uncor_col``) and the
        KDE-corrected ``mz`` column. The colour intensity is maximal at the
        uncorrected m/z position of the peak and falls off linearly towards the
        peak base edges (uniform transition to the background where there is no
        peak). Along the Y axis — a spectral characteristic (coordinates,
        ``spectra_ind`` or the feature-matrix index) — the colours are smoothed
        with a Gaussian so that neighbouring spectra blend smoothly. The bins
        of the KDE peak list (:func:`~pelmesha.utensils.mspeaks_KD`) are marked
        with a solid vertical line at the true m/z centre and dashed lines at
        the left/right bin edges.

        Parameters
        ----------
        feature_matrix : pd.DataFrame
            Feature matrix with at least the columns ``mz`` (corrected),
            ``left_pext_col``, ``right_pext_col`` and an uncorrected-m/z
            column.
        kde_mz : np.ndarray
            KDE m/z grid.
        kde_density : np.ndarray
            KDE density aligned with ``kde_mz``.
        pdf_fwhm_merge_factor : float, optional
            This factor controls the merging of bins that are produced after
            constructing the global probability density function (PDF) (default 0.85). 
            It addresses rare edge-case behavior in the algorithm where a single logical bin
            can be split into two adjacent bins due to numerical or discretization artifacts.
        uncor_col : str | None, optional
            Column holding the uncorrected m/z. When ``None`` the first column
            containing "mz" (except ``mz`` itself) is used.
        left_pext_col : str, optional
            Column with the left peak base m/z (default ``"PextL"``).
        right_pext_col : str, optional
            Column with the right peak base m/z (default ``"PextR"``).
        countf_rel : float | None, optional
            Relative frequency threshold for peak filtering.
        countf : int | None, optional
            Absolute frequency threshold for peak filtering.
        filter_mz_mask : np.ndarray[bool] | None, optional
            Precomputed boolean mask of rows to draw.
        draw_mz_borders : tuple[float, float] | None, optional
            m/z window to draw. Default ``None`` (full KDE range).
        y_axis : str | None, optional
            Column/index level used as the Y characteristic (e.g. coordinates
            ``"x"``/``"y"`` or ``"spectra_ind"``). When ``None``,
            ``spectra_ind`` is used if present, otherwise the feature-matrix
            row position.
        n_px : int, optional
            Number of pixels along the m/z axis (default 15000).
        ppm_vmin, ppm_vmax : float | None, optional
            ppm range mapped onto the colormap. When ``None`` a symmetric
            range based on the 98th percentile of |ppm| is used.
        cmap : str, optional
            Matplotlib colormap name (default ``"coolwarm"``).
        background_color : str | tuple, optional
            Background colour where no peak is present (default ``"white"``).
        draw_bin_borders : bool, optional
            Whether to draw the KDE peak bins: a vertical line at each true
            m/z centre and dashed lines at the left/right bin edges
            (default True).
        axes : plt.Axes | None, optional
            Axes to draw into; a new figure is created when ``None``.

        Returns
        -------
        plt.Axes
            The axes with the drawn mass difference map.
        """
        if feature_matrix is None or feature_matrix.empty:
            raise ValueError("feature_matrix is empty: nothing to draw")

        # def fm_col(name: str) -> pd.Series:
        #     return _feature_matrix_column(feature_matrix, name)

        # ------------------------- uncorrected m/z column -------------------------
        if uncor_col is None:
            probably_uncor_cols = [col for col in feature_matrix.columns
                                   if "mz" in str(col).lower() and col != "mz"]
            if not probably_uncor_cols:
                raise ValueError(
                    "Cannot find the uncorrected m/z column: pass `uncor_col` "
                    "explicitly (e.g. 'uncorrected_mz')"
                )
            uncor_col = probably_uncor_cols[0]
        mz = feature_matrix["mz"].astype(float).to_numpy()
        uncor = feature_matrix[uncor_col].astype(float).to_numpy()
        left_ext = feature_matrix[left_pext_col].astype(float).to_numpy()
        right_ext = feature_matrix[right_pext_col].astype(float).to_numpy()
        # Deviation in ppm of the uncorrected value from the corrected one.
        ppm = np.where(mz != 0, np.abs(uncor - mz) / mz * 1e6, np.nan)

        # ------------------------- optional frequency filtration -------------------------
        if filter_mz_mask is None:
            if countf is not None or countf_rel is not None:
                filter_mz_mask = _frequency_filtration(
                    feature_matrix["mz"], countf, countf_rel).to_numpy()
            else:
                filter_mz_mask = np.ones(len(feature_matrix), dtype=bool)
        else:
            filter_mz_mask = np.asarray(filter_mz_mask, dtype=bool)

        # ------------------------- m/z window & local KDE -------------------------
        if draw_mz_borders is None:
            draw_mz_borders = (float(np.min(kde_mz)), float(np.max(kde_mz)))
            local_kde_mz, local_kde_density = kde_mz, kde_density
        else:
            kde_borders_mask = (kde_mz >= draw_mz_borders[0]) & (kde_mz <= draw_mz_borders[1])
            local_kde_mz = kde_mz[kde_borders_mask]
            local_kde_density = kde_density[kde_borders_mask]
        mz_lo, mz_hi = float(draw_mz_borders[0]), float(draw_mz_borders[1])
        if not (np.isfinite(mz_lo) and np.isfinite(mz_hi) and mz_lo < mz_hi):
            raise ValueError(f"Invalid draw_mz_borders: {draw_mz_borders!r}")

        # ------------------------- KDE peak list with bin edges -------------------------
        true_mz, left_bin_edge, right_bin_edge, _  = mspeaks_KD(local_kde_mz, local_kde_density, pdf_fwhm_merge_factor = pdf_fwhm_merge_factor)

        # ------------------------- Y axis: spectral characteristic -------------------------
        y_axis = feature_matrix.index
        y_label = y_axis.names
        # if any(isinstance(y, tuple) for y in y_axis):
        #     y_axis = np.asaray([zip(y_label, idx) for idx in pd.unique(y_axis)])

        try:
            if isinstance(getattr(y_axis, "index", y_axis), pd.MultiIndex):
                y_inv, y_values = pd.factorize(y_axis, sort=True)
            else:
                y_values, y_inv = np.unique(y_axis.to_numpy(dtype=float),
                                            return_inverse=True)
            # y_row = y_inv.astype(np.intp)
            # n_y = int(y_values.max()) + 1

        except (TypeError, ValueError):

            y_inv, y_values = pd.factorize(y_axis, sort=True)
        # y_row = y_inv.astype(np.intp)
        y_row = np.asarray(y_inv, dtype=np.intp)
        n_y = int(y_row.max()) + 1
        # if n_y * n_px > 50_000_000:
        #     warnings.warn(
        #         f"The mass difference map raster is large ({n_y} x {n_px} pixels). "
        #         "Consider passing `y_axis='spectra_ind'`, a narrower "
        #         "`draw_mz_borders` or a smaller `n_px`."
        #     )

        # ------------------------- ppm scale & colormap -------------------------
        finite_ppm = ppm[np.isfinite(ppm)]
        if finite_ppm.size == 0:
            raise ValueError("No finite ppm values found in feature_matrix")

        ppm_vmin = 0
        ppm_vmax = float(np.percentile(np.abs(finite_ppm), 98))

        norm = Normalize(vmin=ppm_vmin, vmax=ppm_vmax)

        if cmap is None:
            cmap = LinearSegmentedColormap.from_list("white_dark_blue", ["#ffffff", "#222222"])
        colormap = plt.get_cmap(cmap)
        bg_rgb = np.asarray(to_rgb('#222222'), dtype=float)

        # ------------------------- select features to rasterize -------------------------
        sel = (
            filter_mz_mask
            & (left_ext < mz_hi)
            & (right_ext > mz_lo)
            & (left_ext < right_ext)
            & np.isfinite(ppm)
            & np.isfinite(left_ext)
            & np.isfinite(right_ext)
            & np.isfinite(mz)
            & np.isfinite(uncor)
        )
        
        # ------------------------- plotting -------------------------
        if axes is None:
            fig, axes = plt.subplots(figsize=(18, 9), dpi=600)
            axes.set_title(
            f"Mass difference map (uncorrected vs corrected m/z, ppm) - "
            f"range {mz_lo:.3f} - {mz_hi:.3f} m/z"
        )
        else:
            fig = axes.figure
        axes.set_facecolor('#222222')
        
        # y_lo, y_hi = 0.0, float(max(n_y, 1))
        # if y_axis is not None and np.issubdtype(np.asarray(y_values).dtype, np.number):
        #     y_lo, y_hi = float(y_values.min()), float(y_values.max())
        #     if abs(y_hi - y_lo) < 1e-12:
        #         y_lo -= 0.5
        #         y_hi += 0.5
        # axes.imshow(image, origin="lower", aspect="auto",
        #             extent=(mz_lo, mz_hi, 0, float(n_y)), interpolation="nearest", zorder=1)
        axes.set_xlim(mz_lo, mz_hi)
        # axes.set_ylim(y_lo, y_hi)
        axes.set_ylim(0, float(n_y))
        
        # if n_y <= 20000:
        step = max(1, n_y // 10)
        tick_rows = np.arange(0, n_y, step)
        axes.set_yticks(tick_rows + 0.5)
        def _ylab(v):
            """Format a y-axis label value for display."""
            if isinstance(v, (str, np.str_)):
                return v
            if isinstance(v, tuple):
                return " ".join(str(x) for x in v)
            try:
                return f"{v:g}"
            except (TypeError, ValueError):
                return str(v)
        axes.set_yticklabels([_ylab(y_values[i]) for i in tick_rows])
            # axes.set_yticklabels([f"{y_values[i]:g}" if not isinstance(y_values[i], (str, np.str_)) else y_values[i] for i in tick_rows])


        # Bins from the KDE peak list (peaklist_with_edges): a solid vertical
        # line at every true m/z centre and dashed lines at the bin edges.

        legend_handles = []
        legend_labels = []
        mz_cl = mz[filter_mz_mask]
        uncor_cl = uncor[filter_mz_mask]
        y_row_cl = y_row[filter_mz_mask]
        ppm_cl = ppm[filter_mz_mask]

        mz_f = mz[~filter_mz_mask]
        uncor_f = uncor[~filter_mz_mask]
        y_row_f = y_row[~filter_mz_mask]
        ppm_f = ppm[~filter_mz_mask]


        bin_idx = np.searchsorted(true_mz, mz_cl)
        axes.set_prop_cycle(None)
        for i, (t, le, re_) in enumerate(zip(true_mz, left_bin_edge, right_bin_edge)):
            mask_bin = (bin_idx == i)
        # for i, (t, le, re_) in enumerate(zip(true_mz, left_bin_edge, right_bin_edge)):
            color_cycle = axes._get_lines.get_next_color()
            # mask_bin = (mz_cl == t)

            if mask_bin.any():
                axes.scatter(uncor_cl[mask_bin], y_row_cl[mask_bin] + 0.5, edgecolors=color_cycle, linewidths=0.75, c=ppm_cl[mask_bin], cmap=colormap, alpha=0.6, norm=norm, s = 16)

            mask_bin = (mz_f == t)
            if mask_bin.any():
                axes.scatter(uncor_f[mask_bin], y_row_f[mask_bin] + 0.5, edgecolors="w", linewidths=0.5, c="k", s = 36, marker = "X")
            # Legend entry: the marker outline colour and the centre-line
            # colour are shared per bin and encode the true (corrected) m/z.
            bin_handle, = axes.plot([], [], color=color_cycle, lw=1.5, ls="-", alpha=0.7,
                                    marker="o", ms=6, mfc="none", mec=color_cycle, mew=1.2)
            legend_handles.append(bin_handle)
            legend_labels.append(f"Bin {i}: true m/z = {t:.4f}")
            lo_b, hi_b = max(le, mz_lo), min(re_, mz_hi)
            if lo_b >= hi_b:
                continue
            # if i % 2 == 0:
            #     axes.axvspan(lo_b, hi_b, color="grey", alpha=0.07, lw=0, zorder=2)
            # Left and right bin edges.
            axes.axvline(lo_b, color="w", lw=0.75, ls="--", alpha=0.45, zorder=3)
            axes.axvline(hi_b, color="w", lw=0.75, ls="--", alpha=0.45, zorder=3)

            # True (corrected) m/z centre of every bin.

            axes.axvline(t, color=color_cycle, lw=2, ls="-", alpha=0.5, zorder=3)
            axes.axvline(t, color="w", lw=0.5, ls="-", alpha=0.5, zorder=4)

        # Static legend entries: bin-edge lines and the ppm fill of markers.
        edge_handle, = axes.plot([], [], color="w", lw=0.75, ls="--", alpha=0.45)
        legend_handles.append(edge_handle)
        legend_labels.append("Left/right bin edges")
        fill_handle, = axes.plot([], [], marker="o", ms=6, mfc="grey", mec="none", ls="None")
        legend_handles.append(fill_handle)
        legend_labels.append("Marker fill: ppm deviation (colorbar)")

        axes.set_xlabel("m/z")
        axes.set_ylabel(" ".join(y_label) if y_label is not None else "Spectra")

        axes.minorticks_on()
        axes.legend(legend_handles, legend_labels, loc="upper left",
                    fontsize=8, framealpha=0.95)
        # ppm legend (colour scale).
        mappable = ScalarMappable(cmap=colormap, norm=norm)
        mappable.set_array([])
        cbar = fig.colorbar(mappable, ax=axes, pad=0.1, fraction=0.046,orientation='horizontal')
        cbar.set_label("Deviation of uncorrected m/z from corrected, ppm")
        cbar.ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))
        return axes


class AbsoluteFormatter(ticker.ScalarFormatter):
    """
    Matplotlib formatter that displays the absolute value of the tick.

    Subclasses :class:`matplotlib.ticker.ScalarFormatter` and renders the
    magnitude of each tick value, which is useful for symmetric density plots
    drawn around zero (e.g. mirrored probability densities).
    """
    def _set_format(self):
        """
        Set the tick format using the parent's logic.

        Called internally by matplotlib when configuring the formatter.
        """
        # This method is called internally to set up the format.
        super()._set_format()
        
    def __call__(self, x, pos=None):
        """
        Format the tick at position *pos* using ``abs(x)``.

        Parameters
        ----------
        x : float
            Tick value.
        pos : int | None, optional
            Tick position. Default ``None``.

        Returns
        -------
        str
            Formatted string for the absolute value of *x*.
        """
        # Main method: take abs(x) and pass it to the standard parent.
        return super().__call__(abs(x), pos)
    
class Pipeline:
    """
    Unified orchestrator for running MSI data processing.

    Wraps a :class:`DataSet` and runs the processing, peak picking, and KDE
    density-estimation steps using the pipeline functions stored in each
    source's per-ROI configs. Also builds feature matrices across the whole
    :class:`DataSet`.
    """
    def __init__(self,
                 dataset: DataSet):
        """
        Initialize a Pipeline for a dataset.

        Pipeline is a thin orchestrator that accepts a :class:`DataSet` and
        runs the processing, peak-picking, and KDE density-estimation steps
        using the per-ROI pipeline functions stored in each source's
        configuration.

        Parameters
        ----------
        dataset : DataSet
            The dataset whose sources are processed.

        Raises
        ------
        ValueError
            If *dataset* is not a :class:`DataSet`.
        """
        if isinstance(dataset, DataSet):
            self.ds = dataset
        else:
            raise ValueError(
                "Provide a DataSet object."
            )

    def process(self,
                sample_name: str | list[str] | None = None,
                allowed_indices: np.ndarray | None = None,
                allowed_coords: list[dict] | dict | None = None,
                free_cpus: int = 1,
                max_processing_batches_order: int = 3,
                max_secondary_pbars: int = 2, 
                draw: bool = False, 
                draw_mz_range: tuple[float, float] | None = None,
                draw_spectrum_idx: int | None = None,
                Ram_GB_limit: float = 2,
                h5chunk_size_MB: int = 1,
                dtypeconv: np.dtype | str | None = None):
        """
        Process the spectra of every ROI and write them to an HDF5 file.

        Streams the raw spectra through the processing pipeline and writes
        the processed intensities into ``<sample>_processed_spectra.hdf5``,
        one dataset per ROI. Continuous data are written as a common m/z
        scale plus an intensity matrix; discontinuous data require resampling
        before they can be written and are skipped with a warning. Finally,
        the per-ROI configs are saved to disk.

        Parameters
        ----------
        sample_name : str | list[str] | None, optional
            Sample name(s) to process. ``None`` processes all sources.
        allowed_indices : np.ndarray | None, optional
            Restrict processing to these ROI index segments (default None).
        allowed_coords : list[dict] | dict | None, optional
            Restrict processing to these coordinates (default None).
        free_cpus : int, optional
            Number of CPUs to leave free (default 1).
        max_processing_batches_order : int, optional
            Maximum number of batches buffered for processing (default 3).
        max_secondary_pbars : int, optional
            Maximum number of secondary progress bars (default 2).
        draw : bool, optional
            Whether to draw the processed spectra (default False).
        draw_mz_range : tuple[float, float] | None, optional
            m/z range used for drawing (default None).
        draw_spectrum_idx : int | None, optional
            Spectrum index used for drawing (default None).
        Ram_GB_limit : float, optional
            RAM limit in GB for batch processing (default 2).
        h5chunk_size_MB : int, optional
            HDF5 chunk size in MB (default 1).
        dtypeconv : np.dtype | str | None, optional
            Data type conversion (default None).
        """
        ds_samples = list(self.ds.sources.keys())
        if sample_name is None:
            sample_name = ds_samples
        else: 
            if isinstance(sample_name, str):
                sample_name = [sample_name]
            sample_name = list(dict.fromkeys(sample_name))
            missing = set(sample_name) - self.ds.sources.keys()
            if missing:
                warnings.warn(
                    f"Unknown sample_name(s): {sorted(missing)}. "
                    f"Available: {list(self.ds.sources.keys())}"
                )
        cpu_num = max(1, cpu_count() - free_cpus)
        
        main_pbar = tqdm(total=len(sample_name), desc="Samples progress", unit="sample")
        pbar_conf = ProgressConfig(max_secondary=max_secondary_pbars)
        mp_man = MultiProcessorManager(main_pbar, 
                                       cpu_num,
                                       max_processing_batches_order, 
                                       pbar_conf)
        mp_man.set_batching_thread(Pipeline._datasources_batcher,
                                   self.ds, 
                                   sample_name, 
                                   self._procfunc_wrapper,
                                   'process',
                                   cpu_num, 
                                   allowed_indices, 
                                   allowed_coords, 
                                   Ram_GB_limit, 
                                   dtypeconv)
        try:
            for file_id, roi,(loc_idxs, proc_intensity) in mp_man: # Getting results from the MultiProcessorManager by iter
                job = mp_man.jobs.get(file_id)
                if job is None:          # job already closed (close() from update())
                    continue
                part = job.parts[roi]
                job_meta = job.meta
                roi_meta = part.meta
                # Choose the hdf5 file to write to
                if job.writer is not None:
                    hdf5 = job.writer
                    datasource = job_meta['datasource']
                else: # if the file_id's writer to hdf5 file is not created, create a new hdf5 file
                    datasource = job_meta['datasource']
                    
                    hdf5_save_path = datasource._default_save_path("processed_spectra.hdf5")
                    if os.path.exists(hdf5_save_path):
                        os.remove(hdf5_save_path)
                    os.makedirs(os.path.dirname(hdf5_save_path), exist_ok=True)

                    job.writer = hdf5 = File(hdf5_save_path, "a")
                
                if roi not in hdf5.keys():
                    # spectra_count = Indexator(datasource.roi_metadata.loc[roi,"idxroi"]
                    gen_mz = roi_meta["mz"]
                    idxs = roi_meta["idxs"]
                    dots_num  = len(gen_mz)
                    loc_dtypeconv = roi_meta["dtypeconv"]
                    bytes_flsize = loc_dtypeconv.itemsize
                    chunk_size = int(max(1, np.ceil(h5chunk_size_MB*(1024**2)/(dots_num*bytes_flsize))))

                    hdf5.create_dataset(roi,(Indexator(idxs).count, dots_num), chunks=(chunk_size, dots_num), dtype=loc_dtypeconv)
                    hdf5.create_dataset(roi+"/mz", data = gen_mz, dtype = loc_dtypeconv)

                    mp_man.create_secondary_pbar(job_id=file_id, 
                                                 part_id=roi, 
                                                 desc=f"Sample name \"{datasource.sample_name}\" roi \"{roi}\"", 
                                                 unit='batches')           
                
                hdf5[roi]["int"][next(loc_idxs.__iter__()),:] = proc_intensity
                
                if mp_man.secondary_pbar_update(job_id=file_id, part_id=roi):
                    if mp_man.finish_part(file_id):
                        mp_man.release_job(file_id)
        finally:
            mp_man.close()

        if draw:
            if draw_max_sources is None:
                draw_max_sources = len(self.ds.sources)
            for n_source, (source_name, prepdata) in enumerate(self.ds.sources.items()):
                if n_source >= draw_max_sources:
                    break
                print(f"Datasource {source_name}")
                for roi in prepdata.roi_metadata.index:
                    Drawer(prepdata).draw_processed_data(roi, draw_mz_range, draw_spectrum_idx)

        

        #     with File(hdf5_save_path,"a") as hdf5:
        #         dots_num = len(gen_mz)
        #         hdf5.create_dataset(roi+"/int", (Indexator(roi_metadata.loc[roi,"idxroi"]).count, dots_num), chunks=(int(chunk_size_by_elements/dots_num), dots_num), dtype = dtypeconv)
        #         hdf5.create_dataset(roi+"/mz", data = gen_mz, dtype = dtypeconv)
                
        #         for loc_idxs, proc_intensity in processing_stream:
                
        #             hdf5[roi]["int"][next(loc_idxs.__iter__()),:] = proc_intensity
        #             # hdf5[roi]["int"][loc_idxs,:] = proc_intensity

        #     if draw:
        #         Drawer(self.prepdata).draw_processed_data(roi, draw_mz_range, draw_spectrum_idx)

        # self.prepdata.save()
        

    def peakpick(self,
                 sample_name: str | list[str] | None = None,
                 allowed_indices: np.ndarray | None = None,
                 allowed_coords: np.ndarray | None = None,
                 free_cpus: int = 1,
                 max_processing_batches_order: int = 3,
                 max_secondary_pbars: int = 2,
                 draw: bool = False,
                 draw_mz_range: tuple[float, float] | None = None,
                 draw_max_sources: int| None = 10,
                 draw_spectrum_idx: int | None = None,
                 Ram_GB_limit: float = 2,
                 h5chunk_size_MB: int = 10,
                 dtypeconv: np.dtype | str | None = None):
        """
        Run peak picking for the data source.

        Streams the raw spectra through the processing and peak-picking
        pipeline and writes the resulting peaklists (plus the column headers)
        into a per-ROI dataset of ``<sample>_peaklists.hdf5``.

        Parameters
        ----------
        sample_name : str | list[str] | None, optional
            Sample name(s) to process. ``None`` processes all sources.
        allowed_indices : np.ndarray | None, optional
            Restrict peak picking to these ROI index segments (default None).
        allowed_coords : np.ndarray | None, optional
            Restrict peak picking to these coordinates (default None).
        free_cpus : int, optional
            Number of CPUs to leave free (default 1).
        max_processing_batches_order : int, optional
            Maximum number of batches buffered for processing (default 3).
        max_secondary_pbars : int, optional
            Maximum number of secondary progress bars (default 2).
        draw : bool, optional
            Whether to draw the processed spectra after peak picking
            (default False).
        draw_mz_range : tuple[float, float] | None, optional
            m/z range for drawing (default None).
        draw_max_sources : int | None, optional
            Maximum number of sources to draw (default 10).
        draw_spectrum_idx : int | None, optional
            Spectrum index for drawing (default None).
        Ram_GB_limit : float, optional
            RAM limit in GB for batch processing (default 2).
        h5chunk_size_MB : int, optional
            HDF5 chunk size in MB (default 10).
        dtypeconv : numpy.dtype | str | None, optional
            Data type conversion for processing (default None).
        """
        ds_samples = list(self.ds.sources.keys())
        if sample_name is None:
            sample_name = ds_samples
        else: 
            if isinstance(sample_name, str):
                sample_name = [sample_name]
            sample_name = list(dict.fromkeys(sample_name))
            available = self.ds.sources.keys()
            missing = set(sample_name) - available
            if missing:
                warnings.warn(
                    f"Unknown sample_name(s): {sorted(missing)}. "
                    f"Available: {list(self.ds.sources.keys())}"
                )
            sample_name = [s for s in sample_name if s in available]

        cpu_num = max(1, cpu_count() - free_cpus)

        main_pbar = tqdm(total=len(sample_name), desc="Samples peakpicking", unit="sample")
        pbar_conf = ProgressConfig(max_secondary=max_secondary_pbars)
        mp_man = MultiProcessorManager(main_pbar, 
                                       cpu_num, 
                                       max_processing_batches_order,
                                       pbar_conf)
        mp_man.set_batching_thread(Pipeline._datasources_batcher,
                                   self.ds, 
                                   sample_name, 
                                   self._peakpick_wrapper,
                                   'peakpick',
                                   cpu_num, 
                                   allowed_indices, 
                                   allowed_coords, 
                                   Ram_GB_limit, 
                                   dtypeconv)
        try:
            for file_id, roi, peaklists in mp_man: # Getting results from the MultiProcessorManager by iter
                job = mp_man.jobs.get(file_id)
                if job is None:          # job already closed (close() from update())
                    continue
                if peaklists is None:    # Skipped ROI marker
                    if mp_man.finish_part(file_id):
                        mp_man.release_job(file_id)
                    continue
                part = job.parts[roi]
                job_meta = job.meta
                roi_meta = part.meta
                headers_list = roi_meta["headers"]
                jobs_sample_name = job_meta['sample_name']
                n_heads = len(headers_list)

                # Choose the hdf5 file to write to
                if job.writer is not None:
                    hdf5 = job.writer
                    
                else: # if the file_id's writer to hdf5 file is not created, create a new hdf5 file
                    hdf5_save_path = job_meta['hdf5_save_path']
                    if os.path.exists(hdf5_save_path):
                        os.remove(hdf5_save_path)
                    os.makedirs(os.path.dirname(hdf5_save_path), exist_ok=True)
                    peaks_density_path = job_meta['peaks_density_save_path']
                    if os.path.exists(peaks_density_path):
                        os.remove(peaks_density_path)
                    job.writer = hdf5 = File(hdf5_save_path, "a")
                
                if roi not in hdf5.keys():
                    loc_dtypeconv = roi_meta["dtypeconv"]
                    bytes_flsize = loc_dtypeconv.itemsize
                    chunk_size = int(max(1, np.ceil(h5chunk_size_MB*(1024**2)/(n_heads*bytes_flsize))))
                    hdf5.create_dataset(roi,(0, n_heads), maxshape = (None, n_heads), chunks=(chunk_size, n_heads), dtype=loc_dtypeconv)
                    hdf5[roi].attrs["Column headers"] = headers_list
                    mp_man.create_secondary_pbar(job_id=file_id, 
                                                 part_id=roi, 
                                                 desc=f"Sample name \"{jobs_sample_name}\" roi \"{roi}\"", 
                                                 unit='batches')           
                
                list_size = len(peaklists)
                if list_size != 0:    
                    hdf5[roi].resize((hdf5[roi].shape[0] + list_size, n_heads))
                    hdf5[roi][-list_size:,:] = peaklists
                
                if mp_man.secondary_pbar_update(job_id=file_id, part_id=roi):
                    if mp_man.finish_part(file_id):
                        mp_man.release_job(file_id)
        finally:
            mp_man.close()

        if draw:
            if draw_max_sources is None:
                draw_max_sources = len(self.ds.sources)
            for n_source, source_name in enumerate(sample_name):
                prepdata = self.ds.sources[source_name]
                if n_source >= draw_max_sources:
                    break
                print(f"Datasource {source_name}")
                for roi in prepdata.roi_metadata.index:
                    Drawer(prepdata).draw_processed_data(roi, draw_mz_range, draw_spectrum_idx)

            
    @staticmethod
    def _datasources_batcher(mp_man: MultiProcessorManager,
                            ds: DataSet,
                            sample_name: list[str],
                            process_wrapper: Callable,
                            process_wrapperType: ProcessType,
                            cpu_num: int = 1,
                            allowed_indices: list = None,
                            allowed_coords: list = None,
                            Ram_GB_limit: float = 2,
                            dtypeconv: np.dtype | str | None = None):
        """Producer that submits per-ROI processing jobs to the manager.

        Iterates over the selected samples/ROIs, registers a job for each
        source and enqueues batch partials that the manager executes (in
        parallel when ``cpu_num > 1``).

        Parameters
        ----------
        mp_man : MultiProcessorManager
            Manager that executes and tracks the batches.
        ds : DataSet
            Dataset containing the sources to process.
        sample_name : list of str
            Names of the samples to process.
        process_wrapper : Callable
            Function executed for each batch.
        process_wrapperType : ProcessType
            Selects the processing stage (e.g. ``"process"``, ``"peakpick"``).
        cpu_num : int, optional
            Number of CPUs available. Default ``1``.
        allowed_indices : list, optional
            Restrict processing to these ROI indices.
        allowed_coords : list, optional
            Restrict processing to these ROI coordinates.
        Ram_GB_limit : float, optional
            Soft RAM budget (GB) used to size batches. Default ``2``.
        dtypeconv : np.dtype or str, optional
            Target dtype for intensities; inferred per source when ``None``.
        """
        for sample, prepdata in ds.sources.items():

            datasource = prepdata._datasource
            if sample not in sample_name:
                continue
            
            if dtypeconv is None:
                source_dtypeconv = datasource.metadata.iloc[0]["dtype_raw"]
            else:
                source_dtypeconv = dtypeconv
            source_dtypeconv = np.dtype(source_dtypeconv)            
            roi_metadata = datasource.roi_metadata
            file_id = mp_man.get_id()

            mp_man.register_job(job_id = file_id,
                                n_parts = len(roi_metadata.index),
                                meta = {"hdf5_save_path": datasource._default_save_path("peaklists.hdf5"),
                                        "peaks_density_save_path": datasource._default_save_path("peaks_density.hdf5"),
                                        "sample_name": datasource.sample_name})
            
            for roi in roi_metadata.index:
                size_per_spec = None
                prepared_process_wrapper = partial(_run_with_file_ids, process_wrapper, (file_id, roi))
                idxs = Pipeline._filter_roi_segments(datasource,
                                                     roi,
                                                    allowed_indices = allowed_indices,
                                                    allowed_coords = allowed_coords,
                                                    log=mp_man.write)

                if idxs is not None and not isinstance(idxs, (int, np.integer)) and len(idxs) == 0:
                    mp_man.warn(f"Skipping sample {datasource.sample_name} ROI {roi}")
                    if not mp_man.batch_queue_put((_skipped_roi_marker, [(file_id, roi)])):
                        return
                    continue 
                if idxs is None:
                    idxs = roi_metadata.loc[roi,"idxroi"]


                mz, headers_list, partial_worker = Pipeline._prepare_roi_worker(prepdata, roi, 
                                                                                prepared_process_wrapper,
                                                                                process_wrapperType= process_wrapperType, # TODO слабое место - нужно как-то автоматизировать этот вопрос для универсальности батчера
                                                                                dtypeconv = source_dtypeconv)

                if isinstance(idxs, (int,np.integer)):
                    idxs_batches = np.asarray([idxs, idxs + 1])
                else:
                    if mz is not None:
                        size_per_spec = len(mz)
                    idxs_batches = datasource.split_idxs(idxs = idxs,
                                                            cpu_count=cpu_num, 
                                                            Ramcap_GB = Ram_GB_limit, 
                                                            size_per_spec = size_per_spec)
                meta = {"headers": headers_list, 
                       "dtypeconv": source_dtypeconv}
                if process_wrapperType == "process":
                    meta['mz'] = mz
                    meta['idxs'] = idxs
                mp_man.add_part(file_id, 
                                roi, 
                                len(idxs_batches), 
                                meta = meta)
                # mp_man._batch_queue.put((partial_worker, idxs_batches))
                if not mp_man.batch_queue_put((partial_worker, idxs_batches)):
                    return
            prepdata.save()
        mp_man.batch_queue_put(None)

    def estimate_peak_density_kde(self,
                                  sample_name: str | list[str] | None = None,
                                  free_cpus: int = 1,
                                  max_processing_batches_order: int = 3,
                                  max_secondary_pbars: int = 3,
                                  draw: bool = True,
                                  draw_borders: float = 1.5,
                                  draw_max_sources: int | None = 10):
        """
        Estimate the peak density using KDE.

        Computes the kernel density estimate over the peaklists of each ROI
        and writes the resulting m/z and density grids into
        ``<sample>_peaks_density.hdf5``. Optionally draws the density around
        a random peak.

        Parameters
        ----------
        sample_name : str | list[str] | None, optional
            Sample name(s) to process. ``None`` processes all sources.
        free_cpus : int, optional
            Number of CPUs to leave free (default 1).
        max_processing_batches_order : int, optional
            Maximum number of batches buffered for processing (default 3).
        max_secondary_pbars : int, optional
            Maximum number of secondary progress bars (default 3).
        draw : bool, optional
            Whether to draw the resulting peak densities (default True).
        draw_borders : float, optional
            m/z window (in m/z units) around the random peak used for
            drawing (default 1.5).
        draw_max_sources : int | None, optional
            Maximum number of sources to draw (default 10).

        Raises
        ------
        FileNotFoundError
            If the peaklists file does not exist; run :meth:`peakpick` first.
        """
        ds_samples = list(self.ds.sources.keys())
        if sample_name is None:
            sample_name = ds_samples
        else: 
            if isinstance(sample_name, str):
                sample_name = [sample_name]
            sample_name = list(dict.fromkeys(sample_name))
            available = self.ds.sources.keys()
            missing = set(sample_name) - available
            if missing:
                warnings.warn(
                    f"Unknown sample_name(s): {sorted(missing)}. "
                    f"Available: {list(self.ds.sources.keys())}"
                )
            sample_name = [s for s in sample_name if s in available]
        missing_peaklists = [
            name for name in sample_name
            if not os.path.exists(self.ds.sources[name].peaklists_path)
        ]
        if missing_peaklists:
            raise FileNotFoundError(
                "Peaklists are missing for: "
                f"{missing_peaklists}. Run peakpick() first."
            )
        
        cpu_num = max(1, cpu_count() - free_cpus)

        main_pbar = tqdm(total=len(sample_name), desc="Samples peak density estimates", unit="sample")
        pbar_conf = ProgressConfig(max_secondary=max_secondary_pbars)
        mp_man = MultiProcessorManager(main_pbar, 
                                       cpu_num, 
                                       max_processing_batches_order, 
                                       pbar_conf)
        mp_man.set_batching_thread(Pipeline._peaklists_batcher,
                                   self.ds,
                                   sample_name)
        X_buff = {}
        Y_buff = {}
        try:
            for file_id, roi, segment in mp_man:
                job = mp_man.jobs.get(file_id)
                jmeta = job.meta
                path = jmeta["peaks_density_save_path"]
                if job is None:
                    continue

                if job.writer is None:
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    if os.path.exists(path):
                        os.remove(path)
                    job.writer = File(path, "a")
                
                if segment is None: # Skipped ROI marker
                    job.writer.create_dataset(f"{roi}/mz", data=np.array([]))
                    job.writer.create_dataset(f"{roi}/peaks_density", data=np.array([]))
                    if mp_man.finish_part(file_id):
                        mp_man.release_job(file_id)
                    continue

                part = job.parts[roi]
                if part is None:
                    continue

                if part.pbar is None:
                    mp_man.create_secondary_pbar(
                        file_id, roi,
                        desc=f"{jmeta['sample_name']} roi {roi} KDE",
                        unit="segments",
                    )
                key = (file_id, roi)
                X_buff.setdefault(key, {})
                Y_buff.setdefault(key, {})
                n = len(X_buff[key])
                X_buff[key][n], Y_buff[key][n] = segment
                if mp_man.secondary_pbar_update(file_id, roi):
                    X, Y = _merge_kde_segments(X_buff.pop(key), Y_buff.pop(key))
                    job.writer.create_dataset(f"{roi}/mz", data=X)
                    job.writer.create_dataset(f"{roi}/peaks_density", data=Y)

                    if mp_man.finish_part(file_id):
                        self.ds.sources[jmeta['sample_name']].dump_kde_configs()
                        mp_man.release_job(file_id)
        finally:
            mp_man.close()
        
        if draw:
            if draw_max_sources is None:
                draw_max_sources = len(self.ds.sources)
            for n_source, source_name in enumerate(sample_name):
                prepdata = self.ds.sources[source_name]
                if n_source >= draw_max_sources:
                    break
                print(f"Drawing peak density for {source_name}")
                for roi in prepdata.rois:
                    Drawer(prepdata).draw_peak_density(roi, draw_borders)        
    
    @staticmethod
    def _peaklists_batcher(mp_man: MultiProcessorManager,
                            ds: DataSet,
                            sample_name: list[str]):
        """Producer that submits KDE peak-density jobs to the manager.

        For every ROI of the selected samples it prepares the KDE segments and
        enqueues partials that compute the peak probability distribution.

        Parameters
        ----------
        mp_man : MultiProcessorManager
            Manager that executes and tracks the batches.
        ds : DataSet
            Dataset containing the sources to process.
        sample_name : list of str
            Names of the samples to process.
        """
        for sample, prepdata in ds.sources.items():

            datasource = prepdata._datasource
            if sample not in sample_name:
                continue
            roi_metadata = datasource.roi_metadata
            file_id = mp_man.get_id()
            mp_man.register_job(job_id = file_id,
                    n_parts = len(prepdata.rois),
                    meta = {"peaks_density_save_path": datasource._default_save_path("peaks_density.hdf5"),
                            "sample_name": datasource.sample_name})
            for roi in prepdata.rois:
                prepared_segment_probability_distribution = partial(_run_with_file_ids, segment_probability_distribution, (file_id, roi))
                roi_kde_configs = prepdata.roi_kde_configs[roi]
                KDE_func = _get_kde_func(roi_kde_configs.KDE_algo)
                KD_kernel = roi_kde_configs.KD_kernel

                discret_coeffs = roi_metadata.loc[roi,"discret_coeffs"]
                peaklists = datasource.peaklists(roi)
                
                if peaklists.empty:
                    mp_man.warn(f"Peaks list is empty for sample {datasource.sample_name} ROI {roi}")
                    if not mp_man.batch_queue_put((_skipped_roi_marker, [(file_id, roi)])):
                        return
                    continue

                segments = _prepare_kde_segments(peaklists, 
                                                 discret_coeffs,
                                                 KD_bandwidth=roi_kde_configs.KD_bandwidth, 
                                                 bwc=roi_kde_configs.bwc,
                                                 account_mzscale=roi_kde_configs.account_mzscale,
                                                 split_mz_min=roi_kde_configs.split_mz_min,
                                                 split_peaks_min=roi_kde_configs.split_peaks_min)
                if not segments:
                    mp_man.warn(f"No KDE segments for {datasource.sample_name} ROI {roi}")
                    mp_man.add_part(file_id, roi, 0)
                    if not mp_man.batch_queue_put((_skipped_roi_marker, [(file_id, roi)])):
                        return
                    continue
                
                mp_man.add_part(file_id, 
                                roi, 
                                len(segments))
                partial_worker = partial(prepared_segment_probability_distribution, KDE_func, KD_kernel, discret_coeffs)
                if not mp_man.batch_queue_put((partial_worker, segments)):
                    return
            prepdata.dump_kde_configs()
        mp_man.batch_queue_put(None)

    @staticmethod
    def feature_matrix(dataset: DataSet,
                       samples: list[str] | None = None,
                        rois: str | list[str] | None = None,
                        sample_rois_map: dict[str, list[str]] | None = None,
                        countf: int = 10,
                        countf_rel: float | None = None,
                        pdf_fwhm_merge_factor: float = 0.85,
                        duplicates_drop: bool = True,
                        pivot_values: str | list[str] | None = None,  # 'Intensity', ['Intensity', 'Area']
                        fill_values = 0.0,
                        free_cpus: int = 1,
                        save_path: str = None,
                        save_binning_rule: bool = True,
                        binning_rule_save_path: str | None = None,
                        draw_borders: float | tuple | list = 2.5,
                        draw: bool = True,
                        show_stats: bool = True,
                        local_roi_idx: bool = False,
                        merge_with_coords: bool = False) -> pd.DataFrame:
        """
        Build the feature matrix across all sources of a DataSet.

        Aggregates the peaklists of the requested samples/ROIs, applies the
        combined KDE m/z correction, optionally filters by occurrence count,
        merges duplicates into consensus peaks, and optionally pivots and
        saves the result (optionally together with coordinates).

        Parameters
        ----------
        dataset : DataSet
            The dataset whose sources are aggregated.
        samples : list[str] | None, optional
            Sample name(s) to aggregate. ``None`` includes all samples.
        rois : str | list[str] | None, optional
            ROI name(s) to aggregate. ``None`` includes all ROIs.
        sample_rois_map : dict[str, list[str]] | None, optional
            Explicit mapping of ``{sample_name: [roi_name, ...]}``. When
            provided it takes precedence over *samples* and *rois*.
        countf : int, optional
            Minimum absolute occurrence count for a peak to be kept
            (default 10).
        countf_rel : float | None, optional
            Minimum relative occurrence count (fraction of spectra) for a
            peak to be kept. Default ``None``.
        pdf_fwhm_merge_factor : float, optional
            This factor controls the merging of bins that are produced after
            constructing the global probability density function (PDF) (default 0.85). 
            It addresses rare edge-case behavior in the algorithm where a single logical bin
            can be split into two adjacent bins due to numerical or discretization artifacts.
        duplicates_drop : bool, optional
            Whether to merge duplicate peaks into consensus peaks
            (default True).
        pivot_values : str | list[str] | None, optional
            Column(s) to pivot on, e.g. ``'Intensity'``. Default ``None``.
        fill_values : float, optional
            Value used to fill missing cells when pivoting (default 0.0).
        free_cpus : int, optional
            Number of CPUs to leave free (default 1).
        save_path : str | None, optional
            Path to save the feature matrix as Parquet (default None).
            Alongside it, when coordinates are not merged into the matrix,
            ``<dataset_stem>_coordinates.parquet`` is saved containing only
            the rows present in the final dataset.
        save_binning_rule : bool, optional
            Whether to save the binning-rule table (``peak_mz``,
            ``bin_left_edge``, ``bin_right_edge``, ``pdf_y``) next to the
            feature matrix file (default True). Only applies when
            ``save_path`` is given.
        binning_rule_save_path : str | None, optional
            Explicit path for the binning-rule table. When ``None``, it is
            derived from ``save_path`` as
            ``<dataset_stem>_binning_rule.parquet`` in the same directory
            (default None).
        draw_borders : float | tuple | list, optional
            m/z window(s) used when drawing the correction results: a scalar
            width around a random filtered peak, a single ``(low_border, high_border)`` pair,
            or a sequence of ``(low_border, high_border)`` pairs drawn one after another from
            the same source data (default 2.5).
        draw : bool, optional
            Whether to draw the m/z correction verification plot
            (default True).
        show_stats : bool, optional
            Whether to show the statistics of the m/z correction
            (default True).
        local_roi_idx : bool, optional
            Whether to use local (per-ROI) spectrum indices (default False).
        merge_with_coords : bool, optional
            Whether to merge the coordinates into the feature matrix
            (default False).

        Returns
        -------
        pandas.DataFrame
            The aggregated (and optionally pivoted) feature matrix.

        Raises
        ------
        FileNotFoundError
            If peaklists or peaks-density files are missing; run
            :meth:`peakpick` and :meth:`estimate_peak_density_kde` first.
        """
        # Get the combined probability density of the peaks.
        kde_mz_list = []
        kde_density_list = []
        cpu_num = cpu_count() - free_cpus
        datasources = dataset.sources
        sample_rois_map = dataset._resolve_sample_rois_map(samples, rois, sample_rois_map)

        for sample, rois in sample_rois_map.items():
            datasource = datasources[sample]
            if os.path.exists(datasource.peaks_density_path):
                with File(datasource.peaks_density_path, 'r') as f:
                    for roi in rois: 
                        roi_kde_mz = f[roi]['mz'][:]
                        if roi_kde_mz.size == 0:
                            continue
                        kde_mz_list.append(roi_kde_mz)
                        kde_density_list.append( normalize( f[roi]['peaks_density'][:].reshape(1, -1), norm='l1').squeeze() )
            else:
                raise FileNotFoundError(f"Peaks density file {datasource.peaks_density_path} does not exist.\nPlease run `estimate_peak_density_kde` method first")

        kde_mz, kde_density = _summerize_kde_mz(kde_mz_list, kde_density_list)

        # Correcting peaks m/z values in the dataset
        multiindex_keys = []
        feature_matrix = []
        for sample, rois in sample_rois_map.items():
            datasource = datasources[sample]
            
            if os.path.exists(datasource.peaklists_path):
                for roi in rois:
                    multiindex_keys.append((sample, roi))
                    peaklists = datasource.peaklists(roi).set_index('spectra_ind',drop = True)
                    if local_roi_idx:
                        idx_map = Indexator(datasource.roi_metadata.loc[roi, 'idxroi'])
                        idx_map = dict(zip(idx_map,range(idx_map.count)))
                        peaklists.index = peaklists.index.map(idx_map)
                    feature_matrix.append(peaklists)
            else:
                raise FileNotFoundError(f"Peaklists file {datasource.peaklists_path} does not exist.\nPlease run `peakpick` method first")
        nunique_stats = []
        feature_matrix = pd.concat(feature_matrix, keys=multiindex_keys, names = ['sample', 'roi'])
        if draw:
            feature_matrix['uncorrected_mz'] = feature_matrix['mz'].copy()

        if show_stats:
            nunique_stats.append(_nunique_summary(feature_matrix['mz'].droplevel('spectra_ind'),'before correction'))

        _save_binning_rule = bool(((save_path is not None) and save_binning_rule) or (binning_rule_save_path is not None))

        feature_matrix = apply_kde_mzcorrection(feature_matrix,
                                                kde_mz,
                                                kde_density,
                                                pdf_fwhm_merge_factor,
                                                cpu_num,
                                                return_binning_rule=_save_binning_rule)
        if _save_binning_rule:
            feature_matrix, binning_rule = feature_matrix
            
        if show_stats:
            nunique_stats.append(_nunique_summary(feature_matrix['mz'].droplevel('spectra_ind'),'after correction'))

        # Duplicates manipulations
        # Counting duplicates
        if show_stats:
            dupl_stats = _consensus_peaks_summary(feature_matrix['mz'])
        # Merging duplicates and create consensus peaks

        # Peaks filtration
        if countf or countf_rel:
            filter_bool = _frequency_filtration(feature_matrix['mz'], countf, countf_rel)
            if show_stats:
                nunique_stats.append(_nunique_summary(feature_matrix['mz'].loc[filter_bool].droplevel('spectra_ind'),'after filtration'))
                # Duplicates recounting with merging
                dupl_stats_filtration = _consensus_peaks_summary(feature_matrix['mz'].loc[filter_bool])
                all_columns = dupl_stats.columns.union(dupl_stats_filtration.columns)
                dupl_stats = dupl_stats.reindex(columns=all_columns, fill_value=0)
                dupl_stats_filtration = dupl_stats_filtration.reindex(columns=all_columns, fill_value=0)
                dupl_stats = pd.concat([dupl_stats, dupl_stats_filtration],axis=1, keys=["before filtration", "after filtration"])
        
        else:
            # No frequency filtration requested: keep every row. The mask is
            # reused below (stats/draw) and right after the draw block.
            filter_bool = np.ones(len(feature_matrix), dtype=bool)

        if draw:

            peaks_num = filter_bool.sum()
            if peaks_num > 0:
                # ------------------------------------------------------------------
                # Normalize `draw_borders` into a list of (mz_lo, mz_hi) windows:
                #   * a scalar                 -> one window around a random peak;
                #   * (lo, hi) pair of numbers -> a single explicit window;
                #   * [(lo, hi), ...]          -> several windows drawn one after
                #                                another from the same source data.
                # ------------------------------------------------------------------
                borders_kind = 'peak' if isinstance(draw_borders, numbers.Number) else 'pairs'
                if borders_kind == 'pairs':
                    if (isinstance(draw_borders, (tuple, list))
                            and len(draw_borders) == 2
                            and all(isinstance(b, numbers.Number) for b in draw_borders)):
                        draw_borders_list = [tuple(map(float, draw_borders))]
                    elif (isinstance(draw_borders, (tuple, list)) and draw_borders
                          and all(isinstance(b, (tuple, list)) and len(b) == 2
                                  and all(isinstance(x, numbers.Number) for x in b)
                                  for b in draw_borders)):
                        draw_borders_list = [tuple(map(float, b)) for b in draw_borders]
                    else:
                        raise ValueError(
                            f"Invalid draw_borders={draw_borders!r} (expected a scalar, "
                            "a tuple/list of length 2, or a sequence of tuples/lists "
                            "of length 2)"
                        )

                # Randomizer: pick a random sample and ROI once; every window below
                # is drawn from the very same source data (feature_matrix/kde/filter).
                rand_ds_name_list = set(feature_matrix[filter_bool].index.get_level_values(0)) & set(sample_rois_map.keys())
                rand_ds_name = np.random.choice(list(rand_ds_name_list))
                rand_ds = datasources[rand_ds_name]

                sample_rois = list(sample_rois_map[rand_ds_name])
                rand_roi = np.random.choice(sample_rois)

                roi_filtered = feature_matrix[filter_bool].sort_index().loc[(rand_ds_name, rand_roi)]
                if roi_filtered.empty:
                    raise ValueError(
                        f"No filtered peaks for sample={rand_ds_name!r}, roi={rand_roi!r}; "
                        "cannot draw a random peak"
                    )

                # Scalar case: centre the window on a random peak that is guaranteed
                # to exist within the selected ROI's filtered data, so the later m/z
                # query can never run empty (fixes ValueError: high <= 0 from randint(0, 0)).
                if borders_kind == 'peak':
                    rand_num = np.random.randint(0, roi_filtered.shape[0])
                    peak_mz = float(roi_filtered['mz'].values[rand_num])
                    draw_borders_list = [(peak_mz - draw_borders, peak_mz + draw_borders)]

                # Pre-sort once and reuse for every window instead of re-sorting
                # inside each spectrum query.
                feature_matrix_sorted = feature_matrix.sort_index()

                def _spectrum_candidates(roi_name):
                    """Return candidate spectrum indices for *roi_name*.

                    When drawing a specific peak, only spectra containing that
                    m/z are returned; otherwise every spectrum of the ROI is a
                    candidate.
                    """
                    roi_matrix = feature_matrix_sorted.loc[(rand_ds_name, roi_name)]
                    if borders_kind == 'peak':
                        mask = roi_matrix['mz'] == peak_mz
                        return roi_matrix.index[mask].get_level_values('spectra_ind').tolist()
                    return roi_matrix.index.get_level_values('spectra_ind').tolist()

                # Spectrum holding the chosen peak (scalar case) or any spectrum of
                # the ROI; fall back to other ROIs of the sample when none exists.
                spec_candidates = _spectrum_candidates(rand_roi)
                while not spec_candidates and sample_rois:
                    sample_rois.remove(rand_roi)
                    rand_roi = np.random.choice(sample_rois)
                    spec_candidates = _spectrum_candidates(rand_roi)
                if not spec_candidates:
                    raise ValueError(
                        f"No spectra found for sample={rand_ds_name!r} with "
                        f"draw_borders={draw_borders!r}"
                    )
                rand_spec = np.random.choice(spec_candidates)
                # feature_matrix stores LOCAL (per-ROI) spectrum indices when
                # local_roi_idx=True, but audit_processing/_draw_raw expect GLOBAL
                # indices; convert back so the drawn spectra match the labeled ROI.
                if local_roi_idx:
                    idx_map = Indexator(rand_ds.roi_metadata.loc[rand_roi, 'idxroi'])
                    local_to_global = dict(zip(range(idx_map.count), idx_map))
                    rand_spec = local_to_global[rand_spec]

                # ------------------- draw every m/z window sequentially -------------------
                for mz_borders in draw_borders_list:
                    fig, (axes_prob, axes_diff) = plt.subplots(2, 1, sharex=True, figsize=(25, 16))
                    axes_prob = Drawer.draw_mzcorrection(
                        feature_matrix, kde_mz, kde_density,
                        draw_mz_borders=mz_borders, countf_rel=countf_rel, countf=countf,
                        filter_mz_mask=filter_bool, flipped_kde_density=True, axes=axes_prob,
                    )
                    graphs, leg = axes_prob.get_legend_handles_labels()
                    axes_spectrum = axes_prob.twinx()
                    axes_spectrum.set_ylabel("Intensity")

                    mean_mz, mean_intens = rand_ds.get_mean_spectrum(rand_roi, mz_range=mz_borders)
                    if len(mean_mz) == 0:
                        # No raw peaks inside this m/z window (rare for randomly
                        # chosen windows): nothing meaningful to overlay, skip it.
                        plt.close(fig)
                        continue
                    axes_spectrum.plot(mean_mz, mean_intens, color="r", alpha=0.85)

                    # First-axis legend: create it BEFORE the spectra legend so the
                    # later axes.legend() calls (mean spectrum + _draw) do not remove
                    # it, and pin it to a high z-order so it renders on top of data.
                    legend1 = axes_spectrum.legend(graphs, leg, loc='upper left', framealpha=0.95)
                    legend1.set_zorder(10)
                    axes_spectrum.add_artist(legend1)

                    axes_spectrum.legend([f'Mean spectrum. Sample: {rand_ds_name}, ROI: {rand_roi}'], loc='upper right')
                    Drawer(rand_ds).audit_processing(
                        rand_roi, mz_borders, rand_spec, axes=axes_spectrum,
                        configs_path=rand_ds.configs_path,
                    )
                    ylim_min, ylim_max = axes_spectrum.get_ylim()
                    limit = max(abs(ylim_min), abs(ylim_max))
                    axes_spectrum.set_ylim((-limit, limit))
                    legend2 = axes_spectrum.get_legend()
                    legend2.get_texts()[1].set_text(f'Raw mass spectrum. Sample: {rand_ds_name}, ROI: {rand_roi}, N{rand_spec}')
                    legend2.get_texts()[2].set_text(f'Processed mass spectrum. Sample: {rand_ds_name}, ROI: {rand_roi}, N{rand_spec}')
                    if legend2 is not None:
                        legend2.set_zorder(10)

                    Drawer._draw_mass_difference_map(
                        feature_matrix,
                        kde_mz=kde_mz,
                        kde_density=kde_density,
                        uncor_col='uncorrected_mz',
                        filter_mz_mask=filter_bool,
                        draw_mz_borders=mz_borders,
                        axes=axes_diff,
                        pdf_fwhm_merge_factor=pdf_fwhm_merge_factor,
                    )
                    fig.subplots_adjust(hspace=0)
                    plt.setp(axes_prob.get_xticklabels(), visible=False)
                    plt.show()

            else:
                print(f"No peaks after filtration with countf_rel={countf_rel} and countf={countf}")
            # axes_diff = plt.subplot(2, 1, 2, sharex=axes_prob)


        feature_matrix = feature_matrix[filter_bool]
        if duplicates_drop:
            feature_matrix = _consensing_peaks(feature_matrix)
        if show_stats:
            nunique_stats = pd.concat(nunique_stats, axis=1)
            nunique_stats.columns =  pd.MultiIndex.from_tuples( [('Number of unique peaks', c, '') for c in nunique_stats.columns] )
            dupl_stats.columns =  pd.MultiIndex.from_tuples( [('Number of unique consensus peaks', *c) for c in dupl_stats.columns] )
            show_df(pd.concat([nunique_stats, dupl_stats], axis=1), 'Peaks statistics')
 
  
        if pivot_values is not None:
            feature_matrix = feature_matrix.pivot_table(index= [name for name in feature_matrix.index.names if name is not None], 
                                                        columns='mz', 
                                                        values=pivot_values, 
                                                        fill_value = fill_values)
        if save_path or merge_with_coords: 
            coords = dataset.coordinates(sample_rois_map=sample_rois_map, local_roi_idx=local_roi_idx)
        if merge_with_coords:
            nlevels = feature_matrix.columns.nlevels
            if nlevels != 1:
                base_cols = coords.columns.get_level_values(0)
                n_cols = len(base_cols)
                empty_layers = [[""]*n_cols] * (nlevels - 2)
                coords.columns = pd.MultiIndex.from_arrays([['Coordinates'] * n_cols, *empty_layers, base_cols])

            feature_matrix = feature_matrix.merge(coords, left_index=True, right_index=True)

        if save_path is not None:
            save_path = os.path.abspath(save_path)
            dirpath = os.path.dirname(save_path)
            os.makedirs(dirpath, exist_ok=True)
            file_name = os.path.splitext(os.path.basename(save_path))[0]
            if not save_path.endswith('.parquet'):
                save_path += '.parquet'
            feature_matrix.to_parquet(save_path)
            if not merge_with_coords:
                coords = coords.loc[coords.index.isin(feature_matrix.index)]
                coords.to_parquet(os.path.join(dirpath, file_name + '_coordinates.parquet'))

            if _save_binning_rule:
                if binning_rule_save_path is None:
                    binning_rule_save_path = os.path.join(dirpath,
                                                          file_name + '_binning_rule.parquet')
                else:
                    binning_rule_save_path = os.path.abspath(binning_rule_save_path)
                    if not binning_rule_save_path.endswith('.parquet'):
                        binning_rule_save_path += '.parquet'
                br_dirpath = os.path.dirname(binning_rule_save_path)
                if br_dirpath:
                    os.makedirs(br_dirpath, exist_ok=True)
                # Keep only the bins whose peak centres correspond exactly to
                # the columns of the final feature matrix (the countf /
                # countf_rel frequency filtration has already been applied).
                # This makes the rule reusable for mapping new data into the
                # same feature set without creating new features.
                if pivot_values is not None:
                    if feature_matrix.columns.nlevels > 1:
                        final_mz_values = feature_matrix.columns.get_level_values('mz').dropna().unique()
                    else:
                        final_mz_values = feature_matrix.columns.dropna().unique()
                else:
                    final_mz_values = feature_matrix['mz'].dropna().unique()
                binning_rule = binning_rule[binning_rule['peak_mz'].isin(final_mz_values)]
                binning_rule = binning_rule.sort_values('peak_mz').reset_index(drop=True)
                binning_rule.to_parquet(binning_rule_save_path)
                print(f"Binning rule table saved to {binning_rule_save_path}")
                
            with open(os.path.join(dirpath, file_name + '_aggregation_configs.yaml'), 'w', encoding='utf-8') as f:
                sample_dict = {}
                for sample, roi in multiindex_keys:
                    sample_dict[sample] = sample_dict.get(sample, []) + [roi]
                yaml.dump({'samples': sample_dict,
                           'countf': countf, 
                           'countf_rel': countf_rel, 
                           'duplicates_drop': duplicates_drop, 
                           'pivoting values': pivot_values, 
                           'fill values on pivoting': fill_values, 
                           'merge_with_coords': merge_with_coords, 
                           'local_roi_idx': local_roi_idx,
                           'pdf_fwhm_merge_factor': pdf_fwhm_merge_factor}, f, allow_unicode=True, sort_keys=False)
        # if draw:
        #     draw_mz_borders = (peak_mz - draw_borders, peak_mz + draw_borders)
            # Drawer._draw_datasets_mzcorrection(dataset, kde_mz, kde_density, sample_rois_map = sample_rois_map, draw_mz_borders = draw_mz_borders, countf_rel=countf_rel, countf=countf, duplicates_drop=duplicates_drop, cpu_num=cpu_num)

            
        return feature_matrix
    
    def _filter_roi_segments(datasource: DataSource,
                             roi: str,
                             allowed_indices: np.ndarray | None = None,
                             allowed_coords: list[dict]| dict | None = None,
                             log: Callable[[str], None] | None = None):
        """
        Filter the ROI segments to only include those that are allowed.

        Parameters
        ----------
        datasource : DataSource
            The data source whose ROI segments are filtered.
        roi : str
            ROI name to filter.
        allowed_indices : np.ndarray | None, optional
            The indices of the allowed ROI segments.
        allowed_coords : list[dict] | dict | None, optional
            The coordinates of the allowed ROI segments.
        log : Callable[[str], None] | None, optional
            Logger used for progress/notice messages. When ``None``, messages
            are printed.

        Returns
        -------
        np.ndarray or list or None
            The filtered ROI index segments, an empty list when nothing is
            allowed, or ``None`` when no filtering was requested.
        """
        # datasource = self._datasource
        roi_metadata = datasource.roi_metadata

        def _emit(message: str) -> None:
            """Emit *message* through the caller's logger, or ``print`` if absent."""
            # Prefer the caller's logger so active progress bars are not broken;
            # fall back to a plain print when no logger was supplied.
            if log is not None:
                log(message)
            else:
                print(message)

        idxs = None
        
        if allowed_indices is not None or allowed_coords is not None:
            idxs = roi_metadata.loc[roi,"idxroi"]
            total_spectra = Indexator(idxs).count
            if allowed_indices is not None:
                new_idxs = []
                for seg_start, seg_end in idxs:
                    for allowed_start, allowed_end in allowed_indices:
                        intersect_start = max(seg_start, allowed_start)
                        intersect_end = min(seg_end, allowed_end)
                        if intersect_start < intersect_end:
                            new_idxs.append((intersect_start, intersect_end))
                if not new_idxs:
                    _emit(f"No allowed indices for ROI {roi}. Returning empty list.")
                    return []
                else:
                    idxs = new_idxs
            
            if allowed_coords is not None:
                extract = None
                if isinstance(allowed_coords, dict):
                    extract = allowed_coords.keys()
                    allowed_coords = [allowed_coords]
                coords = datasource.get_coords(idxs = idxs, extract = extract)

                new_idxs = set()
                for allowed_coords_rect in allowed_coords:
                    loc_coords = coords.copy()
                    for coord_name, coord_values in allowed_coords_rect.items():
                        coords_array = loc_coords[coord_name].values
                        loc_coords_bool = np.logical_or.reduce([
                            (coords_array >= seg[0]) & (coords_array <= seg[1]) 
                            for seg in coord_values
                        ])
                        loc_coords = loc_coords.loc[loc_coords_bool]
                    new_idxs.update(loc_coords.index)
                if not new_idxs:
                    _emit(f"No allowed coordinates for ROI {roi}. Returning empty list.")
                    return []
                idxs = np.asarray(_index_to_segment(sorted(new_idxs)))
            _emit(f"Sample {datasource.sample_name} ROI {roi}: {total_spectra} → {Indexator(idxs).count} spectra (after coordinate/index filtering)")
        return idxs

    @staticmethod
    def _procfunc_wrapper(idxs: Indexator | SliceIndexator | tuple| np.ndarray,
                          datasource: "DataSource",
                          configs: "dict | Configs | PipelineConfigurator",
                          dtypeconv: np.dtype | None = None,
                          **internal_configs
                          ):
        """
        Worker that processes a batch of spectra for :meth:`process`.

        Streams the spectra in *idxs*, applies the configured process
        function to each one, and returns the local row indices together with
        the stacked processed intensities.

        Parameters
        ----------
        idxs : Indexator | SliceIndexator | tuple | numpy.ndarray
            Global spectrum indices of the batch.
        datasource : DataSource
            The data source to read spectra from.
        configs : dict | Configs | PipelineConfigurator
            Per-step processing configs.
        dtypeconv : numpy.dtype | None, optional
            Data type conversion. Default ``None``.
        **internal_configs
            Internal per-step configs and the process pipeline function.

        Returns
        -------
        tuple
            ``(local_row_indices, processed_intensity_matrix)``.
        """
        process_function = internal_configs.pop("process_pipeline")
        internal_process_configs = internal_configs['process']

        row_idxs = SliceIndexator(datasource._get_local_roi_idx(idxs))
        processed_spectra: list[np.ndarray] = [None] * row_idxs.count
        batch_iter = datasource.get_spectra_stream(Indexator(idxs))
        for n, (_mz, raw_intensity) in enumerate(batch_iter):
            _, proc_intensity = process_function(_mz, np.asarray(raw_intensity, dtype=dtypeconv), configs, **internal_process_configs)
            processed_spectra[n] = proc_intensity
        return row_idxs, np.vstack(processed_spectra)
    
    @staticmethod
    def _peakpick_wrapper(idxs: Indexator | SliceIndexator | tuple| np.ndarray,
                          datasource: "DataSource",
                          configs: "dict | Configs | PipelineConfigurator",
                          dtypeconv: np.dtype | None = None,
                          **internal_configs
                          ):
        """
        Worker that processes and peak-picks a batch of spectra.

        Streams the spectra in *idxs*, applies the process function and then
        the peak-picking function to each one, and returns the stacked peak
        list for the batch.

        Parameters
        ----------
        idxs : Indexator | SliceIndexator | tuple | numpy.ndarray
            Global spectrum indices of the batch.
        datasource : DataSource
            The data source to read spectra from.
        configs : dict | Configs | PipelineConfigurator
            Per-step processing and peak-picking configs.
        dtypeconv : numpy.dtype | None, optional
            Data type conversion. Default ``None``.
        **internal_configs
            Internal per-step configs and the pipeline functions.

        Returns
        -------
        numpy.ndarray
            The stacked peaklist for the batch.
        """
        
        process_function = internal_configs.pop("process_pipeline")
        peakpick_function = internal_configs.pop("peakpick_function")
        proc_configs = configs['process']
        internal_proc_configs = internal_configs['process']
        peakpick_configs = configs['peakpick']
        internal_peakpick_configs = internal_configs['peakpick']

        peaklists = {}
        idxs_list = list(Indexator(idxs))
        batch_iter = datasource.get_spectra_stream(Indexator(idxs))
        for n, (_mz, raw_intensity) in enumerate(batch_iter):
            _mz, proc_intensity = process_function(_mz, raw_intensity, proc_configs, **internal_proc_configs)
            proc_intensity = np.atleast_1d(np.asarray(proc_intensity, dtype=dtypeconv))
            peaklists[n] = peakpick_function(_mz, proc_intensity, idxs_list[n], peakpick_configs, **internal_peakpick_configs)

        return np.vstack(tuple(peaklists.values())) if len(peaklists) > 0 else np.array([])
    
    @staticmethod
    def _alldata_wrapper(idx: Indexator | SliceIndexator | tuple| np.ndarray | int,
                              datasource: "DataSource",
                              configs: "dict | Configs | PipelineConfigurator",
                              dtypeconv: np.dtype | None = None,
                              **internal_configs
                              ):
        """
        Worker that returns processed spectra, intensities, and peaklists.

        Processes and peak-picks a single spectrum (or a batch), returning
        dictionaries keyed by spectrum index along with the stacked peak list.
        Used by the drawing/auditing workflows.

        Parameters
        ----------
        idx : Indexator | SliceIndexator | tuple | numpy.ndarray | int
            Spectrum index or batch of indices to process.
        datasource : DataSource
            The data source to read spectra from.
        configs : dict | Configs | PipelineConfigurator
            Per-step processing and peak-picking configs.
        dtypeconv : numpy.dtype | None, optional
            Data type conversion. Default ``None``.
        **internal_configs
            Internal per-step configs and the pipeline functions.

        Returns
        -------
        tuple
            ``(proc_mz, proc_intensity, stacked_peaklist)`` where the first
            two are dicts keyed by spectrum index.
        """
        process_function = internal_configs.pop("process_pipeline")
        peakpick_function = internal_configs.pop("peakpick_function")
        
        proc_configs = configs['process']
        internal_proc_configs = internal_configs['process']
        
        peakpick_configs = configs['peakpick']
        internal_peakpick_configs = internal_configs['peakpick']

        peaklists = {}
        if isinstance(idx, (int,np.integer)):
            idx = np.asarray([idx,idx+1], dtype=np.int64)
        idxs_list = list(Indexator(idx))
        batch_iter = datasource.get_spectra_stream(Indexator(idx))
        proc_mz = {}
        proc_intensity = {}
        for n, (_mz, raw_intensity) in enumerate(batch_iter):
            i = idxs_list[n]
            _mz, _intensity = process_function(_mz, raw_intensity, proc_configs, **internal_proc_configs)
            proc_mz[i] = _mz
            proc_intensity[i] = _intensity
            peaklists[i] = peakpick_function(_mz, np.asarray(_intensity, dtype=dtypeconv).squeeze(), idxs_list[n], peakpick_configs, **internal_peakpick_configs)
        return proc_mz, proc_intensity, np.vstack(tuple(peaklists.values()))
    @staticmethod
    def _prepare_roi_worker(prepdata: PreparedDataSource,
                       roi: str,
                        process_wrapper: Callable,
                        process_wrapperType: ProcessType,
                        **kwargs):
        """Prepare the per-ROI configuration and execute a processing batch.

        Runs the preprocessing function for *roi* (if any), resolves the m/z
        scale, then delegates to *process_wrapper* with the appropriate
        configuration for the requested processing stage.

        Parameters
        ----------
        prepdata : PreparedDataSource
            Prepared source holding the per-ROI configuration.
        roi : str
            ROI name to process.
        process_wrapper : Callable
            Function executed for the prepared batch.
        process_wrapperType : ProcessType
            Selects the processing stage (e.g. ``"process"``, ``"peakpick"``).
        **kwargs
            Extra arguments forwarded to *process_wrapper*.

        Returns
        -------
        Any
            The result produced by *process_wrapper*.
        """
        datasource = prepdata._datasource
        roi_configs = prepdata.roi_configs[roi]
        preprocess_function = roi_configs._preprocess_function
        mz = None
        headers_list = None
        internal_configs = {}
        if preprocess_function:
            mz, headers_list, internal_configs = preprocess_function(datasource, roi, roi_configs)
            if mz is None and datasource.loader.dcont:
                mz = datasource.loader.mz_scale_cont
        else:
            if datasource.loader.dcont:
                mz = datasource.loader.mz_scale_cont
        
        if process_wrapperType == "process":
            internal_configs['process_pipeline']= roi_configs._process_function
            wrapper_configs = roi_configs.get_step_configs("process")

        elif process_wrapperType in ['peakpick','alldata']:
            internal_configs['process_pipeline']  = roi_configs._process_function
            internal_configs['peakpick_function']  = roi_configs._peakpick_function
            wrapper_configs = {"peakpick":roi_configs.get_step_configs("peakpick"), 
                                "process":roi_configs.get_step_configs("process")}
        else:
            raise ValueError("Unknown process_wrapper function")
        partial_worker = partial(process_wrapper,
                        datasource = datasource,
                        configs = wrapper_configs,
                        **internal_configs,
                        **kwargs
                        )
        return mz, headers_list, partial_worker

