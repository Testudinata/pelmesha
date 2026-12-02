"""Various utilities functions and constants used by the library"""
import time
import warnings
from typing import List, Union, Callable
import pandas as pd
from itertools import pairwise, groupby
import numpy as np
import scipy.interpolate as interpolate
from tqdm.auto import tqdm
import os
import math
from multiprocessing import Pool
from sklearn.preprocessing import normalize
from numba import njit
FWHM_TO_SIGMA_FACTOR = 1 / np.sqrt(8 * np.log(2)) 

def format_time(value: float) -> str:
    """Convert time to nicer format"""
    if value <= 0.005:
        return f"{value * 1000000:.0f}us"
    elif value <= 0.1:
        return f"{value * 1000:.1f}ms"
    elif value > 86400:
        return f"{value / 86400:.2f}day"
    elif value > 1800:
        return f"{value / 3600:.2f}hr"
    elif value > 60:
        return f"{value / 60:.2f}min"
    return f"{value:.2f}s"


def time_loop(t_start: float, n_item: int, n_total: int, as_percentage: bool = True) -> str:
    """Calculate average, remaining and total times

    Parameters
    ----------
    t_start : float
        starting time of the for loop
    n_item : int
        index of the current item - assumes index starts at 0
    n_total : int
        total number of items in the for loop - assumes index starts at 0
    as_percentage : bool, optional
        if 'True', progress will be displayed as percentage rather than the raw value

    Returns
    -------
    timed : str
        loop timing information
    """
    t_tot = time.time() - t_start
    t_avg = t_tot / (n_item + 1)
    t_rem = t_avg * (n_total - n_item + 1)

    # calculate progress
    progress = f"{n_item}/{n_total + 1}"
    if as_percentage:
        progress = f"{(n_item / (n_total + 1)) * 100:.1f}%"

    return f"[Avg: {format_time(t_avg)} | Rem: {format_time(t_rem)} | Tot: {format_time(t_tot)} || {progress}]"


def shift(array, num, fill_value=0):
    """Shift 1d array to new position with 0 padding to prevent wraparound - this function is actually
    quicker than np.roll

    Parameters
    ----------
    array : np.ndarray
        array to be shifted
    num : int
        value by which the array should be shifted
    fill_value : Union[float, int]
        value to fill in the areas where wraparound would have happened
    """
    result = np.empty_like(array)
    if not isinstance(num, int):
        raise ValueError("`num` must be an integer")

    if num > 0:
        result[:num] = fill_value
        result[num:] = array[:-num]
    elif num < 0:
        result[num:] = fill_value
        result[:num] = array[-num:]
    else:
        result[:] = array
    return result


def check_xy(x, array):
    """
    Check zvals input

    Parameters
    ----------
    x : np.ndarray
        1D array of separation units (N). The number of elements of xvals must equal the number of elements of
        zvals.shape[1]
    array : np.ndarray
        2D array of intensities that must have common separation units (M x N) where M is the number of vectors
        and N is number of points in the vector

    Returns
    -------
    zvals : np.ndarray
        2D array that should match the dimensions of xvals input
    """
    if x.shape[0] != array.shape[1]:
        if x.shape[0] != array.shape[0]:
            raise ValueError("Dimensions mismatch")
        array = array.T
        warnings.warn("The input array was rotated to match the x-axis input", UserWarning)

    return array


def generate_function(method, x, y):
    """
    Generate interpolation function

    Parameters
    ----------
    method : str
        name of the interpolator
    x : np.array
        1D array of separation units (N)
    y : np.ndarray
        1D array of intensity values (N)

    Returns
    -------
    fcn : scipy interpolator
        interpolation function
    """
    if method == "pchip":
        return interpolate.PchipInterpolator(x, y, extrapolate=False)
    return interpolate.interp1d(x, y, method, bounds_error=False, fill_value=(y[0],y[-1]))


def find_nearest_index(x: np.ndarray, value: Union[float, int]):
    """Find index of nearest value

    Parameters
    ----------
    x : np.array
        input array
    value : number (float, int)
        input value
    Returns
    -------
    index : int
        index of nearest value
    """
    x = np.asarray(x)
    return np.argmin(np.abs(x - value))


def convert_peak_values_to_index(x: np.ndarray, peaks) -> List:
    """Converts non-integer peak values to index value by finding
    the nearest value in the `xvals` array.

    Parameters
    ----------
    x : np.array
        input array
    peaks : list
        list of peaks

    Returns
    -------
    peaks_idx : list
        list of peaks as index
    """
    return [find_nearest_index(x, peak) for peak in peaks]

def split_array_by_num_distance(array, min_distance2split, by_column = 'mz'):
    """
    Split array by num distance
    args:
        array: array to split
        min_distance2split: minimum distance to split
        by_column: column to split by
    returns:
        batched_array: array split by num distance
    """
    if isinstance(array, pd.DataFrame):
        if by_column is None:
            raise ValueError("by_column is None when array is a DataFrame. Please specify by_column.")
        if by_column not in array.columns:
            raise ValueError("by_column is not in array.columns. Please specify a valid column.")
        nums_sequence = array.sort_values(by=by_column)[by_column].unique()
        array4mask = array[by_column].to_numpy()
    elif isinstance(array, np.ndarray):
        nums_sequence = np.unique(np.sort(array))
        array4mask = array

    nums_distance_bool = np.diff(nums_sequence) > min_distance2split
    left_nums = nums_sequence[:-1][nums_distance_bool]
    right_nums = nums_sequence[1:][nums_distance_bool] 
    mz_bins = np.concatenate(([nums_sequence[0] - min_distance2split], (left_nums + right_nums)/2, [nums_sequence[-1] + min_distance2split]))
    batched_array = [0]*(len(mz_bins) - 1)
    for n_batch, mz_bin in enumerate(pairwise(mz_bins)):
        mask = (array4mask > mz_bin[0]) & (array4mask < mz_bin[1])
        batched_array[n_batch] = array[mask]
    
    return batched_array

def chunking_datasets(data_objs, min_distance2split, index_names = None):
    """
    Chunking aln noaln data
    args:
        data_obj: data object
    returns:
        chunked_data_obj: chunked data object
    """
    if min_distance2split is None:
        raise ValueError("min_distance2split is None. Please specify min_distance2split.")
    elif isinstance(min_distance2split, list):
        min_distance2split = max(min_distance2split)
        Warning(f"min_distance2split is a list. Max value {min_distance2split} will be used.")
        
    if isinstance(data_objs, dict):
        index_names = index_names or data_objs.keys()
    merged_data_obj =  pd.concat(data_objs, index_names)
    return split_array_by_num_distance(merged_data_obj, min_distance2split = min_distance2split)

def split_pdtable_by_peaks_gap(pd_table, split_peaks_min = 25, split_mz_min = 10):
    """
    Split pd.DataFrame table by median FWHM
    args:
        array: array to split
        min_distance2split: minimum distance to split
        by_column: column to split by
    returns:
        batched_array: array split by num distance
    """
    
    pd_table.sort_values(by = "mz", inplace = True, ignore_index = True)
    mz = pd_table['mz'].to_numpy()
    KD_bandwidth = pd_table['KD_bandwidth'].to_numpy()
    mz_distance_bool = np.diff(mz) > np.max( np.vstack((KD_bandwidth[1:], KD_bandwidth[:-1])), axis = 0)*12
    mz_distance_bool[-1] = True
    borders_idx = np.where(np.concatenate(([True], mz_distance_bool)))[0]
    mz_bins_diffs = np.diff(mz[borders_idx])
    borders_idx[-1] +=1

    if split_mz_min is not None:
        current_sum = 0
        borders_idx_corrected = []
        left_idx = borders_idx[0]
        for n, mz_bin_diff in enumerate(mz_bins_diffs,start=1):
            if (current_sum + mz_bin_diff) > split_mz_min:
                borders_idx_corrected.append((left_idx, borders_idx[n]))
                current_sum = 0
                left_idx = borders_idx[n]
            else:
                current_sum += mz_bin_diff
        if not borders_idx_corrected:
            borders_idx_corrected.append((borders_idx[0], borders_idx[-1]))
        if borders_idx_corrected[-1][1] < borders_idx[-1]:
            borders_idx_corrected.append((left_idx, borders_idx[-1]))
        borders_idx = borders_idx_corrected
    else:
        borders_idx = list(pairwise(borders_idx))
   
    # mz_bins = borders_idx_corrected

    # bathcing pd_table with correction by min number of peaks in batch 
    # mask = np.zeros(len(pd_table4mask), dtype=bool)
    
    if split_peaks_min is not None:
        batched_pd_table = []
        left_idx = borders_idx[0][0]
        for border_idx in borders_idx:
            if border_idx[1] - left_idx + 1 >= split_peaks_min:
                slc = slice(left_idx, border_idx[1])
                batched_pd_table.append((mz[slc], KD_bandwidth[slc]))
                left_idx = border_idx[1]
            # else:
            #     left_idx = border_idx[0]
        if border_idx[1] != left_idx:
            slc = slice(left_idx, border_idx[1])
            batched_pd_table.append((mz[slc], KD_bandwidth[slc]))
    else:
        batched_pd_table = [0]*(len(borders_idx))
        for n_batch, border_idx in enumerate(borders_idx):
            slc = slice(*border_idx)
            batched_pd_table[n_batch] = (mz[slc], KD_bandwidth[slc])
    return batched_pd_table

def _set_KDE_X_plot(plot_start, plot_end, min_dist):
    """
    Set the X_plot for KDE function.

    :param plot_start: Start of the plot.
    :type plot_start: float
    :param plot_end: End of the plot.
    :type plot_end: float
    :return: X_plot.
    :rtype: np.ndarray
    """
    mz_range = plot_end - plot_start
    num_of_dots = int((mz_range)*5/min_dist)+1

    X_plot = np.linspace(np.float64(plot_start),np.float64(plot_end),num_of_dots)
    diffs = np.diff(X_plot)

    while not np.allclose(np.ones_like(diffs) * diffs[0], diffs):
        warnings.warn(f"X_plot is not uniform between {plot_start} and {plot_end} with num of dots: {num_of_dots} and distances between points {np.unique_values(diffs)}. Reducing number of dots for X_plot by 2 times")
        num_of_dots=int(num_of_dots/2)
        X_plot = np.linspace(plot_start,plot_end,num_of_dots)
        diffs = np.diff(X_plot)
        if num_of_dots<=1:
            raise AssertionError("Cannot get uniform data for KDE.")
    return X_plot

def del_hdf5(hdf5_path):
    """
    Delete an HDF5 file from disk if it exists.

    :param hdf5_path: Path to the HDF5 file to delete.
    :type hdf5_path: str
    """
    if os.path.exists(hdf5_path):
        os.remove(hdf5_path)
        print(f"Deleted file {os.path.basename(hdf5_path)} in directory {os.path.dirname(hdf5_path)}")


def mspeaks_KD_legacy(X, Y,oversegmentationfilter=None,peaklocation=1, return_pkY = False):
    """
    Detect peaks in a KDE curve and return their centers and boundaries.

    Parameters
    ----------
    X : ndarray
        Monotonic array of X coordinates (e.g., m/z grid).
    Y : ndarray
        Corresponding density/height values.
    oversegmentation_filter : float or None, optional
        Minimal allowed separation between adjacent peaks; when provided, peaks
        closer than this threshold are merged.
    peak_location : float, optional
        Fraction of the peak height to compute a barycentric center; used in
        boundary calculations as a threshold. Default is 1.

    Returns
    -------
    pk_x : ndarray
        Estimated peak centers (X positions). May contain NaNs if a region has
        no samples above the threshold.
    left : ndarray
        Left boundary (valley position) for each peak.
    right : ndarray
        Right boundary (valley position) for each peak.
    """
    n = X.size
    # Robust valley finding
    valley_dots = np.concatenate((np.where(np.diff(Y) != 0)[0], [n-1]))    
    loc_min = np.diff(Y[valley_dots])
    loc_min = (np.array([True,*(loc_min < 0)])) & np.array(([*(loc_min > 0),True]))
    left_min = np.concatenate([[-1],valley_dots[:-1]])[loc_min][:-1] + 1
    right_min = valley_dots[loc_min][1:]
    # Compute max and min for every peak
    size = left_min.shape
    val_max = np.empty(size)
    pos_peak = np.empty(size)
    for idx, [lm, rm] in enumerate(zip(left_min, right_min)):
        pp = lm + np.argmax(Y[lm:rm])
        vm = np.max(Y[lm:rm])
        val_max[idx] = vm 
        pos_peak[idx] = pp
    
    # Remove oversegmented peaks
    if oversegmentationfilter:
        while True:
            peak_thld = val_max * peaklocation - math.sqrt(np.finfo(float).eps)
            pkX = np.empty(left_min.shape)
            
            for idx, [lm, rm, th] in enumerate(zip(left_min, right_min, peak_thld)):
                mask = Y[lm:rm] >= th
                if not mask.any():
                    pkX[idx]=np.nan
                else:
                    pkX[idx] = np.sum(Y[lm:rm][mask] * X[lm:rm][mask]) / np.sum(Y[lm:rm][mask])
            dpkX = np.concatenate(([np.inf], np.diff(pkX), [np.inf]))
            
            j = np.where((dpkX[1:-1] <= oversegmentationfilter) & (dpkX[1:-1] <= dpkX[:-2]) & (dpkX[1:-1] < dpkX[2:]))[0]
            if j.size == 0:
                break
            left_min = np.delete(left_min, j + 1)
            right_min = np.delete(right_min, j)
            
            val_max[j] = np.maximum(val_max[j], val_max[j + 1])
            val_max = np.delete(val_max, j + 1)
    else:
        peak_thld = val_max * peaklocation - math.sqrt(np.finfo(float).eps)
        pkX = np.empty(left_min.shape)
        
        for idx, [lm, rm, th] in enumerate(zip(left_min, right_min, peak_thld)):
            mask = Y[lm:rm] >= th
            if not mask.any():
                pkX[idx]=np.nan
            else:
                pkX[idx] = np.sum(Y[lm:rm][mask] * X[lm:rm][mask]) / np.sum(Y[lm:rm][mask])
    if return_pkY:
        return np.array((pkX, X[left_min], X[right_min], val_max))
    return np.array((pkX, X[left_min], X[right_min]))

@njit(cache=True)
def mspeaks_KD(X: np.ndarray, 
                Y: np.ndarray, 
                peaklocation: float = 1, 
                pdf_fwhm_merge_factor: float = 0.85):
    """Core function for the pdf peak detection algorithm.

    Parameters
    ----------
    X : np.ndarray
        Monotonic array of m/z values.
    Y : np.ndarray
        Array of probability distribuion values.
    peaklocation : float, optional
        Location of the peak, by default 1.
    pdf_fwhm_merge_factor : float, optional
        Merge peaks closer than ``FWHM * pdf_fwhm_merge_factor``, by default 0.85.

    Returns
    -------
    tuple of np.ndarray
        ``(X, left_min, right_min, pY_array)`` — the m/z centres of the
        detected peaks, their left/right bin edges, and the corresponding
        density values at those centres.
    """
    X = np.asarray(X)
    Y = np.asarray(Y)
    xsize = X.size
    if xsize < 2:
        empty_f64 = np.empty(0, dtype=np.float64)
        return (empty_f64, empty_f64, empty_f64, empty_f64)
    
    valley_dots = np.where(np.abs(Y[1:] - Y[:-1]) > 0)[0]
    valley_dots = _append(valley_dots, xsize - 1)
    loc_min = np.diff(Y[valley_dots])
    loc_min = (np.array([True, *(loc_min < 0)])) & np.array(([*(loc_min > 0), True]))

    left_min = _prepend(valley_dots[:-1], -1)[loc_min][:-1] + 1
    right_min = valley_dots[loc_min][1:]

    pX_array, pY_array = _compute_max(Y, left_min, right_min)

    fwhm= _fwhm_interp(X,Y,pX_array,pY_array, left_min, right_min)
    eps = np.sqrt(np.finfo(np.float64).eps)

    if pdf_fwhm_merge_factor is not None: # This is just copy of peak merging by fwhm distance from _peakpicker_core - i 
        n_peaks = left_min.size
        
        # Индексы переразбитых пиков
        j_prealloc = np.empty(n_peaks, dtype=np.int64) # Выносим за цикл while, так как считаем, что почти не затронет памяти, но сэкономит время на создание нового массива в памяти в цикле while
        while True:
            fwhm_res = fwhm*pdf_fwhm_merge_factor
            peak_thld = pY_array*peaklocation - eps
            pkX = np.empty(n_peaks, dtype=np.float64)
            
            for n in range(n_peaks):
                lm = left_min[n]
                rm = right_min[n]
                th = peak_thld[n]

                sum_Y = 0.0
                sum_X_Y = 0.0
                any_ = False
                for i in range(lm, rm):
                    Y_value = Y[i]
                    if Y_value > th:
                        sum_Y += Y_value
                        sum_X_Y += X[i]*Y_value
                        any_ = True
                pkX[n] = sum_X_Y / sum_Y if any_ else np.nan

            dpkX = np.empty(n_peaks + 1, dtype=np.float64)
            for n in range(1, n_peaks):
                dpkX[n] = pkX[n] - pkX[n - 1]
            dpkX[0] = np.inf
            dpkX[-1] = np.inf


            count = 0
            for n in range(1, n_peaks):
                prev_n = n - 1
                d = dpkX[n]
                if d <= fwhm_res[prev_n] and d <= dpkX[prev_n] and d < dpkX[n + 1]:
                    j_prealloc[count] = prev_n
                    count += 1
            j = j_prealloc[:count]
            j_size = j.size
            if j_size == 0:
                break

            for unres_peak_idx in range(j_size):
                idx = j[unres_peak_idx]
                idx_next = idx + 1
                if pY_array[idx_next] > pY_array[idx]:
                    pY_array[idx] = pY_array[idx_next]
                    pX_array[idx] = pX_array[idx_next]
            # Удаление
            keep_mask = np.ones(n_peaks, dtype=np.bool_)
            keep_mask[j] = False
            keep_mask_r = np.ones(n_peaks, dtype=np.bool_)
            keep_mask_r[j+1] = False
            
            left_min = left_min[keep_mask_r]
            right_min = right_min[keep_mask]
            pY_array = pY_array[keep_mask_r]
            pX_array = pX_array[keep_mask_r]

            # Обновляем FWHM-массивы (нужно для адаптивного режима)
            fwhm = fwhm[keep_mask_r]
            n_peaks = left_min.size

    return X[pX_array], X[left_min], X[right_min], pY_array
    

def Peak_assignment(peakstable_batch,pX, Xl, Xr, pY = None):
    """Assign the corrected m/z value of each detected KDE peak to the peaks of a batch.

    For every peak found in the KDE density (defined by its centre and left/
    right boundaries), all the rows of ``peakstable_batch`` whose ``mz`` falls
    within that peak's ``[left, right]`` window are reassigned to the peak
    centre. When the KDE peak data include a fourth row (the density value),
    it is written into a ``Density`` column as well.

    Parameters
    ----------
    peakstable_batch : pd.DataFrame
        A batch of the peak table containing an ``mz`` column.
    Xp_batch : np.ndarray
        Array of shape ``(3, n_peaks)`` or ``(4, n_peaks)`` with the KDE
        peaks, where the rows are ``[peak_center, left, right]`` and,
        optionally, ``density``.

    Returns
    -------
    pd.DataFrame
        The same table with the ``mz`` values reassigned to the peak centres
        (and the ``Density`` column populated when available).
    """
    if not peakstable_batch.empty:
        mz_col_dtype = peakstable_batch["mz"].dtype.type
        if pY is None:
            for i in range(pX.size):
                peak, xl, xr = pX[i], Xl[i], Xr[i]
                bool_mask = (peakstable_batch['mz']>=xl) & (peakstable_batch['mz']<=xr)
                
                peakstable_batch.loc[bool_mask, "mz"] = mz_col_dtype(peak)
        else:
            density_col_dtype = peakstable_batch["Density"].dtype.type
            for i in range(pX.size):
                peak, xl, xr, density = pX[i], Xl[i], Xr[i], pY[i]
                bool_mask = (peakstable_batch['mz']>=xl) & (peakstable_batch['mz']<=xr)
                peakstable_batch.loc[bool_mask,"mz"] = mz_col_dtype(peak)
                peakstable_batch.loc[bool_mask,"Density"] = density_col_dtype(density)
    return peakstable_batch

def _align_kde_mz_grids(kde_mz_list: list[np.ndarray]) -> np.ndarray:
    """Build a common m/z grid for summing KDE results from several sources.

    Parameters
    ----------
    kde_mz_list : list of np.ndarray
        A list of m/z grids, one per source.

    Returns
    -------
    np.ndarray
        A uniform m/z grid spanning the union of all the input ranges. The
        step is chosen as the finest (smallest 25th percentile step) among
        all the input grids.
    """
    mz_min = min(kmz[0] for kmz in kde_mz_list)
    mz_max = max(kmz[-1] for kmz in kde_mz_list)
    # Use the finest discretisation among all grids.
    min_step = min(np.quantile(np.diff(kmz), q= 0.25) for kmz in kde_mz_list)
    num_points = int((mz_max - mz_min) / min_step) + 1
    return np.linspace(mz_min, mz_max, num_points)

def _summerize_kde_mz(kde_mz_list: list[np.ndarray],
                      kde_density_list: list[np.ndarray],
                      normalize_bool: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Sum the KDE densities of several sources on a common m/z grid.

    Interpolates every source density onto a shared m/z grid (built by
    :func:`_align_kde_mz_grids`) and sums them. Optionally normalises the
    resulting total density with an L1 norm.

    Parameters
    ----------
    kde_mz_list : list of np.ndarray
        A list of m/z grids, one per source.
    kde_density_list : list of np.ndarray
        A list of density values aligned with ``kde_mz_list``.
    normalize_bool : bool, optional
        Whether to L1-normalise the summed density. Default ``True``.

    Returns
    -------
    tuple of np.ndarray
        ``(common_kde_mz, total_density)`` — the shared m/z grid and the
        summed (optionally normalised) density.
    """
    common_kde_mz = _align_kde_mz_grids(kde_mz_list)
    total_density = np.zeros_like(common_kde_mz)
    for kmz, kden in zip(kde_mz_list, kde_density_list):
        total_density += np.interp(common_kde_mz, kmz, kden, left=0, right=0)
    if normalize_bool:
        total_density = normalize( total_density.reshape(1, -1), norm='l1' ).squeeze()
    return common_kde_mz, total_density

def apply_kde_mzcorrection(peaklist: pd.DataFrame,
                           kde_mz: np.ndarray,
                           kde_density: np.ndarray,
                           pdf_fwhm_merge_factor: float = 0.85,
                           cpu_num: int = 1,
                           return_binning_rule: bool = False) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Correct the m/z values of the peaks using a KDE density.

    Detects peaks in the combined kernel density estimate with
    :func:`mspeaks_KD` and reassigns every peak of *peaklist* to the centre
    of the KDE peak whose ``[left, right]`` window contains it. The work is
    parallelised across the sorted unique m/z values.

    Parameters
    ----------
    peaklist : pd.DataFrame
        Peak table that must contain an ``mz`` column.
    kde_mz : np.ndarray
        The m/z grid of the combined density.
    kde_density : np.ndarray
        The density values aligned with ``kde_mz``.
    pdf_fwhm_merge_factor : float, optional
        This factor controls the merging of bins that are produced after
        constructing the global probability density function (PDF) (default 0.85). 
        It addresses rare edge-case behavior in the algorithm where a single logical bin
        can be split into two adjacent bins due to numerical or discretization artifacts.
    cpu_num : int, optional
        Number of processes used for the correction. Default ``1``.
    return_binning_rule : bool, optional
        If ``True``, additionally return the binning-rule table built from
        the detected KDE peaks with columns ``peak_mz``, ``bin_left_edge``,
        ``bin_right_edge`` and ``pdf_y`` (default ``False``).

    Returns
    -------
    pd.DataFrame or tuple of pd.DataFrame
        A new peak table with the corrected ``mz`` values (and a ``Density``
        column when the KDE data include density values). When
        ``return_binning_rule=True``, returns a tuple
        ``(corrected_peak_table, binning_rule_table)``.
    """
    Xp, Xl, Xr, pdf_y = mspeaks_KD(kde_mz,kde_density, pdf_fwhm_merge_factor = pdf_fwhm_merge_factor)
    mz_sequence = np.sort(peaklist['mz'].unique())
    mz_num = len(mz_sequence)
    if mz_num < cpu_num*3:
        batches_num = mz_num
    else:
        batches_num = cpu_num*3
    idxmz_batches = list(pairwise(np.linspace(0,mz_sequence.shape[0],batches_num,dtype=int)))
    par_args=[None]*len(idxmz_batches)
    for batch_n,idx_batch in enumerate(idxmz_batches):
        mzb_min = mz_sequence[idx_batch[0]]
        mzb_max = mz_sequence[idx_batch[1]-1]
        idx_l = np.searchsorted(Xl, mzb_min, side='right') - 1
        idx_r = np.searchsorted(Xr, mzb_max, side='left')
        Xl_min = Xl[max(0, idx_l)]
        Xr_max = Xr[min(len(Xr) - 1, idx_r)]
        batch_indexes = (Xp>=Xl_min) & (Xp<=Xr_max)
        par_args[batch_n] = (peaklist.loc[(peaklist['mz'] >= mzb_min) & (peaklist['mz'] <= mzb_max)],
                             Xp[batch_indexes],
                             Xl[batch_indexes],
                             Xr[batch_indexes])
    with Pool(cpu_num) as p:
        grftable = p.starmap(Peak_assignment,par_args)
    grftable=pd.concat(grftable)
    if return_binning_rule:
        binning_rule = pd.DataFrame({
            'peak_mz': Xp,
            'bin_left_edge': Xl,
            'bin_right_edge': Xr,
            'pdf_y': pdf_y,
        })
        return grftable, binning_rule
    return grftable

def _consensing_peaks(peaklists: pd.DataFrame):
    """Merge duplicated peaks into single consensus peaks after m/z correction.

    Groups rows by their corrected ``mz`` value (per sample/ROI and spectrum)
    and aggregates the peak properties according to the following rules:

    * ``SNR`` — keep the maximum value.
    * ``Intensity`` — keep the maximum value.
    * ``Area`` — keep the sum.
    * ``PextL`` — keep the minimum value.
    * ``PextR`` — keep the maximum value.
    * ``FWHM`` — keep the sum.
    * All other columns — keep the first encountered value.

    Parameters
    ----------
    peaklists : pd.DataFrame
        Peak table with an ``mz`` column and, typically, a (sample, roi)
        index.

    Returns
    -------
    pd.DataFrame
        A new table with the duplicated peaks merged into consensus peaks.
    """

    column_headers = peaklists.columns
    preset_rules = {
        "SNR": "max", "Intensity": "max", "Area": "sum",
        "PextL": "min", "PextR": "max", "FWHM": "sum"
    }
    dict4drop = {col: agg for col, agg in preset_rules.items() if col in column_headers}
    excluded_cols = set(dict4drop.keys()) | {'spectra_ind', 'mz'}
    oth_cols = [col for col in column_headers if col not in excluded_cols]
    
    for col in oth_cols:
        dict4drop[col] = 'first'
    
    # If the index has a name (MultiIndex or a named SingleIndex), keep it.
    base_index = [name for name in peaklists.index.names if name is not None]
    group_keys = base_index + ['spectra_ind', 'mz']

    result = peaklists.reset_index().groupby(group_keys, as_index=False).agg(dict4drop)

    return result.set_index(base_index)

def _consensus_peaks_summary(feature_series: pd.Series) -> pd.DataFrame:
    """Summarise consensus peaks per (sample, roi, mz) multiplicity.

    Counts how many times each (index combo, mz) group occurs, keeps only
    groups that are actual has multiplicity (count > 1), then pivots to show the
    number of unique m/z values for each multiplicity, per (sample, roi)
    and globally across all samples.

    Parameters
    ----------
    feature_matrix : pd.DataFrame
        Frame whose index is a (sample, roi, ...) MultiIndex and which has
        a corrected 'mz' column.

    Returns
    -------
    pd.DataFrame
        Pivot with index ('sample', 'roi'), columns = multiplicity ('count'),
        values = number of unique m/z, and column name
        'mz multiplicity'. Empty frame if there are no consensus peaks.
    """
    # Derive index names dynamically so nothing depends on a fixed level count.
    index_names = [name for name in feature_series.index.names if name is not None]
    peak_counts = (
        feature_series
        .groupby([*index_names], observed=True)
        .value_counts()
        .rename("count")
    )
    col_name = feature_series.name    
    # Proper boolean filter on the 'count' column (fixes the old [..., "mz"] mis-filter).
    consesused = peak_counts[peak_counts> 1]
    # Global row: collapse (sample, roi) into a single "all samples" bucket.
    n_consesused = len(consesused)
 
    consesused = consesused.reset_index()
    total_summary = consesused.copy()
    total_summary.loc[:,index_names[0]] = ["Total"] * n_consesused
    total_summary.loc[:,index_names[1]] = [''] * n_consesused 
     
    return (
    pd.concat([consesused, total_summary], ignore_index=True)
    .groupby(["sample", "roi",'count'])[col_name]
    .nunique()
    .unstack(level="count", fill_value=0)
    .add_suffix(" subs")
    )

def _nunique_summary(feature_series: pd.Series,
                     column_name: str | None = None) -> pd.Series:
    """Summarise the number of unique values per level.

    Parameters
    ----------
    feature_series : pd.Series
        Series whose index is a MultiIndex.
    column_name : str | None, default None
        Name of the column to use for the index.

    Returns
    -------
    pd.Series
        A series with the number of unique values per level.
        The series is indexed by the levels of the MultiIndex.
    """
    levels = feature_series.index.names
    
    multi_level_nunique = feature_series.groupby(level=levels).nunique()
    
    total_index = pd.MultiIndex.from_tuples([["Total"]+ [""] * (len(levels)-1)], names=levels)
    total_nunique = pd.Series([feature_series.nunique()], index=total_index)
    resulted = pd.concat([multi_level_nunique, total_nunique])
    if column_name:
        resulted.name = column_name
    return resulted
def _frequency_filtration(series: pd.Series,
                            countf: int | float | None = 10,
                            countf_rel: float | None = None) -> pd.Series:
    """Build a boolean mask that keeps peaks occurring with a minimum frequency.

    The filter is applied **globally by ``m/z`` value**, not per index entry:
    a given ``m/z`` is either kept in every row where it appears or dropped
    from all of them. The frequency of an ``m/z`` is the number of distinct
    index entries (e.g. ``(sample, roi)`` pairs) in which that ``m/z`` was
    detected; duplicate rows sharing the same index entry *and* the same
    ``m/z`` count only once.

    Parameters
    ----------
    series : pd.Series
        The ``m/z`` column of the feature matrix. Its index is typically a
        MultiIndex such as ``('sample', 'roi')``; the index is preserved in the
        result but does not affect the per-row decision.
    countf : int | float | None, default 10
        Minimum absolute frequency. A row is kept when its ``m/z`` occurs in at
        least ``countf`` distinct index entries. Ignored when ``None``.
    countf_rel : float | None, default None
        Minimum frequency expressed as a fraction of the number of unique index
        entries (``series.index.unique().size``). May be given instead of, or
        in addition to, ``countf``; when both are given the stricter (larger)
        threshold wins.

    Returns
    -------
    pd.Series
        Boolean mask aligned with ``series.index``: ``True`` where the row's
        ``m/z`` frequency meets the threshold, ``False`` otherwise. Rows with a
        NaN ``m/z`` are dropped (their mask value is ``False``).

    Raises
    ------
    ValueError
        If ``countf`` is negative, or if ``countf_rel`` is not within ``(0, 1]``.
    """
    if countf is not None and countf < 0:
        raise ValueError(f"countf must be >= 0, got {countf!r}")
    if countf_rel is not None and not 0 < countf_rel <= 1:
        raise ValueError(f"countf_rel must be in (0, 1], got {countf_rel!r}")

    if countf is None and countf_rel is None:
        # No threshold requested: keep every row.
        return pd.Series(True, index=series.index)

    # Resolve the effective threshold: the absolute ``countf``, or ``countf_rel``
    # as a fraction of the number of unique index entries; the stricter one wins.
    threshold = countf
    if countf_rel is not None:
        rel_threshold = countf_rel * series.index.unique().size
        threshold = (
            rel_threshold
            if threshold is None
            else max(threshold, rel_threshold)
        )

    # Count how many distinct index entries (e.g. (sample, roi)) contain each
    # m/z value. drop_duplicates() collapses rows that share the same index
    # entry AND the same m/z, so duplicates within one entry count only once.
    target_col = series.name if series.name is not None else "value"
    working_series = series if series.name is not None else series.rename(target_col)
    counts = (
        working_series.reset_index()   # MultiIndex -> regular columns
        .drop_duplicates()             # one row per (index entry, m/z) pair
        [target_col]                   # keep only the m/z column
        .value_counts()                # global frequency of each m/z value
    )

    # Map each row's m/z value to its global frequency (lookup by value; the
    # index is only carried along), then keep the rows meeting the threshold.
    peaklist_counts = series.map(counts)
    return peaklist_counts >= threshold

def show_df(dataframe, title=""):
    """Display a DataFrame, with an optional title, in any environment.

    In a Jupyter notebook the table is rendered as HTML with a bold header.
    In a plain terminal the DataFrame is printed as text, with the title
    shown between ``===`` markers.

    Parameters
    ----------
    dataframe : pd.DataFrame
        The table to display.
    title : str, optional
        An optional heading to show above the table. Default ``""``.
    """
    try:
        from IPython.display import HTML
        # In Jupyter render a bold HTML title together with the table.
        if title:
            display(HTML(f"<h3>{title}</h3>"))
        display(dataframe)
    except (ImportError, NameError):
        # In a plain terminal print the title as text and the DataFrame.
        if title:
            print(f"=== {title} ===")
        print(dataframe)

        
@njit(cache=True)
def _prepend(arr, number):
    """Return a new array with *number* inserted at the front.

    Parameters
    ----------
    arr : np.ndarray
        Source array.
    number : Any
        Value to prepend (cast to ``arr.dtype``).

    Returns
    -------
    np.ndarray
        Array of length ``len(arr) + 1``.
    """
    result = np.empty(len(arr) + 1, dtype=arr.dtype)
    result[0] = number
    result[1:] = arr
    
    return result
@njit(cache=True)
def _append(arr, number):
    """Return a new array with *number* appended at the end.

    Parameters
    ----------
    arr : np.ndarray
        Source array.
    number : Any
        Value to append (cast to ``arr.dtype``).

    Returns
    -------
    np.ndarray
        Array of length ``len(arr) + 1``.
    """
    result = np.empty(len(arr) + 1, dtype=arr.dtype)
    result[:-1] = arr
    result[-1] = number
    return result

@njit(cache=True)
def _snr_filter(mz: np.ndarray[float],
                intens: np.ndarray[float],
                pmz_array: np.ndarray[float], 
                pint_array: np.ndarray[float], 
                left_min: np.ndarray[int], 
                right_min: np.ndarray[int],
                SNR_threshold: float,
                noise_mz_width: float = 9.0,
                noise_est_iter: int = 3,
                non_plaetau_bool: np.ndarray[bool] = None):
    """Estimate local noise and filter peaks by signal-to-noise ratio.

    Internal kernel for :func:`peakpicker`. Computes, for each peak, a
    local noise level from the surrounding baseline points and keeps only
    peaks whose SNR meets the threshold. The noise estimate is refined
    iteratively, treating previously detected signal peaks as non-noise
    on each pass.

    Algorithm
    ---------
    1. A seed mask marks low-intensity peaks (below the median apex
       intensity) as noise; their base regions seed ``noise_bool``.
    2. For each peak, a symmetric window of ``noise_mz_width`` (converted
       to a point count via ``discret_coeffs``) is extended outward from
       the peak until ``n_half`` noise points are collected on each side.
    3. Mean and standard deviation of the baseline are estimated from the
       windowed points (sample std, ddof=1).
    4. Peaks with ``SNR = (apex - noise_mean) / noise_std >= SNR_threshold``
       are kept; the noise mask is updated and steps 2-4 repeat for
       ``noise_est_iter`` iterations.

    Parameters
    ----------
    mz, intens : np.ndarray (float64)
        m/z axis and matching intensity profile.
    pmz_array : np.ndarray (int64)
        Apex positions (indices into ``intens``), one per peak.
    pint_array : np.ndarray (float64)
        Apex intensities, one per peak.
    left_min, right_min : np.ndarray (int64)
        Peak-base boundaries (valleys) as indices into ``intens``.
    SNR_threshold : float
        Minimum signal-to-noise ratio for a peak to be kept.
    noise_mz_width : float, optional
        Width of the noise window, interpreted as a point count. Default is
        ``9.0``.
    noise_est_iter : int, optional
        Number of noise-estimation refinement iterations. Default is ``3``.
    non_plaetau_bool : np.ndarray (bool), optional
        Optional pre-computed mask of non-plateau points. When provided it is
        updated in place; otherwise an all-``True`` mask is created.

    Returns
    -------
    pmz_array : np.ndarray (int64)
        Apex positions of the peaks passing the SNR filter.
    pint_array : np.ndarray (float64)
        Corresponding apex intensities.
    left_min, right_min : np.ndarray (int64)
        Peak-base boundaries of the surviving peaks.
    noise_std, noise_mean : np.ndarray (float64)
        Local noise statistics (sample std, mean) for each surviving peak.
    non_plaetau_bool : np.ndarray (bool)
        Boolean mask indicating non-plateau points in the resampled spectrum.

        This mask is used to improve noise estimation by excluding points that were
        artificially added during resampling into empty gaps between signal regions.
        Such points do not represent real signal or baseline and can distort noise
        metrics if included.

        The mask is relevant only for resampled data. For native (non-resampled)
        spectra, this array is setted to all True.

    Notes
    -----
    - Positions are returned as *indices* into ``mz`` and ``intens`` arrays, not m/z values.
    - Uses sample standard deviation (ddof=1) for the noise estimate.
    - Does not mutate input arrays.
    """
    
    xsize = mz.size
    n_peaks = pmz_array.size
    mz_half = noise_mz_width/2

    if n_peaks == 0:
        # Degenerate spectrum: nothing to estimate. Return empty results instead
        # of crashing downstream numba kernels (e.g. np.quantile on a size-1
        # array), which would otherwise silently kill a worker under multiprocessing.
        empty_f64 = np.empty(0, dtype=np.float64)
        empty_i64 = np.empty(0, dtype=np.int64)
        return empty_i64, empty_f64, empty_i64, empty_i64, empty_f64, empty_f64
    if non_plaetau_bool is not None:
        noise_bool = non_plaetau_bool
    else:
        noise_bool = np.ones(xsize,dtype = np.bool_)

    psl_left = np.zeros(n_peaks,dtype = np.int64)
    psl_right = np.zeros(n_peaks,dtype = np.int64)
    noise_std = np.ones(n_peaks,dtype = np.float64)
    noise_mean = np.zeros(n_peaks,dtype = np.float64)

    # Median apex intensity. Computed manually because np.quantile(x, 0.5) hits
    # numba's _select_two (assert high > low) on size-1 arrays, which raises an
    # AssertionError that silently kills a worker process under multiprocessing.
    # Heuristic: peaks below this value are treated as pure noise (seed mask).
    sp = np.sort(pint_array)
    mid = n_peaks // 2
    if n_peaks % 2 == 1:
        quantile_threshold = sp[mid]
    else:
        quantile_threshold = 0.5 * (sp[mid - 1] + sp[mid])
    filtered = pint_array <= quantile_threshold
    for ind in range(n_peaks):
        pext_left = left_min[ind]
        pext_right = right_min[ind]

        noise_bool[pext_left:pext_right+1] = filtered[ind] 

    for ind in range(n_peaks):
        pext_left = left_min[ind]
        pext_right = right_min[ind]

        sl_left, sl_right = _peaks_snr_window(mz,
                                              noise_bool, 
                                              pext_left, 
                                              pext_right, 
                                              mz_half,
                                              xsize)

        noise_mean[ind], noise_std[ind] = _snr_window_stats(intens,
                                                            noise_bool,
                                                            pext_left,
                                                            pext_right,
                                                            sl_left,
                                                            sl_right)


        psl_left[ind] = sl_left
        psl_right[ind] = sl_right
    noise_std = np.maximum(noise_std, np.finfo(np.float64).eps)
    SNR = (pint_array - noise_mean)/noise_std
    k =  SNR >= SNR_threshold
    if noise_est_iter > 1:
        for _ in range(noise_est_iter-1):
            for ind in range(n_peaks):
                b = k[ind]
                pext_left = left_min[ind]
                pext_right = right_min[ind]
                noise_bool[pext_left:pext_right+1] = ~b

            for ind in range(n_peaks):
                pext_left = left_min[ind]
                pext_right = right_min[ind]

                sl_left, sl_right = _peaks_snr_window(mz,
                                                    noise_bool, 
                                                    pext_left, 
                                                    pext_right, 
                                                    mz_half,
                                                    xsize)
                
                if psl_left[ind] != sl_left or psl_right[ind] != sl_right:
                    noise_mean[ind], noise_std[ind] = _snr_window_stats(intens,
                                                                        noise_bool,
                                                                        pext_left,
                                                                        pext_right,
                                                                        sl_left,
                                                                        sl_right)


                    psl_left[ind] = sl_left
                    psl_right[ind] = sl_right
            noise_std = np.maximum(noise_std, np.finfo(np.float64).eps)
            SNR = (pint_array - noise_mean)/noise_std
            k = SNR >= SNR_threshold
    pmz_array = pmz_array[k] 
    pint_array = pint_array[k] 
    left_min = left_min[k] 
    right_min = right_min[k] 
    noise_std = noise_std[k]
    noise_mean = noise_mean[k]
    return pmz_array, pint_array, left_min, right_min, noise_std, noise_mean

@njit(cache=True)
def _peaks_snr_window(mz: np.ndarray[float],
                     noise_bool: np.ndarray[bool],
                     pext_left: int,
                     pext_right: int,
                     mz_half: float,
                     xsize: int):
    """Compute the window for the peak SNR calculations.

    Internal kernel for :func:`peakpicker`.

    Parameters
    ----------
    mz: np.ndarray (float64)
        m/z axis.
    pext_left, pext_right : int
        Indices into ``mz`` and ``intens`` of the left and right peaks bases.
    mz_half : float
        Half the m/z width of the peak.

    Returns
    -------
    sl_left, sl_right : int
        Indices into ``mz`` and ``intens`` of the left and right boundaries of
        the window.
    """
    sl_left = pext_left
    sl_right = pext_right
    mz_left_res = 0.0
    mz_right_res = 0.0
    mz_count = 0
    for i in range(pext_left-1, -1,-1):
        if noise_bool[i] and noise_bool[i+1]:
            mz_count += mz[i+1] - mz[i]
            if mz_count > mz_half:
                sl_left = i
                break
            elif i == 0:
                sl_left = 0
                mz_left_res = mz_half - mz_count if mz_count < mz_half else 0
                break

    mz_count = 0 - mz_left_res
    for i in range(pext_right+1, xsize):
        if noise_bool[i] and noise_bool[i-1]:
            mz_count += mz[i] - mz[i-1]
            if mz_count > mz_half:
                sl_right = i
                break
            elif i == xsize-1:
                sl_right = xsize-1
                mz_right_res = mz_half - mz_count if mz_count < mz_half else 0
                break

    mz_count = 0
    if sl_left !=0 and mz_right_res > 0:
        for i in range(sl_left-1, -1,-1):
            if noise_bool[i] and noise_bool[i+1]:
                mz_count += mz[i+1] - mz[i]
                if mz_count > mz_right_res:
                    sl_left = i
                    break
                elif i == 0:
                    sl_left = 0
                    break
    
    return sl_left, sl_right

@njit(cache=True)
def _snr_window_stats(intens: np.ndarray[float],
                       noise_bool: np.ndarray[bool],
                       pext_left: int,
                       pext_right: int,
                       sl_left: int,
                       sl_right: int):
    """Compute the statistics of the SNR window.

    Internal kernel for :func:`peakpicker`.

    Parameters
    ----------
    intens : np.ndarray (float64)
        Intensity profile.
    noise_bool : np.ndarray (bool)
        Boolean array indicating the noise points.
    pext_left, pext_right : int
        Indices into ``intens`` of the left and right peaks bases.
    sl_left, sl_right : int
        Indices into ``intens`` of the left and right boundaries of
        the window.

    """
    sum_ = 0.0
    sum_sq = 0.0
    count_local = 0
                
    count_valid = 0
    for j in range(sl_left, pext_left + 1):
        count_valid += noise_bool[j]
        if count_valid > 2:
            break
    if count_valid <= 2:
        for j in range(pext_right, sl_right + 1):
            count_valid += noise_bool[j]
            if count_valid > 2:
                break
    if count_valid > 2:
        for i in range(sl_left, pext_left +1): 
            if noise_bool[i]:
                val = intens[i]
                sum_ += val
                sum_sq += val * val
                count_local += 1
        for i in range(pext_right, sl_right + 1):
            if noise_bool[i]:
                val = intens[i]
                sum_ += val
                sum_sq += val * val
                count_local += 1
    else:
        for i in range(sl_left, pext_left +1): 
            # if ~noise_bool[i]:
                val = intens[i]
                sum_ += val
                sum_sq += val * val
                count_local += 1
        for i in range(pext_right, sl_right + 1):
            # if ~noise_bool[i]:
                val = intens[i]
                sum_ += val
                sum_sq += val * val
                count_local += 1


    mean = sum_ / count_local
    # var = (sum_sq / count_local) - mean * mean # ddof = 0
    var = ((sum_sq - sum_ * mean) / (count_local - 1)) # ddof = 1
    std = np.sqrt(var) if var > 0 else np.inf
    return mean, std

@njit(cache=True)
def _fwhm_interp_old(mz: np.ndarray[float],
                 intens: np.ndarray[float],
                 pmz_array: np.ndarray[float], 
                 pint_array: np.ndarray[float], 
                 left_min: np.ndarray[int], 
                 right_min: np.ndarray[int]):
    """Interpolate the FWHM boundaries of each peak.

    Internal kernel for :func:`peakpicker`. For every peak, finds the m/z
    positions where the intensity drops to half its apex value on the
    left and right sides of the peak.

    Parameters
    ----------
    mz, intens : np.ndarray (float64)
        m/z axis and matching intensity profile.
    pmz_array : np.ndarray (int64)
        Apex positions of the peaks (indices into ``intens``).
    pint_array : np.ndarray (float64)
        Apex intensities, one per peak.
    left_min, right_min : np.ndarray (int64)
        Peak-base boundaries (valleys) as indices into ``intens``,
        such that ``left_min[n] < pmz_array[n] < right_min[n]``.

    Returns
    -------
    fwhm : np.ndarray (float64)
        Interpolated m/z FWHM of peaks where intensity falls to half the apex on the
        left side and right side.

    Notes
    -----
    - Uses linear interpolation (:func:`np.interp`) between the sampled
      points bracketing the half-maximum level.
    - The right boundary is interpolated on a reversed window, so the
      intensity argument is monotonically decreasing.
    - The FWHM width itself is ``fwhm_right - fwhm_left``; callers
      compute it rather than this function returning a width directly.
    - Does not mutate input arrays.
    """
    n_peaks = pmz_array.size

    fwhm_left = np.empty(n_peaks, dtype= np.float64)
    fwhm_right = np.empty(n_peaks, dtype= np.float64)
    for n in range(n_peaks):
        lm =  left_min[n]
        rm =  right_min[n]
        vm = pint_array[n]
        pp = pmz_array[n]
        half_max = vm / 2.0
        fwhm_left[n] = np.interp(
        half_max, intens[lm : pp + 1], mz[lm : pp + 1]
        )
        fwhm_right[n] = np.interp(
            half_max, intens[pp : rm + 1][::-1], mz[pp : rm + 1][::-1]
        )
    return fwhm_right - fwhm_left
@njit(cache=True)
def _fwhm_interp(mz: np.ndarray[float],
                 intens: np.ndarray[float],
                 pmz_array: np.ndarray[float], 
                 pint_array: np.ndarray[float], 
                 left_min: np.ndarray[int], 
                 right_min: np.ndarray[int]):
    """Interpolate the FWHM boundaries of each peak.

    Internal kernel for :func:`peakpicker`. For every peak, finds the m/z
    positions where the intensity drops to half its apex value on the
    left and right sides of the peak.

    Parameters
    ----------
    mz, intens : np.ndarray (float64)
        m/z axis and matching intensity profile.
    pmz_array : np.ndarray (int64)
        Apex positions of the peaks (indices into ``intens``).
    pint_array : np.ndarray (float64)
        Apex intensities, one per peak.
    left_min, right_min : np.ndarray (int64)
        Peak-base boundaries (valleys) as indices into ``intens``,
        such that ``left_min[n] < pmz_array[n] < right_min[n]``.

    Returns
    -------
    fwhm : np.ndarray (float64)
        Interpolated m/z FWHM of peaks where intensity falls to half the apex on the
        left side and right side.

    Notes
    -----
    - Uses linear interpolation (:func:`np.interp`) between the sampled
      points bracketing the half-maximum level.
    - The right boundary is interpolated on a reversed window, so the
      intensity argument is monotonically decreasing.
    - The FWHM width itself is ``fwhm_right - fwhm_left``; callers
      compute it rather than this function returning a width directly.
    - Does not mutate input arrays.
    """
    n_peaks = pmz_array.size

    fwhm_left = np.empty(n_peaks, dtype= np.float64)
    fwhm_right = np.empty(n_peaks, dtype= np.float64)
    for n in range(n_peaks):
        pp = pmz_array[n]
        lm = left_min[n]
        rm = right_min[n]
        half = pint_array[n] * 0.5

        # левый склон: от вершины влево до первого пересечения half
        fwl = mz[lm]                      # fallback: пересечения нет — край окна
        for i in range(pp - 1, lm - 1, -1):
            if intens[i] <= half:
                y0, y1 = intens[i], intens[i + 1]
                x0, x1 = mz[i], mz[i + 1]
                t = (half - y0) / (y1 - y0) if y1 != y0 else 0.0
                fwl = x0 + t * (x1 - x0)
                break
        fwhm_left[n] = fwl

        # правый склон: зеркально
        fwr = mz[rm]
        for i in range(pp + 1, rm + 1):
            if intens[i] <= half:
                y0, y1 = intens[i - 1], intens[i]
                x0, x1 = mz[i - 1], mz[i]
                t = (half - y0) / (y1 - y0) if y1 != y0 else 0.0
                fwr = x0 + t * (x1 - x0)
                break
        fwhm_right[n] = fwr
    return fwhm_right - fwhm_left


@njit(cache=True)
def _peakpicker_core(mz: np.ndarray,
                    intens: np.ndarray,
                    heightfilter: float | None = None,
                    rel_heightfilter: float | None = None,
                    fwhm_min: float | None = None,
                    fwhm_max: float | None = None,
                    SNR_threshold: float | None = 3.5,
                    noise_mz_width: float = 5,
                    fwhm_merge_factor: float | None = None,
                    peaklocation: float = 1,
                    return_areas: bool = False,
                    noise_est_iter: int = 3,
                    resampled_discontinuous: bool = False):
    """Numba kernel for peak detection. Do not call directly.

    Internal implementation of :func:`peakpicker`; inputs are assumed to be
    already validated by the wrapper.

    Parameters
    ----------
    mz, intens : np.ndarray (float64), contiguous
        m/z axis and matching intensity profile.
    spectra_ind : int
        Spectrum index, written into the first column of the output.
    fwhm_min : float or None
        Peak-width filter as lower bound.
    fwhm_max : float or None
        Peak-width filter as upper bound.
    fwhm_merge_factor : float or None
        Merge peaks closer than ``FWHM * fwhm_merge_factor``.
    heightfilter : float or None
        Drop peaks with apex intensity below this value.
    rel_heightfilter : float or None
        Drop peaks whose apex intensity is below this fraction of the
        spectrum maximum.
    peaklocation : float
        Fraction of peak height for the barycentric centre and merge thresholds.
    noise_est_iter : int
        Noise-estimation iterations (>= 1).
    SNR_threshold : float or None
        Drop peaks with SNR below this threshold.
    noise_mz_width : float
        Width of the noise window (in points when ``discret_coeffs`` is None).
    return_areas : bool
        Whether to compute peak areas.
    resampled_discontinuous : bool
        Whether the input arrays are resampled discontiniuous.

    Returns
    -------
    tuple of ndarrays
        ``(peak_mz_idx, peak_intensity, areas, snr, left_idx, right_idx,
        fwhm, noise_std, noise_mean)``. Positions are *indices*, not m/z;
        the wrapper converts them to m/z and orders columns via ``headers``.

    Notes
    -----
    - Does not mutate input arrays.
    - Expects contiguous float64 arrays; pass ``np.ascontiguousarray`` copies.
    """

    # Remove zero/valley plateaus so the valley detector only sees meaningful
    # profile transitions. The SAME mask is applied to both intens and mz so
    # the two arrays stay length-aligned; mismatched domains make the downstream
    # kernels (SNR windows, FWHM, area) index a shorter array and can stall or
    # crash a worker process under multiprocessing.
    float_threshold = np.finfo(intens.dtype).eps * 10.0
    if resampled_discontinuous:
        if intens.size < 2:
            empty_f64 = np.empty(0, dtype=np.float64)
            return (empty_f64, empty_f64, empty_f64, empty_f64,
                    empty_f64, empty_f64, empty_f64, empty_f64, empty_f64)
        non_zero_plaetau_mask = intens > float_threshold
        valley_dots = np.abs(intens[1:] - intens[:-1]) > float_threshold
        non_zero_plaetau_mask[1:-1] = non_zero_plaetau_mask[1:-1] | valley_dots[:-1] | valley_dots[1:]
        non_zero_plaetau_mask[0] = non_zero_plaetau_mask[1]
        non_zero_plaetau_mask[-1] = non_zero_plaetau_mask[-2]
        intens = intens[non_zero_plaetau_mask]
        mz = mz[non_zero_plaetau_mask]

    xsize = intens.size
    if xsize < 2:
        empty_f64 = np.empty(0, dtype=np.float64)
        return (empty_f64, empty_f64, empty_f64, empty_f64,
                empty_f64, empty_f64, empty_f64, empty_f64, empty_f64)
    
    valley_dots = np.where(np.abs(intens[1:] - intens[:-1]) > float_threshold)[0]
    valley_dots = _append(valley_dots, xsize - 1)
    loc_min = np.diff(intens[valley_dots])
    loc_min = (np.array([True, *(loc_min < 0)])) & np.array(([*(loc_min > 0), True]))

    left_min = _prepend(valley_dots[:-1], -1)[loc_min][:-1] + 1
    right_min = valley_dots[loc_min][1:]

    if resampled_discontinuous:
        pmz_array, pint_array, left_min, right_min, non_plaetau_mask  = _compute_max_with_ext_correction(mz, intens, left_min, right_min)
    else:
        pmz_array, pint_array = _compute_max(intens, left_min, right_min)
        non_plaetau_mask = None

    # Remove peaks below the height, relative height
    if heightfilter is not None and rel_heightfilter is not None:
        k = (pint_array >= heightfilter) & (pint_array/max(intens) >= rel_heightfilter)
        pint_array = pint_array[k]
        left_min = left_min[k]
        right_min = right_min[k]
        pmz_array = pmz_array[k]
    elif heightfilter is not None:
        k = (pint_array >= heightfilter)
        pint_array = pint_array[k]
        left_min = left_min[k]
        right_min = right_min[k]
        pmz_array = pmz_array[k]
    elif rel_heightfilter is not None:
        k = (pint_array/max(intens) >= rel_heightfilter)
        pint_array = pint_array[k]
        left_min = left_min[k]
        right_min = right_min[k]
        pmz_array = pmz_array[k]

    

    if SNR_threshold is not None:
        pmz_array, pint_array, left_min, right_min, noise_std, noise_mean = _snr_filter(mz,
                                                                                        intens,
                                                                                        pmz_array,
                                                                                        pint_array, 
                                                                                        left_min, 
                                                                                        right_min, 
                                                                                        SNR_threshold,
                                                                                        noise_mz_width,
                                                                                        noise_est_iter,
                                                                                        non_plaetau_bool = non_plaetau_mask)
    else:
        n_peaks = pint_array.size
        noise_std = np.ones(n_peaks,dtype = np.float64)
        noise_mean = np.zeros(n_peaks,dtype = np.float64)
    
    fwhm = _fwhm_interp(mz,intens,pmz_array,pint_array, left_min, right_min)
    if fwhm_min is None and fwhm_max is None:
        pass  
    else:
        
        k = np.ones(len(fwhm), dtype=np.bool_)

        if fwhm_min is not None:
            k &= fwhm >= fwhm_min

        if fwhm_max is not None:
            k &= fwhm <= fwhm_max

        pmz_array = pmz_array[k]
        pint_array = pint_array[k]
        left_min = left_min[k]
        right_min = right_min[k]
        fwhm = fwhm[k]
        noise_std = noise_std[k]
        noise_mean = noise_mean[k]
    
    if fwhm_merge_factor is not None:
        n_peaks = pmz_array.size
        eps = np.sqrt(np.finfo(np.float64).eps)
        # Индексы переразбитых пиков
        j_prealloc = np.empty(n_peaks, dtype=np.int64) # Выносим за цикл while, так как считаем, что почти не затронет памяти, но сэкономит время на создание нового массива в памяти в цикле while
        while True:
            fwhm_res = fwhm*fwhm_merge_factor
            peak_thld = pint_array*peaklocation - eps
            pkmz = np.empty(n_peaks, dtype=np.float64)
            
            for n in range(n_peaks):
                lm = left_min[n]
                rm = right_min[n]
                th = peak_thld[n]

                sum_int = 0.0
                sum_mz_int = 0.0
                any_ = False
                for i in range(lm, rm):
                    intens_value = intens[i]
                    if intens_value > th:
                        sum_int += intens_value
                        sum_mz_int += mz[i]*intens_value
                        any_ = True
                pkmz[n] = sum_mz_int / sum_int if any_ else np.nan

            dpkmz = np.empty(n_peaks + 1, dtype=np.float64)
            for n in range(1, n_peaks):
                dpkmz[n] = pkmz[n] - pkmz[n - 1]
            dpkmz[0] = np.inf
            dpkmz[-1] = np.inf


            count = 0
            for n in range(1, n_peaks):
                prev_n = n - 1
                d = dpkmz[n]
                if d <= fwhm_res[prev_n] and d <= dpkmz[prev_n] and d < dpkmz[n + 1]:
                    j_prealloc[count] = prev_n
                    count += 1
            j = j_prealloc[:count]
            j_size = j.size
            if j_size == 0:
                break

            for unres_peak_idx in range(j_size):
                idx = j[unres_peak_idx]
                idx_next = idx + 1
                if pint_array[idx_next] > pint_array[idx]:
                    pint_array[idx] = pint_array[idx_next]
                    pmz_array[idx] = pmz_array[idx_next]
                    noise_mean[idx] = noise_mean[idx_next]
                    noise_std[idx] = noise_std[idx_next]
            # Deleting merged peaks data
            keep_mask = np.ones(n_peaks, dtype=np.bool_)
            keep_mask[j] = False
            keep_mask_r = np.ones(n_peaks, dtype=np.bool_)
            keep_mask_r[j+1] = False
            
            left_min = left_min[keep_mask_r]
            right_min = right_min[keep_mask]
            pint_array = pint_array[keep_mask_r]
            noise_std = noise_std[keep_mask_r]
            noise_mean = noise_mean[keep_mask_r]
            pmz_array = pmz_array[keep_mask_r]

            # Обновляем FWHM-массивы (нужно для адаптивного режима)
            fwhm = fwhm[keep_mask_r]
            n_peaks = left_min.size

    # Correcting peak extension size for big peaks
    left_bool = (pmz_array - left_min) > 2
    right_bool = (right_min - pmz_array) > 2
    if left_bool.any():
        left_min[left_bool] += 1
    if right_bool.any():
        right_min[right_bool] -= 1

    # compute peaks area
    n_peaks = left_min.size
    areas = np.empty(n_peaks, dtype=np.float64)
    if return_areas:
        for idx in range(n_peaks):
            start = left_min[idx]
            end = right_min[idx] + 1
            intens_slice = intens[start:end]
            mz_slice = mz[start:end]
            min_intens = np.min(intens_slice)
            if min_intens < 0:
                offset = -min_intens
            else:
                offset = 0
            area = 0.0
            for i in range(intens_slice.size-1):
                y1 = intens_slice[i] + offset 
                y2 = intens_slice[i+1] + offset
                x1, x2 = mz_slice[i], mz_slice[i+1]
                area += (y1 + y2) * (x2 - x1) / 2
            areas[idx] = area
    SNR = (pint_array - noise_mean)/noise_std
    return mz[pmz_array], pint_array, areas, SNR, mz[left_min], mz[right_min], fwhm, noise_std, noise_mean

def _index_to_segment(arr):
    """Group a sorted array of consecutive indices into ``(start, end)`` ranges.

    Parameters
    ----------
    arr : iterable of int
        Sorted integer indices.

    Returns
    -------
    list of tuple
        List of half-open ``(start, end)`` segments covering *arr*.
    """
    ranges = []
    for _, group in groupby(enumerate(arr), lambda pair: pair[1] - pair[0]):
        group_list = list(group)
        start = group_list[0][1]
        end = group_list[-1][1] + 1
        ranges.append((start, end))
    # return np.asarray(ranges, dtype=np.int64)
    return ranges

@njit(cache=True)
def _compute_max_with_ext_correction(mz: np.ndarray,
                                    intens: np.ndarray,
                                    left_min: np.ndarray,
                                    right_min: np.ndarray):
    """Locate peak maxima and correct boundaries for plateau/gap artefacts.

    For each peak the apex (maximum intensity and its index) is found within
    ``[left_min, right_min]``. Wide peaks whose left/right flanks contain
    plateaus or unusually large m/z gaps have their boundaries tightened so
    the reported peak extent reflects the real signal. A mask of points that
    belong to a plateau is also returned.

    Parameters
    ----------
    mz : np.ndarray
        The m/z scale.
    intens : np.ndarray
        The intensity values aligned with *mz*.
    left_min : np.ndarray
        Left boundary index of each peak (modified in place).
    right_min : np.ndarray
        Right boundary index of each peak (modified in place).

    Returns
    -------
    tuple
        ``(pmz_array, pint_array, left_min, right_min, non_plaetau_bool)``
        where ``pmz_array`` holds apex indices and ``pint_array`` the apex
        intensities.
    """
    # Compute max for every peak
    n_peaks = left_min.size
    pint_array = np.empty(n_peaks,dtype=np.float64)
    pmz_array = np.empty(n_peaks,dtype=np.int64)
    non_plaetau_bool = np.ones(mz.size,dtype=np.bool_)
    for idx in range(n_peaks):
        lm = left_min[idx]
        rm = right_min[idx]
        # pint_array[idx] = np.max(intens[lm:rm])
        # pmz_array[idx] = lm + np.argmax(intens[lm:rm])
        
        max_val = intens[lm]
        max_idx = lm
        min_val = intens[lm]
        dmz = np.zeros(rm - lm, dtype=mz.dtype)
        # dintens = np.zeros(rm - lm, dtype=intens.dtype) # TODO old
        gintens = np.zeros(rm - lm, dtype=intens.dtype)
        count = 0

        for i in range(lm + 1, rm+1):
            val = intens[i]
            dmz[count] = mz[i] - mz[i-1]
            # dintens[count] = val - intens[i-1] # TODO old
            gintens[count] = (val - intens[i-1])/dmz[count] # TODO experimental

            if val > max_val:
                max_val = val
                max_idx = i
            if val < min_val:
                min_val = val
            count += 1

        pint_array[idx] = max_val
        pmz_array[idx] = max_idx
        base_peak_threshold = min_val + (max_val - min_val)*0.05
        
        # Correcting m/z gaps for big peaks extensions plateau
        if max_idx - lm > 3:
            med_left = np.median(dmz[:max_idx-lm+1])

            base_bool = intens[lm:max_idx] < base_peak_threshold
            left_gintens = gintens[:max_idx-lm]

            plaetau_bool = (left_gintens < np.max(left_gintens)*0.01 ) & base_bool
            if plaetau_bool.sum() >= 5:
                non_plaetau_bool[lm:max_idx] = ~plaetau_bool

            gaps_idx = np.where((dmz[:max_idx-lm]/med_left > 3) | plaetau_bool)[0]

            if gaps_idx.size > 0:
                left_min[idx] = lm + gaps_idx[-1]+1

        if rm - max_idx > 3:
            med_right = np.median(dmz[max_idx-lm:rm-lm+1])

            right_gintens = gintens[max_idx-lm:rm-lm+1]
            base_bool = intens[max_idx+1:rm+1] < base_peak_threshold
            plaetau_bool = (right_gintens > np.min(right_gintens)*0.01 ) & base_bool
            if plaetau_bool.sum() >= 5:
                non_plaetau_bool[max_idx+1:rm+1] = ~plaetau_bool

            gaps_idx = np.where((dmz[max_idx-lm:rm-lm+1]/med_right > 3) | plaetau_bool)[0]

            if gaps_idx.size > 0:
                right_min[idx] = max_idx + gaps_idx[0]

    return pmz_array, pint_array, left_min, right_min, non_plaetau_bool

@njit(cache=True)
def _compute_max(intens: np.ndarray,
                 left_min: np.ndarray,
                 right_min: np.ndarray):
    """Find the apex intensity and index of each peak.

    Parameters
    ----------
    intens : np.ndarray
        The intensity values.
    left_min : np.ndarray
        Left boundary index of each peak.
    right_min : np.ndarray
        Right boundary index of each peak.

    Returns
    -------
    tuple of np.ndarray
        ``(pmz_array, pint_array)`` — apex indices and apex intensities.
    """
    n_peaks = left_min.size
    pint_array = np.empty(n_peaks,dtype=np.float64)
    pmz_array = np.empty(n_peaks,dtype=np.int64)
    for idx in range(n_peaks):
        lm = left_min[idx]
        rm = right_min[idx]

        max_val = intens[lm]
        max_idx = lm

        for i in range(lm + 1, rm+1):
            val = intens[i]
            if val > max_val:
                max_val = val
                max_idx = i


        pint_array[idx] = max_val
        pmz_array[idx] = max_idx
    return pmz_array, pint_array