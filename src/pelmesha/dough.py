'''various utility classes used by the library'''
import numpy as np
from typing import Any
from dataclasses import dataclass, field
from tqdm.auto import tqdm
import warnings
import queue
import threading
import heapq
import sys
from multiprocessing import cpu_count
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import count

class LinkedList(np.ndarray):
    """
    NumPy ndarray subclass that keeps a second "linked" array in sync for
    element-wise updates and structural operations (sort, delete, reshape).

    Attributes
    ----------
    linked_array : array_like or None
        Secondary array kept in sync with the primary array.

    Methods
    -------
    sync_sort()
        Sort values and apply the same permutation to `linked_array`.
    sync_delete(index)
        Delete items by index in both arrays and return a new object when a
        `linked_array` is present.
    sync_reshape(size)
        Reshape both arrays consistently and return a new object when a
        `linked_array` is present.
    """
    def __new__(cls, input_array, linked_array=None):
        """
        Create a LinkedList view over an input array and attach an optional
        linked array.

        Parameters
        ----------
        input_array : array_like
            Data used to construct the primary ndarray view.
        linked_array : array_like or None, optional
            A secondary array to keep in sync with the primary array. Should be
            broadcast-compatible for the operations used (typically 1-D with the
            same length as `input_array`).

        Returns
        -------
        LinkedList
            An instance viewing `input_array` with a `linked_array` attribute
            set to the provided secondary array.
        """
        obj = np.asarray(input_array).view(cls)
        obj.linked_array = linked_array
        return obj

    def __array_finalize__(self, obj):
        """
        Finalize the view creation, propagating the `linked_array` attribute.

        Parameters
        ----------
        obj : ndarray or None
            The source object from which the view is derived. When None, the
            method is called from `__new__` and no action is required.

        Returns
        -------
        None
            This method does not return a value.
        """
        if obj is None: return
        self.linked_array = getattr(obj, 'linked_array', None)

    def __setitem__(self, index, value):
        """
        Set items and mirror the assignment into the linked array if present.

        Parameters
        ----------
        index : int, slice, or array_like
            Index specification for item assignment.
        value : Any
            Value(s) to assign at the specified index.

        Returns
        -------
        None
            This method does not return a value.
        """
        super().__setitem__(index, value)
        if self.linked_array is not None:
            self.linked_array[index] = value

    def sync_sort(self):
        """
        Sort the array in ascending order and apply the same permutation to the
        linked array.

        Returns
        -------
        None
            In-place operation; no return value.
        """
        sort_indices = np.argsort(self)
        sorted_self = self[sort_indices]
        sorted_linked = self.linked_array[sort_indices]

        self[:] = sorted_self
        self.linked_array[:] = sorted_linked

    def sync_delete(self, index):
        """
        Delete the specified index/indices from the array and its linked array.

        Parameters
        ----------
        index : int, slice, or array_like
            Indices to remove. Passed to ``np.delete``.

        Returns
        -------
        LinkedList or ndarray
            A new `LinkedList` with the specified entries removed when a
            `linked_array` is present; otherwise, a regular ndarray.
        """
        new_self = np.delete(self, index)
        if self.linked_array is not None:
            new_linked_array = np.delete(self.linked_array, index, axis=0)
            return LinkedList(new_self, new_linked_array)
        return new_self

    def sync_reshape(self,size):
        """
        Reshape both the array and the linked array to the specified size.

        Parameters
        ----------
        size : tuple of int
            New shape to apply to both arrays. Must be compatible with the
            number of elements.

        Returns
        -------
        LinkedList or ndarray
            A new `LinkedList` if a `linked_array` exists; otherwise, a regular
            ndarray.
        """
        new_self = np.reshape(self, size)
        if self.linked_array is not None:
            new_linked_array = np.reshape(self.linked_array, size)
            return LinkedList(new_self, new_linked_array)
        return new_self

    def sync_split(self,indices_or_sections,axis=0):
        """
        Split both the array and the linked array into multiple sub-arrays.

        Parameters
        ----------
        indices_or_sections : int or 1-D array_like
            If an integer, it indicates the number of equal splits to make.
            If an array, it indicates the indices at which to split.
        axis : int, optional
            Axis along which to split. Default is 0.

        Returns
        -------
        list of LinkedList or ndarray
            A list of `LinkedList` objects if a `linked_array` exists;
            otherwise, a list of regular ndarray arrays.
        """
        split_self = np.array_split(self, indices_or_sections, axis=axis)
        if self.linked_array is not None:
            split_linked = np.array_split(self.linked_array, indices_or_sections, axis=axis)
            return [LinkedList(s, l) for s, l in zip(split_self, split_linked)]
        return split_self
    
class AdaptiveParameter():
    """A parameter whose value is resolved dynamically by an adaptation rule.

    Holds a base *parameter* and an *adaptation_rule*. When the instance is
    called, the rule is applied to produce the resolved ``implicit`` value;
    until then the object behaves as the base *parameter*. Arithmetic,
    comparison, and array operations are proxied to the current ``implicit``
    value.
    """
    def __init__(self, parameter, adaptation_rule):
        """Initialise the adaptive parameter.

        Parameters
        ----------
        parameter : Any
            Base value used before the adaptation rule is applied.
        adaptation_rule : callable
            Callable that receives the base *parameter* (plus any extra
            positional arguments passed to :meth:`__call__`) and returns the
            resolved ``implicit`` value.
        """
        self.parameter = parameter
        self.adaptation_rule = adaptation_rule
        self.implicit = None
    def __index__(self):
        """Return the current ``implicit`` value (or the base parameter if unset)."""
        return self.implicit if self.implicit is not None else self.parameter
    def __repr__(self):
        """Return a string of the resolved ``implicit`` value or the base parameter."""
        return f"{self.implicit}" if self.implicit is not None else f"{self.parameter}"

    def __call__(self, *args, **kwargs):
        """Resolve and return the implicit value by applying the adaptation rule.

        If the currently resolved value is callable and keyword arguments are
        supplied, the call is forwarded to it. Otherwise the adaptation rule is
        applied to the base parameter (when callable), or the base parameter is
        returned unchanged.
        """
        if callable(self.implicit) and kwargs: # TODO: weakspot with kwargs
            return self.implicit(*args, **kwargs)
        if callable(self.adaptation_rule):
            self.implicit = self.adaptation_rule(self.parameter, *args)
        else:
            self.implicit = self.parameter
        return self.implicit
    def __len__(self):
        """Return the length of the resolved value, or a boolean-like size.

        Returns ``True`` when the resolved value is callable and ``False`` when
        it is ``None``; otherwise the length of the resolved value.
        """
        if callable(self.implicit): # TODO: weakspot for None len
            return True
        elif self.implicit is None:
            return False
        return len(self.implicit)
    def __array__(self):
        """Convert the resolved ``implicit`` value to a NumPy array."""
        return np.array(self.implicit)
    # Arithmetic operations
    def __add__(self, other):
        """Add *other* to the resolved value."""
        return self.implicit + other
    def __sub__(self, other):
        """Subtract *other* from the resolved value."""
        return self.implicit  - other
    def __mul__(self, other):
        """Multiply the resolved value by *other*."""
        return self.implicit * other
    def __truediv__(self, other):
        """Divide the resolved value by *other*."""
        return self.implicit / other
    def __floordiv__(self, other):
        """Floor-divide the resolved value by *other*."""
        return self.implicit // other
    def __mod__(self, other):
        """Return the resolved value modulo *other*."""
        return self.implicit % other
    def __pow__(self, other):
        """Raise the resolved value to the power *other*."""
        return self.implicit ** other
    # Comparison operations
    def __eq__(self, other):
        """Return whether the resolved value equals *other*."""
        return self.implicit == other
    def __ne__(self, other):
        """Return whether the resolved value differs from *other*."""
        return self.implicit != other
    def __lt__(self, other):
        """Return whether the resolved value is less than *other*."""
        return self.implicit < other
    def __le__(self, other):
        """Return whether the resolved value is less than or equal to *other*."""
        return self.implicit <= other
    def __gt__(self, other):
        """Return whether the resolved value is greater than *other*."""
        return self.implicit > other
    def __ge__(self, other):
        """Return whether the resolved value is greater than or equal to *other*."""
        return self.implicit >= other
    
# Indexers
class Indexator(np.ndarray):
    """
    A numpy ndarray subclass that represents a collection of index segments ``(start, end)``
    and provides iteration over individual indices.

    :param idxs: Index segments as a 2-D array of shape ``(n, 2)`` or a 1-D array of length 2.
    :type idxs: np.ndarray or list

    :raises ValueError: If a 1-D array does not have exactly 2 elements.
    """
    def __new__(cls, idxs):
        """Create an :class:`Indexator` from index segments.

        Parameters
        ----------
        idxs : array_like
            Index segments as a 2-D array of shape ``(n, 2)`` or a 1-D array
            of length 2. Values are cast to ``int64``.

        Returns
        -------
        Indexator
            A view of the supplied segments.

        Raises
        ------
        ValueError
            If a 1-D input does not contain exactly two elements.
        """
        if not isinstance(idxs, np.ndarray):
            idxs = np.array(idxs, dtype=np.int64)
        if len(idxs.shape) == 1:
            if idxs.shape[0] != 2:
                raise ValueError('Indexes must be a 2D array with shape (n, 2)')
            idxs = idxs[np.newaxis, :]
        return np.asarray(idxs, dtype=np.int64).view(cls)
    def __getitem__(self, index):
        """Index the segments, preserving the :class:`Indexator` type for 2-D results.

        Parameters
        ----------
        index : int, slice, or array_like
            Index specification applied to the underlying segment array.

        Returns
        -------
        Indexator, ndarray, or scalar
            A 2-D result is returned as an :class:`Indexator`; rows, columns and
            scalars are returned as plain NumPy objects.
        """
        res = super().__getitem__(index)
        
        # If the result is a 2-D matrix, return it as an Indexator.
        if isinstance(res, np.ndarray) and len(res.shape) == 2:
            return res.view(Indexator)
            
        # For a row, column, or scalar, return a plain NumPy object.
        return res.view(np.ndarray) if isinstance(res, np.ndarray) else res
    
    @property
    def count(self):
        """
        Return the total number of individual indices across all segments.

        :return: Total count of indices.
        :rtype: int
        """
        full_size = 0
        for segment in self.view(np.ndarray):
            full_size += np.diff(segment)
        return full_size[0]
    def __iter__(self):
        """Yield every individual index contained in the segments."""
        for start, end in self.view(np.ndarray):
            yield from range(start, end)
class SliceIndexator(Indexator):
    """
    An :class:`Indexator` subclass that yields Python ``slice`` objects instead of individual indices.

    :param idxs: Index segments as a 2-D array of shape ``(n, 2)`` or a 1-D array of length 2.
    :type idxs: np.ndarray or list
    """
    def __iter__(self):
        """Yield a ``slice(start, end)`` for each stored segment."""
        for start, end in self.view(np.ndarray):
            yield slice(start, end)

def _run_with_file_ids(func, file_ids, *args, **kwargs):
    """Run *func* and return ``(file_id, roi, result)``.

    Parameters
    ----------
    func : callable
        Function to execute.
    file_ids : tuple
        ``(file_id, roi)`` identifying the source being processed.
    *args, **kwargs
        Forwarded to *func*.

    Returns
    -------
    tuple
        ``(file_id, roi, func(*args, **kwargs))``.
    """
    file_id, roi = file_ids
    return file_id, roi, func(*args, **kwargs)
def _skipped_roi_marker(payload):
    """Return a ``(file_id, roi, None)`` marker for a skipped ROI.

    Parameters
    ----------
    payload : tuple
        ``(file_id, roi)`` pair for the skipped source.

    Returns
    -------
    tuple
        ``(file_id, roi, None)`` signalling that no result was produced.
    """
    file_id, roi = payload
    return file_id, roi, None

@dataclass
class ProgressConfig:
    """
    Tunable settings for progress-bar rendering.

    Keeping these values in one object means rendering behaviour can be changed
    without touching pipeline code (no hardcoded magic numbers).

    Attributes
    ----------
    enabled : bool
        When ``False``, secondary bars are not created at all, but progress is
        still counted so completion logic keeps working.
    first_secondary_position : int
        Lowest terminal row a secondary bar may occupy. It is raised
        automatically so secondary bars always sit *below* the main bar.
    max_secondary : int | None
        Number of persistent secondary bars created up front. ``None`` means
        "one per CPU" (the natural concurrency bound). Tasks beyond this limit
        still run and count progress, they just do not get a visible bar.
    leave_secondary : bool
        Whether a finished secondary bar stays on screen. ``False`` keeps the
        block compact by reusing its row for the next bar.
    dynamic_ncols : bool
        Let tqdm re-measure the terminal width, preventing line-wrap drift.
    mininterval : float
        Minimum seconds between redraws of a single bar (throttling).
    desc_maxlen : int | None
        If set, longer descriptions are truncated so a bar never wraps.
    output_stream : Any
        Stream used by :meth:`MultiProcessorManager.write` / ``warn``.
        ``None`` means ``sys.stderr`` (the same stream tqdm bars use).
    """
    enabled: bool = True
    first_secondary_position: int = 1
    max_secondary: int | None = None
    leave_secondary: bool = False
    dynamic_ncols: bool = False
    mininterval: float = 0.1
    desc_maxlen: int | None = None
    output_stream: Any = None


def _tqdm_is_notebook() -> bool:
    """True when ``tqdm.auto`` resolved to the notebook backend."""
    return getattr(tqdm, "__module__", "").startswith("tqdm.notebook")


def _in_jupyter() -> bool:
    """True when running inside a Jupyter kernel (notebook/lab/VSCode)."""
    try:
        from IPython import get_ipython
        shell = get_ipython()
    except Exception:
        return False
    return shell is not None and type(shell).__name__ == "ZMQInteractiveShell"


def _resolve_bar_factory():
    """
    Return ``(bar_factory, is_notebook)`` for the current environment.

    In Jupyter, tqdm's ANSI row positioning does not work, so the notebook
    widget backend is required; otherwise bars would overwrite each other.
    """
    if _in_jupyter():
        try:
            from tqdm.notebook import tqdm as notebook_tqdm
            return notebook_tqdm, True
        except Exception:
            return tqdm, False
    return tqdm, _tqdm_is_notebook()


class _BarPool:
    """
    A fixed set of persistent progress bars, created once and reused.

    Creating a bar lazily for every task is what makes new bars appear *below*
    the latest printed messages (very visible in notebooks, where ``position``
    is ignored). Instead, this pool creates all bars up front — before any
    message is printed — so they form one stable block. A task borrows a bar,
    resets it, and returns it when done; no new bar is ever created mid-run.

    Parameters
    ----------
    size : int
        Number of bars to create. ``0`` disables rendering entirely.
    first_position : int
        Terminal row of the first bar (used only in a real terminal; notebooks
        ignore positions and stack widgets in creation order).
    config : ProgressConfig
        Rendering options.
    is_notebook : bool
        When True, positions are not passed to tqdm.
    """

    def __init__(self, size: int, first_position: int,
                 config: "ProgressConfig", is_notebook: bool,
                 bar_factory: Any = None):
        """Initialise the pool of reusable progress bars.

        Parameters
        ----------
        size : int
            Number of persistent bars to manage. ``0`` disables rendering.
        first_position : int
            Terminal row of the first bar (ignored in notebooks).
        config : ProgressConfig
            Rendering options shared by every bar.
        is_notebook : bool
            When ``True``, positions are not passed to tqdm.
        bar_factory : callable, optional
            Factory used to create bars; defaults to :data:`tqdm`.
        """
        self._size = max(0, int(size))
        self._first = max(0, int(first_position))
        self._config = config
        self._is_notebook = is_notebook
        self._bar_factory = bar_factory or tqdm
        self._bars: list[Any] = []
        self._free: list[int] = list(range(self._size))
        self._created = False

    @property
    def size(self) -> int:
        """Number of persistent bars managed by the pool."""
        return self._size

    @property
    def active(self) -> int:
        """Number of bars currently borrowed by a task."""
        return self._size - len(self._free)

    def ensure_created(self) -> None:
        """Create every bar once. Call before any output is printed."""
        if self._created or self._size == 0:
            return
        cfg = self._config
        for i in range(self._size):
            kwargs = dict(total=0, desc="", unit="batches",
                          leave=cfg.leave_secondary)
            if not self._is_notebook:
                kwargs.update(
                    dynamic_ncols=cfg.dynamic_ncols,
                    mininterval=cfg.mininterval,
                    position=self._first + i,
                )
            self._bars.append(self._bar_factory(**kwargs))
        self._created = True

    def get(self, index: int | None):
        """Return the bar at *index*, or ``None`` if it does not exist."""
        if index is None or index < 0 or index >= len(self._bars):
            return None
        return self._bars[index]

    def acquire(self, total: int, desc: str, unit: str,
                initial: int = 0) -> int | None:
        """Borrow the lowest free bar and configure it. None if all busy."""
        self.ensure_created()
        if not self._free:
            return None
        index = heapq.heappop(self._free)
        bar = self._bars[index]
        bar.reset(total=total)
        if initial:
            # A task may get its bar after some batches already completed.
            bar.update(initial)
        bar.set_description(desc)
        bar.unit = unit
        return index

    def update(self, index: int | None, n: int = 1) -> None:
        """Advance the bar at *index* by *n* steps (no-op if missing)."""
        bar = self.get(index)
        if bar is not None:
            bar.update(n)

    def release(self, index: int | None) -> None:
        """Return a bar to the pool and clear its label."""
        if index is None or index < 0 or index >= len(self._bars):
            return
        if index in self._free:
            return
        bar = self._bars[index]
        bar.reset(total=0)
        bar.set_description("")
        heapq.heappush(self._free, index)

    def close(self) -> None:
        """Close every bar and reset the pool to its initial state."""
        for bar in self._bars:
            try:
                bar.close()
            except Exception:
                pass
        self._bars.clear()
        self._free = list(range(self._size))
        self._created = False


@dataclass(slots=True)
class PartState:
    """
    Support class for MultiProcessorManager with meta and progress bar for each part of the job.
    """
    n_batches: int
    meta: Any = None
    pbar: Any = None
    bar_index: int | None = None  # index of the borrowed bar in the persistent pool
    progress: int = 0             # batches reported so far (independent of the bar)

@dataclass(slots=True)
class JobState:
    """
    Support class for MultiProcessorManager with meta, file writer and process state.
    """
    n_parts: int
    done: int = 0
    meta: Any = None
    writer: Any = None
    parts: dict[Any, PartState] = field(default_factory=dict)

class MultiProcessorManager:
    """
    Manager for multi-processor workflows with progress bars.
    
    Parameters
    ----------
    dataset : DataSet
        The dataset to process.
    cpu_count : int
        The number of CPUs to use.
    """

    def __init__(self,
                 main_bar: tqdm = None,
                 cpu_count: int = 1,
                 max_processing_batches_order: int = 3,
                 progress_config: ProgressConfig | None = None):
        """Initialise the multi-processor manager.

        Parameters
        ----------
        main_bar : tqdm, optional
            Main progress bar updated once per completed job part.
        cpu_count : int, optional
            Number of worker processes (``1`` runs in-process).
        max_processing_batches_order : int, optional
            Maximum number of pending batches buffered in the queue.
        progress_config : ProgressConfig, optional
            Rendering options for the secondary progress bars.
        """
        self.cpu_count = cpu_count
        self.main_pbar = main_bar
        self._config = progress_config or ProgressConfig()
        # Secondary bars must start strictly below the main bar. With the usual
        # main bar at row 0, the first free row is 1. tqdm stores ``pos=None``
        # unless a position was given explicitly, so treat that as row 0.
        if main_bar is None:
            main_row = -1
        else:
            main_row = max(0, getattr(main_bar, "pos", 0) or 0)
        first_row = max(self._config.first_secondary_position, main_row + 1)

        # In Jupyter, tqdm's ANSI row positioning does not work, so use the
        # notebook widget backend and reuse the same widgets via reset().
        self._is_jupyter = _in_jupyter()
        self._bar_factory, self._is_notebook = _resolve_bar_factory()
        pool_size = self._config.max_secondary
        if pool_size is None:
            pool_size = max(1, cpu_count)
        if not self._config.enabled or (self._is_jupyter and not self._is_notebook):
            pool_size = 0
        self._bars = _BarPool(
            size=pool_size,
            first_position=first_row,
            config=self._config,
            is_notebook=self._is_notebook,
            bar_factory=self._bar_factory,
        )
        self.jobs = {}
        self._jobs_lock = threading.Lock()
        if cpu_count > 1:
            self._pool = ProcessPoolExecutor(self.cpu_count)
        else:
            self._pool = None
        self.batcher = None
        # self._max_jobs = max_processing_batches_order
        self._batch_queue = queue.Queue(maxsize = max_processing_batches_order)

        self._id_counter = count()
        self._id_counter_lock = threading.Lock()

        self._cancel = threading.Event()        # emergency termination flag
        self._batcher_error = None              # excluding from thread
        self._closed = False                    # double-close protection
        
    def __iter__(self):
        """Iterate over completed batches, running them in-process or via a pool.

        Yields
        ------
        Any
            Results produced by the batcher's partial functions. With
            ``cpu_count > 1`` work is dispatched to a
            :class:`~concurrent.futures.ProcessPoolExecutor`; otherwise batches
            are executed sequentially in the current process.
        """
        # Create all bars up front, before the batcher can print anything, so
        # they form one stable block instead of being appended below messages.
        self._bars.ensure_created()
        self.batcher.start()
        tasks_limit = self.cpu_count * 2
        if self._pool is not None:
            tasks = set()
            try:
                batch = self._batch_queue.get()
                if batch is None:
                    if self._batcher_error is not None:
                        raise RuntimeError("batcher thread failed") from self._batcher_error
                    else:
                        raise ValueError("First batch is None")
                partial_function, batches = batch
                tasks = {self._pool.submit(partial_function, b) for b in batches}
                while True:
                    if len(tasks) <= tasks_limit and batch is not None:
                        try:
                            batch = self._batch_queue.get(timeout=0.1)
                        except queue.Empty:
                            if self._batcher_error is not None:
                                raise RuntimeError("batcher thread failed") from self._batcher_error
                            batch = False
                        if batch is not None and batch:
                            partial_function, batches = batch
                            # partial_function, batches = next(self.batch_generator())
                            tasks.update({self._pool.submit(partial_function, b) for b in batches})

                    done, tasks = wait(tasks, return_when=FIRST_COMPLETED)
                    for task in done:
                        yield task.result()
                    if self._cancel.is_set() or (batch is None and len(tasks) == 0):
                        if self._batcher_error is not None:
                            raise RuntimeError("batcher thread failed") from self._batcher_error
                        break
            except GeneratorExit:
                self._cancel.set()
                for t in tasks: t.cancel()
                raise
            except BaseException:
                self._cancel.set()                # останавливаем батчер
                for t in tasks: t.cancel()
                raise
        else:
            for partial_function, batches in self.batch_generator(): 
                for b in batches:
                    yield partial_function(b) 
    
    def _batcher_runner(self, target, args, kwargs):
        """Run the batching *target* in a worker thread.

        Captures any exception raised by *target* into ``self._batcher_error``
        and signals cancellation so the consumer can re-raise it. A ``None``
        sentinel is always pushed onto the queue on exit.
        """
        try:
            target(self, *args, **kwargs)
        except BaseException as e:
            self._batcher_error = e
            self._cancel.set()
        finally:
            try:
                self._batch_queue.put_nowait(None)
            except queue.Full:
                pass
    def set_batching_thread(self,
                              batching_function: callable,
                              *args,
                              **kwargs):
        """Create and configure the daemon thread that produces batches.

        Parameters
        ----------
        batching_function : callable
            Function invoked as ``batching_function(manager, *args, **kwargs)``
            to feed batches into the queue.
        *args, **kwargs
            Extra arguments forwarded to *batching_function*.
        """
        self.batcher = threading.Thread(
            target=self._batcher_runner, 
            args=(batching_function, args, kwargs),
            daemon=True)

    def batch_generator(self):
        """Yield batches from the queue until the sentinel or batcher exit.

        Yields
        ------
        tuple
            ``(partial_function, batches)`` produced by the batching thread.

        Raises
        ------
        RuntimeError
            If the batching thread failed.
        """
        while True:
            if self._batcher_error is not None:
                raise RuntimeError("batcher thread failed") from self._batcher_error
            try:
                batch = self._batch_queue.get(timeout=0.1)
            except queue.Empty:
                if self._batcher_error is not None:
                    raise RuntimeError("batcher thread failed") from self._batcher_error
                if self.batcher is None or not self.batcher.is_alive():
                    break
                continue

            if batch is None:
                break            
            yield batch

    def register_job(self, job_id: int, n_parts: int, meta=None) -> None:
        """Register a new job with *n_parts* parts and optional metadata.

        Raises
        ------
        ValueError
            If *job_id* is already registered.
        """
        with self._jobs_lock:
            if job_id in self.jobs:
                raise ValueError(f"job {job_id} already registered")
            self.jobs[job_id] = JobState(n_parts=n_parts, meta=meta)

    def add_part(self, job_id: int, part_id, n_batches: int, meta: Any = None) -> None:
        """Add a part to a registered job.

        Parameters
        ----------
        job_id : int
            Identifier of the parent job.
        part_id : Any
            Identifier of the part within the job.
        n_batches : int
            Number of batches the part is expected to produce.
        meta : Any, optional
            Arbitrary metadata associated with the part.

        Raises
        ------
        ValueError
            If *job_id* has not been registered.
        """
        with self._jobs_lock:
            job = self.jobs.get(job_id)
            if job is None:
                raise ValueError(f"job {job_id} is not registered")
            job.parts[part_id] = PartState(
                n_batches=n_batches, meta=meta
            )

    def finish_part(self, job_id: int) -> bool:
        """
        Finish a part of a job.
        Returns True if all parts are finished.
        Calling ONLY in main thread.
        """

        job = self.jobs.get(job_id)
        if job is None:
            return False
        job.done += 1
        return job.done == job.n_parts
    
    def release_job(self, job_id: int) -> None:
        """Remove a job, closing its writer and returning its progress bars."""
        job = self.jobs.pop(job_id, None)
        if job is None:
            return
        if job.writer is not None:
            job.writer.close()
            job.writer = None
        for part in job.parts.values():
            self._bars.release(part.bar_index)
            part.bar_index = None
            part.pbar = None
        self.update()
        
    def load_journal(self):
        """Load the processing journal (reserved for future use)."""
        pass
    def create_journal(self):
        """Create a new processing journal (reserved for future use)."""
        pass
    def add_to_journal(self):
        """Append an entry to the processing journal (reserved for future use)."""
        pass
    def delete_journal(self):
        """Delete the processing journal (reserved for future use)."""
        pass
    def create_secondary_pbar(self,
                               job_id,
                               part_id,
                               desc: str = "File batches processed",
                               unit: str = "batches"):
        """
        Create (or recycle) the progress bar for one part of a job.

        The bar gets a stable terminal row from the slot pool, so it always sits
        *below* the main bar and never drifts when other parts start or finish.
        If rendering is disabled or the configured limit of concurrent bars is
        reached, no bar is created, but progress is still tracked by
        :meth:`secondary_pbar_update`.
        """
        job = self.jobs.get(job_id, None)
        if job is None:
            raise ValueError(f"Job {job_id} not found")
        part = job.parts.get(part_id, None)
        if part is None:
            raise ValueError(f"Part {part_id} of job {job_id} not found")

        cfg = self._config
        if part.pbar is not None:
            # A bar may only be replaced once its part has finished.
            if part.progress < part.n_batches:
                raise ValueError("Secondary progress bar already exists")
            self._bars.release(part.bar_index)
            part.pbar = None
            part.bar_index = None

        if not cfg.enabled:
            return

        if cfg.desc_maxlen is not None and len(desc) > cfg.desc_maxlen:
            keep = max(0, cfg.desc_maxlen - 3)
            desc = (desc[:keep] + "...") if keep else ""

        index = self._bars.acquire(part.n_batches, desc, unit,
                                   initial=part.progress)
        part.bar_index = index
        part.pbar = self._bars.get(index)

    def batch_queue_put(self, item, timeout: float = 0.1) -> bool:
        """Put *item* on the batch queue, retrying while the queue is full.

        Parameters
        ----------
        item : Any
            Item to enqueue.
        timeout : float, optional
            Seconds to wait between attempts.

        Returns
        -------
        bool
            ``True`` when the item was enqueued, ``False`` if cancellation was
            requested first.
        """
        while not self._cancel.is_set():
            try:
                self._batch_queue.put(item, timeout=timeout)
                return True
            except queue.Full:
                continue
        return False
    
    def get_id(self):
        """Return the next monotonically increasing id, or ``None`` if cancelled."""
        if self._cancel.is_set():
            return None
        with self._id_counter_lock:
            return next(self._id_counter)

    def write(self, message: str = "", *, stream=None) -> None:
        """
        Print a line without corrupting the progress bars.

        In a real terminal ``tqdm.write`` clears the bar block, writes the
        message above it and redraws the bars, so it is safe to call from the
        batcher thread. In a notebook the bars are widgets: a plain ``print``
        appends the message *below* them and leaves the bars in place.
        """
        text = str(message)
        if self._is_notebook:
            # Widgets stay in place; the message is appended below them.
            print(text, file=stream)
        else:
            target = stream if stream is not None else (self._config.output_stream or sys.stderr)
            tqdm.write(text, file=target)

    def warn(self, message: str) -> None:
        """Convenience wrapper around :meth:`write` for warnings."""
        self.write(f"Warning: {message}")
        
    def secondary_pbar_update(self, job_id, part_id, n: int = 1):
        """
        Report ``n`` completed batches for a part.

        Progress is always counted, even when no bar was created (rendering
        disabled or the concurrency limit reached), so the caller can rely on the
        boolean "part finished" result in every configuration.
        """
        job = self.jobs.get(job_id)
        if job is None:
            return False
        part = job.parts.get(part_id)
        if part is None:
            return False

        part.progress += n
        if part.bar_index is not None:
            self._bars.update(part.bar_index, n)
            if part.progress >= part.n_batches:
                self._bars.release(part.bar_index)
                part.bar_index = None
                part.pbar = None
        return part.progress >= part.n_batches
    
    def update(self, n: int = 1):
        """Advance the main progress bar by *n* steps.

        Raises
        ------
        ValueError
            If the progress exceeds the configured total.
        """
        if self.main_pbar is None:
            return
        main_pbar = self.main_pbar
        main_pbar.update(n)
        if main_pbar.n > main_pbar.total:
            raise ValueError("Main progress exceeded total num of batches") # TODO - пока для дебагинга
    
    def close(self):
        """Shut down the manager, stopping the batcher and releasing resources.

        The operation is idempotent: subsequent calls are no-ops.
        """
        if self._closed:
            return
        self._closed = True

        # Stoping producers
        self._cancel.set()
        if self.batcher:
            self.batcher.join(timeout = 5)
            if self.batcher.is_alive():
                warnings.warn("Batcher thread did not stop in 5 s; continuing shutdown")

        # closing all resources in jobs
        for job in list(self.jobs.values()):
            if job.writer is not None:
                job.writer.close()
                job.writer = None
            for part in job.parts.values():
                self._bars.release(part.bar_index)
                part.bar_index = None
                part.pbar = None
        self.jobs.clear()
        self._bars.close()

        if self.main_pbar:
            self.main_pbar.close()

        # 3) Closing pool
        # terminate() kills pending tasks immediately, so an interrupt
        # (Ctrl+C / KeyboardInterrupt) is not blocked by pool.join()
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None