"""CUDA device selection, asynchronous work, graph capture and profiling.

Importing this module never initializes CUDA. Device and stream selections
belong to the calling thread. Streams and events own their native resources.
"""

from contextlib import contextmanager
from operator import index
from threading import local
from typing import NamedTuple

from . import _native
from ._native import _cuda

device_count = _native._cuda_device_count
current_device = _native._cuda_current_device
is_available = _native.cuda_available
memory_stats = _native.cuda_memory_stats
reset_peak_memory_stats = _native._cuda_reset_peak_memory_stats
empty_cache = _native.empty_cache
configure_allocator = _native.configure_cuda_allocator
is_current_stream_capturing = _native._cuda_graph_capturing


def _ordinal(device):
    if device is None or device == "cuda":
        return current_device()
    if isinstance(device, str):
        prefix, _, suffix = device.partition(":")
        if prefix != "cuda" or not suffix.isdecimal():
            raise ValueError("expected cuda or cuda:<index>")
        device = int(suffix)
    device = index(device)
    if device < 0:
        raise ValueError("expected a nonnegative CUDA device index")
    return device


def set_device(device):
    """Select the default device for unqualified CUDA operations."""
    _cuda("set_device", _ordinal(device))


@contextmanager
def device(device):
    """Temporarily select a CUDA device on this thread."""
    previous = current_device()
    set_device(device)
    try:
        yield
    finally:
        set_device(previous)


class DeviceProperties(NamedTuple):
    name: str
    major: int
    minor: int
    total_memory: int
    multi_processor_count: int


def get_device_properties(device=None):
    return DeviceProperties(*_cuda("properties", _ordinal(device)))


def get_device_name(device=None):
    return get_device_properties(device).name


def get_device_capability(device=None):
    props = get_device_properties(device)
    return props.major, props.minor


def mem_get_info(device=None):
    """Return the selected device's free and total memory in bytes."""
    return _cuda("mem_get_info", _ordinal(device))


def memory_allocated():
    return memory_stats()["allocated_bytes"]


def memory_reserved():
    return memory_stats()["reserved_bytes"]


def max_memory_allocated():
    return memory_stats()["peak_allocated_bytes"]


def max_memory_reserved():
    return memory_stats()["peak_reserved_bytes"]


def can_device_access_peer(device, peer_device):
    return _native.cuda_can_access_peer(_ordinal(device), _ordinal(peer_device))


def synchronize(device=None):
    """Wait for all work on the selected device."""
    if is_current_stream_capturing():
        raise RuntimeError("cannot synchronize during CUDA graph capture")
    _native.cuda_synchronize(_ordinal(device))


class Stream:
    """An independent CUDA work queue on one device."""

    __slots__ = ("__weakref__", "_device", "_handle")

    def __init__(self, device=None, priority=0, *, non_blocking=True):
        if hasattr(self, "_handle"):
            raise RuntimeError("a CUDA stream cannot be reinitialized")
        self._device = _ordinal(device)
        self._handle = _cuda("new_stream", self.device, index(priority), non_blocking)

    @property
    def device(self):
        return self._device

    @property
    def cuda_stream(self):
        """Borrow the native stream pointer as an integer."""
        return _cuda("stream_id", self.device, self._handle)

    @property
    def priority(self):
        return _cuda("stream_priority", self.device, self._handle)

    def query(self):
        return _cuda("stream_query", self.device, self._handle)

    def synchronize(self):
        _cuda("stream_sync", self.device, self._handle)

    def wait_event(self, event):
        """Order subsequent work after the event without blocking the host."""
        _cuda("stream_wait", self.device, self._handle, event._handle)

    def wait_stream(self, stream):
        """Wait for work already submitted to another stream."""
        _cuda("stream_join", self.device, self._handle, stream._handle)

    def record_event(self, event=None):
        if event is None:
            event = Event(device=self.device)
        event.record(self)
        return event


class Event:
    """A reusable completion marker. Timing must be enabled on both endpoints."""

    __slots__ = ("_device", "_handle")

    def __init__(self, enable_timing=False, *, device=None):
        self._device = _ordinal(device)
        self._handle = _cuda("new_event", self.device, enable_timing)

    @property
    def device(self):
        return self._device

    def record(self, stream=None):
        if stream is None:
            stream = current_stream(self.device)
        _cuda("event_record", self.device, self._handle, stream._handle)

    def wait(self, stream=None):
        if stream is None:
            stream = current_stream(self.device)
        stream.wait_event(self)

    def query(self):
        return _cuda("event_query", self.device, self._handle)

    def synchronize(self):
        _cuda("event_sync", self.device, self._handle)

    def elapsed_time(self, end_event):
        """Return milliseconds between two completed timing events."""
        return _cuda("event_elapsed", self.device, self._handle, end_event._handle)


class _Selection(local):
    def __init__(self):
        self.defaults = {}
        self.current = {}


_selection = _Selection()


def default_stream(device=None):
    ordinal = _ordinal(device)
    if ordinal not in _selection.defaults:
        value = Stream.__new__(Stream)
        value._device = ordinal
        value._handle = _cuda("default_stream", ordinal)
        _selection.defaults[ordinal] = value
    return _selection.defaults[ordinal]


def current_stream(device=None):
    ordinal = _ordinal(device)
    return _selection.current.get(ordinal) or default_stream(ordinal)


def set_stream(stream):
    """Select a stream, retaining its owner until the selection changes."""
    if not isinstance(stream, Stream):
        raise TypeError("expected a CUDA Stream")
    _cuda("set_stream", stream.device, stream._handle)
    _selection.current[stream.device] = stream


@contextmanager
def stream(stream):
    """Select a stream and its device, restoring both even after exceptions."""
    if stream is None:
        yield
        return
    if not isinstance(stream, Stream):
        raise TypeError("expected a CUDA Stream")
    with device(stream.device):
        previous = current_stream()
        set_stream(stream)
        try:
            yield stream
        finally:
            set_stream(previous)


class _Profiler:
    @staticmethod
    def start():
        _cuda("profiler_start", current_device())

    @staticmethod
    def stop():
        _cuda("profiler_stop", current_device())

    @contextmanager
    def profile(self):
        self.start()
        try:
            yield
        finally:
            self.stop()


class _NVTX:
    """NVTX 3 annotations. No-op when NVTX instrumentation is unavailable."""

    @staticmethod
    def range_push(message):
        return _native._cuda_nvtx("push", message)

    @staticmethod
    def range_pop():
        return _native._cuda_nvtx("pop")

    @staticmethod
    def mark(message):
        _native._cuda_nvtx("mark", message)

    @contextmanager
    def range(self, message):
        self.range_push(message)
        try:
            yield
        finally:
            self.range_pop()


profiler = _Profiler()
nvtx = _NVTX()


class CUDAGraph:
    """A replayable graph of warmed-up operations with fixed tensor addresses."""

    def __init__(self):
        self._exec = None
        self._stream = None

    def capture_begin(self):
        if self._stream is not None:
            raise RuntimeError("graph is already capturing")
        selected = current_stream()
        _native._cuda_graph_begin()
        self._stream = selected
        _selection.graph = self

    def _end(self, commit):
        if getattr(_selection, "graph", None) is not self:
            raise RuntimeError("graph is not capturing on this thread")
        try:
            executable = _native._cuda_graph_end(commit)
            if commit:
                self._exec = executable
        finally:
            self._stream = None
            del _selection.graph

    def capture_end(self):
        self._end(True)

    def replay(self):
        """Enqueue the graph on the current stream of its capture device."""
        if self._exec is None:
            raise RuntimeError("graph has no executable capture")
        _native._cuda_graph_replay(self._exec)

    def reset(self):
        if self._stream is not None:
            raise RuntimeError("cannot reset a graph during capture")
        self._exec = None


@contextmanager
def graph(cuda_graph, stream=None):
    """Capture fixed-address work on a non-default stream. Abort on exceptions."""
    if stream is None:
        stream = Stream()
    with _stream_context(stream):
        cuda_graph.capture_begin()
        try:
            yield cuda_graph
        except BaseException:
            cuda_graph._end(False)
            raise
        else:
            cuda_graph.capture_end()


_stream_context = stream
