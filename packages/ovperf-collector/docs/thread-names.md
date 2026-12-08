# Thread names

Use `ovpc_set_thread_name` in C, `ovpc::set_thread_name` in C++, or
`ovperf_collector.set_thread_name` in Python to name the calling thread.
The function changes only the calling thread. It does not rename a thread
identified by a handle or change Python's `threading.Thread.name` property.

Thread naming does not require initialization or collection. It does not
start resource collection, record a duration, or create a profiling zone.
The OS retains the name after collector shutdown.

```c
ovpc_result_t result = ovpc_set_thread_name("physics-worker");
if (result.status != OVPC_API_SUCCESS) {
    /* Report the failure according to application policy. */
}
```

```cpp
int status = ovpc::set_thread_name("physics-worker");
```

```python
import ovperf_collector

status = ovperf_collector.set_thread_name("physics-worker")
```

## Platform behavior

| Destination | Name behavior |
| --- | --- |
| Linux OS | Retains the longest complete UTF-8 prefix that fits in 15 bytes, excluding the terminator. Uses `prctl(PR_SET_NAME)`. |
| macOS OS | Retains the longest complete UTF-8 prefix that fits in 63 bytes, excluding the terminator. Uses `pthread_setname_np`. |
| Windows OS | Converts valid UTF-8 to UTF-16 and calls `SetThreadDescription`. Retains the full name. Requires Windows 10 version 1607 or later, consistent with this API's platform requirement. |
| NVTX profiler | Receives the full name and native OS thread ID (on macOS, the kernel thread ID that `SYS_thread_selfid` returns) when the collector's NVTX gate is enabled. A profiler must be attached to capture the annotation. |

Call the function after collector initialization to send an explicit NVTX
thread-name annotation. A call before initialization sets the OS name only.
Names are not cached for later NVTX delivery. Disabling NVTX does not disable
OS naming. NVTX does not report whether a profiler accepted the annotation.

The Linux and macOS limits count bytes, not characters. For example, within
Linux's 15 bytes the three-byte character `€` cannot fit after a 13-byte
prefix. In that case, the OS name contains the 13-byte prefix. NVTX still
receives the full name.

## Input and errors

Pass a nonempty, NUL-terminated UTF-8 name to the C and C++ functions. The
caller owns the input buffer. The function completes before it returns and
does not retain that buffer. Python accepts a `str` and rejects embedded NULs.
The C interface treats the first NUL as the end of the name.

All interfaces use the existing API status values. C returns
`ovpc_result_t`; C++ and Python return the integer status.

- `OVPC_API_SUCCESS`: The OS name was set. Linux and macOS truncation is successful.
- `OVPC_API_ERROR_INVALID_ARGUMENT`: The name is empty, NULL, or invalid UTF-8.
  Python also returns this status for a non-string, an embedded NUL, or an
  unpaired Unicode surrogate. Invalid input leaves the OS name unchanged.
- `OVPC_API_ERROR_OUT_OF_MEMORY`: Windows could not allocate the UTF-16 buffer.
- `OVPC_API_ERROR_IO`: The OS rejected the name.
- Python returns `API_ERROR` on an unsupported platform. It does not attempt
  to set an OS name.

This function uses the OS APIs and the NVTX headers already included with
ovperf-collector. It adds no mandatory package or runtime dependency.
