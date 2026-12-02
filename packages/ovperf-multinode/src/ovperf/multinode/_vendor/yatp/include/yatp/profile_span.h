// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <chrono>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <utility>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#define YATP_UNDEFINE_NOMINMAX
#endif
#include <windows.h>
#ifdef YATP_UNDEFINE_NOMINMAX
#undef YATP_UNDEFINE_NOMINMAX
#undef NOMINMAX
#endif
#elif defined(__APPLE__)
#include <pthread.h>
#include <unistd.h>
#elif defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#else
#error "YATP C++ instruments support Windows, Linux, and macOS"
#endif

namespace yatp {

namespace detail {

template <class... Args>
inline void emit_record(std::FILE* sink, const char* format, Args... args) {
#if defined(__linux__)
  char line[4096];
  const int size = std::snprintf(line, sizeof(line), format, args...);
  if (size < 0) return;
  const int fd = fileno(sink);
  if (fd >= 0) {
    std::string overflow;
    const char* data = line;
    if (static_cast<std::size_t>(size) >= sizeof(line)) {
      overflow.resize(static_cast<std::size_t>(size) + 1);
      std::snprintf(overflow.data(), overflow.size(), format, args...);
      data = overflow.data();
    }
    // Format outside the shared FILE lock; normally emit the line in one write.
    std::size_t offset = 0;
    while (offset < static_cast<std::size_t>(size)) {
      const auto written = ::write(fd, data + offset, size - offset);
      if (written > 0) offset += static_cast<std::size_t>(written);
      else if (written < 0 && errno == EINTR) continue;
      else break;
    }
    return;
  }
#endif
  // Preserve other platforms and streams without a file descriptor.
  std::fprintf(sink, format, args...);
}

inline unsigned long long process_id() {
#if defined(_WIN32)
  return GetCurrentProcessId();
#else
  return static_cast<unsigned long long>(getpid());
#endif
}

inline unsigned long long thread_id() {
#if defined(_WIN32)
  return GetCurrentThreadId();
#elif defined(__APPLE__)
  std::uint64_t id = 0;
  pthread_threadid_np(nullptr, &id);
  return id;
#else
  return static_cast<unsigned long long>(syscall(SYS_gettid));
#endif
}

// Set once by emit_process; empty until then.
inline std::string& process_instance() {
  static std::string instance;
  return instance;
}

}  // namespace detail

inline std::int64_t monotonic_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// The process instance named by emit_process, or empty when it was not called.
inline const std::string& process_instance() { return detail::process_instance(); }

// Declares this process once, before its first operation. The instance is
// <host>-<pid>-<start>, unique in a capture; other tokens are caller-chosen
// and whitespace-free. Call from one thread before other threads emit.
inline const std::string& emit_process(const char* service, const char* role,
                                       const char* host, bool enabled,
                                       std::FILE* sink = stderr,
                                       std::string_view details = {}) {
  if (!enabled) return detail::process_instance();
  detail::process_instance() = std::string(host) + "-" +
                               std::to_string(detail::process_id()) + "-" +
                               std::to_string(monotonic_ns());
  detail::emit_record(sink, "[yatp-process] instance=%s service=%s role=%s host=%s pid=%llu%s%.*s\n",
               detail::process_instance().c_str(), service, role, host,
               detail::process_id(), details.empty() ? "" : " ",
               static_cast<int>(details.size()), details.empty() ? "" : details.data());
  return detail::process_instance();
}

// Tokens are nonempty and contain no whitespace. The caller owns enablement.
inline void emit_operation(const char* producer, const char* name,
                           std::int64_t start_ns,
                           std::int64_t simulation_time_ns, bool enabled,
                           std::FILE* sink = stderr,
                           std::string_view details = {}) {
  if (!enabled) return;
  const double duration_ms = (monotonic_ns() - start_ns) / 1e6;
  detail::emit_record(sink,
               "[%s-op] name=%s sim_time_ns=%lld mono_start_ns=%lld %.3f ms "
               "pid=%llu tid=%llu%s%.*s\n",
               producer, name, static_cast<long long>(simulation_time_ns),
               static_cast<long long>(start_ns), duration_ms,
               detail::process_id(), detail::thread_id(),
               details.empty() ? "" : " ", static_cast<int>(details.size()),
               details.empty() ? "" : details.data());
}

// Counters are increments; gauges are samples; values are capture-level scalars.
// Caller data must be finite, counters nonnegative, and tokens whitespace-free.
inline void emit_metric(const char* producer, const char* kind, const char* name,
                        double value, const char* unit, std::int64_t mono_time_ns,
                        std::int64_t simulation_time_ns, bool enabled,
                        std::FILE* sink = stderr) {
  if (!enabled) return;
  detail::emit_record(sink,
               "[%s-metric] kind=%s name=%s sim_time_ns=%lld mono_time_ns=%lld "
               "value=%.17g unit=%s\n",
               producer, kind, name, static_cast<long long>(simulation_time_ns),
               static_cast<long long>(mono_time_ns), value, unit);
}

// Optional stack-local convenience for timing scopes, including early returns.
class ScopedOperation {
 public:
  ScopedOperation(const char* producer, const char* name,
                  std::int64_t simulation_time_ns, bool enabled,
                  std::FILE* sink = stderr)
      : producer_(producer), name_(name), simulation_time_ns_(simulation_time_ns),
        enabled_(enabled), sink_(sink), start_ns_(enabled ? monotonic_ns() : 0) {}
  ~ScopedOperation() { finish(); }
  void set_details(std::string details) { details_ = std::move(details); }
  // An identifier the other side of a call also records; a rule in the
  // capture definition joins the two operations by it.
  void set_key(std::string_view key, std::string_view value) {
    if (!keys_.empty()) keys_ += ' ';
    keys_ += "key." + std::string(key) + "=" + std::string(value);
  }
  void finish() {
    if (!enabled_) return;
    enabled_ = false;
    std::string details = keys_;
    if (!details_.empty()) details += (details.empty() ? "" : " ") + details_;
    emit_operation(producer_, name_, start_ns_, simulation_time_ns_, true, sink_,
                   details);
  }
  ScopedOperation(const ScopedOperation&) = delete;
  ScopedOperation& operator=(const ScopedOperation&) = delete;

 private:
  const char* producer_;
  const char* name_;
  std::int64_t simulation_time_ns_;
  bool enabled_;
  std::FILE* sink_;
  std::int64_t start_ns_;
  std::string details_;
  std::string keys_;
};

}  // namespace yatp
