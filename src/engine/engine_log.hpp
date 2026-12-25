// Lightweight, thread-safe logging for the xxq engine.
// Levels: error < warn < info < debug (default info). Configure with XXQ_LOG_LEVEL or --log-level.
// Set XXQ_LOG_FILE (or engine --log-file) to also append timestamped lines to a file. The stdout line
// protocol is never touched: all diagnostics go to stderr and/or the log file.
#pragma once

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <string>

namespace xxq {
namespace detail {
enum LogLevel { kLogError = 0, kLogWarn = 1, kLogInfo = 2, kLogDebug = 3 };

inline int parse_log_level(const char* s, int def) {
    if (!s || !*s) return def;
    if (!std::strcmp(s, "error") || !std::strcmp(s, "ERROR") || !std::strcmp(s, "0")) return kLogError;
    if (!std::strcmp(s, "warn") || !std::strcmp(s, "warning") || !std::strcmp(s, "1")) return kLogWarn;
    if (!std::strcmp(s, "info") || !std::strcmp(s, "2")) return kLogInfo;
    if (!std::strcmp(s, "debug") || !std::strcmp(s, "3")) return kLogDebug;
    return def;
}

inline int& log_level_ref() {
    static int lvl = parse_log_level(std::getenv("XXQ_LOG_LEVEL"), kLogInfo);
    return lvl;
}

inline std::string& log_file_path_ref() {
    static std::string path;
    return path;
}

inline FILE*& log_file_ref() {
    static FILE* f = nullptr;
    return f;
}

inline std::mutex& log_mutex_ref() {
    static std::mutex m;
    return m;
}

inline void log_open_file_locked() {
    if (log_file_ref()) return;
    std::string& p = log_file_path_ref();
    if (p.empty()) {
        const char* e = std::getenv("XXQ_LOG_FILE");
        if (e && *e) p = e;
    }
    if (!p.empty()) log_file_ref() = std::fopen(p.c_str(), "a");
}

inline const char* level_name(int level) {
    switch (level) {
        case kLogError: return "error";
        case kLogWarn: return "warning";
        case kLogDebug: return "debug";
        default: return "info";
    }
}
}  // namespace detail

inline void log_set_level(const char* level) { detail::log_level_ref() = detail::parse_log_level(level, detail::kLogInfo); }
inline int log_level() { return detail::log_level_ref(); }

inline void log_set_file(const char* path) {
    std::lock_guard<std::mutex> lk(detail::log_mutex_ref());
    if (detail::log_file_ref()) { std::fclose(detail::log_file_ref()); detail::log_file_ref() = nullptr; }
    detail::log_file_path_ref() = (path && *path) ? path : "";
    detail::log_open_file_locked();
}

inline bool log_enabled(int level) { return level <= detail::log_level_ref(); }

inline void log_write(int level, const char* fmt, ...) {
    if (!log_enabled(level)) return;
    char msg[4096];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    std::lock_guard<std::mutex> lk(detail::log_mutex_ref());
    const char* tag = detail::level_name(level);
    if (level == detail::kLogError) std::fprintf(stderr, "[xxq] error: %s\n", msg);
    else if (level == detail::kLogWarn) std::fprintf(stderr, "[xxq] warning: %s\n", msg);
    else if (level == detail::kLogDebug) std::fprintf(stderr, "[xxq] debug: %s\n", msg);
    else std::fprintf(stderr, "[xxq] %s\n", msg);
    std::fflush(stderr);
    detail::log_open_file_locked();
    if (FILE* f = detail::log_file_ref()) {
        char ts[64];
        const std::time_t now = std::time(nullptr);
        std::tm tmv{};
#if defined(_WIN32)
        localtime_s(&tmv, &now);
#else
        localtime_r(&now, &tmv);
#endif
        std::strftime(ts, sizeof(ts), "%Y-%m-%dT%H:%M:%S", &tmv);
        std::fprintf(f, "%s [%s] %s\n", ts, tag, msg);
        std::fflush(f);
    }
}

inline void log_error(const char* fmt, ...) {
    if (!log_enabled(detail::kLogError)) return;
    char msg[4096];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    log_write(detail::kLogError, "%s", msg);
}
inline void log_warn(const char* fmt, ...) {
    if (!log_enabled(detail::kLogWarn)) return;
    char msg[4096];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    log_write(detail::kLogWarn, "%s", msg);
}
inline void log_info(const char* fmt, ...) {
    if (!log_enabled(detail::kLogInfo)) return;
    char msg[4096];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    log_write(detail::kLogInfo, "%s", msg);
}
inline void log_debug(const char* fmt, ...) {
    if (!log_enabled(detail::kLogDebug)) return;
    char msg[4096];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    log_write(detail::kLogDebug, "%s", msg);
}
}  // namespace xxq
