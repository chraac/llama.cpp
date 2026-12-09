#pragma once

// h1327: the process environment as a hash table that checks itself.
//
// knob_getenv() called libc getenv() on every read, and getenv is a linear
// scan of the whole environment with a string compare per entry. The backend
// reads it on per-op and per-pass paths (launch(), batch_flush(), the claim
// functions), so that scan was paid dozens of times per op.
//
// The table is rebuilt whenever the `environ` pointer array differs from the
// copy taken when it was built. setenv / unsetenv / putenv each change at
// least one pointer in that array, so the getter stays LIVE: code that changes
// the environment after the first read (the launcher's own GAUDI_SUBMIT
// default, a host test, a bring-up rung) is still seen, and nothing has to be
// reset. A read costs one pass over the pointer array plus a hash probe.
//
// The values are the environment's own strings, valid for as long as their
// entry is. Header-only, so any file can ask for a value without libc getenv.
// A name that is changed in-process and must be read through libc getenv
// (GAUDI_SUBMIT in the session) stays on libc getenv.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#if defined(_WIN32)
#    include <stdlib.h>  // _get_environ
inline char ** gaudi_environ() {
    return *_get_environ();
}
#else
// C linkage, exactly as <unistd.h> declares it: a C++-linkage redeclaration is
// a conflicting declaration in any translation unit that includes <unistd.h>.
extern "C" {
extern char ** environ;
}
inline char ** gaudi_environ() {
    return environ;
}
#endif

namespace ggml::gaudi {

// One picture of the environment: the `environ` pointer array it was built
// from, and an open-addressing table over its NAME=VALUE strings. Immutable
// once built.
class env_table {
  public:
    explicit env_table(char ** env) {
        size_t n = 0;
        for (char ** e = env; e != nullptr && *e != nullptr; ++e) {
            ++n;
        }
        if (env != nullptr) {
            seen_.assign(env, env + n);
        }
        size_t cap = 16;
        while (cap < n * 2) {
            cap <<= 1;
        }
        slots_.assign(cap, slot{});
        mask_ = cap - 1;
        for (char ** e = env; e != nullptr && *e != nullptr; ++e) {
            insert(*e);
        }
    }

    // True when `env` is the same array, entry for entry, this table was built
    // from. Any setenv / unsetenv / putenv breaks this.
    bool same_array(char ** env) const {
        if (env == nullptr) {
            return seen_.empty();
        }
        size_t i = 0;
        for (; env[i] != nullptr; ++i) {
            if (i >= seen_.size() || seen_[i] != env[i]) {
                return false;
            }
        }
        return i == seen_.size();
    }

    // The value of `name`, or nullptr when it is unset. An empty value ("NAME=")
    // reads as "" exactly as getenv returns it.
    const char * find(const char * name) const {
        const size_t   len  = std::strlen(name);
        const uint64_t hash = hash_bytes(name, len);
        for (size_t i = hash & mask_;; i = (i + 1) & mask_) {
            const slot & s = slots_[i];
            if (s.entry == nullptr) {
                return nullptr;
            }
            if (s.hash == hash && std::strncmp(s.entry, name, len) == 0 && s.entry[len] == '=') {
                return s.entry + len + 1;
            }
        }
    }

  private:
    struct slot {
        uint64_t    hash  = 0;
        const char * entry = nullptr;  // the whole "NAME=VALUE" string
    };

    static uint64_t hash_bytes(const char * p, size_t n) {
        uint64_t h = 0xcbf29ce484222325ull;
        for (size_t i = 0; i < n; i++) {
            h ^= (uint8_t) p[i];
            h *= 0x100000001b3ull;
        }
        return h;
    }

    void insert(const char * entry) {
        const char * eq = std::strchr(entry, '=');
        if (eq == nullptr || eq == entry) {
            return;  // not a NAME=VALUE string
        }
        const size_t   len  = (size_t) (eq - entry);
        const uint64_t hash = hash_bytes(entry, len);
        for (size_t i = hash & mask_;; i = (i + 1) & mask_) {
            slot & s = slots_[i];
            if (s.entry == nullptr) {
                s.hash  = hash;
                s.entry = entry;
                return;
            }
            if (s.hash == hash && std::strncmp(s.entry, entry, len) == 0 && s.entry[len] == '=') {
                return;  // getenv returns the first of two entries with one name
            }
        }
    }

    std::vector<const char *> seen_;
    std::vector<slot>         slots_;
    size_t                    mask_ = 0;
};

// One instance per process, built on first use and rebuilt when the
// environment changes. A retired table is kept, never freed: a reader that
// loaded it just before a rebuild may still be inside find(). Production
// rebuilds once (the launcher's GAUDI_SUBMIT default); only a test or a
// bring-up rung that flips the environment dozens of times makes more.
class env_snapshot {
  public:
    static env_snapshot & instance() {
        static env_snapshot snapshot;
        return snapshot;
    }

    const char * find(const char * name) {
        char **            env = gaudi_environ();
        const env_table *  t   = table_.load(std::memory_order_acquire);
        if (t == nullptr || !t->same_array(env)) {
            t = rebuild(env);
        }
        return t->find(name);
    }

  private:
    env_snapshot() = default;

    const env_table * rebuild(char ** env) {
        std::lock_guard<std::mutex> lock(mu_);
        const env_table *           t = table_.load(std::memory_order_relaxed);
        if (t == nullptr || !t->same_array(env)) {
            std::unique_ptr<env_table> built(new env_table(env));
            t = built.get();
            kept_.push_back(std::move(built));
            table_.store(t, std::memory_order_release);
        }
        return t;
    }

    std::atomic<const env_table *>         table_{ nullptr };
    std::mutex                             mu_;
    std::vector<std::unique_ptr<env_table>> kept_;
};

}  // namespace ggml::gaudi
