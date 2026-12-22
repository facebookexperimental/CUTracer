/*
 * SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <pthread.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <iterator>
#include <optional>
#include <utility>
#include <vector>

namespace cutracer {

// Switches the calling thread's stream-capture interaction mode for one scope
// and switches it back on exit. `exchange` swaps the thread's mode with its
// argument, as cudaThreadExchangeStreamCaptureMode does, and returns whether
// the swap happened. Tool setup that allocates memory on the first launch of
// a context uses the relaxed mode: that launch may be issued into a stream
// capture in global or thread-local mode, which forbids such calls on this
// thread and would fail them.
template <typename Mode>
class ScopedStreamCaptureMode {
 public:
  ScopedStreamCaptureMode(Mode mode, std::function<bool(Mode&)> exchange)
      : exchange_(std::move(exchange)), previous_(mode) {
    swapped_ = exchange_(previous_);
  }

  ~ScopedStreamCaptureMode() {
    if (swapped_) {
      exchange_(previous_);
    }
  }

  ScopedStreamCaptureMode(const ScopedStreamCaptureMode&) = delete;
  ScopedStreamCaptureMode& operator=(const ScopedStreamCaptureMode&) = delete;
  ScopedStreamCaptureMode(ScopedStreamCaptureMode&&) = delete;
  ScopedStreamCaptureMode& operator=(ScopedStreamCaptureMode&&) = delete;

  bool swapped() const {
    return swapped_;
  }

 private:
  std::function<bool(Mode&)> exchange_;
  Mode previous_;
  bool swapped_ = false;
};

// Suppress only CUDA callbacks caused by this thread's tool code. In particular,
// context teardown must not suppress another thread's matching launch exit.
class ScopedCudaCallbackSuppression {
 public:
  ScopedCudaCallbackSuppression() : previous_(suppressed_) {
    suppressed_ = true;
  }

  ~ScopedCudaCallbackSuppression() {
    suppressed_ = previous_;
  }

  ScopedCudaCallbackSuppression(const ScopedCudaCallbackSuppression&) = delete;
  ScopedCudaCallbackSuppression& operator=(const ScopedCudaCallbackSuppression&) = delete;
  ScopedCudaCallbackSuppression(ScopedCudaCallbackSuppression&&) = delete;
  ScopedCudaCallbackSuppression& operator=(ScopedCudaCallbackSuppression&&) = delete;

  static bool is_suppressed() {
    return suppressed_;
  }

 private:
  inline static thread_local bool suppressed_ = false;
  bool previous_;
};

// A callback owns one acquisition of the recursive event mutex. Launch entries
// may retain it across the driver call; an exit releases only its own entry's
// acquisition, even when that entry is no longer at the top of the thread's stack.
class ScopedCudaLaunchCallback {
 public:
  struct PendingLaunch {
    const void* context;
    int api;
    std::optional<uint64_t> launch_id;
    bool retained_lock;
    // Commit entry-time capture facts only on a successful matching exit.
    std::function<void()> on_success{};
  };

  using PendingLaunches = std::vector<PendingLaunch>;

  struct LaunchExit {
    std::optional<PendingLaunch> launch;
    bool in_order = false;
  };

  ScopedCudaLaunchCallback(pthread_mutex_t& mutex, PendingLaunches& pending_launches)
      : mutex_(mutex), pending_launches_(pending_launches) {
    pthread_mutex_lock(&mutex_);
  }

  ~ScopedCudaLaunchCallback() {
    if (release_entry_lock_) {
      pthread_mutex_unlock(&mutex_);
    }
    if (!retain_entry_lock_) {
      pthread_mutex_unlock(&mutex_);
    }
  }

  ScopedCudaLaunchCallback(const ScopedCudaLaunchCallback&) = delete;
  ScopedCudaLaunchCallback& operator=(const ScopedCudaLaunchCallback&) = delete;
  ScopedCudaLaunchCallback(ScopedCudaLaunchCallback&&) = delete;
  ScopedCudaLaunchCallback& operator=(ScopedCudaLaunchCallback&&) = delete;

  void enter(PendingLaunch launch) {
    retain_entry_lock_ = launch.retained_lock;
    pending_launches_.push_back(std::move(launch));
  }

  LaunchExit take_pending_launch(const void* context, int api, bool succeeded = false) {
    const auto entry = std::find_if(
        pending_launches_.rbegin(), pending_launches_.rend(),
        [context, api](const PendingLaunch& launch) { return launch.context == context && launch.api == api; });
    if (entry == pending_launches_.rend()) {
      // An unrelated exit cannot prove that any existing entry has ended.
      return {};
    }
    const bool in_order = entry == pending_launches_.rbegin();
    auto launch = std::move(*entry);
    pending_launches_.erase(std::next(entry).base());
    release_entry_lock_ = launch.retained_lock;
    if (in_order && succeeded && launch.on_success) {
      launch.on_success();
    }
    return {std::move(launch), in_order};
  }

 private:
  pthread_mutex_t& mutex_;
  PendingLaunches& pending_launches_;
  bool retain_entry_lock_ = false;
  bool release_entry_lock_ = false;
};

}  // namespace cutracer
