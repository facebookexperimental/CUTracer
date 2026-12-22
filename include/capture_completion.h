/*
 * SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <list>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

struct CaptureCompletionRequest {
  uint64_t launch_id;
  bool kernel_completed;
  bool channel_drained;
  std::string error;
};

class CaptureCompletionQueue {
 public:
  void request(CaptureCompletionRequest request) {
    std::lock_guard<std::mutex> lock(mutex_);
    pending_.push_back(std::move(request));
  }

  void register_graph_launch(uint64_t launch_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    graph_launches_.unowned.push_back(launch_id);
  }

  // A cuGraphLaunch issued by `thread` into `stream` is in progress. Until its
  // exit takes them, the kernel nodes that thread registers for that stream
  // belong to it, and complete with it.
  void begin_graph_launch(uint64_t thread, uint64_t stream, uint64_t exec) {
    std::lock_guard<std::mutex> lock(mutex_);
    graph_frame_ = GraphFrame{thread, stream, exec};
  }

  // A kernel node registered from another thread or stream, or outside a
  // graph launch, cannot be tied to the launch whose completion would close
  // its trace, so its completion stays unverified.
  std::optional<uint64_t> register_graph_launch(uint64_t launch_id, uint64_t thread, uint64_t stream) {
    std::lock_guard<std::mutex> lock(mutex_);
    const bool owned = graph_frame_ && graph_frame_->thread == thread && graph_frame_->stream == stream;
    (owned ? graph_launches_.owned : graph_launches_.unowned).push_back(launch_id);
    return owned ? std::optional<uint64_t>(graph_frame_->exec) : std::nullopt;
  }

  // The kernel launches registered by one cuGraphLaunch, taken at its exit so
  // that a later graph launch cannot add to them before they are completed.
  struct GraphLaunches {
    std::vector<uint64_t> owned;
    std::vector<uint64_t> unowned;

    bool empty() const {
      return owned.empty() && unowned.empty();
    }
  };

  GraphLaunches take_graph_launches() {
    std::lock_guard<std::mutex> lock(mutex_);
    GraphLaunches launches;
    std::swap(launches, graph_launches_);
    graph_frame_.reset();
    return launches;
  }

  void request_graph_completion(bool kernel_completed, bool channel_drained, const std::string& error) {
    request_graph_completion(take_graph_launches(), kernel_completed, channel_drained, error);
  }

  // `error` applies to every launch of the batch; a launch the graph launch
  // does not own is graph_launch_completion_unverified when nothing else failed.
  void request_graph_completion(const GraphLaunches& launches, bool kernel_completed, bool channel_drained,
                                const std::string& error) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto launch_id : launches.owned) {
      pending_.push_back({launch_id, kernel_completed, channel_drained, error});
    }
    for (const auto launch_id : launches.unowned) {
      pending_.push_back(
          {launch_id, kernel_completed, channel_drained, error.empty() ? kGraphCompletionUnverified : error});
    }
  }

  static constexpr const char* kGraphCompletionUnverified = "graph_launch_completion_unverified";

  // ChannelHost ACKs after copying, before the receiver parses the chunk.
  // Only the receiver may consume this queue, between complete chunks.
  std::vector<CaptureCompletionRequest> take_at_chunk_boundary() {
    std::lock_guard<std::mutex> lock(mutex_);
    taken_barrier_ = barrier_;
    std::vector<CaptureCompletionRequest> ready;
    ready.swap(pending_);
    return ready;
  }

  // The receiver calls this after finishing the requests it took.
  void finished_chunk_boundary() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      finished_barrier_ = taken_barrier_;
    }
    boundary_.notify_all();
  }

  // Waits until the receiver has parsed every chunk it copied before this call
  // and finished the requests enqueued before it. False after the timeout.
  bool wait_for_receiver(std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(mutex_);
    const auto barrier = ++barrier_;
    return boundary_.wait_for(lock, timeout, [&] { return finished_barrier_ >= barrier; });
  }

 private:
  struct GraphFrame {
    uint64_t thread;
    uint64_t stream;
    uint64_t exec;
  };

  std::mutex mutex_;
  std::condition_variable boundary_;
  std::vector<CaptureCompletionRequest> pending_;
  GraphLaunches graph_launches_;
  std::optional<GraphFrame> graph_frame_;
  uint64_t barrier_ = 0;
  uint64_t taken_barrier_ = 0;
  uint64_t finished_barrier_ = 0;
};

// NVBit reuses the first launch id (the tag) of a graph node. Its lifetime
// differs from that of the writers: destroying an exec can leave work in
// flight, and a drain can finish while the receiver still parses its chunk.
class GraphNodeTags {
 public:
  // A launch overlaps the earlier launches of its node still executing.
  std::vector<uint64_t> launched(uint64_t node, uint64_t launch_id, std::optional<uint64_t> exec = std::nullopt) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto tag = node_tag(node, launch_id, exec);
    auto& writers = writers_[tag];
    std::vector<uint64_t> earlier;
    for (const auto& [epoch, writer] : writers) {
      if (writer.executing) {
        earlier.push_back(writer.id);
      }
    }
    auto it = writers.emplace(++epoch_, Writer{launch_id, true}).first;
    launches_.emplace(launch_id, Launch{tag, it});
    return earlier;
  }

  void destroyed(uint64_t exec) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = nodes_by_exec_.find(exec);
    if (it == nodes_by_exec_.end()) {
      return;
    }
    for (const auto node : it->second) {
      nodes_.erase({node, exec});
    }
    nodes_by_exec_.erase(it);
  }

  // Drain completion ends overlap, not routing for an already copied chunk.
  void executed(uint64_t launch_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = launches_.find(launch_id);
    if (it != launches_.end()) {
      it->second.writer->second.executing = false;
    }
  }

  // Only the receiver retires a writer, between chunks.
  void retire(uint64_t launch_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = launches_.find(launch_id);
    if (it == launches_.end()) {
      return;
    }
    auto writers = writers_.find(it->second.tag);
    writers->second.erase(it->second.writer);
    if (writers->second.empty()) {
      writers_.erase(writers);
    }
    launches_.erase(it);
  }

  uint64_t epoch() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return epoch_;
  }

  // ChannelHost publishes the bytes left after each read. Every packet is
  // at least eight bytes, so reading one byte observes a sealed chunk without
  // acknowledging it. A blocking replay cannot finish its flush until the
  // second read. Neither receive runs under a lock.
  template <typename Channel>
  std::pair<uint32_t, uint64_t> receive(Channel& channel, char* buffer, uint32_t capacity) const {
    if (!channel.recv(buffer, 1)) {
      return {0, 0};
    }
    const auto chunk_epoch = epoch();
    return {1 + channel.recv(buffer + 1, capacity - 1), chunk_epoch};
  }

  std::optional<uint64_t> reroute(uint64_t tag, uint64_t epoch) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = writers_.find(tag);
    if (it == writers_.end()) {
      return std::nullopt;
    }
    const auto& writers = it->second;
    auto next = writers.upper_bound(epoch);
    if (next == writers.begin()) {
      return std::nullopt;
    }
    const auto id = (--next)->second.id;
    if (id == tag) {
      return std::nullopt;
    }
    return id;
  }

 private:
  struct Writer {
    uint64_t id;
    bool executing;
  };

  using Writers = std::map<uint64_t, Writer>;

  struct Launch {
    uint64_t tag;
    Writers::iterator writer;
  };

  struct UnownedTag {
    uint64_t tag;
    std::list<uint64_t>::iterator position;
  };

  uint64_t node_tag(uint64_t node, uint64_t launch_id, std::optional<uint64_t> exec) {
    if (!exec) {
      return unowned_tag(node, launch_id);
    }
    auto [it, inserted] = nodes_.try_emplace(std::make_pair(node, *exec), launch_id);
    if (inserted) {
      nodes_by_exec_[*exec].push_back(node);
      const auto prior = unowned_.find(node);
      if (prior != unowned_.end()) {
        it->second = prior->second.tag;
        order_.erase(prior->second.position);
        unowned_.erase(prior);
      }
    }
    return it->second;
  }

  // A missing frame cannot certify completion, but the records still need
  // their tag. Bound only handles with no observable exec lifetime.
  uint64_t unowned_tag(uint64_t node, uint64_t launch_id) {
    const auto known = nodes_.lower_bound({node, 0});
    if (known != nodes_.end() && known->first.first == node) {
      return known->second;
    }
    auto [it, inserted] = unowned_.try_emplace(node, UnownedTag{launch_id, order_.end()});
    if (inserted) {
      it->second.position = order_.insert(order_.end(), node);
      constexpr size_t kMaxUnownedNodes = 1u << 20;
      if (unowned_.size() > kMaxUnownedNodes) {
        unowned_.erase(order_.front());
        order_.pop_front();
      }
    } else {
      order_.splice(order_.end(), order_, it->second.position);
    }
    return it->second.tag;
  }

  mutable std::mutex mutex_;
  uint64_t epoch_ = 0;
  std::map<std::pair<uint64_t, uint64_t>, uint64_t> nodes_;  // (node, exec) -> first tag
  std::unordered_map<uint64_t, std::vector<uint64_t>> nodes_by_exec_;
  std::unordered_map<uint64_t, UnownedTag> unowned_;
  std::list<uint64_t> order_;
  std::unordered_map<uint64_t, Writers> writers_;
  std::unordered_map<uint64_t, Launch> launches_;
};
