/*
 * SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: MIT
 */
#include "runtime_identity.h"

#include <picosha2.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace cutracer {
void RuntimeIdentitySession::start(RuntimeIdentityLedger::Json process, RuntimeIdentityLedger::Sink sink) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (ledger_) {
    throw std::logic_error("Runtime identity session is already active");
  }
  ledger_ = std::make_unique<RuntimeIdentityLedger>(std::move(process), std::move(sink));
}

bool RuntimeIdentitySession::active() {
  std::lock_guard<std::mutex> lock(mutex_);
  return static_cast<bool>(ledger_);
}

bool RuntimeIdentitySession::event(const std::function<void(RuntimeIdentityLedger&)>& callback) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!ledger_) {
    return false;
  }
  callback(*ledger_);
  return true;
}

void RuntimeIdentitySession::stop() {
  std::lock_guard<std::mutex> lock(mutex_);
  auto ledger = std::move(ledger_);
  if (ledger) {
    ledger->finish();
  }
}

namespace {
using Json = nlohmann::json;

// A native thread id can be reused after thread exit. The token identifies
// one host-thread lifetime within this process, including its default stream.
uint64_t host_thread_key() {
  static std::atomic<uint64_t> next{1};
  static thread_local const uint64_t key = next.fetch_add(1, std::memory_order_relaxed);
  return key;
}

std::string read_line(const char* path) {
  std::ifstream input(path);
  std::string line;
  if (!std::getline(input, line) || line.empty() || line.size() > 16384) {
    throw std::runtime_error(std::string("Cannot read process identity: ") + path);
  }
  return line;
}

std::string hint(const char* name) {
  const char* value = std::getenv(name);
  if (!value) {
    return {};
  }
  std::string result(value);
  if (result.size() > 1024) {
    throw std::runtime_error("Oversized runtime identity hint");
  }
  return result;
}

template <class Map, class Predicate>
void erase_where(Map& map, Predicate predicate) {
  for (auto it = map.begin(); it != map.end();) {
    if (predicate(*it)) {
      it = map.erase(it);
    } else {
      ++it;
    }
  }
}
}  // namespace

uint64_t RuntimeGraphTracker::begin(uint64_t context, uint64_t stream, int api) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!context || (frames_.count(context) == 0 && frames_.size() >= 1024)) {
    throw std::logic_error("Invalid or excessive graph contexts");
  }
  auto& frames = frames_[context];
  if (frames.size() >= kMaxDepth) {
    throw std::logic_error("Graph invocation depth budget exhausted");
  }
  const auto ordinal = next_++;
  frames.push_back({ordinal, stream, api, {}});
  return ordinal;
}

std::optional<uint64_t> RuntimeGraphTracker::current(uint64_t context, uint64_t stream) {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto it = frames_.find(context);
  if (it == frames_.end() || it->second.empty() || it->second.back().stream != stream) {
    return std::nullopt;
  }
  return it->second.back().ordinal;
}

void RuntimeGraphTracker::attach(uint64_t context, uint64_t stream, uint64_t ordinal, uint64_t launch) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = frames_.find(context);
  if (it == frames_.end() || it->second.empty()) {
    throw std::logic_error("Graph node has no invocation");
  }
  auto& frame = it->second.back();
  if (frame.ordinal != ordinal || frame.stream != stream || frame.launches.size() >= 1000000) {
    throw std::logic_error("Graph node invocation changed or exceeded its launch budget");
  }
  frame.launches.push_back(launch);
}

RuntimeGraphTracker::Exit RuntimeGraphTracker::take(uint64_t context, uint64_t stream, int api, bool entry_matched) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = frames_.find(context);
  if (it == frames_.end() || it->second.empty()) {
    return {false, {}};
  }
  auto& frames = it->second;
  if (entry_matched && frames.back().stream == stream && frames.back().api == api) {
    auto launches = std::move(frames.back().launches);
    frames.pop_back();
    if (frames.empty()) {
      frames_.erase(it);
    }
    return {true, std::move(launches)};
  }
  std::vector<uint64_t> incomplete;
  for (auto& frame : frames) {
    incomplete.insert(incomplete.end(), frame.launches.begin(), frame.launches.end());
  }
  frames_.erase(it);
  return {false, std::move(incomplete)};
}

void RuntimeGraphTracker::clear(uint64_t context) {
  std::lock_guard<std::mutex> lock(mutex_);
  frames_.erase(context);
}

std::string runtime_digest(const Json& value) {
  return picosha2::hash256_hex_string(value.dump(-1, ' ', true));
}

std::string runtime_bytes_sha256(const void* data, size_t size) {
  const auto* bytes = static_cast<const unsigned char*>(data);
  return picosha2::hash256_hex_string(bytes, bytes + size);
}

Json runtime_group_tags(const std::string& text) {
  static const std::vector<std::string> keys = {"run_id", "attempt_id", "communicator_generation",
                                                "collective_sequence"};
  // ASCII whatever the program's LC_CTYPE (std::isalnum follows the locale).
  const auto valid = [](char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '.' || c == '_' ||
           c == ':' || c == '/' || c == '-';
  };
  if (text.size() > 4096) {
    throw std::invalid_argument("group tags are longer than 4096 bytes");
  }
  Json tags = Json::object();
  size_t start = 0;
  for (size_t position = 1;; ++position) {
    const auto comma = text.find(',', start);
    const auto item = text.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
    const auto equals = item.find('=');
    if (equals == std::string::npos) {
      throw std::invalid_argument("group tag " + std::to_string(position) + " is not key=value");
    }
    const auto key = item.substr(0, equals);
    const auto value = item.substr(equals + 1);
    if (std::find(keys.begin(), keys.end(), key) == keys.end()) {
      throw std::invalid_argument("group tag " + std::to_string(position) + " has an unknown key");
    }
    if (tags.contains(key)) {
      throw std::invalid_argument("group tag '" + key + "' is given twice");
    }
    if (value.empty() || value.size() > 256 || !std::all_of(value.begin(), value.end(), valid)) {
      throw std::invalid_argument("group tag '" + key + "' needs 1-256 characters of [A-Za-z0-9._:/-]");
    }
    tags[key] = value;
    if (comma == std::string::npos) {
      break;
    }
    start = comma + 1;
  }
  for (const auto& key : keys) {
    if (!tags.contains(key)) {
      throw std::invalid_argument("group tag '" + key + "' is missing");
    }
  }
  return tags;
}

Json runtime_process_identity(const std::string& tool_sha256) {
  const auto stat = read_line("/proc/self/stat");
  // comm may contain spaces or ')'. The numeric fields start after its final ')'.
  const auto end = stat.rfind(')');
  if (end == std::string::npos) {
    throw std::runtime_error("Malformed process stat");
  }
  std::istringstream fields(stat.substr(end + 1));
  std::string token, start_ticks;
  for (int field = 3; field <= 22; ++field) {
    if (!(fields >> token)) {
      throw std::runtime_error("Incomplete process stat");
    }
    if (field == 22) {
      start_ticks = token;
    }
  }
  return {{"pid", getpid()},
          {"parent_pid", getppid()},
          {"start_ticks", start_ticks},
          {"boot_id", read_line("/proc/sys/kernel/random/boot_id")},
          {"nonce", read_line("/proc/sys/kernel/random/uuid")},
          {"tool_sha256", tool_sha256},
          {"run_hint", hint("CUTRACER_RUN_ID")},
          {"worker_hint", hint("CUTRACER_WORKER_ID")},
          {"rank_hint", hint("RANK")},
          {"world_size_hint", hint("WORLD_SIZE")},
          {"hints_authenticated", false}};
}

RuntimeIdentityLedger::RuntimeIdentityLedger(Json process, Sink sink, RuntimeIdentityLimits limits)
    : sink_(std::move(sink)), limits_(limits), process_key_(runtime_digest(process)) {
  if (!process.is_object() || !sink_) {
    throw std::invalid_argument("Process object and runtime event sink required");
  }
  emit("process_start", std::move(process));
}

void RuntimeIdentityLedger::live() const {
  if (finished_) {
    throw std::logic_error("Runtime identity ledger is closed");
  }
}

void RuntimeIdentityLedger::emit(const std::string& type, Json data) {
  live();
  try {
    sink_({{"schema", "cutracer.runtime/v1"},
           {"process", process_key_},
           {"sequence", sequence_++},
           {"type", type},
           {"data", std::move(data)}});
  } catch (...) {
    // A transient sink failure must remain visible even if later writes work.
    // A completion not published successfully remains pending for teardown.
    gap_ = true;
    throw;
  }
}

RuntimeIdentityLedger::Context& RuntimeIdentityLedger::context(uint64_t handle) {
  const auto it = contexts_.find(handle);
  if (it == contexts_.end()) {
    throw std::logic_error("Unknown context lifetime");
  }
  return it->second;
}

void RuntimeIdentityLedger::retire_launch_id(uint64_t launch_id) {
  if (!limits_.retired_launch_ids || !retired_launch_ids_.insert(launch_id).second) {
    return;
  }
  retired_launch_order_.push_back(launch_id);
  if (retired_launch_order_.size() > limits_.retired_launch_ids) {
    retired_launch_ids_.erase(retired_launch_order_.front());
    retired_launch_order_.pop_front();
  }
}

std::string RuntimeIdentityLedger::context_begin(uint64_t handle) {
  std::lock_guard<std::mutex> lock(mutex_);
  live();
  if (!handle || contexts_.count(handle) || contexts_.size() >= limits_.contexts) {
    throw std::logic_error("Duplicate invalid or excessive live context");
  }
  const auto key =
      runtime_digest(Json{{"process", process_key_}, {"context_ordinal", context_counter_++}, {"handle", handle}});
  contexts_.emplace(handle, Context{key, {}});
  emit("context_begin", {{"context", key}, {"handle", handle}});
  return key;
}

void RuntimeIdentityLedger::context_end(uint64_t handle) {
  std::lock_guard<std::mutex> lock(mutex_);
  live();
  const auto key = context(handle).key;
  std::vector<std::string> incomplete;
  for (auto it = pending_.begin(); it != pending_.end();) {
    if (it->second.context == handle) {
      incomplete.push_back(it->second.key);
      retire_launch_id(it->first);
      it = pending_.erase(it);
    } else {
      ++it;
    }
  }
  const auto in_context = [handle](const auto& entry) { return entry.first.first == handle; };
  erase_where(modules_, in_context);
  erase_where(functions_, in_context);
  erase_where(failed_functions_, in_context);
  erase_where(memory_mappings_,
              [handle](const auto& entry) { return entry.second.context_owned && entry.second.context == handle; });
  contexts_.erase(handle);
  if (!incomplete.empty()) {
    gap_ = true;
  }
  for (const auto& launch : incomplete) {
    emit("launch_incomplete", {{"launch", launch}, {"reason", "context_ended_before_completion"}});
  }
  emit("context_end", {{"context", key}, {"incomplete_launches", incomplete.size()}});
}

std::string RuntimeIdentityLedger::module_locked(uint64_t ctx, uint64_t module, const std::string& api, bool observed) {
  const auto context_key = context(ctx).key;
  if (!module) {
    throw std::logic_error("Invalid module lifetime");
  }
  if (const auto it = modules_.find({ctx, module}); it != modules_.end()) {
    if (observed) {
      throw std::logic_error("Module loaded without ending its previous lifetime");
    }
    return it->second.key;
  }
  if (modules_.size() >= limits_.modules) {
    throw std::logic_error("Excessive module lifetimes");
  }
  const auto key =
      runtime_digest(Json{{"context", context_key}, {"module_ordinal", module_counter_++}, {"handle", module}});
  modules_.emplace(HandleKey{ctx, module}, Module{key, observed});
  emit("module_begin",
       {{"context", context_key}, {"module", key}, {"handle", module}, {"load_observed", observed}, {"api", api}});
  return key;
}

std::string RuntimeIdentityLedger::module_load(uint64_t ctx, uint64_t module, const std::string& api) {
  std::lock_guard<std::mutex> lock(mutex_);
  return module_locked(ctx, module, api, true);
}

void RuntimeIdentityLedger::module_unload(uint64_t ctx, uint64_t module) {
  std::lock_guard<std::mutex> lock(mutex_);
  live();
  const auto context_key = context(ctx).key;
  const auto it = modules_.find({ctx, module});
  if (it == modules_.end()) {
    gap_ = true;
    emit("gap", {{"reason", "unload_without_module_begin"}, {"context", context_key}, {"handle", module}});
    return;
  }
  const auto key = it->second.key;
  modules_.erase(it);
  erase_where(functions_,
              [&](const auto& entry) { return entry.first.first == ctx && entry.second.at("module") == key; });
  erase_where(failed_functions_, [&](const auto& entry) { return entry.first.first == ctx && entry.second == key; });
  emit("module_end", {{"context", context_key}, {"module", key}});
}

Json RuntimeIdentityLedger::function(uint64_t ctx, uint64_t module, uint64_t function, Json attributes) {
  std::lock_guard<std::mutex> lock(mutex_);
  return function_locked(ctx, module, function, std::move(attributes));
}

Json RuntimeIdentityLedger::capture_function(uint64_t ctx, uint64_t module, uint64_t function,
                                             const std::function<Json()>& capture) {
  std::lock_guard<std::mutex> lock(mutex_);
  live();
  if (!function || !capture) {
    throw std::invalid_argument("Function handle and capture callback required");
  }
  const auto module_key = module_locked(ctx, module, "first_seen_function", false);
  const auto key = HandleKey{ctx, function};
  if (const auto it = failed_functions_.find(key); it != failed_functions_.end()) {
    if (it->second != module_key) {
      throw std::logic_error("Live function changed module without unload");
    }
    return nullptr;
  }
  if (const auto it = functions_.find(key); it != functions_.end()) {
    if (it->second.at("module") != module_key) {
      throw std::logic_error("Live function changed module without unload");
    }
    return it->second;
  }
  if (functions_.size() + failed_functions_.size() >= limits_.functions) {
    throw std::logic_error("Excessive function inventory");
  }
  try {
    return function_locked(ctx, module, function, capture());
  } catch (...) {
    failed_functions_.emplace(key, module_key);
    gap_ = true;
    throw;
  }
}

Json RuntimeIdentityLedger::function_locked(uint64_t ctx, uint64_t module, uint64_t function, Json attributes) {
  live();
  if (!function || !attributes.is_object() || !attributes.contains("entry") || !attributes.contains("cubin_sha256")) {
    throw std::invalid_argument("Incomplete function identity");
  }
  const auto module_key = module_locked(ctx, module, "first_seen_function", false);
  const auto key = HandleKey{ctx, function};
  if (failed_functions_.count(key)) {
    throw std::logic_error("Function identity unavailable until its module ends");
  }
  attributes["process"] = process_key_;
  attributes["context"] = context(ctx).key;
  attributes["module"] = module_key;
  attributes["module_load_observed"] = modules_.at({ctx, module}).load_observed;
  attributes["function_handle"] = function;
  attributes["function"] = runtime_digest(attributes);
  if (const auto it = functions_.find(key); it != functions_.end()) {
    if (it->second != attributes) {
      throw std::logic_error("Live function changed identity without unload");
    }
    return it->second;
  }
  if (functions_.size() + failed_functions_.size() >= limits_.functions) {
    throw std::logic_error("Excessive function inventory");
  }
  try {
    emit("function", attributes);
  } catch (...) {
    failed_functions_.emplace(key, module_key);
    throw;
  }
  functions_.emplace(key, attributes);
  return attributes;
}

Json RuntimeIdentityLedger::launch(uint64_t ctx, uint64_t function, uint64_t id, Json attributes) {
  std::lock_guard<std::mutex> lock(mutex_);
  live();
  auto& current = context(ctx);
  const auto fit = functions_.find({ctx, function});
  if (fit == functions_.end() || !attributes.is_object()) {
    throw std::logic_error("Launch lacks function identity");
  }
  if (pending_.count(id) || retired_launch_ids_.count(id)) {
    throw std::logic_error("Duplicate launch ID");
  }
  if (pending_.size() >= limits_.pending_launches) {
    throw std::logic_error("Excessive in-flight launches");
  }
  const bool capture_selected = attributes.value("capture_selected", true);
  const auto& binding = fit->second;
  const auto ordinal_key =
      std::make_pair(binding.at("cubin_sha256").get<std::string>(), binding.at("entry").get<std::string>());
  attributes["process"] = process_key_;
  attributes["context"] = current.key;
  attributes["module"] = binding.at("module");
  attributes["function"] = binding.at("function");
  attributes["entry"] = binding.at("entry");
  attributes["cubin_sha256"] = binding.at("cubin_sha256");
  attributes["host_thread"] = host_thread_key();
  attributes["launch_id"] = id;
  attributes["kernel_ordinal"] = current.ordinals[ordinal_key]++;
  attributes["launch"] = runtime_digest(attributes);
  try {
    emit("launch", attributes);
  } catch (...) {
    retire_launch_id(id);
    throw;
  }
  pending_.emplace(id, Launch{ctx, attributes.at("launch").get<std::string>(), capture_selected});
  return attributes;
}

void RuntimeIdentityLedger::complete(uint64_t ctx, uint64_t id, bool completed, bool drained) {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto it = pending_.find(id);
  if (it == pending_.end() || it->second.context != ctx) {
    throw std::logic_error("Completion does not identify a pending launch in this context");
  }
  emit("driver_completion", {{"launch", it->second.key},
                             {"launch_id", id},
                             {"context", context(ctx).key},
                             {"kernel_completed", completed},
                             {"channel_drained", drained},
                             {"trace_footer_required", it->second.capture_selected}});
  if (!completed || !drained) {
    gap_ = true;
  }
  retire_launch_id(id);
  pending_.erase(it);
}

void RuntimeIdentityLedger::stream_order(uint64_t ctx, Json data) {
  std::lock_guard<std::mutex> lock(mutex_);
  live();
  if (!data.is_object() || !data.contains("call") || !data["call"].is_string()) {
    throw std::invalid_argument("Stream order record needs its call");
  }
  data["context"] = context(ctx).key;
  emit("stream_order", std::move(data));
}

void RuntimeIdentityLedger::gap(const std::string& reason) {
  std::lock_guard<std::mutex> lock(mutex_);
  gap_ = true;
  emit("gap", {{"reason", reason}});
}

void RuntimeIdentityLedger::plan_event(const std::string& type, Json data) {
  static const std::set<std::string> types = {"plan_loaded", "plan_applied", "plan_capture_completion", "plan_gap",
                                              "plan_error"};
  if (!types.count(type)) {
    throw std::invalid_argument("Unknown plan runtime event");
  }
  std::lock_guard<std::mutex> lock(mutex_);
  live();
  if (type == "plan_gap" || type == "plan_error") {
    gap_ = true;
  }
  emit(type, std::move(data));
}

std::string RuntimeIdentityLedger::memory_key(const std::string& type, uint64_t value) {
  return runtime_digest(
      Json{{"process", process_key_}, {"memory_ordinal", memory_counter_++}, {"type", type}, {"value", value}});
}

void RuntimeIdentityLedger::memory_budget() const {
  if (memory_handles_.size() + memory_mappings_.size() >= limits_.memory_objects) {
    throw std::logic_error("Excessive live memory objects");
  }
}

RuntimeIdentityLedger::MappingRange RuntimeIdentityLedger::overlapping_mappings(uint64_t va, uint64_t size) {
  // Live mappings are disjoint. Only the immediate predecessor can straddle va.
  auto first = memory_mappings_.lower_bound(va);
  if (first != memory_mappings_.begin()) {
    auto previous = first;
    --previous;
    if (va - previous->first < previous->second.size) {
      first = previous;
    }
  }
  auto last = first;
  const auto length = std::max<uint64_t>(size, 1);
  while (last != memory_mappings_.end() && (last->first < va || last->first - va < length)) {
    ++last;
  }
  return {first, last};
}

Json RuntimeIdentityLedger::mapping_keys(MappingRange range) {
  Json keys = Json::array();
  for (auto it = range.first; it != range.second; ++it) {
    keys.push_back(it->second.key);
  }
  return keys;
}

std::string RuntimeIdentityLedger::memory_object(const std::string& type, uint64_t ctx, uint64_t handle, Json data) {
  static const std::map<std::string, std::string> kinds = {
      {"memory_create", "allocation"}, {"memory_import", "allocation"}, {"multicast_create", "multicast"}};
  const auto kind = kinds.find(type);
  if (kind == kinds.end() || !handle || !data.is_object()) {
    throw std::invalid_argument("Invalid memory object record");
  }
  std::lock_guard<std::mutex> lock(mutex_);
  live();
  // The driver returned this handle value for a new object: a live binding of
  // the same value is stale (its release was not observed).
  const bool replaced = memory_handles_.erase(handle) > 0;
  memory_budget();
  const auto key = memory_key(type, handle);
  const auto context_it = contexts_.find(ctx);
  data["context"] = context_it == contexts_.end() ? Json(nullptr) : Json(context_it->second.key);
  data["handle"] = handle;
  data[kind->second] = key;
  if (replaced) {
    data["replaced_live_handle"] = true;
  }
  emit(type, std::move(data));
  memory_handles_[handle] = MemoryHandle{key, kind->second};
  return key;
}

Json RuntimeIdentityLedger::memory_handle_event(const std::string& type, uint64_t handle, Json data, uint64_t other) {
  static const std::set<std::string> types = {"memory_export", "multicast_add_device", "multicast_bind",
                                              "multicast_unbind"};
  if (!types.count(type) || !data.is_object()) {
    throw std::invalid_argument("Invalid memory handle record");
  }
  std::lock_guard<std::mutex> lock(mutex_);
  live();
  const auto it = memory_handles_.find(handle);
  const bool known = it != memory_handles_.end();
  data["handle"] = handle;
  data["object"] = known ? Json(it->second.key) : Json(nullptr);
  data["object_kind"] = known ? Json(it->second.kind) : Json(nullptr);
  if (other) {
    const auto bound = memory_handles_.find(other);
    data["allocation_handle"] = other;
    data["allocation"] = bound == memory_handles_.end() ? Json(nullptr) : Json(bound->second.key);
  }
  if (data.contains("va") && data.contains("size")) {
    data["mappings"] = mapping_keys(overlapping_mappings(data["va"].get<uint64_t>(), data["size"].get<uint64_t>()));
  }
  emit(type, data);
  return data;
}

std::string RuntimeIdentityLedger::memory_mapping(const std::string& type, uint64_t ctx, uint64_t va, uint64_t size,
                                                  uint64_t handle, Json data) {
  static const std::set<std::string> types = {"memory_map", "memory_alloc", "ipc_open"};
  if (!types.count(type) || !va || !size || !data.is_object()) {
    throw std::invalid_argument("Invalid memory mapping record");
  }
  std::lock_guard<std::mutex> lock(mutex_);
  live();
  // The driver mapped this range again: mappings over it whose end was not
  // observed are gone.
  const auto overlaps = overlapping_mappings(va, size);
  if (overlaps.first != overlaps.second) {
    data["replaced_mappings"] = mapping_keys(overlaps);
    memory_mappings_.erase(overlaps.first, overlaps.second);
  }
  memory_budget();
  const auto key = memory_key(type, va);
  const auto context_it = contexts_.find(ctx);
  data["context"] = context_it == contexts_.end() ? Json(nullptr) : Json(context_it->second.key);
  data["mapping"] = key;
  data["va"] = va;
  data["size"] = size;
  if (type == "memory_map") {
    const auto it = memory_handles_.find(handle);
    const bool known = it != memory_handles_.end();
    data["handle"] = handle;
    data["object"] = known ? Json(it->second.key) : Json(nullptr);
    data["object_kind"] = known ? Json(it->second.kind) : Json(nullptr);
  } else if (type == "memory_alloc") {
    data["allocation"] = memory_key("memory_alloc_allocation", va);
  }
  emit(type, std::move(data));
  memory_mappings_[va] = MemoryMapping{key, size, ctx, type != "memory_map"};
  return key;
}

Json RuntimeIdentityLedger::memory_range_event(const std::string& type, uint64_t ctx, uint64_t va, uint64_t size,
                                               Json data) {
  static const std::set<std::string> types = {"memory_access", "ipc_export"};
  if (!types.count(type) || !data.is_object()) {
    throw std::invalid_argument("Invalid memory range record");
  }
  std::lock_guard<std::mutex> lock(mutex_);
  live();
  const auto context_it = contexts_.find(ctx);
  data["context"] = context_it == contexts_.end() ? Json(nullptr) : Json(context_it->second.key);
  data["va"] = va;
  data["size"] = size;
  data["mappings"] = mapping_keys(overlapping_mappings(va, size));
  emit(type, data);
  return data;
}

Json RuntimeIdentityLedger::synchronize(const std::string& type, uint64_t ctx, Json data) {
  static const std::set<std::string> types = {"stream_synchronize", "context_synchronize"};
  if (!types.count(type) || !data.is_object()) {
    throw std::invalid_argument("Invalid synchronization record");
  }
  std::lock_guard<std::mutex> lock(mutex_);
  live();
  const auto context_it = contexts_.find(ctx);
  data["context"] = context_it == contexts_.end() ? Json(nullptr) : Json(context_it->second.key);
  data["host_thread"] = host_thread_key();
  emit(type, data);
  return data;
}

RuntimeIdentityLedger::MemoryTeardown RuntimeIdentityLedger::take_memory_call(const std::string& type, uint64_t value,
                                                                              uint64_t size) {
  const auto it = memory_calls_.find(host_thread_key());
  if (it == memory_calls_.end() || it->second.empty()) {
    throw std::logic_error("Memory teardown return without a call");
  }
  auto& stack = it->second;
  auto call = std::move(stack.back());
  if (call.type != type || call.value != value || call.size != size) {
    memory_calls_.erase(it);
    throw std::logic_error("Mismatched memory teardown return");
  }
  stack.pop_back();
  if (stack.empty()) {
    memory_calls_.erase(it);
  }
  return call;
}

Json RuntimeIdentityLedger::memory_teardown(const std::string& type, uint64_t value, uint64_t size,
                                            const std::string& result) {
  static const std::set<std::string> types = {"memory_release", "memory_unmap", "memory_free", "memory_free_async",
                                              "ipc_close"};
  if (!types.count(type)) {
    throw std::invalid_argument("Invalid memory teardown record");
  }
  std::lock_guard<std::mutex> lock(mutex_);
  live();
  const bool entry = result.empty();
  const bool release = type == "memory_release";
  MemoryTeardown call{type, value, size, std::nullopt, {}};
  if (!entry) {
    call = take_memory_call(type, value, size);
  } else if (release) {
    const auto it = memory_handles_.find(value);
    if (it != memory_handles_.end()) {
      call.object = it->second;
    }
  } else if (size) {
    const auto [first, last] = overlapping_mappings(value, size);
    for (auto it = first; it != last; ++it) {
      call.mappings.emplace_back(it->first, it->second.key);
    }
  } else if (const auto it = memory_mappings_.find(value); it != memory_mappings_.end()) {
    call.mappings.emplace_back(value, it->second.key);
  }

  // A driver call may nest, or another thread may already have published a
  // new lifetime at the same address or handle before this thread returns.
  if (release) {
    if (entry) {
      memory_calls_[host_thread_key()].push_back(std::move(call));
      return nullptr;
    }
    if (result != "CUDA_SUCCESS") {
      return nullptr;
    }
    const auto it = memory_handles_.find(value);
    if (call.object && it != memory_handles_.end() && it->second.key == call.object->key) {
      memory_handles_.erase(it);
    }
    Json data = {{"handle", value},
                 {"object", call.object ? Json(call.object->key) : Json(nullptr)},
                 {"object_kind", call.object ? Json(call.object->kind) : Json(nullptr)}};
    emit(type, data);
    return data;
  }

  Json keys = Json::array();
  for (const auto& [base, key] : call.mappings) {
    keys.push_back(key);
    if (result == "CUDA_SUCCESS") {
      const auto it = memory_mappings_.find(base);
      if (it != memory_mappings_.end() && it->second.key == key) {
        memory_mappings_.erase(it);
      }
    }
  }
  if (entry) {
    memory_calls_[host_thread_key()].push_back(std::move(call));
  }
  Json data = {{"va", value}, {"size", size}, {"phase", entry ? "call" : "return"}, {"mappings", std::move(keys)}};
  if (!entry) {
    data["result"] = result;
  }
  const bool async = type == "memory_free_async";
  if (async) {
    data["stream_ordered"] = true;
  }
  emit(async ? "memory_free" : type, data);
  return data;
}

void RuntimeIdentityLedger::finish() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (finished_) {
    return;
  }
  emit("process_end", {{"pending_launches", pending_.size()},
                       {"live_contexts", contexts_.size()},
                       {"has_gaps", gap_ || !pending_.empty() || !memory_calls_.empty()},
                       {"trace_footers_required", true}});
  finished_ = true;
}

}  // namespace cutracer
