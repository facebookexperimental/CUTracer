/*
 * SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "TemporaryDirectoryTest.h"
#include "capture_completion.h"
#include "message_launch_id.h"
#include "trace_writer.h"

// TraceWriter references the extern configuration variable from env_config.h.
// NOLINTNEXTLINE(facebook-avoid-non-const-global-variables)
int zstd_compression_level = 9;

namespace {

template <typename Packet>
void checkLaunchId(message_type_t type) {
  Packet packet{};
  packet.header.type = type;
  packet.kernel_launch_id = 11;
  EXPECT_EQ(get_kernel_launch_id(&packet.header), 11);
  EXPECT_FALSE(matches_capture_writer(&packet.header, 22));
  set_kernel_launch_id(&packet.header, 22);
  EXPECT_EQ(packet.kernel_launch_id, 22);
  EXPECT_EQ(get_kernel_launch_id(&packet.header), 22);
  EXPECT_TRUE(matches_capture_writer(&packet.header, 22));
  EXPECT_FALSE(matches_capture_writer(&packet.header, 11));
}

TEST(MessageLaunchIdTest, EveryChannelPacketFollowsTheReplayWriter) {
  static_assert(MSG_TYPE_COUNT == 7, "Exercise every channel message here");
  checkLaunchId<reg_info_t>(MSG_TYPE_REG_INFO);
  checkLaunchId<mem_addr_access_t>(MSG_TYPE_MEM_ADDR_ACCESS);
  checkLaunchId<opcode_only_t>(MSG_TYPE_OPCODE_ONLY);
  checkLaunchId<mem_value_access_t>(MSG_TYPE_MEM_VALUE_ACCESS);
  checkLaunchId<load_value_t>(MSG_TYPE_LOAD_VALUE);
  checkLaunchId<tma_access_t>(MSG_TYPE_TMA_ACCESS);
  checkLaunchId<plan_observation_t>(MSG_TYPE_PLAN_OBSERVATION);
  message_header_t unknown{};
  unknown.type = MSG_TYPE_COUNT;
  EXPECT_FALSE(matches_capture_writer(&unknown, 0));
}

class CaptureCompletionTest : public cutracer::test::TemporaryDirectoryTest {
 protected:
  std::vector<nlohmann::json> records(const std::string& name) const {
    std::ifstream file(path(name + ".ndjson"));
    std::vector<nlohmann::json> result;
    for (std::string line; std::getline(file, line);) {
      result.push_back(nlohmann::json::parse(line));
    }
    return result;
  }

  bool record(TraceWriter& writer, uint64_t launch_id, uint64_t index) {
    reg_info_t value{};
    value.header.type = MSG_TYPE_REG_INFO;
    value.kernel_launch_id = launch_id;
    value.opcode_id = 1;
    value.pc = 16;
    value.active_mask = 0xffffffff;
    auto trace = TraceRecord::create_reg_trace(nullptr, "EXIT;", index, 0, &value);
    trace.reg_ipoint = "before";
    return writer.write_trace(trace);
  }
};

TEST_F(CaptureCompletionTest, FinishedCaptureWritesCompletionAfterRecords) {
  TraceWriter writer(path("zero"), 2);
  writer.write_metadata({{"type", "kernel_metadata"}});
  writer.flush();
  ASSERT_EQ(records("zero").size(), 1);

  ASSERT_TRUE(record(writer, 0, 0));
  ASSERT_TRUE(record(writer, 0, 1));
  writer.finish(0, true, true);

  const auto rows = records("zero");
  ASSERT_EQ(rows.size(), 4);
  EXPECT_EQ(rows[1]["ipoint"], "before");
  const nlohmann::json expected = {{"type", "capture_completion"}, {"version", 1},
                                   {"grid_launch_id", 0},          {"kernel_completed", true},
                                   {"channel_drained", true},      {"trace_records_written", 2},
                                   {"dropped_records", 0},         {"errors", nlohmann::json::array()},
                                   {"status", "complete"}};
  EXPECT_EQ(rows.back(), expected);
}

TEST_F(CaptureCompletionTest, EncodedRecordsCountPayloadsButNotMetadata) {
  TraceWriter writer(path("encoded"), 2, 64);
  writer.write_metadata({{"type", "test_metadata"}});
  const nlohmann::json payload = {{"type", "test_record"}, {"value", 0}};
  const auto encoded = payload.dump();
  for (int i = 0; i < 3; ++i) {
    ASSERT_TRUE(writer.write_encoded_record(encoded));
  }
  writer.write_metadata({{"type", "test_metadata"}});
  writer.finish(0, true, true);
  const auto rows = records("encoded");
  ASSERT_EQ(rows.size(), 6);
  EXPECT_EQ(rows[1], payload);
  EXPECT_EQ(rows.back()["trace_records_written"], 3);
  EXPECT_EQ(rows.back()["status"], "complete");
  EXPECT_FALSE(writer.write_encoded_record(encoded));
}

TEST_F(CaptureCompletionTest, DisabledEncodedWriterCannotPublishSuccessfulCapture) {
  TraceWriter writer(path("encoded_disabled"), 2);
  ASSERT_TRUE(writer.write_encoded_record(R"({"type":"test_record"})"));
  writer.disable();
  EXPECT_FALSE(writer.write_encoded_record(R"({"type":"test_record"})"));
  writer.finish(3, true, true);
  const auto footer = records("encoded_disabled").back();
  EXPECT_EQ(footer["status"], "incomplete");
  EXPECT_EQ(footer["dropped_records"], 1);
  EXPECT_EQ(footer["trace_records_written"], 1);
}

TEST_F(CaptureCompletionTest, ClosingWithoutVerifiedCompletionHasNoCompleteFooter) {
  {
    TraceWriter writer(path("unfinished"), 2);
    ASSERT_TRUE(record(writer, 0, 0));
  }
  const auto rows = records("unfinished");
  ASSERT_EQ(rows.size(), 1);
  EXPECT_EQ(rows.back()["type"], "reg_trace");
}

TEST_F(CaptureCompletionTest, CompletionCountsFlushedAndBufferedRecordsOnce) {
  TraceWriter writer(path("batches"), 2, 1024);
  writer.write_metadata({{"type", "kernel_metadata"}});
  for (uint64_t index = 0; index < 10; ++index) {
    ASSERT_TRUE(record(writer, 4, index));
  }
  ASSERT_GT(writer.get_file_size_bytes(), 0);
  writer.finish(4, true, true);
  const auto rows = records("batches");
  ASSERT_EQ(rows.size(), 12);
  EXPECT_EQ(rows.back()["trace_records_written"], 10);
  EXPECT_EQ(rows.back()["dropped_records"], 0);
  EXPECT_EQ(rows.back()["status"], "complete");
}

TEST_F(CaptureCompletionTest, DisabledTraceRemainsIncompleteAfterSuccessfulKernelExit) {
  TraceWriter writer(path("disabled"), 2);
  ASSERT_TRUE(record(writer, 4, 0));
  writer.disable();
  EXPECT_FALSE(record(writer, 4, 1));
  writer.finish(4, true, true);
  const auto footer = records("disabled").back();
  EXPECT_EQ(footer["status"], "incomplete");
  EXPECT_EQ(footer["dropped_records"], 1);
  EXPECT_EQ(footer["errors"], nlohmann::json::array({"trace_disabled"}));
}

TEST_F(CaptureCompletionTest, MalformedAndUnserializableRecordsCannotBeOverwrittenBySuccess) {
  TraceWriter writer(path("malformed"), 2);
  writer.mark_capture_error("invalid_register_counts", true);
  TraceRecord bad{};
  bad.type = MSG_TYPE_REG_INFO;
  bad.sass_instruction = "unknown";
  EXPECT_FALSE(writer.write_trace(bad));
  ASSERT_TRUE(record(writer, 4, 0));
  writer.finish(4, true, true);
  const auto footer = records("malformed").back();
  EXPECT_EQ(footer["status"], "incomplete");
  EXPECT_EQ(footer["dropped_records"], 2);
  EXPECT_EQ(footer["trace_records_written"], 1);
}

TEST_F(CaptureCompletionTest, MissingKernelOrDrainConfirmationIsIncomplete) {
  for (bool drained : {false, true}) {
    const auto name = drained ? "no_kernel" : "no_drain";
    TraceWriter writer(path(name), 2);
    ASSERT_TRUE(record(writer, 2, 0));
    writer.finish(2, !drained, drained);
    EXPECT_EQ(records(name).back()["status"], "incomplete");
  }
}

TEST_F(CaptureCompletionTest, WriteFailureCountsTheWholeBatchWithoutCompletion) {
  if (!std::filesystem::exists("/dev/full")) {
    GTEST_SKIP() << "/dev/full unavailable";
  }
  for (const int mode : {1, 2}) {
    const auto name = "full_" + std::to_string(mode);
    const auto extension = mode == 1 ? ".ndjson.zst" : ".ndjson";
    std::filesystem::create_symlink("/dev/full", path(name + extension));
    TraceWriter writer(path(name), mode, 1024);
    uint64_t attempted = 0;
    bool accepted = true;
    while (accepted && attempted < 32) {
      accepted = record(writer, 1, attempted++);
    }
    ASSERT_FALSE(accepted);
    ASSERT_GT(attempted, 1);
    EXPECT_FALSE(writer.is_enabled());
    writer.flush();  // Retrying a disabled writer must not count the batch twice.
    EXPECT_FALSE(record(writer, 1, attempted++));
    testing::internal::CaptureStderr();
    writer.finish(1, true, true);
    const auto diagnostic = testing::internal::GetCapturedStderr();
    EXPECT_NE(diagnostic.find("capture completion unavailable"), std::string::npos);
    EXPECT_NE(diagnostic.find("trace_records_written=0 dropped_records=" + std::to_string(attempted) + "\n"),
              std::string::npos);
  }
}

TEST_F(CaptureCompletionTest, FinalFlushFailureCountsPreviouslyAcceptedRecords) {
  if (!std::filesystem::exists("/dev/full")) {
    GTEST_SKIP() << "/dev/full unavailable";
  }
  std::filesystem::create_symlink("/dev/full", path("final_flush.ndjson"));
  TraceWriter writer(path("final_flush"), 2);
  for (uint64_t index = 0; index < 4; ++index) {
    ASSERT_TRUE(record(writer, 1, index));
  }
  testing::internal::CaptureStderr();
  writer.finish(1, true, true);
  const auto diagnostic = testing::internal::GetCapturedStderr();
  EXPECT_NE(diagnostic.find("trace_records_written=0 dropped_records=4\n"), std::string::npos);
}

TEST_F(CaptureCompletionTest, CompressionFailureRemainsSticky) {
  TraceWriter writer(path("compression"), 1, 1024);
  for (uint64_t index = 0; index < 3; ++index) {
    ASSERT_TRUE(record(writer, 1, index));
  }
  std::string noise;
  for (unsigned int i = 0; i < 4096; ++i) {
    noise.push_back(static_cast<char>(32 + (((i * 73) ^ (i >> 3)) % 94)));
  }
  writer.write_metadata({{"type", "kernel_metadata"}, {"noise", noise}});
  writer.flush();
  EXPECT_FALSE(writer.is_enabled());
  EXPECT_FALSE(record(writer, 1, 0));
  testing::internal::CaptureStderr();
  writer.finish(1, true, true);
  const auto diagnostic = testing::internal::GetCapturedStderr();
  EXPECT_NE(diagnostic.find("trace_records_written=0 dropped_records=4\n"), std::string::npos);
  EXPECT_EQ(std::filesystem::file_size(path("compression.ndjson.zst")), 0);
}

TEST_F(CaptureCompletionTest, SyncFailureReportsWhyCompletionIsUnavailable) {
  if (!std::filesystem::exists("/dev/null")) {
    GTEST_SKIP() << "/dev/null unavailable";
  }
  std::filesystem::create_symlink("/dev/null", path("sync.ndjson"));
  TraceWriter writer(path("sync"), 2);
  ASSERT_TRUE(record(writer, 1, 0));
  testing::internal::CaptureStderr();
  writer.finish(1, true, true);
  const auto diagnostic = testing::internal::GetCapturedStderr();
  EXPECT_FALSE(writer.is_enabled());
  EXPECT_NE(diagnostic.find("TraceWriter: failed to sync trace data"), std::string::npos);
}

TEST_F(CaptureCompletionTest, CopiedChunkMustBeParsedBeforeCompletion) {
  TraceWriter writer(path("zero"), 2);
  writer.write_metadata({{"type", "kernel_metadata"}});
  CaptureCompletionQueue queue;
  std::thread callback([&] { queue.request({0, true, true, ""}); });
  callback.join();
  writer.flush();
  ASSERT_EQ(records("zero").size(), 1);

  ASSERT_TRUE(record(writer, 0, 0));
  ASSERT_TRUE(record(writer, 0, 1));
  const auto ready = queue.take_at_chunk_boundary();
  ASSERT_EQ(ready.size(), 1);
  writer.finish(ready[0].launch_id, ready[0].kernel_completed, ready[0].channel_drained);

  const auto rows = records("zero");
  ASSERT_EQ(rows.size(), 4);
  EXPECT_EQ(rows[1]["ipoint"], "before");
  const nlohmann::json expected = {{"type", "capture_completion"}, {"version", 1},
                                   {"grid_launch_id", 0},          {"kernel_completed", true},
                                   {"channel_drained", true},      {"trace_records_written", 2},
                                   {"dropped_records", 0},         {"errors", nlohmann::json::array()},
                                   {"status", "complete"}};
  EXPECT_EQ(rows.back(), expected);
  EXPECT_TRUE(queue.take_at_chunk_boundary().empty());
}

TEST_F(CaptureCompletionTest, InterleavedLaunchesKeepTheirOwnWriters) {
  std::map<uint64_t, std::unique_ptr<TraceWriter>> writers;
  for (uint64_t id : {3, 9}) {
    writers[id] = std::make_unique<TraceWriter>(path(std::to_string(id)), 2);
  }
  ASSERT_TRUE(record(*writers[3], 3, 0));
  ASSERT_TRUE(record(*writers[9], 9, 0));
  CaptureCompletionQueue queue;
  queue.request({9, true, true, ""});
  queue.request({3, true, true, ""});
  ASSERT_TRUE(record(*writers[3], 3, 1));
  for (const auto& ready : queue.take_at_chunk_boundary()) {
    writers.at(ready.launch_id)->finish(ready.launch_id, ready.kernel_completed, ready.channel_drained);
  }
  EXPECT_EQ(records("3").back()["trace_records_written"], 2);
  EXPECT_EQ(records("9").back()["trace_records_written"], 1);
  EXPECT_EQ(records("3").back()["grid_launch_id"], 3);
  EXPECT_EQ(records("9").back()["grid_launch_id"], 9);
}

// The receiver's handling of one request (finish_requested_captures).
void finish_like_receiver(TraceWriter& writer, const CaptureCompletionRequest& request) {
  if (!request.error.empty()) {
    writer.mark_capture_error(request.error);
  }
  writer.finish(request.launch_id, request.kernel_completed, request.channel_drained);
}

TEST_F(CaptureCompletionTest, GraphDrainIncludesEmptyLaunchAndRetiresTheBatch) {
  TraceWriter active(path("graph_active"), 2);
  TraceWriter empty(path("graph_empty"), 2);
  CaptureCompletionQueue queue;
  queue.begin_graph_launch(/*thread=*/11, /*stream=*/5, /*exec=*/42);
  queue.register_graph_launch(3, 11, 5);
  queue.register_graph_launch(9, 11, 5);
  ASSERT_TRUE(record(active, 3, 0));
  queue.request_graph_completion(true, true, "");
  ASSERT_TRUE(record(active, 3, 1));
  const auto ready = queue.take_at_chunk_boundary();
  ASSERT_EQ(ready.size(), 2);
  finish_like_receiver(active, ready[0]);
  finish_like_receiver(empty, ready[1]);
  const auto empty_rows = records("graph_empty");
  ASSERT_EQ(empty_rows.size(), 1);
  const nlohmann::json expected = {{"type", "capture_completion"}, {"version", 1},
                                   {"grid_launch_id", 9},          {"kernel_completed", true},
                                   {"channel_drained", true},      {"trace_records_written", 0},
                                   {"dropped_records", 0},         {"errors", nlohmann::json::array()},
                                   {"status", "complete"}};
  EXPECT_EQ(empty_rows.back(), expected);
  const auto active_rows = records("graph_active");
  ASSERT_EQ(active_rows.size(), 3);
  EXPECT_EQ(active_rows.back()["trace_records_written"], 2);
  EXPECT_EQ(active_rows.back()["status"], "complete");

  queue.begin_graph_launch(11, 5, /*exec=*/42);
  queue.register_graph_launch(17, 11, 5);
  queue.request_graph_completion(true, true, "");
  const auto next = queue.take_at_chunk_boundary();
  ASSERT_EQ(next.size(), 1);
  EXPECT_EQ(next[0].launch_id, 17);
  queue.request_graph_completion(true, true, "");
  EXPECT_TRUE(queue.take_at_chunk_boundary().empty());
}

TEST_F(CaptureCompletionTest, AGraphNodeNoGraphLaunchOwnsStaysUnverified) {
  CaptureCompletionQueue queue;
  EXPECT_EQ(queue.register_graph_launch(2, 11, 5), std::nullopt);  // before any graph launch
  queue.begin_graph_launch(11, 5, /*exec=*/42);
  EXPECT_EQ(queue.register_graph_launch(3, 11, 5), 42);
  EXPECT_EQ(queue.register_graph_launch(4, 12, 5), std::nullopt);  // another thread
  EXPECT_EQ(queue.register_graph_launch(6, 11, 7), std::nullopt);  // another stream
  queue.request_graph_completion(true, true, "");
  std::map<uint64_t, std::string> errors;
  for (const auto& request : queue.take_at_chunk_boundary()) {
    errors[request.launch_id] = request.error;
  }
  const std::string unverified = CaptureCompletionQueue::kGraphCompletionUnverified;
  const std::map<uint64_t, std::string> expected = {{2, unverified}, {3, ""}, {4, unverified}, {6, unverified}};
  EXPECT_EQ(errors, expected);

  TraceWriter node(path("graph_unowned"), 2);
  finish_like_receiver(node, {4, true, true, unverified});
  EXPECT_EQ(records("graph_unowned").back()["errors"], nlohmann::json::array({unverified}));
  EXPECT_EQ(records("graph_unowned").back()["status"], "incomplete");
}

TEST_F(CaptureCompletionTest, GraphRequestPreservesLaunchFailureAfterSuccessfulDrain) {
  CaptureCompletionQueue queue;
  queue.register_graph_launch(4);
  queue.request_graph_completion(false, true, "cuda_graph_launch_or_flush_failed");
  const auto ready = queue.take_at_chunk_boundary();
  ASSERT_EQ(ready.size(), 1);
  EXPECT_EQ(ready[0].launch_id, 4);
  EXPECT_FALSE(ready[0].kernel_completed);
  EXPECT_TRUE(ready[0].channel_drained);
  EXPECT_EQ(ready[0].error, "cuda_graph_launch_or_flush_failed");
}

TEST(CaptureCompletionQueueTest, AGraphLaunchCompletesOnlyTheLaunchesItTook) {
  CaptureCompletionQueue queue;
  queue.begin_graph_launch(11, 5, /*exec=*/42);
  queue.register_graph_launch(3, 11, 5);
  queue.register_graph_launch(9, 11, 5);
  const auto first_graph = queue.take_graph_launches();
  // A second cuGraphLaunch registers its kernels before the first one's drain.
  queue.begin_graph_launch(11, 5, /*exec=*/42);
  queue.register_graph_launch(17, 11, 5);
  queue.request_graph_completion(first_graph, true, true, "");
  const auto ready = queue.take_at_chunk_boundary();
  ASSERT_EQ(ready.size(), 2);
  EXPECT_EQ(ready[0].launch_id, 3);
  EXPECT_EQ(ready[1].launch_id, 9);

  queue.request_graph_completion(queue.take_graph_launches(), true, true, "");
  const auto next = queue.take_at_chunk_boundary();
  ASSERT_EQ(next.size(), 1);
  EXPECT_EQ(next[0].launch_id, 17);
}

TEST(GraphNodeTagsTest, ARecordReachesTheNodesLatestLaunchBeforeItsChunk) {
  GraphNodeTags tags;
  const uint64_t before = tags.epoch();
  // Node 0xa's first launch (id 3) carries its own id.
  EXPECT_TRUE(tags.launched(0xa, 3).empty());
  const uint64_t first = tags.epoch();
  EXPECT_EQ(tags.reroute(3, first), std::nullopt);
  tags.executed(3);
  // Its next launch (id 7) still carries id 3: records copied after 7 was
  // registered are 7's; records copied before are 3's own.
  EXPECT_TRUE(tags.launched(0xa, 7).empty());
  const uint64_t second = tags.epoch();
  EXPECT_EQ(tags.reroute(3, second), std::optional<uint64_t>(7));
  EXPECT_EQ(tags.reroute(3, first), std::nullopt);
  EXPECT_EQ(tags.reroute(3, before), std::nullopt);
  // Another node and an unknown id never take each other's records.
  EXPECT_TRUE(tags.launched(0xb, 11).empty());
  EXPECT_EQ(tags.reroute(11, tags.epoch()), std::nullopt);
  EXPECT_EQ(tags.reroute(5, tags.epoch()), std::nullopt);
  EXPECT_EQ(tags.reroute(3, tags.epoch()), std::optional<uint64_t>(7));
}

TEST(GraphNodeTagsTest, ALaunchOfANodeStillExecutingOverlapsTheNext) {
  GraphNodeTags tags;
  EXPECT_TRUE(tags.launched(0xa, 3).empty());
  EXPECT_EQ(tags.launched(0xa, 7), (std::vector<uint64_t>{3}));
  tags.executed(3);
  tags.executed(7);
  EXPECT_TRUE(tags.launched(0xa, 9).empty());
}

TEST(GraphNodeTagsTest, FirstTagAndPendingDrainSurviveAMillionOtherLaunches) {
  GraphNodeTags tags;
  tags.launched(0xa, 0, 42);
  constexpr uint64_t replays = 1u << 20;
  for (uint64_t id = 1; id <= replays; ++id) {
    tags.launched(0xb, id, 42);
    tags.executed(id);
    tags.retire(id);
  }
  tags.executed(0);
  tags.retire(0);
  EXPECT_TRUE(tags.launched(0xa, replays + 1, 42).empty());
  EXPECT_TRUE(tags.launched(0xb, replays + 2, 42).empty());
  EXPECT_EQ(tags.reroute(0, tags.epoch()), replays + 1);
  EXPECT_EQ(tags.reroute(1, tags.epoch()), replays + 2);
}

TEST(GraphNodeTagsTest, QueuedReplaysCannotDisplaceTheWriterOfACopiedChunk) {
  GraphNodeTags tags;
  tags.launched(0xa, 3, 42);
  tags.executed(3);
  tags.retire(3);
  tags.launched(0xa, 7, 42);
  const auto copied = tags.epoch();
  std::vector<uint64_t> overlapping{7};
  for (uint64_t id = 8; id <= 24; ++id) {
    EXPECT_EQ(tags.launched(0xa, id, 42), overlapping);
    overlapping.push_back(id);
  }
  for (const auto id : overlapping) {
    tags.executed(id);
  }
  EXPECT_EQ(tags.reroute(3, copied), 7);
  EXPECT_EQ(tags.reroute(3, tags.epoch()), 24);
  for (const auto id : overlapping) {
    tags.retire(id);
  }
  EXPECT_EQ(tags.reroute(3, tags.epoch()), std::nullopt);
  EXPECT_TRUE(tags.launched(0xa, 25, 42).empty());
  EXPECT_EQ(tags.reroute(3, tags.epoch()), 25);
}

TEST(GraphNodeTagsTest, ReusedHandlesDoNotStealADestroyedExecsPendingRecords) {
  GraphNodeTags tags;
  tags.launched(0xa, 3, 42);
  tags.executed(3);
  tags.retire(3);
  tags.launched(0xa, 7, 42);
  tags.destroyed(42);
  EXPECT_TRUE(tags.launched(0xa, 9, 42).empty());
  EXPECT_EQ(tags.reroute(3, tags.epoch()), 7);
  EXPECT_EQ(tags.reroute(9, tags.epoch()), std::nullopt);
  tags.executed(7);
  tags.retire(7);
  EXPECT_EQ(tags.launched(0xa, 11, 42), (std::vector<uint64_t>{9}));
  EXPECT_EQ(tags.reroute(3, tags.epoch()), std::nullopt);
  EXPECT_EQ(tags.reroute(9, tags.epoch()), 11);
}

TEST(GraphNodeTagsTest, DestroyOnlyReleasesTheNamedExec) {
  GraphNodeTags tags;
  tags.launched(0xa, 3, 42);
  EXPECT_TRUE(tags.launched(0xa, 7, 43).empty());
  tags.executed(3);
  tags.retire(3);
  tags.executed(7);
  tags.retire(7);
  tags.destroyed(42);
  tags.launched(0xa, 9, 43);
  EXPECT_EQ(tags.reroute(3, tags.epoch()), std::nullopt);
  EXPECT_EQ(tags.reroute(7, tags.epoch()), 9);
}

TEST(GraphNodeTagsTest, UnownedTagSurvivesUntilTheNodeGetsAnOwner) {
  GraphNodeTags tags;
  tags.launched(0xa, 3);
  tags.executed(3);
  tags.retire(3);
  tags.launched(0xa, 7, 42);
  EXPECT_EQ(tags.reroute(3, tags.epoch()), 7);
  tags.executed(7);
  tags.retire(7);
  tags.destroyed(42);
  tags.launched(0xa, 9, 43);
  EXPECT_EQ(tags.reroute(3, tags.epoch()), std::nullopt);
}

TEST(GraphNodeTagsTest, ReceiveSamplesAfterPublicationAndBeforeAcknowledgement) {
  GraphNodeTags tags;
  tags.launched(0xa, 3, 42);
  tags.executed(3);
  tags.retire(3);

  // Model ChannelHost: a partial read leaves the same round published.
  // Register a replay just before the poll and another at the final ACK.
  struct Channel {
    GraphNodeTags& tags;
    uint32_t offset = 0;

    uint32_t recv(char* out, uint32_t capacity) {
      if (offset == 8) {
        return 0;
      }
      if (offset == 0) {
        tags.launched(0xa, 7, 42);
      }
      uint32_t copied = 0;
      while (copied < capacity && offset < 8) {
        out[copied++] = "abcdefgh"[offset++];
      }
      if (offset == 8) {
        tags.executed(7);
        tags.launched(0xa, 9, 42);
      }
      return copied;
    }
  } channel{tags};

  char buffer[8]{};
  const auto [bytes, epoch] = tags.receive(channel, buffer, sizeof(buffer));
  ASSERT_EQ(bytes, sizeof(buffer));
  EXPECT_EQ(std::string(buffer, bytes), "abcdefgh");
  EXPECT_EQ(tags.reroute(3, epoch), 7);
  EXPECT_EQ(tags.reroute(3, tags.epoch()), 9);
  EXPECT_EQ(tags.receive(channel, buffer, sizeof(buffer)).first, 0);
}

TEST(CaptureCompletionQueueTest, ReceiverWaitNeedsABoundaryAfterTheWaitBegins) {
  CaptureCompletionQueue queue;
  queue.request({7, true, true, ""});
  ASSERT_EQ(queue.take_at_chunk_boundary().size(), 1);
  queue.finished_chunk_boundary();
  EXPECT_FALSE(queue.wait_for_receiver(std::chrono::milliseconds(1)));
}

TEST(CaptureCompletionQueueTest, ReceiverWaitReturnsAfterTheNextFinishedBoundary) {
  CaptureCompletionQueue queue;
  std::atomic<bool> returned{false};
  bool reached = false;
  std::thread waiter([&] {
    reached = queue.wait_for_receiver(std::chrono::seconds(60));
    returned = true;
  });
  while (!returned) {
    queue.take_at_chunk_boundary();
    queue.finished_chunk_boundary();
    std::this_thread::yield();
  }
  waiter.join();
  EXPECT_TRUE(reached);
}

}  // namespace
