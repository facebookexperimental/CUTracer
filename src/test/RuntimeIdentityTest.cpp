/*
 * SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: MIT
 */
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <clocale>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "runtime_identity.h"
#include "stream_order.h"

namespace {
using Json = nlohmann::json;
using cutracer::RuntimeIdentityLedger;

Json function_attributes(char binary = 'a') {
  return {{"entry", "same_name"},
          {"cubin_sha256", std::string(64, binary)},
          {"pc_namespace", "function_relative_bytes"},
          {"instructions", Json::array()}};
}

class RuntimeIdentityTest : public ::testing::Test {
 protected:
  std::vector<Json> events;
  RuntimeIdentityLedger ledger{Json{{"pid", 123}, {"nonce", "fixture"}},
                               [&](const auto& record) { events.push_back(record); }};
};

TEST_F(RuntimeIdentityTest, ContextAndModuleHandleReuseGetsNewLifetime) {
  const auto c1 = ledger.context_begin(1);
  const auto m1 = ledger.module_load(1, 2, "cuModuleLoadData");
  const auto f1 = ledger.function(1, 2, 3, function_attributes());
  ledger.module_unload(1, 2);
  const auto m2 = ledger.module_load(1, 2, "cuModuleLoadData");
  const auto f2 = ledger.function(1, 2, 3, function_attributes('b'));
  EXPECT_NE(m1, m2);
  EXPECT_NE(f1["function"], f2["function"]);
  ledger.context_end(1);
  const auto c2 = ledger.context_begin(1);
  EXPECT_NE(c1, c2);
}

TEST_F(RuntimeIdentityTest, SameNameDifferentModulesRetainBothBinaries) {
  ledger.context_begin(1);
  auto a = ledger.function(1, 2, 3, function_attributes());
  auto b = ledger.function(1, 4, 5, function_attributes('b'));
  EXPECT_EQ(a["entry"], b["entry"]);
  EXPECT_NE(a["cubin_sha256"], b["cubin_sha256"]);
  EXPECT_NE(a["module"], b["module"]);
  EXPECT_FALSE(a["module_load_observed"]);
  EXPECT_THROW(ledger.function(1, 2, 3, function_attributes('c')), std::logic_error);
}

TEST_F(RuntimeIdentityTest, FailedCaptureIsNotRetriedOnLaterLaunches) {
  ledger.context_begin(1);
  int attempts = 0;
  auto capture = [&]() -> Json {
    ++attempts;
    throw std::runtime_error("instruction bytes unavailable");
  };
  EXPECT_THROW(ledger.capture_function(1, 2, 3, capture), std::runtime_error);
  for (int launch = 0; launch < 1000; ++launch) {
    EXPECT_TRUE(ledger.capture_function(1, 2, 3, capture).is_null());
  }
  EXPECT_EQ(attempts, 1);
  EXPECT_THROW(ledger.launch(1, 3, 0, Json::object()), std::logic_error);
  ledger.finish();
  EXPECT_TRUE(events.back()["data"]["has_gaps"]);
}

TEST_F(RuntimeIdentityTest, CaptureFailuresRetireWithTheirModuleAndContext) {
  ledger.context_begin(1);
  ledger.context_begin(9);
  int attempts = 0;
  bool fail = true;
  auto capture = [&]() -> Json {
    ++attempts;
    if (fail) {
      throw std::runtime_error("cubin unavailable");
    }
    return function_attributes();
  };
  EXPECT_THROW(ledger.capture_function(1, 2, 3, capture), std::runtime_error);
  EXPECT_THROW(ledger.capture_function(9, 2, 3, capture), std::runtime_error);
  EXPECT_EQ(attempts, 2);
  ledger.module_unload(1, 2);
  ledger.module_load(1, 2, "cuModuleLoadData");
  fail = false;
  const auto identity = ledger.capture_function(1, 2, 3, capture);
  EXPECT_FALSE(identity.is_null());
  EXPECT_EQ(ledger.capture_function(1, 2, 3, capture), identity);
  EXPECT_TRUE(ledger.capture_function(9, 2, 3, capture).is_null());
  EXPECT_EQ(attempts, 3);
  ledger.context_end(9);
  ledger.context_begin(9);
  EXPECT_FALSE(ledger.capture_function(9, 2, 3, capture).is_null());
  EXPECT_EQ(attempts, 4);
}

TEST(RuntimeFunctionCaptureTest, FailedPublicationDoesNotYieldACachedIdentity) {
  bool fail = true;
  RuntimeIdentityLedger ledger(Json{{"pid", 123}}, [&](const auto& record) {
    if (fail && record.at("type") == "function") {
      throw std::runtime_error("sink failed");
    }
  });
  ledger.context_begin(1);
  int attempts = 0;
  auto capture = [&] {
    ++attempts;
    return function_attributes();
  };
  EXPECT_THROW(ledger.capture_function(1, 2, 3, capture), std::runtime_error);
  fail = false;
  EXPECT_TRUE(ledger.capture_function(1, 2, 3, capture).is_null());
  EXPECT_EQ(attempts, 1);
  EXPECT_THROW(ledger.launch(1, 3, 0, Json::object()), std::logic_error);
}

TEST(RuntimeFunctionCaptureTest, FailedDirectPublicationLeavesTheFunctionUnavailable) {
  bool fail = true;
  RuntimeIdentityLedger ledger(Json{{"pid", 123}}, [&](const auto& record) {
    if (fail && record.at("type") == "function") {
      throw std::runtime_error("sink failed");
    }
  });
  ledger.context_begin(1);
  EXPECT_THROW(ledger.function(1, 2, 3, function_attributes()), std::runtime_error);
  fail = false;
  int attempts = 0;
  auto capture = [&] {
    ++attempts;
    return function_attributes();
  };
  EXPECT_TRUE(ledger.capture_function(1, 2, 3, capture).is_null());
  EXPECT_EQ(attempts, 0);
  EXPECT_THROW(ledger.function(1, 2, 3, function_attributes()), std::logic_error);
  EXPECT_THROW(ledger.launch(1, 3, 0, Json::object()), std::logic_error);
}

TEST_F(RuntimeIdentityTest, DirectIdentityCannotReplaceAFailedCapture) {
  ledger.context_begin(1);
  int attempts = 0;
  auto capture = [&]() -> Json {
    ++attempts;
    throw std::runtime_error("instruction bytes unavailable");
  };
  EXPECT_THROW(ledger.capture_function(1, 2, 3, capture), std::runtime_error);
  EXPECT_THROW(ledger.function(1, 2, 3, function_attributes()), std::logic_error);
  EXPECT_THROW(ledger.launch(1, 3, 0, Json::object()), std::logic_error);
  EXPECT_EQ(attempts, 1);
}

TEST(RuntimeIdentityRetirementTest, FailedEndRecordsStillRetireTheirLifetimes) {
  for (const std::string failed : {"module_end", "launch_incomplete", "context_end"}) {
    SCOPED_TRACE(failed);
    bool fail = false;
    RuntimeIdentityLedger ledger(Json{{"pid", 123}}, [&](const Json& record) {
      if (fail && record.at("type") == failed) {
        fail = false;
        throw std::runtime_error("one-shot sink failure");
      }
    });
    const auto old_context = ledger.context_begin(1);
    ledger.module_load(1, 2, "cuModuleLoadData");
    ledger.capture_function(1, 2, 3, [] { return function_attributes('a'); });
    ledger.launch(1, 3, 0, Json::object());
    if (failed != "launch_incomplete") {
      ledger.complete(1, 0, true, true);
    }
    fail = true;
    if (failed == "module_end") {
      EXPECT_THROW(ledger.module_unload(1, 2), std::runtime_error);
    } else {
      EXPECT_THROW(ledger.context_end(1), std::runtime_error);
      EXPECT_NE(ledger.context_begin(1), old_context);
    }
    ledger.module_load(1, 2, "cuModuleLoadData");
    int attempts = 0;
    const auto identity = ledger.capture_function(1, 2, 3, [&] {
      ++attempts;
      return function_attributes('b');
    });
    EXPECT_EQ(attempts, 1);
    EXPECT_EQ(identity["cubin_sha256"], std::string(64, 'b'));
  }
}

TEST(RuntimeIdentityRetirementTest, UnpublishedLaunchIsNeverPending) {
  bool fail = false;
  std::vector<Json> events;
  RuntimeIdentityLedger ledger(Json{{"pid", 123}}, [&](const Json& record) {
    if (fail && record.at("type") == "launch") {
      throw std::runtime_error("sink failed");
    }
    events.push_back(record);
  });
  ledger.context_begin(1);
  ledger.function(1, 2, 3, function_attributes());
  fail = true;
  EXPECT_THROW(ledger.launch(1, 3, 0, Json::object()), std::runtime_error);
  fail = false;
  EXPECT_THROW(ledger.complete(1, 0, true, true), std::logic_error);
  EXPECT_THROW(ledger.launch(1, 3, 0, Json::object()), std::logic_error);
  ledger.context_end(1);
  EXPECT_EQ(events.back()["data"]["incomplete_launches"], 0);
  ledger.finish();
  EXPECT_TRUE(events.back()["data"]["has_gaps"]);
}

TEST(RuntimeIdentityLimitsTest, CachedIdentitiesStayReadableAtTheLimits) {
  cutracer::RuntimeIdentityLimits limits;
  limits.modules = 2;
  limits.functions = 2;
  RuntimeIdentityLedger ledger(Json{{"pid", 123}}, [](const Json&) {}, limits);
  ledger.context_begin(1);
  const auto identity = ledger.capture_function(1, 2, 3, [] { return function_attributes(); });
  int failures = 0;
  auto failure = [&]() -> Json {
    ++failures;
    throw std::runtime_error("cubin unavailable");
  };
  EXPECT_THROW(ledger.capture_function(1, 4, 5, failure), std::runtime_error);
  EXPECT_THROW(ledger.module_load(1, 6, "cuModuleLoadData"), std::logic_error);
  EXPECT_THROW(ledger.capture_function(1, 2, 7, [] { return function_attributes(); }), std::logic_error);
  EXPECT_EQ(ledger.capture_function(1, 2, 3, [] { return function_attributes('z'); }), identity);
  EXPECT_TRUE(ledger.capture_function(1, 4, 5, failure).is_null());
  EXPECT_EQ(ledger.function(1, 2, 3, function_attributes()), identity);
  EXPECT_EQ(failures, 1);
}

TEST(RuntimeIdentityLimitsTest, LaunchBudgetCountsOnlyInFlightLaunches) {
  cutracer::RuntimeIdentityLimits limits;
  limits.pending_launches = 2;
  limits.retired_launch_ids = 2;
  RuntimeIdentityLedger ledger(Json{{"pid", 123}}, [](const Json&) {}, limits);
  ledger.context_begin(1);
  ledger.function(1, 2, 3, function_attributes());
  for (uint64_t id = 0; id < 10; ++id) {
    ledger.launch(1, 3, id, Json::object());
    ledger.complete(1, id, true, true);
  }
  EXPECT_THROW(ledger.launch(1, 3, 9, Json::object()), std::logic_error);
  ledger.launch(1, 3, 10, Json::object());
  ledger.launch(1, 3, 11, Json::object());
  EXPECT_THROW(ledger.launch(1, 3, 12, Json::object()), std::logic_error);
  ledger.complete(1, 10, true, true);
  EXPECT_EQ(ledger.launch(1, 3, 12, Json::object())["kernel_ordinal"], 12);
}

TEST_F(RuntimeIdentityTest, OrdinalIsPerContextBinaryAndEntryAcrossReloads) {
  ledger.context_begin(1);
  ledger.context_begin(9);
  ledger.function(1, 2, 3, function_attributes());
  ledger.function(1, 4, 5, function_attributes('b'));
  ledger.function(9, 2, 3, function_attributes());
  EXPECT_EQ(ledger.launch(1, 3, 0, Json::object())["kernel_ordinal"], 0);
  EXPECT_EQ(ledger.launch(1, 3, 1, Json::object())["kernel_ordinal"], 1);
  EXPECT_EQ(ledger.launch(1, 5, 2, Json::object())["kernel_ordinal"], 0);
  EXPECT_EQ(ledger.launch(9, 3, 3, Json::object())["kernel_ordinal"], 0);
  ledger.module_unload(1, 2);
  ledger.function(1, 2, 3, function_attributes());
  EXPECT_EQ(ledger.launch(1, 3, 4, Json::object())["kernel_ordinal"], 2);
}

TEST_F(RuntimeIdentityTest, CompletionCannotBeSplicedFromAnotherContextOrLaunch) {
  ledger.context_begin(1);
  ledger.context_begin(9);
  ledger.function(1, 2, 3, function_attributes());
  const auto launch = ledger.launch(1, 3, 7, Json::object());
  EXPECT_THROW(ledger.complete(9, 7, true, true), std::logic_error);
  EXPECT_THROW(ledger.complete(1, 8, true, true), std::logic_error);
  ledger.complete(1, 7, true, true);
  EXPECT_EQ(events.back()["data"]["launch"], launch["launch"]);
  EXPECT_TRUE(events.back()["data"]["trace_footer_required"]);
  EXPECT_THROW(ledger.complete(1, 7, true, true), std::logic_error);
  EXPECT_THROW(ledger.launch(1, 3, 7, Json::object()), std::logic_error);
}

TEST_F(RuntimeIdentityTest, MissingCompletionAndFailureRemainIncomplete) {
  ledger.context_begin(1);
  ledger.function(1, 2, 3, function_attributes());
  ledger.launch(1, 3, 0, Json::object());
  ledger.launch(1, 3, 1, Json::object());
  ledger.complete(1, 1, false, false);
  EXPECT_FALSE(events.back()["data"]["kernel_completed"]);
  ledger.context_end(1);
  EXPECT_EQ(events[events.size() - 2]["type"], "launch_incomplete");
  EXPECT_EQ(events.back()["data"]["incomplete_launches"], 1);
  ledger.finish();
  EXPECT_TRUE(events.back()["data"]["has_gaps"]);
}

TEST_F(RuntimeIdentityTest, OldFunctionCannotBeUsedAfterUnload) {
  ledger.context_begin(1);
  ledger.function(1, 2, 3, function_attributes());
  ledger.module_unload(1, 2);
  EXPECT_THROW(ledger.launch(1, 3, 0, Json::object()), std::logic_error);
  ledger.context_end(1);
  EXPECT_THROW(ledger.function(1, 2, 3, function_attributes()), std::logic_error);
}

TEST_F(RuntimeIdentityTest, UnselectedAndGraphLaunchesStillHaveSeparateIdentity) {
  ledger.context_begin(1);
  ledger.function(1, 2, 3, function_attributes());
  const auto a = ledger.launch(1, 3, 1, {{"launch_kind", "direct"}, {"capture_selected", false}});
  const auto b =
      ledger.launch(1, 3, 2, {{"launch_kind", "graph"}, {"graph_node_handle", 99}, {"capture_selected", true}});
  const auto c =
      ledger.launch(1, 3, 3, {{"launch_kind", "graph"}, {"graph_node_handle", 99}, {"capture_selected", true}});
  EXPECT_FALSE(a["capture_selected"]);
  EXPECT_NE(a["launch"], b["launch"]);
  EXPECT_NE(b["launch"], c["launch"]);
  EXPECT_EQ(c["kernel_ordinal"], 2);
  ledger.complete(1, 1, true, true);
  EXPECT_FALSE(events.back()["data"]["trace_footer_required"]);
  ledger.complete(1, 2, true, true);
  EXPECT_TRUE(events.back()["data"]["trace_footer_required"]);
}

TEST_F(RuntimeIdentityTest, CanonicalKeysAndSequenceCoverEveryEvent) {
  ledger.context_begin(1);
  ledger.function(1, 2, 3, function_attributes());
  auto launch = ledger.launch(1, 3, 0, Json::object());
  const auto key = launch["launch"];
  launch.erase("launch");
  EXPECT_EQ(key, cutracer::runtime_digest(launch));
  ledger.complete(1, 0, true, true);
  ledger.context_end(1);
  ledger.finish();
  const auto size = events.size();
  ledger.finish();
  EXPECT_EQ(events.size(), size);
  for (size_t i = 0; i < events.size(); ++i) {
    EXPECT_EQ(events[i]["sequence"], i);
    EXPECT_EQ(events[i]["process"], ledger.process_key());
  }
  EXPECT_THROW(ledger.context_begin(2), std::logic_error);
}

TEST_F(RuntimeIdentityTest, ConcurrentCallbacksDoNotReuseSequenceOrLifetimes) {
  std::vector<std::thread> threads;
  for (uint64_t i = 1; i <= 8; ++i) {
    threads.emplace_back([&, i] {
      ledger.context_begin(i);
      ledger.function(i, 2, 3, function_attributes());
      ledger.launch(i, 3, i, Json::object());
      ledger.complete(i, i, true, true);
      ledger.context_end(i);
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  std::set<std::string> contexts;
  for (size_t i = 0; i < events.size(); ++i) {
    EXPECT_EQ(events[i]["sequence"], i);
    if (events[i]["type"] == "context_begin") {
      contexts.insert(events[i]["data"]["context"].get<std::string>());
    }
  }
  EXPECT_EQ(contexts.size(), 8);
}

TEST_F(RuntimeIdentityTest, FailedSinkCannotProduceSuccessFooter) {
  int calls = 0;
  RuntimeIdentityLedger broken(Json::object(), [&](const Json&) {
    if (++calls > 1) {
      throw std::runtime_error("write failed");
    }
  });
  EXPECT_THROW(broken.context_begin(1), std::runtime_error);
  EXPECT_THROW(broken.finish(), std::runtime_error);
}

TEST_F(RuntimeIdentityTest, TransientCompletionWriteFailureRemainsVisible) {
  bool fail = false;
  RuntimeIdentityLedger transient(Json::object(), [&](const Json& record) {
    if (fail) {
      throw std::runtime_error("transient sink failure");
    }
    events.push_back(record);
  });
  transient.context_begin(1);
  transient.function(1, 2, 3, function_attributes());
  transient.launch(1, 3, 0, Json::object());
  fail = true;
  EXPECT_THROW(transient.complete(1, 0, true, true), std::runtime_error);
  fail = false;
  transient.context_end(1);
  EXPECT_EQ(events.back()["data"]["incomplete_launches"], 1);
  transient.finish();
  EXPECT_TRUE(events.back()["data"]["has_gaps"]);
}

TEST(RuntimeGraphTrackerTest, NestedInvocationsAndContextsHaveIndependentOwnership) {
  cutracer::RuntimeGraphTracker tracker;
  const auto outer = tracker.begin(1, 10, 1);
  tracker.attach(1, 10, outer, 100);
  const auto inner = tracker.begin(1, 20, 2);
  tracker.attach(1, 20, inner, 200);
  const auto other = tracker.begin(2, 10, 1);
  tracker.attach(2, 10, other, 300);
  EXPECT_NE(outer, other);
  EXPECT_FALSE(tracker.current(1, 10));
  const auto inner_exit = tracker.take(1, 20, 2, true);
  EXPECT_TRUE(inner_exit.matched);
  EXPECT_EQ(inner_exit.launches, std::vector<uint64_t>({200}));
  EXPECT_EQ(tracker.current(1, 10), outer);
  EXPECT_TRUE(tracker.take(2, 10, 1, true).matched);
  EXPECT_TRUE(tracker.take(1, 10, 1, true).matched);
  EXPECT_FALSE(tracker.current(1, 10));
}

TEST(RuntimeGraphTrackerTest, MismatchedStreamOrApiRetiresAllUncertainFramesOnlyInThatContext) {
  for (const auto api : {1, 9}) {
    cutracer::RuntimeGraphTracker tracker;
    const auto outer = tracker.begin(1, 10, 1);
    tracker.attach(1, 10, outer, 100);
    const auto inner = tracker.begin(1, 20, 2);
    tracker.attach(1, 20, inner, 200);
    const auto other = tracker.begin(2, 10, 1);
    const auto exit = tracker.take(1, 10, api, true);
    EXPECT_FALSE(exit.matched);
    EXPECT_EQ(exit.launches, std::vector<uint64_t>({100, 200}));
    EXPECT_FALSE(tracker.current(1, 20));
    EXPECT_EQ(tracker.current(2, 10), other);
    const auto replay = tracker.begin(1, 10, 1);
    EXPECT_GT(replay, inner);
    EXPECT_TRUE(tracker.take(1, 10, 1, true).matched);
  }
}

TEST(RuntimeGraphTrackerTest, UnmatchedExitAndExcessiveMissingExitsCannotGrowWithoutBound) {
  cutracer::RuntimeGraphTracker tracker;
  for (size_t depth = 0; depth < cutracer::RuntimeGraphTracker::kMaxDepth; ++depth) {
    tracker.begin(1, 10, 1);
  }
  EXPECT_THROW(tracker.begin(1, 10, 1), std::logic_error);
  const auto exit = tracker.take(1, 10, 1, false);
  EXPECT_FALSE(exit.matched);
  EXPECT_FALSE(tracker.current(1, 10));
  const auto replay = tracker.begin(1, 10, 1);
  tracker.clear(1);
  EXPECT_THROW(tracker.attach(1, 10, replay, 0), std::logic_error);
  EXPECT_FALSE(tracker.take(1, 10, 1, true).matched);
}

TEST(RuntimeIdentitySessionTest, TerminationWaitsForCallbacksAndRetainsSinkLifetime) {
  cutracer::RuntimeIdentitySession session;
  std::atomic<bool> closed{false};
  auto resource = std::shared_ptr<int>(new int(0), [&](int* pointer) {
    closed.store(true);
    delete pointer;
  });
  std::vector<Json> events;
  session.start({{"pid", 123}, {"nonce", "owner"}},
                [resource, &events](const Json& event) { events.push_back(event); });
  resource.reset();
  std::promise<void> entered, release, stopping;
  auto resumed = release.get_future();
  std::thread callback([&] {
    session.event([&](auto& ledger) {
      entered.set_value();
      resumed.wait();
      EXPECT_FALSE(closed.load());
      ledger.gap("controlled callback");
    });
  });
  entered.get_future().wait();
  std::thread shutdown([&] {
    stopping.set_value();
    session.stop();
  });
  stopping.get_future().wait();
  EXPECT_FALSE(closed.load());
  release.set_value();
  callback.join();
  shutdown.join();
  EXPECT_TRUE(closed.load());
  EXPECT_FALSE(session.active());
  EXPECT_FALSE(session.event([](auto&) { FAIL() << "Callback after shutdown"; }));
  ASSERT_FALSE(events.empty());
  EXPECT_EQ(events.back().at("type"), "process_end");
}

TEST(RuntimeIdentitySessionTest, FailedFinalWriteStillClosesTheSession) {
  cutracer::RuntimeIdentitySession session;
  bool fail = false;
  session.start({{"pid", 123}, {"nonce", "owner"}}, [&](const Json&) {
    if (fail) {
      throw std::runtime_error("write failed");
    }
  });
  fail = true;
  EXPECT_THROW(session.stop(), std::runtime_error);
  EXPECT_FALSE(session.active());
}

TEST(RuntimeGroupTagsTest, ParsesTheFourTagsInAnyOrder) {
  const Json expected = {
      {"run_id", "job-7/step:3"}, {"attempt_id", "0"}, {"communicator_generation", "2"}, {"collective_sequence", "41"}};
  EXPECT_EQ(
      cutracer::runtime_group_tags("collective_sequence=41,run_id=job-7/step:3,communicator_generation=2,attempt_id=0"),
      expected);
}

TEST(RuntimeGroupTagsTest, RejectsMalformedTags) {
  const std::vector<std::string> malformed = {
      "",
      "run_id=r,attempt_id=0,communicator_generation=0",
      "run_id=r,attempt_id=0,communicator_generation=0,collective_sequence=1,rank=2",
      "run_id=r,run_id=s,attempt_id=0,communicator_generation=0,collective_sequence=1",
      "run_id=,attempt_id=0,communicator_generation=0,collective_sequence=1",
      "run_id=a b,attempt_id=0,communicator_generation=0,collective_sequence=1",
      "run_id=r,attempt_id=0,communicator_generation=0,collective_sequence=1,",
      "run_id=r;attempt_id=0,communicator_generation=0,collective_sequence=1",
      "run_id=" + std::string(257, 'r') + ",attempt_id=0,communicator_generation=0,collective_sequence=1",
  };
  for (const auto& text : malformed) {
    EXPECT_THROW(cutracer::runtime_group_tags(text), std::invalid_argument) << text;
  }
}

TEST(RuntimeGroupTagsTest, AcceptsOnlyAsciiValueCharacters) {
  const std::string latin1 = "run_id=caf\xe9,attempt_id=0,communicator_generation=0,collective_sequence=1";
  const std::string utf8 = "run_id=caf\xc3\xa9,attempt_id=0,communicator_generation=0,collective_sequence=1";
  EXPECT_THROW(cutracer::runtime_group_tags(latin1), std::invalid_argument);
  EXPECT_THROW(cutracer::runtime_group_tags(utf8), std::invalid_argument);
  // The instrumented program may switch LC_CTYPE to a single-byte locale in
  // which 0xE9 is a letter.
  const std::string previous = std::setlocale(LC_CTYPE, nullptr);
  for (const char* name : {"en_US.ISO-8859-1", "en_US.iso88591", "de_DE.ISO-8859-1"}) {
    if (std::setlocale(LC_CTYPE, name) != nullptr) {
      EXPECT_THROW(cutracer::runtime_group_tags(latin1), std::invalid_argument) << name;
    }
  }
  std::setlocale(LC_CTYPE, previous.c_str());
}

TEST_F(RuntimeIdentityTest, MalformedGroupTagBytesStillAllowLaunchRecording) {
  ledger.context_begin(1);
  ledger.function(1, 2, 3, function_attributes());
  const std::vector<std::pair<std::string, std::string>> cases = {
      {"run_id=r,\xff\xfe,attempt_id=0,communicator_generation=0,collective_sequence=1",
       "group tag 2 is not key=value"},
      {"run_id=r,bogus\"\\\xff=1,attempt_id=0,communicator_generation=0,collective_sequence=1",
       "group tag 2 has an unknown key"},
      {"run_id=\xff,attempt_id=0,communicator_generation=0,collective_sequence=1",
       "group tag 'run_id' needs 1-256 characters of [A-Za-z0-9._:/-]"},
  };
  uint64_t id = 0;
  for (const auto& [text, expected] : cases) {
    try {
      cutracer::runtime_group_tags(text);
      FAIL() << "accepted " << expected;
    } catch (const std::invalid_argument& error) {
      const auto launch = ledger.launch(1, 3, ++id, {{"group_tags", nullptr}, {"group_tags_error", error.what()}});
      const auto event = Json::parse(events.back().dump());
      EXPECT_EQ(event.at("type"), "launch");
      EXPECT_EQ(event.at("data"), launch);
      EXPECT_EQ(launch.at("group_tags_error"), expected);
      EXPECT_TRUE(launch.at("group_tags").is_null());
    }
  }
}

TEST_F(RuntimeIdentityTest, GroupTagsAndDeviceAreBoundIntoTheLaunchKey) {
  ledger.context_begin(1);
  ledger.function(1, 2, 3, function_attributes());
  const Json tags =
      cutracer::runtime_group_tags("run_id=r,attempt_id=0,communicator_generation=0,collective_sequence=1");
  auto a = ledger.launch(1, 3, 1, {{"group_tags", tags}, {"device_uuid", "aa"}});
  auto b = ledger.launch(1, 3, 2, {{"group_tags", tags}, {"device_uuid", "aa"}});
  EXPECT_EQ(a["group_tags"], tags);
  EXPECT_NE(a["launch"], b["launch"]);
  const auto key = a["launch"];
  a.erase("launch");
  EXPECT_EQ(key, cutracer::runtime_digest(a));
}

std::vector<Json> of_type(const std::vector<Json>& events, const std::string& type) {
  std::vector<Json> out;
  for (const auto& event : events) {
    if (event.at("type") == type) {
      out.push_back(event.at("data"));
    }
  }
  return out;
}

TEST_F(RuntimeIdentityTest, TwoMappingsOfOneAllocationAreDistinctLifetimes) {
  ledger.context_begin(1);
  const auto allocation = ledger.memory_object("memory_create", 1, 7, {{"size", 4096}});
  const auto a = ledger.memory_mapping("memory_map", 1, 0x10000, 4096, 7, {{"offset", 0}});
  const auto b = ledger.memory_mapping("memory_map", 1, 0x20000, 4096, 7, {{"offset", 0}});
  EXPECT_NE(a, b);
  const auto maps = of_type(events, "memory_map");
  ASSERT_EQ(maps.size(), 2u);
  for (const auto& map : maps) {
    EXPECT_EQ(map["object"], allocation);
    EXPECT_EQ(map["object_kind"], "allocation");
  }
  const auto access = ledger.memory_range_event("memory_access", 1, 0x10000, 0x20000, {{"grants", Json::array()}});
  EXPECT_EQ(access["mappings"], Json::array({a, b}));
  // The call names what it may end; only a successful return ends it.
  const auto call = ledger.memory_teardown("memory_unmap", 0x10000, 4096, "");
  EXPECT_EQ(call["phase"], "call");
  EXPECT_EQ(call["mappings"], Json::array({a}));
  ledger.memory_teardown("memory_unmap", 0x10000, 4096, "CUDA_ERROR_INVALID_VALUE");
  EXPECT_EQ(ledger.memory_teardown("memory_unmap", 0x10000, 4096, "")["mappings"], Json::array({a}));
  EXPECT_EQ(ledger.memory_teardown("memory_unmap", 0x10000, 4096, "CUDA_SUCCESS")["mappings"], Json::array({a}));
  EXPECT_EQ(ledger.memory_range_event("memory_access", 1, 0x10000, 4096, Json::object())["mappings"], Json::array());
  // A released handle value the driver returns again is a new allocation.
  ledger.memory_teardown("memory_release", 7, 0, "");
  EXPECT_EQ(ledger.memory_teardown("memory_release", 7, 0, "CUDA_SUCCESS")["object"], allocation);
  EXPECT_TRUE(ledger.memory_handle_event("memory_export", 7, Json::object())["object"].is_null());
  EXPECT_NE(ledger.memory_object("memory_create", 1, 7, {{"size", 4096}}), allocation);
  // A range mapped again without an observed unmap replaces the old mapping.
  ledger.memory_mapping("memory_map", 1, 0x20000, 4096, 7, {{"offset", 0}});
  EXPECT_EQ(of_type(events, "memory_map").back()["replaced_mappings"], Json::array({b}));
}

TEST_F(RuntimeIdentityTest, ReplacementOnlyRetiresOverlapsInAddressOrder) {
  auto map = [&](uint64_t va, uint64_t size) {
    return ledger.memory_mapping("memory_map", 1, va, size, 7, Json::object());
  };
  const auto left = map(100, 10);
  const auto b = map(120, 10);
  const auto a = map(110, 10);
  const auto right = map(130, 10);
  EXPECT_FALSE(events.back()["data"].contains("replaced_mappings"));
  const auto middle = map(115, 15);
  EXPECT_EQ(events.back()["data"]["replaced_mappings"], Json::array({a, b}));
  EXPECT_EQ(ledger.memory_range_event("memory_access", 1, 100, 40, Json::object())["mappings"],
            Json::array({left, middle, right}));
  EXPECT_EQ(ledger.memory_range_event("ipc_export", 1, 116, 0, Json::object())["mappings"], Json::array({middle}));
  EXPECT_TRUE(ledger.memory_teardown("memory_free", 116, 0, "")["mappings"].empty());
  ledger.memory_teardown("memory_free", 116, 0, "CUDA_SUCCESS");
  EXPECT_EQ(ledger.memory_range_event("memory_access", 1, 115, 15, Json::object())["mappings"], Json::array({middle}));
}

TEST_F(RuntimeIdentityTest, DelayedUnmapRetiresOnlyUnchangedGenerations) {
  auto map = [&](uint64_t va) { return ledger.memory_mapping("memory_map", 1, va, 10, 7, Json::object()); };
  const auto a = map(100);
  const auto b = map(120);
  const auto neighbor = map(130);
  const auto call = ledger.memory_teardown("memory_unmap", 105, 25, "");
  EXPECT_EQ(call["mappings"], Json::array({a, b}));
  const auto replacement = std::async(std::launch::async, [&] { return map(100); }).get();
  const auto inserted = map(110);
  const auto done = ledger.memory_teardown("memory_unmap", 105, 25, "CUDA_SUCCESS");
  EXPECT_EQ(done["mappings"], call["mappings"]);
  EXPECT_EQ(ledger.memory_range_event("memory_access", 1, 100, 40, Json::object())["mappings"],
            Json::array({replacement, inserted, neighbor}));
}

TEST_F(RuntimeIdentityTest, ConcurrentReuseDoesNotRetargetFreeOrRelease) {
  const auto allocation = ledger.memory_object("memory_create", 1, 7, Json::object());
  const auto original = ledger.memory_mapping("memory_alloc", 1, 100, 10, 0, Json::object());
  ledger.memory_teardown("memory_release", 7, 0, "");
  ledger.memory_teardown("memory_free", 100, 0, "");
  std::promise<void> ready, resume;
  auto worker = std::async(std::launch::async, [&] {
    const auto multicast = ledger.memory_object("multicast_create", 1, 7, Json::object());
    const auto fresh = ledger.memory_mapping("memory_alloc", 1, 100, 10, 0, Json::object());
    ledger.memory_teardown("memory_release", 7, 0, "");
    ledger.memory_teardown("memory_free", 100, 0, "");
    ready.set_value();
    EXPECT_EQ(resume.get_future().wait_for(std::chrono::seconds(10)), std::future_status::ready);
    ledger.memory_teardown("memory_free", 100, 0, "CUDA_ERROR_INVALID_VALUE");
    ledger.memory_teardown("memory_release", 7, 0, "unknown");
    return std::make_pair(multicast, fresh);
  });
  ASSERT_EQ(ready.get_future().wait_for(std::chrono::seconds(10)), std::future_status::ready);
  const auto freed = ledger.memory_teardown("memory_free", 100, 0, "CUDA_SUCCESS");
  const auto released = ledger.memory_teardown("memory_release", 7, 0, "CUDA_SUCCESS");
  resume.set_value();
  const auto [multicast, fresh] = worker.get();
  EXPECT_EQ(freed["mappings"], Json::array({original}));
  EXPECT_EQ(released["object"], allocation);
  EXPECT_EQ(released["object_kind"], "allocation");
  EXPECT_EQ(of_type(events, "memory_release"), std::vector<Json>({released}));
  EXPECT_EQ(of_type(events, "memory_alloc").back()["replaced_mappings"], Json::array({original}));
  EXPECT_EQ(ledger.memory_handle_event("memory_export", 7, Json::object())["object"], multicast);
  EXPECT_EQ(ledger.memory_range_event("ipc_export", 1, 100, 0, Json::object())["mappings"], Json::array({fresh}));
}

TEST_F(RuntimeIdentityTest, UnknownAndUnmatchedTeardownsCannotEndLaterLifetimes) {
  ledger.memory_teardown("memory_release", 7, 0, "");
  ledger.memory_teardown("ipc_close", 100, 0, "");
  const auto allocation = ledger.memory_object("memory_create", 1, 7, Json::object());
  const auto imported = ledger.memory_mapping("ipc_open", 1, 100, 10, 0, Json::object());
  EXPECT_TRUE(ledger.memory_teardown("ipc_close", 100, 0, "CUDA_SUCCESS")["mappings"].empty());
  EXPECT_TRUE(ledger.memory_teardown("memory_release", 7, 0, "CUDA_SUCCESS")["object"].is_null());
  EXPECT_THROW(ledger.memory_teardown("memory_release", 7, 0, "CUDA_SUCCESS"), std::logic_error);
  EXPECT_THROW(ledger.memory_handle_event("memory_release", 7, Json::object()), std::invalid_argument);
  ledger.memory_teardown("ipc_close", 100, 0, "");
  EXPECT_THROW(ledger.memory_teardown("memory_free", 100, 0, "CUDA_SUCCESS"), std::logic_error);
  EXPECT_THROW(ledger.memory_teardown("ipc_close", 100, 0, "CUDA_SUCCESS"), std::logic_error);
  EXPECT_EQ(ledger.memory_handle_event("memory_export", 7, Json::object())["object"], allocation);
  EXPECT_EQ(ledger.memory_range_event("memory_access", 1, 100, 10, Json::object())["mappings"],
            Json::array({imported}));
}

TEST_F(RuntimeIdentityTest, StreamOrderedFreeEndsLegacyViewOnlyOnSuccessfulEnqueue) {
  const auto old = ledger.memory_mapping("memory_alloc", 1, 100, 10, 0, Json::object());
  auto live = [&] { return ledger.memory_range_event("ipc_export", 1, 100, 0, Json::object())["mappings"]; };
  ledger.memory_teardown("memory_free_async", 100, 0, "");
  ledger.memory_teardown("memory_free_async", 100, 0, "CUDA_ERROR_INVALID_VALUE");
  EXPECT_EQ(live(), Json::array({old}));
  ledger.memory_teardown("memory_free_async", 100, 0, "");
  EXPECT_EQ(live(), Json::array({old}));
  ledger.memory_teardown("memory_free_async", 100, 0, "CUDA_SUCCESS");
  EXPECT_TRUE(live().empty());
  const auto frees = of_type(events, "memory_free");
  ASSERT_EQ(frees.size(), 4u);
  EXPECT_EQ(frees[2]["phase"], "call");
  EXPECT_EQ(frees[3]["phase"], "return");
  for (const auto& record : frees) {
    EXPECT_EQ(record["stream_ordered"], true);
    EXPECT_EQ(record["mappings"], Json::array({old}));
  }
}

TEST_F(RuntimeIdentityTest, StreamOrderedFreeCannotEndAReusedAddress) {
  const auto old = ledger.memory_mapping("memory_alloc", 1, 100, 10, 0, Json::object());
  ledger.memory_teardown("memory_free_async", 100, 0, "");
  const auto fresh = ledger.memory_mapping("memory_alloc", 1, 100, 10, 0, Json::object());
  EXPECT_EQ(events.back()["data"]["replaced_mappings"], Json::array({old}));
  EXPECT_EQ(ledger.memory_teardown("memory_free_async", 100, 0, "CUDA_SUCCESS")["mappings"], Json::array({old}));
  EXPECT_EQ(ledger.memory_range_event("ipc_export", 1, 100, 0, Json::object())["mappings"], Json::array({fresh}));
  ledger.finish();
  EXPECT_EQ(events.back()["data"]["has_gaps"], false);
}

TEST_F(RuntimeIdentityTest, OutstandingReleaseMakesTerminationIncomplete) {
  ledger.memory_teardown("memory_release", 7, 0, "");
  ledger.finish();
  EXPECT_TRUE(of_type(events, "memory_release").empty());
  EXPECT_EQ(events.back()["data"]["has_gaps"], true);
}

TEST(RuntimeStreamTest, DomainQuerySubstitutesOnlyPerThreadZero) {
  constexpr int legacy = 1, per_thread = 2, explicit_stream = 3;
  EXPECT_EQ(cutracer::runtime_domain_stream(0, true, per_thread), per_thread);
  EXPECT_EQ(cutracer::runtime_domain_stream(0, false, per_thread), 0);
  EXPECT_EQ(cutracer::runtime_domain_stream(legacy, true, per_thread), legacy);
  EXPECT_EQ(cutracer::runtime_domain_stream(per_thread, false, per_thread), per_thread);
  EXPECT_EQ(cutracer::runtime_domain_stream(explicit_stream, true, per_thread), explicit_stream);
}

TEST_F(RuntimeIdentityTest, MulticastBindsNameTheirAllocationsAndMappings) {
  ledger.context_begin(1);
  const auto multicast = ledger.memory_object("multicast_create", 1, 9, {{"size", 4096}, {"num_devices", 2}});
  const auto allocation = ledger.memory_object("memory_create", 1, 7, {{"size", 4096}});
  const auto unicast = ledger.memory_mapping("memory_map", 1, 0x30000, 4096, 7, {{"offset", 0}});
  ledger.memory_handle_event("multicast_add_device", 9, {{"device", {{"ordinal", 0}, {"uuid", "aa"}}}});
  const auto by_handle = ledger.memory_handle_event("multicast_bind", 9, {{"mc_offset", 0}, {"size", 4096}}, 7);
  EXPECT_EQ(by_handle["object"], multicast);
  EXPECT_EQ(by_handle["object_kind"], "multicast");
  EXPECT_EQ(by_handle["allocation"], allocation);
  const auto by_address = ledger.memory_handle_event("multicast_bind", 9, {{"va", 0x30000}, {"size", 4096}});
  EXPECT_EQ(by_address["mappings"], Json::array({unicast}));
  ledger.memory_mapping("memory_map", 1, 0x40000, 4096, 9, {{"offset", 0}});
  EXPECT_EQ(of_type(events, "memory_map").back()["object_kind"], "multicast");
  EXPECT_EQ(ledger.memory_handle_event("multicast_unbind", 9, {{"phase", "call"}})["object"], multicast);
}

TEST_F(RuntimeIdentityTest, LegacyAllocationsAndIpcImportsEndWithTheirContext) {
  ledger.context_begin(1);
  const auto owner = ledger.memory_mapping("memory_alloc", 1, 0x50000, 4096, 0, Json::object());
  EXPECT_FALSE(of_type(events, "memory_alloc").back()["allocation"].is_null());
  const auto exported = ledger.memory_range_event("ipc_export", 1, 0x50000, 4096, {{"handle_sha256", "h"}});
  EXPECT_EQ(exported["mappings"], Json::array({owner}));
  const auto imported = ledger.memory_mapping("ipc_open", 1, 0x60000, 4096, 0, {{"handle_sha256", "h"}});
  ledger.memory_mapping("memory_map", 1, 0x70000, 4096, 0, Json::object());
  EXPECT_EQ(ledger.memory_teardown("ipc_close", 0x60000, 0, "")["mappings"], Json::array({imported}));
  ledger.context_end(1);
  ledger.context_begin(2);
  EXPECT_EQ(ledger.memory_teardown("memory_free", 0x50000, 0, "")["mappings"], Json::array());
  EXPECT_EQ(ledger.memory_teardown("memory_unmap", 0x70000, 4096, "")["mappings"].size(), 1u);
}

TEST_F(RuntimeIdentityTest, PerThreadWaitAndLaunchShareOnlyTheCallingThreadsIdentity) {
  ledger.context_begin(1);
  ledger.function(1, 2, 3, function_attributes());
  const Json stream = {{"stream_kind", "per_thread"}, {"stream_handle", 0}};
  const auto launch = ledger.launch(1, 3, 1, stream);
  auto wait = [&] {
    auto data = stream;
    data["phase"] = "call";
    const auto call = ledger.synchronize("stream_synchronize", 1, data);
    data["phase"] = "return";
    data["result"] = "CUDA_SUCCESS";
    const auto done = ledger.synchronize("stream_synchronize", 1, data);
    EXPECT_EQ(call.at("host_thread"), done.at("host_thread"));
    EXPECT_EQ(call.at("context"), launch.at("context"));
    return call.at("host_thread");
  };
  EXPECT_EQ(wait(), launch.at("host_thread"));
  const auto other = std::async(std::launch::async, wait).get();
  EXPECT_NE(other, launch.at("host_thread"));
  EXPECT_NE(other, std::async(std::launch::async, wait).get());
}

TEST_F(RuntimeIdentityTest, HostWaitsAreRecordedAtCallAndReturn) {
  ledger.context_begin(1);
  const auto call = ledger.synchronize("stream_synchronize", 1, {{"phase", "call"}, {"stream_handle", 5}});
  const auto done = ledger.synchronize("context_synchronize", 1, {{"phase", "return"}, {"result", "CUDA_SUCCESS"}});
  EXPECT_EQ(call["context"], done["context"]);
  EXPECT_FALSE(call["context"].is_null());
  EXPECT_TRUE(ledger.synchronize("stream_synchronize", 9, {{"phase", "call"}})["context"].is_null());
  EXPECT_THROW(ledger.synchronize("event_synchronize", 1, Json::object()), std::invalid_argument);
}

TEST(RuntimeIdentityLimitsTest, LiveMemoryObjectsAreBudgeted) {
  cutracer::RuntimeIdentityLimits limits;
  limits.memory_objects = 2;
  std::vector<Json> events;
  RuntimeIdentityLedger ledger(Json{{"pid", 123}}, [&](const Json& record) { events.push_back(record); }, limits);
  ledger.memory_object("memory_create", 0, 7, Json::object());
  ledger.memory_mapping("memory_map", 0, 0x10000, 4096, 7, Json::object());
  EXPECT_THROW(ledger.memory_mapping("memory_map", 0, 0x20000, 4096, 7, Json::object()), std::logic_error);
  EXPECT_THROW(ledger.memory_object("memory_create", 0, 8, Json::object()), std::logic_error);
  EXPECT_THROW(ledger.memory_object("memory_teleport", 0, 8, Json::object()), std::invalid_argument);
  ledger.memory_teardown("memory_unmap", 0x10000, 4096, "");
  ledger.memory_teardown("memory_unmap", 0x10000, 4096, "CUDA_SUCCESS");
  ledger.memory_mapping("memory_map", 0, 0x20000, 4096, 7, Json::object());
  // Records without a known context carry a null one; the sequence stays dense.
  EXPECT_TRUE(of_type(events, "memory_create").front()["context"].is_null());
  for (size_t i = 0; i < events.size(); ++i) {
    EXPECT_EQ(events[i]["sequence"], i);
  }
}

}  // namespace

namespace {

TEST_F(RuntimeIdentityTest, StreamOrderRecordsCarryTheirContextInSequence) {
  const auto context = ledger.context_begin(1);
  ledger.stream_order(1, {{"call", "event_record"}, {"event", 7}});
  ledger.stream_order(1, {{"call", "stream_wait_event"}, {"event", 7}});
  ASSERT_EQ(events.size(), 4);
  const Json expected = {{"call", "event_record"}, {"event", 7}, {"context", context}};
  EXPECT_EQ(events[2]["type"], "stream_order");
  EXPECT_EQ(events[2]["data"], expected);
  EXPECT_EQ(events[3]["sequence"], 3);
  EXPECT_EQ(events[3]["data"]["call"], "stream_wait_event");
}

TEST_F(RuntimeIdentityTest, StreamOrderNeedsALiveContextAndACall) {
  EXPECT_THROW(ledger.stream_order(1, {{"call", "event_record"}}), std::logic_error);
  ledger.context_begin(1);
  EXPECT_THROW(ledger.stream_order(1, {{"event", 7}}), std::invalid_argument);
}

TEST(StreamOrderCallTest, NamesTheCallsThatOrderWork) {
  const std::vector<std::pair<const char*, const char*>> cases = {
      {"cuEventRecord", "event_record"},
      {"cuEventRecordWithFlags_ptsz", "event_record"},
      {"cuStreamWaitEvent_ptsz", "stream_wait_event"},
      {"cuEventDestroy_v2", "event_destroy"},
      {"cuIpcOpenEventHandle", "ipc_event_open"},
      {"cuCtxSynchronize_v2", "context_synchronize"},
      {"cuStreamBeginCapture_v2_ptsz", "capture_begin"},
      {"cuStreamUpdateCaptureDependencies_v2", "capture_dependencies"},
      {"cuGraphLaunch_ptsz", "graph_launch"},
      {"cuGraphLaunchWithArguments", "other"},
      {"cuMemcpyHtoD_v2", "other"},
      {"cuLaunchHostFunc_v2_ptsz", "other"},
      {"cuWaitExternalSemaphoresAsync", "other"},
      {"cuSignalExternalSemaphoresAsync_ptsz", "other"},
      {"cuGraphicsMapResources_v2_ptsz", "other"},
      {"cuGraphicsUnmapResources", "other"},
  };
  for (const auto& [api, call] : cases) {
    ASSERT_NE(cutracer::stream_order_call(api), nullptr) << api;
    EXPECT_EQ(std::string(cutracer::stream_order_call(api)), call) << api;
  }
  for (const char* api : {"cuStreamGetCaptureInfo_v3", "cuEventCreate", "cuLaunchKernelEx", "cuEventRecordX",
                          "cuGraphicsMapResourcesX", "cuWaitExternalSemaphoresAsyncX", "cuImportExternalSemaphore"}) {
    EXPECT_EQ(cutracer::stream_order_call(api), nullptr) << api;
  }
  EXPECT_TRUE(cutracer::per_thread_stream_api("cuEventRecord_ptsz"));
  EXPECT_FALSE(cutracer::per_thread_stream_api("cuEventRecord"));
}

}  // namespace
