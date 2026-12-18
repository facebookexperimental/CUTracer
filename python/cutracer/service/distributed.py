"""Event-driven ports for the distributed experiment and reasoning driver."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
from functools import partial
from typing import Callable, Protocol

from cutracer.service.contracts import (
    AnalysisDecision,
    AnalysisSession,
    ArtifactRef,
    DEFAULT_MAX_DISCOVERED_KERNELS,
    ExperimentEnvelope,
    ExperimentResult,
    ExperimentSpec,
    ReportPublicationStatus,
    SanitizerSweepResult,
    SessionBudget,
    SessionReport,
    SessionStatus,
    WorkUnit,
)
from cutracer.service.discovery_plan import (
    discovery_child_session_id,
    pin_discovered_work_units,
)
from cutracer.service.policy import ExperimentGuardPolicy, InitialCampaignPolicy
from cutracer.service.sanitizer_results import is_target_scoped_sanitizer
from cutracer.service.session import (
    build_session_report,
    create_discovery_session,
    create_session,
    EffectKind,
    ExperimentResultValidationError,
    record_analysis_decision,
    record_discovery_children_started,
    record_experiment_result,
    record_infrastructure_failure,
    record_report_publication_failed,
    record_report_published,
    record_triage_decision,
    resume_session,
    Transition,
)
from cutracer.service.storage import DurableSessionStore, StoreConflict
from cutracer.service.triage import TriagePolicy

logger: logging.Logger = logging.getLogger(__name__)


def session_admission_digest(
    unit: WorkUnit,
    *,
    budget: SessionBudget,
    campaign_policy: InitialCampaignPolicy,
    max_kernels: int = DEFAULT_MAX_DISCOVERED_KERNELS,
    shared_sanitizer_results: tuple[SanitizerSweepResult, ...] = (),
) -> str:
    payload = {
        "unit": unit.to_dict(),
        "budget": budget.to_dict(),
        "sanitizer_tools": list(campaign_policy.sanitizer_tools),
        "stress_options": campaign_policy.stress_options.to_dict(),
        "enable_stress": campaign_policy.enable_stress,
        "max_kernels": max_kernels,
        "shared_sanitizer_results": [
            result.to_dict() for result in shared_sanitizer_results
        ],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


@dataclasses.dataclass(frozen=True)
class ExperimentCallbackResult:
    session: AnalysisSession
    accepted: bool


@dataclasses.dataclass(frozen=True)
class ReasoningCallbackResult:
    session: AnalysisSession
    accepted: bool


@dataclasses.dataclass(frozen=True)
class InfrastructureFailureResult:
    session: AnalysisSession
    accepted: bool


@dataclasses.dataclass(frozen=True)
class ReportPublicationFailureResult:
    session: AnalysisSession
    accepted: bool


class MastDispatcher(Protocol):
    """Submit by revision-bound dispatch key; implementations are idempotent."""

    def submit(
        self,
        session_id: str,
        state_revision: int,
        experiments: tuple[ExperimentSpec, ...],
    ) -> None: ...


class SandcastleDispatcher(Protocol):
    """Submit by (session_id, state_revision); implementations must be idempotent."""

    def submit_reasoning_turn(self, session_id: str, state_revision: int) -> None: ...


class DistributedReportSink(Protocol):
    """Publish by session_id; implementations must be idempotent."""

    def publish(self, report: SessionReport) -> ArtifactRef | None: ...


class DistributedCoordinator:
    """CAS session state before dispatching replayable, idempotent effects."""

    _MAX_CAS_ATTEMPTS = 8

    def __init__(
        self,
        *,
        store: DurableSessionStore,
        mast: MastDispatcher,
        sandcastle: SandcastleDispatcher,
        reports: DistributedReportSink,
        guard_policy: ExperimentGuardPolicy | None = None,
        triage_policy: TriagePolicy | None = None,
        before_dispatch: Callable[[], None] | None = None,
    ) -> None:
        self._store = store
        self._mast = mast
        self._sandcastle = sandcastle
        self._reports = reports
        self._guard = guard_policy or ExperimentGuardPolicy()
        self._triage = triage_policy or TriagePolicy()
        self._before_dispatch = before_dispatch

    def _dispatch(self, transition: Transition) -> AnalysisSession:
        session = transition.session
        # Validated before anything is dispatched: a violation discovered
        # mid-loop would leave a submitted experiment job behind an error.
        pending_triage = any(
            effect.kind == EffectKind.RUN_TRIAGE for effect in transition.effects
        )
        if pending_triage and len(transition.effects) != 1:
            raise ValueError("RUN_TRIAGE must be the only effect in a transition")
        pending_children = any(
            effect.kind == EffectKind.CREATE_CHILD_SESSIONS
            for effect in transition.effects
        )
        if pending_children and len(transition.effects) != 1:
            raise ValueError(
                "CREATE_CHILD_SESSIONS must be the only effect in a transition"
            )
        for effect in transition.effects:
            if self._before_dispatch is not None:
                self._before_dispatch()
            if effect.kind == EffectKind.SUBMIT_EXPERIMENTS:
                self._mast.submit(
                    session.session_id,
                    session.state_revision,
                    effect.experiments,
                )
            elif effect.kind == EffectKind.RUN_TRIAGE:
                # Pure computation with no remote effect: resolved after the
                # loop and committed through its own CAS round.
                continue
            elif effect.kind == EffectKind.CREATE_CHILD_SESSIONS:
                session = self._create_discovery_children(session)
            elif effect.kind == EffectKind.RUN_REASONER:
                self._sandcastle.submit_reasoning_turn(
                    session.session_id, session.state_revision
                )
            elif effect.kind == EffectKind.PUBLISH_REPORT:
                artifact = self._reports.publish(build_session_report(session))
                published = record_report_published(session, artifact=artifact).session
                self._triage.record_published_baselines(published)
                session = self._apply(
                    session.session_id,
                    partial(record_report_published, artifact=artifact),
                )
            else:
                raise ValueError(f"unknown effect kind: {effect.kind}")
        if pending_triage:
            return self._apply(
                session.session_id,
                self._record_triage_if_pending,
            )
        return session

    def _create_discovery_children(
        self,
        parent: AnalysisSession,
    ) -> AnalysisSession:
        if len(parent.evidence.discovery) != 1:
            raise ValueError("discovery parent must contain exactly one result")
        manifest = parent.evidence.discovery[0].discovery
        if manifest is None:
            raise ValueError("discovery parent has no successful manifest")
        stress_options = parent.child_stress_options
        if stress_options is None:
            raise ValueError("discovery parent has no child stress policy")
        policy = InitialCampaignPolicy(
            sanitizer_tools=tuple(parent.child_sanitizer_tools),
            stress_options=stress_options,
            enable_stress=parent.child_enable_stress,
        )
        shared_sanitizer_results = tuple(
            result
            for result in parent.evidence.sanitizer
            if is_target_scoped_sanitizer(result.tool)
        )
        child_ids = []
        failures: list[str] = []
        for unit in pin_discovered_work_units(parent.unit, manifest.kernels):
            if self._before_dispatch is not None:
                self._before_dispatch()
            child_id = discovery_child_session_id(parent.session_id, unit)
            try:
                self.start(
                    child_id,
                    unit,
                    budget=parent.budget,
                    campaign_policy=policy,
                    shared_sanitizer_results=shared_sanitizer_results,
                )
            except Exception as exc:
                failures.append(f"{child_id}: {exc}")
                continue
            child_ids.append(child_id)
        if failures:
            raise RuntimeError(
                "discovery fanout failed for "
                f"{len(failures)} child sessions: " + "; ".join(failures)
            )
        return self._apply(
            parent.session_id,
            lambda current: record_discovery_children_started(current, child_ids),
        )

    def _record_triage_if_pending(self, current: AnalysisSession) -> Transition:
        if current.status != SessionStatus.WAITING_TRIAGE:
            return Transition(session=current, effects=())
        return record_triage_decision(current, self._triage.decide(current))

    def _apply(
        self,
        session_id: str,
        reducer: Callable[[AnalysisSession], Transition],
    ) -> AnalysisSession:
        for _attempt in range(self._MAX_CAS_ATTEMPTS):
            current = self._store.load(session_id)
            transition = reducer(current)
            if (
                not transition.effects
                and transition.session.to_dict() == current.to_dict()
            ):
                return current
            transition.session.state_revision = current.state_revision + 1
            try:
                self._store.compare_and_swap(
                    session_id,
                    current.state_revision,
                    transition.session,
                )
                return self._dispatch(transition)
            except StoreConflict:
                continue
        raise RuntimeError(
            f"session update contention exceeded retry limit: {session_id}"
        )

    def start(
        self,
        session_id: str,
        unit: WorkUnit,
        *,
        budget: SessionBudget | None = None,
        campaign_policy: InitialCampaignPolicy | None = None,
        max_kernels: int = DEFAULT_MAX_DISCOVERED_KERNELS,
        shared_sanitizer_results: tuple[SanitizerSweepResult, ...] = (),
    ) -> AnalysisSession:
        policy = campaign_policy or InitialCampaignPolicy()
        resolved_budget = budget or SessionBudget()
        admission_digest = session_admission_digest(
            unit,
            budget=resolved_budget,
            campaign_policy=policy,
            max_kernels=max_kernels,
            shared_sanitizer_results=shared_sanitizer_results,
        )
        transition = (
            create_discovery_session(
                session_id,
                unit,
                budget=resolved_budget,
                campaign_policy=policy,
                max_kernels=max_kernels,
            )
            if unit.kernel is None
            else create_session(
                session_id,
                unit,
                budget=resolved_budget,
                campaign_policy=policy,
                shared_sanitizer_results=shared_sanitizer_results,
            )
        )
        transition.session.state_revision = 1
        transition.session.admission_input_digest = admission_digest
        try:
            self._store.create(transition.session)
        except StoreConflict:
            existing = self._store.load(session_id)
            if existing.admission_input_digest != admission_digest:
                raise ValueError(
                    "session ID is already bound to different or legacy inputs; "
                    "use explicit resume for a legacy session"
                ) from None
            return self.resume(session_id)
        return self._dispatch(transition)

    def resume(self, session_id: str) -> AnalysisSession:
        return self._dispatch(resume_session(self._store.load(session_id)))

    def on_experiment_result(
        self, session_id: str, result: ExperimentResult
    ) -> AnalysisSession:
        return self._apply(
            session_id,
            lambda session: record_experiment_result(session, result),
        )

    def on_experiment_envelope(
        self,
        envelope: ExperimentEnvelope,
    ) -> ExperimentCallbackResult:
        accepted = False

        def apply_envelope(session: AnalysisSession) -> Transition:
            nonlocal accepted
            if envelope.analyzed_state_revision > session.state_revision:
                raise ExperimentResultValidationError(
                    "future_dispatch_revision",
                    "experiment callback was dispatched from a future session revision",
                )
            accepted = envelope.experiment_id not in session.completed_experiment_ids
            return record_experiment_result(session, envelope.result)

        session = self._apply(envelope.session_id, apply_envelope)
        return ExperimentCallbackResult(session=session, accepted=accepted)

    def on_reasoning_decision(
        self,
        session_id: str,
        state_revision: int,
        decision: AnalysisDecision,
    ) -> ReasoningCallbackResult:
        accepted = False

        def apply_decision(session: AnalysisSession) -> Transition:
            nonlocal accepted
            if session.state_revision != state_revision:
                accepted = False
                logger.info(
                    "Discarding stale reasoning decision: session=%s "
                    "expected_revision=%d current_revision=%d",
                    session.session_id,
                    state_revision,
                    session.state_revision,
                )
                return Transition(session, ())
            accepted = True
            return record_analysis_decision(session, decision, guard_policy=self._guard)

        session = self._apply(
            session_id,
            apply_decision,
        )
        return ReasoningCallbackResult(session=session, accepted=accepted)

    def on_infrastructure_failure(
        self,
        session_id: str,
        state_revision: int,
        reason: str,
    ) -> InfrastructureFailureResult:
        accepted = False

        def apply_failure(session: AnalysisSession) -> Transition:
            nonlocal accepted
            accepted = (
                session.state_revision == state_revision
                and session.status
                not in (
                    SessionStatus.COMPLETED,
                    SessionStatus.INCONCLUSIVE,
                    SessionStatus.FAILED,
                )
            )
            if not accepted:
                return Transition(session, ())
            return record_infrastructure_failure(session, reason)

        session = self._apply(session_id, apply_failure)
        return InfrastructureFailureResult(session=session, accepted=accepted)

    def on_report_publication_failure(
        self,
        session_id: str,
        state_revision: int,
        reason: str,
    ) -> ReportPublicationFailureResult:
        accepted = False

        def apply_failure(session: AnalysisSession) -> Transition:
            nonlocal accepted
            accepted = (
                session.state_revision == state_revision
                and session.report_publication == ReportPublicationStatus.PENDING
            )
            if not accepted:
                return Transition(session, ())
            return record_report_publication_failed(session, reason)

        session = self._apply(session_id, apply_failure)
        return ReportPublicationFailureResult(session=session, accepted=accepted)
