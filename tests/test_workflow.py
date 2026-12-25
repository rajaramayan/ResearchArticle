"""LangGraph workflow, routing, checkpoints, approvals, recovery and events (test areas 3 to 6 and 19)."""
from datetime import timedelta

import pytest

from tests.conftest import all_rows, run_worker, status_of
from database.models import (
    ApprovalRequest, ExecutionEvent, IntegrityReport, Job, ManuscriptSection, NotificationDelivery, Project, ReviewerComment, RevisionRecord,
    StoredFile, WorkflowCheckpoint, WorkflowStage, utcnow,
)
from database.schema import session_scope
from orchestration import approval_manager, routing
from services.errors import FatalError, ServiceUnavailable
from services.manuscript import SECTIONS
from workers import job_queue
from workers.agent_worker import Worker


def pending():
    return all_rows(ApprovalRequest, status="pending")


def test_autonomous_run_completes_with_dataset(with_dataset, llm, academic):
    approval_manager.start_run(with_dataset)
    run_worker(llm)
    assert status_of(with_dataset) == "completed"
    assert {s.status for s in all_rows(WorkflowStage)} == {"completed"}
    assert {f.name.rsplit(".")[-1] for f in all_rows(StoredFile, category="export")} == {"docx", "pdf", "md", "bib"}
    assert all_rows(ReviewerComment)[0].status == "addressed"
    assert all_rows(RevisionRecord, kind="humanization")
    assert all_rows(IntegrityReport)[-1].passed
    completed = [e for e in all_rows(ExecutionEvent, event_type="AGENT_COMPLETED")]
    assert len({e.agent_name for e in completed}) == 13  # 11 agents, integrity check and document service
    assert all(e.execution_duration is not None for e in completed)
    final = all_rows(ExecutionEvent, event_type="PROJECT_COMPLETED")
    assert len(final) == 1 and set(final[0].data["links"]) == {"DOCX", "PDF"}
    assert all_rows(WorkflowCheckpoint)
    keys = [(d.dedupe_key, d.channel) for d in all_rows(NotificationDelivery)]
    assert len(keys) == len(set(keys)) and {c for _, c in keys} == {"telegram", "email"}


def test_run_without_dataset_marks_results_missing(project, llm, academic):
    approval_manager.start_run(project)
    run_worker(llm)
    assert status_of(project) == "completed"
    results = all_rows(ManuscriptSection, key="results")[0].content
    assert results.startswith("[MISSING: experimental results")
    assert any(i["kind"] == "missing" for i in all_rows(IntegrityReport)[-1].issues)


def test_guided_mode_pauses_at_every_gate(project, llm, academic):
    with session_scope() as session:
        session.get(Project, project).mode = "guided"
    approval_manager.start_run(project)
    seen = []
    for _ in range(12):
        run_worker(llm)
        if status_of(project) == "completed":
            break
        assert status_of(project) == "waiting_approval"
        request, = pending()
        seen.append(request.gate)
        calls = len(llm.calls)
        run_worker(llm)  # nothing may happen without a decision
        assert len(llm.calls) == calls
        approval_manager.decide(request.id, "approve")
    assert seen == ["problem", "objectives", "gaps", "methodology", "findings", "structure", "final"]
    assert len(all_rows(ExecutionEvent, event_type="APPROVAL_REQUIRED")) == 7


def test_revision_request_reruns_agent_with_feedback(project, llm, academic):
    with session_scope() as session:
        session.get(Project, project).mode = "guided"
    approval_manager.start_run(project)
    run_worker(llm)
    first, = pending()
    with pytest.raises(ValueError):
        approval_manager.decide(first.id, "revise", "")
    approval_manager.decide(first.id, "revise", "Focus on medical images")
    with pytest.raises(ValueError):
        approval_manager.decide(first.id, "approve")  # one decision only
    run_worker(llm)
    assert llm.calls.count("Plan") == 2
    assert "Focus on medical images" in [p for n, _, _, p in llm.prompts if n == "Plan"][-1]
    second, = pending()
    assert (second.gate, second.round) == ("problem", 2)
    approval_manager.decide(second.id, "reject")
    run_worker(llm)
    assert llm.calls.count("Plan") == 3


def test_final_rejection_goes_through_revision(project, llm, academic):
    with session_scope() as session:
        session.get(Project, project).require_final_approval = True
    approval_manager.start_run(project)
    run_worker(llm)
    request, = pending()
    assert request.gate == "final" and not all_rows(StoredFile, category="export")
    before = llm.calls.count("Revised")
    approval_manager.decide(request.id, "reject", "Explain the clinical meaning")
    run_worker(llm)
    assert llm.calls.count("Revised") == before + 1
    assert all_rows(ReviewerComment, source="researcher")[0].status == "addressed"
    approval_manager.decide(pending()[0].id, "approve")
    run_worker(llm)
    assert status_of(project) == "completed"


def test_edit_during_final_approval_is_checked_again(project, llm, academic):
    with session_scope() as session:
        session.get(Project, project).require_final_approval = True
    approval_manager.start_run(project)
    run_worker(llm)
    with session_scope() as session:
        session.query(ManuscriptSection).filter_by(key="discussion").one().content = "Our method reached 99.87% accuracy."
    checks = len(all_rows(IntegrityReport))
    approval_manager.decide(pending()[0].id, "approve")
    run_worker(llm)
    assert not all_rows(IntegrityReport)[checks].passed  # the invented number was found before export


def test_failed_integrity_never_completes(project, llm, academic):
    llm.answers["Consistency"] = lambda p, c: {"problems": [{"severity": "blocking", "section": "conclusion", "problem": "Contradiction", "correction": "Fix"}]}
    approval_manager.start_run(project)
    run_worker(llm)
    request, = pending()
    assert request.gate == "integrity" and status_of(project) == "waiting_approval"
    approval_manager.decide(request.id, "approve")  # means "check again", not "ignore"
    run_worker(llm)
    assert status_of(project) == "waiting_approval"
    assert not all_rows(ExecutionEvent, event_type="PROJECT_COMPLETED") and not all_rows(StoredFile, category="export")


def test_failure_keeps_finished_stages_and_continues(project, llm, academic):
    llm.answers["MethodologyPlan"] = FatalError("Broken")
    approval_manager.start_run(project)
    run_worker(llm)
    assert status_of(project) == "failed"
    assert all_rows(WorkflowStage, stage="gaps")[0].status == "completed" and all_rows(WorkflowStage, stage="methodology")[0].status == "failed"
    assert len(all_rows(NotificationDelivery, category="error_alerts")) == 2  # one error, two channels
    plans = llm.calls.count("Plan")
    del llm.answers["MethodologyPlan"]
    approval_manager.continue_run(project)
    run_worker(llm)
    assert status_of(project) == "completed" and llm.calls.count("Plan") == plans


def test_temporary_error_is_retried(project, llm, academic):
    llm.answers["Plan"] = [ServiceUnavailable("Busy"), ServiceUnavailable("Busy")]
    approval_manager.start_run(project)
    run_worker(llm)
    assert status_of(project) == "completed"
    failures = all_rows(ExecutionEvent, event_type="AGENT_FAILED")
    assert [f.retry_count for f in failures] == [0, 1] and "retry" in failures[0].error_details["recovery"].lower()
    assert len(all_rows(ExecutionEvent, event_type="RETRY_STARTED")) == 2


def test_crashed_worker_is_recovered(project, llm, academic):
    """The first worker dies during the review: its lease expires and another worker continues."""
    class Crash(BaseException):
        pass

    def crash(p, c):
        raise Crash()

    llm.answers["Review"] = crash
    approval_manager.start_run(project)
    with pytest.raises(Crash):
        Worker(llm).run_once()
    job, = all_rows(Job)
    assert job.status == "running" and job_queue.claim("other") is None  # the lease is still valid
    with session_scope() as session:
        session.get(Job, job.id).lease_until = utcnow() - timedelta(seconds=1)
    del llm.answers["Review"]
    run_worker(llm)
    assert status_of(project) == "completed" and llm.calls.count("Plan") == 1
    done = [e.dedupe_key for e in all_rows(ExecutionEvent, event_type="AGENT_COMPLETED")]
    assert len(done) == len(set(done))


def test_shutdown_requeues_and_cancel_stops(project, llm, academic):
    worker = Worker(llm)

    def stop_worker(p, c):
        worker.stop.set()
        return None

    llm.answers["Queries"] = stop_worker
    approval_manager.start_run(project)
    worker.run_once()
    assert all_rows(Job)[0].status == "queued" and all_rows(Job)[0].attempts == 0

    def cancel(p, c):
        approval_manager.stop_run(project)
        return None

    llm.answers["Review"] = cancel
    run_worker(llm)
    assert status_of(project) == "cancelled"
    del llm.answers["Review"]
    approval_manager.continue_run(project)
    run_worker(llm)
    assert status_of(project) == "completed"


def test_restart_from_stage_and_locked_section(project, llm, academic):
    with pytest.raises(ValueError):
        approval_manager.start_run(project, "writing")
    approval_manager.start_run(project)
    run_worker(llm)
    with session_scope() as session:
        section = session.query(ManuscriptSection).filter_by(key="introduction").one()
        section.content, section.approved = "My own introduction [@P1].", True
    calls = llm.calls.count("Plan")
    approval_manager.start_run(project, "writing")
    run_worker(llm)
    assert status_of(project) == "completed" and llm.calls.count("Plan") == calls
    assert all_rows(ManuscriptSection, key="introduction")[0].content == "My own introduction [@P1]."


def test_one_job_per_project_and_no_duplicate_jobs(project):
    with session_scope() as session:
        a = job_queue.submit(session, project, "export")
        assert job_queue.submit(session, project, "export").id == a.id
        job_queue.submit(session, project, "analysis")
    assert job_queue.claim("w1") is not None
    assert job_queue.claim("w2") is None


@pytest.mark.parametrize("function, state, expected", [
    (routing.after_literature, {"signals": {"relevant": 1}, "limits": {"literature": 1}}, "literature"),
    (routing.after_literature, {"signals": {"relevant": 1}, "limits": {"literature": 2}}, "review"),
    (routing.after_literature, {"signals": {"relevant": 9}, "limits": {"literature": 1}}, "review"),
    (routing.after_gaps, {"signals": {"supported": 0, "relevant": 5}, "limits": {"gaps": 1}}, "review"),
    (routing.after_gaps, {"signals": {"supported": 0, "relevant": 5}, "limits": {"gaps": 2}}, "gate_gaps"),
    (routing.after_methodology, {"signals": {"missing": ["algorithms"]}, "limits": {"methodology": 1}}, "methodology"),
    (routing.after_verification, {"signals": {"citation_errors": 2}, "limits": {}}, "correction"),
    (routing.after_verification, {"signals": {"citation_errors": 2}, "limits": {"correction": 2}}, "peer_review"),
    (routing.after_verification, {"signals": {}, "late": True}, "humanization"),
    (routing.after_review, {"signals": {"open_comments": 2, "max_revisions": 2}, "limits": {"revision": 1}}, "revision"),
    (routing.after_review, {"signals": {"open_comments": 2, "max_revisions": 2}, "limits": {"revision": 2}}, "humanization"),
    (routing.after_integrity, {"signals": {"passed": False, "citation_issues": 1}, "limits": {"integrity": 1}}, "correction"),
    (routing.after_integrity, {"signals": {"passed": False, "citation_issues": 0}, "limits": {"integrity": 1}}, "revision"),
    (routing.after_integrity, {"signals": {"passed": False}, "limits": {"integrity": 3}}, "gate_integrity"),
    (routing.after_integrity_gate, {"decision": {"integrity": "approved"}}, "integrity"),
    (routing.after_final_gate, {"decision": {"final": "approved"}, "signals": {"changed": True}}, "integrity"),
    (routing.after_final_gate, {"decision": {"final": "rejected"}}, "revision"),
])
def test_routing(function, state, expected):
    assert function(state) == expected


def test_all_sections_exist(project, llm, academic):
    approval_manager.start_run(project)
    run_worker(llm)
    assert {s.key for s in all_rows(ManuscriptSection)} == {k for k, _ in SECTIONS}
