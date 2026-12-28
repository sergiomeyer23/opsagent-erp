import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from conftest import APPROVER, PO_REQUEST, REQUESTER
from opsagent.api import create_app
from opsagent.config import Settings

REQUESTER_TOKEN, APPROVER_TOKEN, BOTH_TOKEN = "requester-token-0001", "approver-token-00001", "dana-has-both-roles-1"
TOKENS = {
    "requester_tokens": {REQUESTER: REQUESTER_TOKEN, "dana.ops": BOTH_TOKEN},
    "approver_tokens": {APPROVER: APPROVER_TOKEN, "Dana.Ops": BOTH_TOKEN},
}


def bearer(token):
    return {"Authorization": f"Bearer {token}"} if token else {}


@pytest.fixture
def client(settings):
    configured = Settings(database_url=settings.database_url, **TOKENS)
    with TestClient(create_app(configured)) as client:
        yield client


@pytest.fixture
def demo_client(settings):
    with TestClient(create_app(settings.model_copy(update={"insecure_demo_mode": True}))) as client:
        yield client


def submit(client, message=PO_REQUEST, token=REQUESTER_TOKEN, **extra):
    return client.post("/api/runs", json={"message": message, **extra}, headers=bearer(token))


def decide(client, approval_id, decision="approve", token=APPROVER_TOKEN, digest=None, **extra):
    if digest is None:
        digest = client.get(f"/api/approvals/{approval_id}").json().get("proposal_digest", "0" * 64)
    return client.post(
        f"/api/approvals/{approval_id}/decision", json={"decision": decision, "proposal_digest": digest, **extra},
        headers=bearer(token),
    )


def test_full_approval_flow(client):
    run = submit(client)
    assert run.status_code == 201
    assert run.json()["requested_by"] == REQUESTER
    approval_id = run.json()["approval_id"]

    [pending] = client.get("/api/approvals", params={"status": "pending"}).json()
    [change] = pending["actions"][0]["changes"]
    assert (change["operation"], change["before"], change["after"]["total_cents"]) == ("create", None, 225_000)

    assert decide(client, approval_id).json()["status"] == "completed"
    assert client.get("/api/approvals", params={"status": "pending"}).json() == []
    assert client.get(f"/api/approvals/{approval_id}").json()["decided_by"] == APPROVER
    events = client.get("/api/audit", params={"entity_id": "PO-0003"}).json()
    assert events[0]["payload"]["approved_by"] == APPROVER
    [decision] = [e for e in client.get("/api/audit").json() if e["event_type"] == "approval.approved"]
    assert decision["payload"]["authenticated"] is True
    assert client.get("/api/audit/verify").json() == {"ok": True, "events": 5, "broken_at_seq": None}


def test_error_statuses(client):
    approval_id = submit(client).json()["approval_id"]
    assert decide(client, "APR-missing").status_code == 404
    assert decide(client, approval_id, decision="maybe").status_code == 422
    assert decide(client, approval_id, digest="").status_code == 422
    assert decide(client, approval_id, decision="reject").status_code == 200
    assert decide(client, approval_id).status_code == 409
    assert client.get("/api/runs/run_missing").status_code == 404
    assert submit(client, message="").status_code == 422


# --- identity


@pytest.mark.parametrize("token", [None, "wrong", REQUESTER_TOKEN])
def test_only_an_approver_token_can_decide(client, token):
    approval_id = submit(client).json()["approval_id"]
    assert decide(client, approval_id, token=token).status_code == 401
    assert client.get(f"/api/approvals/{approval_id}").json()["status"] == "pending"


def test_requesters_are_authenticated_too(client):
    assert submit(client, token=None).status_code == 401
    assert submit(client, token=APPROVER_TOKEN).status_code == 401


def test_names_in_the_body_are_refused(client):
    assert submit(client, requested_by="someone.else").status_code == 400
    approval_id = submit(client).json()["approval_id"]
    assert decide(client, approval_id, approver="someone.else").status_code == 400


def test_holding_both_roles_does_not_allow_self_approval(client):
    own = submit(client, token=BOTH_TOKEN).json()["approval_id"]
    assert decide(client, own, token=BOTH_TOKEN).status_code == 403
    assert decide(client, own).status_code == 200
    others = submit(client).json()["approval_id"]
    assert decide(client, others, token=BOTH_TOKEN).json()["status"] == "completed"


def test_unconfigured_server_fails_closed(settings):
    with TestClient(create_app(settings)) as client:
        assert client.get("/api/config").json()["auth"] == "token"
        assert submit(client).status_code == 401
        assert decide(client, "APR-any").status_code == 401


def test_demo_mode_is_explicit_and_still_separates_names(demo_client):
    assert demo_client.get("/api/config").json()["auth"] == "demo"
    assert submit(demo_client, token=None).status_code == 400
    approval_id = submit(demo_client, token=None, requested_by=REQUESTER).json()["approval_id"]
    assert decide(demo_client, approval_id, token=None, approver=REQUESTER).status_code == 403
    assert decide(demo_client, approval_id, token=None, approver=APPROVER).json()["status"] == "completed"
    [decision] = [e for e in demo_client.get("/api/audit").json() if e["event_type"] == "approval.approved"]
    assert decision["payload"]["authenticated"] is False


@pytest.mark.parametrize(
    "values",
    [
        {"approver_tokens": {"kim": "short"}},
        {"requester_tokens": {"kim": "x" * 20}, "approver_tokens": {"lee": "x" * 20}},
        {"approver_tokens": {"kim": "x" * 20, "Kim": "y" * 20}},
        {"approver_tokens": {"kim": "x" * 20}, "insecure_demo_mode": True},
    ],
)
def test_unsafe_token_settings_are_rejected(values):
    with pytest.raises(ValidationError):
        Settings(**values)


def test_tokens_are_read_from_json_and_blank_means_unset(monkeypatch):
    monkeypatch.setenv("OPSAGENT_APPROVER_TOKENS", '{"morgan.lead": "approver-token-00001"}')
    monkeypatch.setenv("OPSAGENT_REQUESTER_TOKENS", "")  # what Compose passes when it is not set
    settings = Settings()
    assert settings.approver_tokens["morgan.lead"].get_secret_value() == APPROVER_TOKEN
    assert settings.requester_tokens == {}
    assert APPROVER_TOKEN not in repr(settings)


# --- requests and decisions


def test_decision_with_an_outdated_digest_conflicts(client):
    approval_id = submit(client).json()["approval_id"]
    assert decide(client, approval_id, digest="0" * 64).status_code == 409
    assert client.get(f"/api/approvals/{approval_id}").json()["status"] == "pending"


def test_request_key(client):
    first, again = submit(client, request_key="browser-key-1"), submit(client, request_key="browser-key-1")
    assert first.json()["id"] == again.json()["id"]
    assert submit(client, message="Show stock", request_key="browser-key-1").status_code == 409


def test_resume_does_not_bypass_the_gate(client):
    run = submit(client).json()
    assert client.post(f"/api/runs/{run['id']}/resume").status_code == 401
    resumed = client.post(f"/api/runs/{run['id']}/resume", headers=bearer(REQUESTER_TOKEN))
    assert resumed.json()["status"] == "awaiting_approval"


def test_ui_and_metadata(client):
    page = client.get("/")
    assert "Pending approvals" in page.text
    assert "innerHTML" not in page.text  # untrusted text is only ever rendered through textContent
    assert client.get("/healthz").json() == {"status": "ok"}
    assert len(client.get("/api/tools").json()) == 12
