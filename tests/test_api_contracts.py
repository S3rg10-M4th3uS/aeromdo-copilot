"""API and agent integration checks without external data, models or CLI access."""

from __future__ import annotations

import json
import subprocess
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

import aeromdo.agent as agent_module
import aeromdo.api as api_module
from aeromdo.agent import AeroMDOCopilotAgent
from aeromdo.schemas import AgentChatResponse, SimulationResult


@pytest.fixture
def isolated_client(tmp_path, monkeypatch):
    agent = AeroMDOCopilotAgent(
        db_path=tmp_path / "missing.db", model_dir=tmp_path / "models"
    )
    monkeypatch.setattr(api_module, "_agent", agent)
    # Fail immediately if a test accidentally invokes a real CLI.
    blocked = Mock(side_effect=AssertionError("Unexpected external CLI call"))
    monkeypatch.setattr(agent, "_route_with_agy", blocked)
    monkeypatch.setattr(agent, "_route_with_codex", blocked)
    with TestClient(api_module.app) as client:
        yield client, agent


def test_api_without_external_artifacts(isolated_client):
    client, _ = isolated_client
    index_res = client.get("/")
    assert index_res.status_code == 200
    assert "/static/styles.css" in index_res.text
    assert "/static/app.js" in index_res.text
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {
        "status": "ok", "database_ready": False, "surrogate_ready": False
    }
    simulation = client.post("/simulate", json={"architecture": "monoplane"})
    assert simulation.status_code == 200
    result = SimulationResult.model_validate(simulation.json())
    assert result.outputs.mtow > result.outputs.pv > 0
    assert client.post("/simulate", json={"b_asa": -1}).status_code == 422
    assert client.post(
        "/agent/chat", json={"message": "Test", "provider": "invalid"}
    ).status_code == 422
    assert client.post("/agent/approve/unknown-ticket").status_code == 404


@pytest.mark.parametrize("provider", ["agy", "codex"])
def test_batch_waits_for_explicit_approval(isolated_client, monkeypatch, provider):
    client, agent = isolated_client
    monkeypatch.setattr(agent, f"_route_with_{provider}", lambda _: {
        "intent": "batch_optimization", "tool_name": "run_multifidelity_pso",
        "architecture": "monoplane",
    })
    benchmark = Mock(return_value={"physics_calls_reduction_pct": 80.0})
    monkeypatch.setattr(agent_module, "optimize_aircraft_pso", benchmark)
    response = client.post("/agent/chat", json={
        "message": "Rodar PSO para monoplano", "provider": provider
    })
    assert response.status_code == 200
    chat = AgentChatResponse.model_validate(response.json())
    assert chat.approval_ticket is not None
    assert chat.approval_ticket.status == "pending"
    assert chat.tool_calls[0].status == "pending_human_approval"
    benchmark.assert_not_called()

    approved = client.post(f"/agent/approve/{chat.approval_ticket.ticket_id}")
    assert approved.status_code == 200
    assert approved.json()["ticket"]["status"] == "approved"
    benchmark.assert_called_once()


def test_agent_abstains_without_running_tools(isolated_client, monkeypatch):
    client, agent = isolated_client
    monkeypatch.setattr(agent, "_route_with_agy", lambda _: {
        "intent": "out_of_scope", "tool_name": "none"
    })
    response = client.post("/agent/chat", json={"message": "Receita de bolo?"})
    assert response.status_code == 200
    chat = AgentChatResponse.model_validate(response.json())
    assert chat.abstained
    assert chat.tool_calls == []
    assert chat.citations == []


def test_route_with_agy_omits_effort_and_parses_structured_output(monkeypatch):
    captured_cmds: list[list[str]] = []
    expected_output = {"intent": "database_query", "tool_name": "query_mdo_database"}

    monkeypatch.setattr(agent_module.shutil, "which", lambda name: "/usr/bin/agy" if name == "agy" else None)

    def fake_run_success(cmd, **kwargs):
        captured_cmds.append(cmd)
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout=json.dumps({"structured_output": expected_output}),
            stderr="",
        )

    monkeypatch.setattr(agent_module.subprocess, "run", fake_run_success)
    result = AeroMDOCopilotAgent._route_with_agy("Qual o melhor monoplano?")
    assert result == expected_output
    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    assert "--effort" not in cmd
    for flag in ("--print", "--output-format", "json", "--json-schema", "--disable-slash-commands"):
        assert flag in cmd

    def fake_run_failure(cmd, **kwargs):
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=1,
            stdout="",
            stderr="error: invalid model selection",
        )

    monkeypatch.setattr(agent_module.subprocess, "run", fake_run_failure)
    assert AeroMDOCopilotAgent._route_with_agy("Qual o melhor monoplano?") is None


def _fake_pso_result(n_iterations: int) -> dict:
    return {
        "mode": "multifidelity_pso",
        "n_iterations": n_iterations,
        "full_physics_equivalent_calls": 20 * n_iterations,
        "physics_calls_reduction_pct": 80.0,
        "multifidelity_surrogate_pso": {
            "best_p_voo": 92.5,
            "best_mtow": 14.2,
            "best_pv": 3.4,
            "best_b_asa": 2.45,
            "wall_time_ms": 1250.0,
        },
    }


def test_router_schema_includes_n_iterations():
    schema = AeroMDOCopilotAgent.STANDARD_ROUTER_SCHEMA
    assert "n_iterations" in schema["properties"]
    assert schema["properties"]["n_iterations"] == {"type": ["integer", "null"]}
    assert "n_iterations" in schema["required"]
    assert "n_iterations" in AeroMDOCopilotAgent.ROUTER_SYSTEM_INSTRUCTION


@pytest.mark.parametrize("provider", ["agy", "codex"])
def test_pso_100_iterations_hitl_ticket_and_approval(isolated_client, monkeypatch, provider):
    client, agent = isolated_client
    monkeypatch.setattr(
        agent,
        f"_route_with_{provider}",
        lambda _: {
            "intent": "batch_optimization",
            "tool_name": "run_multifidelity_pso",
            "architecture": "monoplane",
            "n_iterations": 100,
        },
    )
    benchmark = Mock(return_value=_fake_pso_result(100))
    monkeypatch.setattr(agent_module, "optimize_aircraft_pso", benchmark)

    response = client.post(
        "/agent/chat",
        json={
            "message": "rode 100 iterações de PSO para um monoplano",
            "provider": provider,
            "require_human_approval_for_batch": True,
        },
    )
    assert response.status_code == 200
    chat = AgentChatResponse.model_validate(response.json())
    assert chat.approval_ticket is not None
    ticket = chat.approval_ticket
    assert ticket.status == "pending"
    assert ticket.proposed_arguments == {
        "architecture": "monoplane",
        "n_particles": 20,
        "n_iterations": 100,
        "top_k_high_fidelity": 4,
        "seeds": [42],
    }
    assert ticket.evaluation_breakdown == {
        "n_seeds": 1,
        "multifidelity_surrogate_pso": 400,
        "full_physics_equivalent_calls": 2000,
        "total_physics_evaluations": 400,
    }
    assert ticket.estimated_evaluations == 400
    assert "100 iterações" in chat.answer
    assert "400" in chat.answer
    assert "2000" in chat.answer
    benchmark.assert_not_called()

    approved = client.post(f"/agent/approve/{ticket.ticket_id}")
    assert approved.status_code == 200
    assert approved.json()["ticket"]["status"] == "approved"
    benchmark.assert_called_once_with(
        agent.surrogate,
        n_particles=20,
        n_iterations=100,
        top_k_high_fidelity=4,
        architecture="monoplane",
        seeds=[42],
    )


@pytest.mark.parametrize("provider", ["agy", "codex"])
def test_pso_100_iterations_direct_mode_matches_ticket(isolated_client, monkeypatch, provider):
    client, agent = isolated_client
    monkeypatch.setattr(
        agent,
        f"_route_with_{provider}",
        lambda _: {
            "intent": "batch_optimization",
            "tool_name": "run_multifidelity_pso",
            "architecture": "monoplane",
            "n_iterations": 100,
        },
    )
    benchmark = Mock(return_value=_fake_pso_result(100))
    monkeypatch.setattr(agent_module, "optimize_aircraft_pso", benchmark)

    response = client.post(
        "/agent/chat",
        json={
            "message": "rode 100 iterações de PSO para um monoplano",
            "provider": provider,
            "require_human_approval_for_batch": False,
        },
    )
    assert response.status_code == 200
    chat = AgentChatResponse.model_validate(response.json())
    assert chat.approval_ticket is None
    assert chat.tool_calls[0].status == "executed"
    assert chat.tool_calls[0].arguments == {
        "architecture": "monoplane",
        "n_particles": 20,
        "n_iterations": 100,
        "top_k_high_fidelity": 4,
        "seeds": [42],
    }
    assert "100 iterações" in chat.answer
    benchmark.assert_called_once_with(
        agent.surrogate,
        n_particles=20,
        n_iterations=100,
        top_k_high_fidelity=4,
        architecture="monoplane",
        seeds=[42],
    )


def test_pso_default_iterations_and_validation(isolated_client, monkeypatch):
    client, agent = isolated_client
    benchmark = Mock(return_value=_fake_pso_result(10))
    monkeypatch.setattr(agent_module, "optimize_aircraft_pso", benchmark)

    monkeypatch.setattr(
        agent,
        "_route_with_agy",
        lambda _: {
            "intent": "batch_optimization",
            "tool_name": "run_multifidelity_pso",
            "architecture": "monoplane",
            "n_iterations": None,
        },
    )

    ticket_res = client.post(
        "/agent/chat",
        json={"message": "Rodar PSO para monoplano", "require_human_approval_for_batch": True},
    )
    assert ticket_res.status_code == 200
    ticket = AgentChatResponse.model_validate(ticket_res.json()).approval_ticket
    assert ticket is not None
    assert ticket.proposed_arguments["n_iterations"] == 10
    assert ticket.evaluation_breakdown["multifidelity_surrogate_pso"] == 40
    assert ticket.evaluation_breakdown["full_physics_equivalent_calls"] == 200
    assert ticket.estimated_evaluations == 40
    benchmark.assert_not_called()

    direct_res = client.post(
        "/agent/chat",
        json={"message": "Rodar PSO para monoplano", "require_human_approval_for_batch": False},
    )
    assert direct_res.status_code == 200
    benchmark.assert_called_once_with(
        agent.surrogate,
        n_particles=20,
        n_iterations=10,
        top_k_high_fidelity=4,
        architecture="monoplane",
        seeds=[42],
    )
    benchmark.reset_mock()

    for bad_val in (0, -5, 1.5, True, 201):
        monkeypatch.setattr(
            agent,
            "_route_with_agy",
            lambda _, v=bad_val: {
                "intent": "batch_optimization",
                "tool_name": "run_multifidelity_pso",
                "architecture": "monoplane",
                "n_iterations": v,
            },
        )
        bad_res = client.post(
            "/agent/chat",
            json={"message": "Rodar PSO para monoplano", "require_human_approval_for_batch": True},
        )
        assert bad_res.status_code == 422

    monkeypatch.setattr(
        agent,
        "_route_with_agy",
        lambda _: {
            "intent": "batch_optimization",
            "tool_name": "run_multifidelity_pso",
            "architecture": "monoplane",
            "n_iterations": None,
        },
    )
    for bad_msg in ("rode 0 iterações de PSO", "rode -3 iterações de PSO", "rode 2.5 iterações de PSO"):
        bad_res = client.post(
            "/agent/chat",
            json={"message": bad_msg, "require_human_approval_for_batch": False},
        )
        assert bad_res.status_code == 422

    benchmark.assert_not_called()

