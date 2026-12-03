"""TireForge extension: early-warning Trend Agent + human approval for shutdowns.

Built with Microsoft Agent Framework (Python) on your Microsoft Foundry project.

Flow (sequential):
  1. Trend Agent         - spots slow drift BEFORE a threshold is crossed
  2. Anomaly Agent       - checks current readings against thresholds
  3. Diagnosis Agent     - likely cause, maintenance action, urgency
  4. Maintenance Agent   - creates work orders; a shutdown needs shift-lead approval

Run from the factory/extension folder:
    python trend_workflow_v3.py

v2: tighter Trend Agent instructions, no empty headers.
v3: each agent's text is collected and printed once (exact repeats removed).
"""

import asyncio
import json
import os
from pathlib import Path
from typing import Annotated

from agent_framework import Agent, AgentResponseUpdate, tool
from agent_framework.foundry import FoundryChatClient
from agent_framework.orchestrations import SequentialBuilder
from azure.identity import AzureCliCredential
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
load_dotenv(HERE.parent / ".env")  # factory/.env, written by deploy.sh

DATA = json.loads((HERE / "sensor_history.json").read_text(encoding="utf-8"))
MACHINES = {m["machine_id"]: m for m in DATA["machines"]}

EARLY_WARNING_DAYS = 7      # flag drift that will breach a limit within this many days
CRITICAL_DEVIATION_PCT = 20  # deviation beyond a limit, as % of the allowed range
WORK_ORDERS: list[dict] = []


# ---------------------------------------------------------------------------
# Deterministic helpers (no AI): the agents call these through tools
# ---------------------------------------------------------------------------

def _slope_per_day(values: list[float]) -> float:
    """Least-squares slope of the readings, in units per day."""
    n = len(values)
    mean_x = (n - 1) / 2
    mean_y = sum(values) / n
    num = sum((i - mean_x) * (v - mean_y) for i, v in enumerate(values))
    den = sum((i - mean_x) ** 2 for i in range(n))
    return num / den if den else 0.0


def _check_machine(machine: dict) -> dict:
    """Compare the latest reading of each sensor with its thresholds."""
    out_of_spec = []
    critical = False
    for metric, limits in machine["thresholds"].items():
        value = machine["history"][metric][-1]
        lo, hi = limits["min"], limits["max"]
        if lo <= value <= hi:
            continue
        limit = hi if value > hi else lo
        deviation_pct = abs(value - limit) / (hi - lo) * 100
        severity = "critical" if deviation_pct > CRITICAL_DEVIATION_PCT else "warning"
        critical = critical or severity == "critical"
        out_of_spec.append({
            "metric": metric,
            "value": value,
            "unit": limits["unit"],
            "limit_violated": f"{'max' if value > hi else 'min'} {limit}",
            "deviation_pct_of_range": round(deviation_pct, 1),
            "severity": severity,
        })
    if critical or len(out_of_spec) >= 3:
        status = "critical"
    elif out_of_spec:
        status = "warning"
    else:
        status = "normal"
    return {
        "machine_id": machine["machine_id"],
        "name": machine["name"],
        "status": status,
        "out_of_spec": out_of_spec,
    }


def _trend_machine(machine: dict) -> dict:
    """Slope per sensor and, for in-spec sensors, days until a limit is crossed."""
    early_warnings, worsening = [], []
    for metric, limits in machine["thresholds"].items():
        values = machine["history"][metric]
        current = values[-1]
        slope = _slope_per_day(values)
        lo, hi = limits["min"], limits["max"]
        in_spec = lo <= current <= hi
        if in_spec and slope > 0:
            days = (hi - current) / slope
            limit = f"max {hi}"
        elif in_spec and slope < 0:
            days = (current - lo) / -slope
            limit = f"min {lo}"
        else:
            days = None
            limit = None
        item = {
            "metric": metric,
            "current": current,
            "unit": limits["unit"],
            "slope_per_day": round(slope, 3),
            "first_reading": values[0],
        }
        if days is not None and days <= EARLY_WARNING_DAYS:
            early_warnings.append({**item, "limit": limit, "days_until_breach": round(days, 1)})
        elif not in_spec and abs(slope) > 0.01 * (hi - lo):
            worsening.append(item)
    return {
        "machine_id": machine["machine_id"],
        "name": machine["name"],
        "early_warnings": early_warnings,
        "out_of_spec_and_trending": worsening,
    }


# ---------------------------------------------------------------------------
# Tools the agents can call
# ---------------------------------------------------------------------------

@tool
def get_sensor_trends() -> str:
    """Analyse the last 7 days of sensor history for all machines.

    Returns per machine: early warnings (in spec now, but drifting toward a limit,
    with days until breach) and out-of-spec sensors that have been trending.
    """
    return json.dumps({
        "period": f"{DATA['dates'][0]} to {DATA['dates'][-1]}",
        "machines": [_trend_machine(m) for m in MACHINES.values()],
    })


@tool
def check_thresholds() -> str:
    """Check the latest reading of every machine against its thresholds."""
    return json.dumps({
        "date": DATA["dates"][-1],
        "machines": [_check_machine(m) for m in MACHINES.values()],
    })


@tool
def create_work_order(
    machine_id: Annotated[str, "Machine ID, for example EX-002"],
    action: Annotated[str, "Maintenance action to carry out"],
    urgency: Annotated[str, "IMMEDIATE, WITHIN 24H or PLANNED"],
) -> str:
    """Create a maintenance work order (demo: stored in memory)."""
    order = {
        "id": f"WO-{1001 + len(WORK_ORDERS)}",
        "machine_id": machine_id,
        "action": action,
        "urgency": urgency,
    }
    WORK_ORDERS.append(order)
    return json.dumps(order)


@tool(approval_mode="always_require")
def request_machine_shutdown(
    machine_id: Annotated[str, "Machine ID to stop, for example CP-003"],
    reason: Annotated[str, "Why the machine must be stopped now"],
) -> str:
    """Stop a machine and lock it out. Requires shift-lead approval before it runs."""
    return f"Machine {machine_id} stopped and locked out. Reason: {reason}"


# ---------------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------------

def resolve_project_endpoint() -> str:
    """Find the Foundry project endpoint in factory/.env."""
    for key in ("FOUNDRY_PROJECT_ENDPOINT", "FOUNDRY_ENDPOINT", "PROJECT_CONNECTION_STRING"):
        value = os.getenv(key, "")
        if value.startswith("https://") and "/api/projects/" in value:
            return value.rstrip("/")
    return (
        f"https://{os.environ['FOUNDRY_RESOURCE_NAME']}.services.ai.azure.com"
        f"/api/projects/{os.environ['PROJECT_NAME']}"
    )


def build_workflow():
    client = FoundryChatClient(
        project_endpoint=resolve_project_endpoint(),
        model=os.environ["MODEL_DEPLOYMENT_NAME"],
        credential=AzureCliCredential(),
    )

    trend_agent = Agent(
        client=client,
        name="trend-agent",
        instructions=(
            "You are the Trend Agent for TireForge Industries. Call get_sensor_trends once. "
            "Report EARLY WARNINGS first: machines whose sensors are still within spec but drifting "
            "toward a limit. For each, give machine name and ID, sensor, current value, change per day "
            "and days until the limit is breached. Mark them with 🟡. "
            "Then briefly list out-of-spec sensors that have been worsening steadily. "
            "Only mention machines that have a finding; do not list machines without findings. "
            "Write the report once. Do not diagnose causes. Be concise and structured."
        ),
        tools=[get_sensor_trends],
    )

    anomaly_agent = Agent(
        client=client,
        name="anomaly-agent",
        instructions=(
            "You are the Anomaly Detection Agent for TireForge Industries. Call check_thresholds once. "
            "For each machine report name and ID and status (normal / warning / critical). "
            "For out-of-spec sensors give current value, limit violated and deviation. "
            "Use ⚠️ for warning and 🔴 for critical. Be concise and structured."
        ),
        tools=[check_thresholds],
    )

    diagnosis_agent = Agent(
        client=client,
        name="diagnosis-agent",
        instructions=(
            "You are the Fault Diagnosis Agent for TireForge Industries. Use the trend report and the "
            "anomaly report above. For every machine that is critical, warning, or has an early warning, give: "
            "LIKELY CAUSE, MAINTENANCE ACTION and URGENCY. Use URGENCY: IMMEDIATE for critical machines, "
            "WITHIN 24H for warnings, and PLANNED for early warnings only. Do not call tools. Be concise."
        ),
    )

    maintenance_agent = Agent(
        client=client,
        name="maintenance-agent",
        instructions=(
            "You are the Maintenance Action Agent for TireForge Industries. For each machine diagnosed above: "
            "if URGENCY is IMMEDIATE, first call request_machine_shutdown (a shift lead must approve it), "
            "then call create_work_order. For other urgencies call only create_work_order. "
            "If a shutdown is rejected, still create an IMMEDIATE work order and add "
            "'shutdown rejected by shift lead - monitor closely' to the action. "
            "Finish with a FACTORY HEALTH REPORT: machines checked, early warnings, warnings, critical, "
            "work orders created (ID, machine, urgency) and every approval decision."
        ),
        tools=[create_work_order, request_machine_shutdown],
    )

    return SequentialBuilder(
        participants=[trend_agent, anomaly_agent, diagnosis_agent, maintenance_agent],
        intermediate_output_from="all_other",
    ).build()


# ---------------------------------------------------------------------------
# Run with human approval in the terminal
# ---------------------------------------------------------------------------

async def ask_shift_lead(request) -> bool:
    call = getattr(request, "function_call", None)
    name = getattr(call, "name", "tool")
    args = getattr(call, "arguments", "")
    print(f"\n\n🛑 APPROVAL REQUIRED: {name} {args}")
    answer = await asyncio.to_thread(input, "Shift lead - approve? (y/n): ")
    approved = answer.strip().lower() in ("y", "yes")
    print("✅ Approved" if approved else "❌ Rejected")
    return approved


def remove_exact_repeat(text: str) -> str:
    """If the text is the same block twice in a row, keep one copy."""
    s = text.strip()
    half = len(s) // 2
    for cut in (half, half + 1, half - 1):
        first, second = s[:cut].strip(), s[cut:].strip()
        if first and first == second:
            return first
    return s


async def consume(stream) -> dict | None:
    responses = {}
    buffers: dict[str, str] = {}  # collected text per agent
    current = None

    def flush() -> None:
        if current and buffers.get(current, "").strip():
            print(f"\n===== {current} =====")
            print(remove_exact_repeat(buffers[current]))
            buffers[current] = ""

    async for event in stream:
        if event.type in ("output", "intermediate") and isinstance(event.data, AgentResponseUpdate):
            text = event.data.text or ""
            if not text:
                continue  # skip empty updates (tool calls, approval markers)
            author = event.data.author_name or current or "agent"
            if author != current:
                flush()
                current = author
                print(f"\n... {author} is working", flush=True)
            buffers[author] = buffers.get(author, "") + text
        elif event.type == "request_info" and getattr(event.data, "type", None) == "function_approval_request":
            flush()
            approved = await ask_shift_lead(event.data)
            responses[event.request_id] = event.data.to_function_approval_response(approved=approved)
    flush()
    return responses or None


async def main() -> None:
    workflow = build_workflow()
    task = "Run the daily health check for all 5 machines on TireForge Production Line A."
    print(f"Task: {task}")

    pending = await consume(workflow.run(task, stream=True))
    while pending:
        pending = await consume(workflow.run(stream=True, responses=pending))

    print("\n\n===== Work orders created =====")
    for order in WORK_ORDERS:
        print(f"{order['id']}  {order['machine_id']:7}  {order['urgency']:10}  {order['action']}")


if __name__ == "__main__":
    asyncio.run(main())
