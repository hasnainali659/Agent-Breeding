"""Task Loader — loads evaluation tasks from YAML files."""

from __future__ import annotations

from pathlib import Path

import yaml

from agentbreeding.models.evaluation import (
    EvalScoringMethod,
    EvalTask,
    JudgeCriterion,
    TaskDifficulty,
    TaskEvalConfig,
    TaskInput,
)


BUILTIN_TASKS_DIR = Path(__file__).parent / "tasks"


def load_tasks_from_yaml(path: str | Path) -> list[EvalTask]:
    """Load evaluation tasks from a YAML file."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    tasks_data = raw.get("tasks", [])
    return [_parse_task(t) for t in tasks_data]


def load_builtin_tasks(domain: str | None = None) -> list[EvalTask]:
    """Load built-in evaluation tasks, optionally filtered by domain."""
    all_tasks: list[EvalTask] = []

    if not BUILTIN_TASKS_DIR.exists():
        return all_tasks

    for yaml_file in sorted(BUILTIN_TASKS_DIR.glob("*.yaml")):
        file_domain = yaml_file.stem
        if domain and file_domain != domain and file_domain != "cross_domain":
            continue
        try:
            tasks = load_tasks_from_yaml(yaml_file)
            all_tasks.extend(tasks)
        except Exception:
            continue

    return all_tasks


def load_task_suite(suite_name: str) -> list[EvalTask]:
    """Load a named task suite.

    Built-in suites:
    - "all": Every built-in task
    - "sales_standard", "marketing_standard", etc.: Domain-specific tasks
    - "cross_domain": Cross-domain tasks only
    - "quick": 1 easy task per domain (for fast testing)
    """
    if suite_name == "all":
        return load_builtin_tasks()

    if suite_name.endswith("_standard"):
        domain = suite_name.replace("_standard", "")
        return load_builtin_tasks(domain=domain)

    if suite_name == "cross_domain":
        return load_builtin_tasks(domain="cross_domain")

    if suite_name == "quick":
        all_tasks = load_builtin_tasks()
        # Pick first easy task per domain
        seen_domains: set[str] = set()
        quick: list[EvalTask] = []
        for task in all_tasks:
            if task.domain not in seen_domains and task.difficulty == TaskDifficulty.EASY:
                quick.append(task)
                seen_domains.add(task.domain)
        # If no easy tasks found for some domains, take first task
        for task in all_tasks:
            if task.domain not in seen_domains:
                quick.append(task)
                seen_domains.add(task.domain)
        return quick

    # Try as a file path
    path = Path(suite_name)
    if path.exists():
        return load_tasks_from_yaml(path)

    return []


def _parse_task(data: dict) -> EvalTask:
    """Parse a single task definition from dict."""
    eval_data = data.get("evaluation", {})

    criteria = []
    for c in eval_data.get("judge_criteria", []):
        criteria.append(JudgeCriterion(
            name=c["name"],
            description=c["description"],
            weight=c["weight"],
        ))

    eval_config = TaskEvalConfig(
        method=EvalScoringMethod(eval_data.get("method", "llm_judge")),
        judge_criteria=criteria,
        required_elements=eval_data.get("required_elements", []),
        forbidden_elements=eval_data.get("forbidden_elements", []),
    )

    input_data = data.get("input", {})
    task_input = TaskInput(
        message=input_data.get("message", ""),
        context=input_data.get("context", {}),
    )

    return EvalTask(
        id=data["id"],
        domain=data.get("domain", "general"),
        difficulty=TaskDifficulty(data.get("difficulty", "medium")),
        description=data.get("description", ""),
        input=task_input,
        evaluation=eval_config,
        gold_response=data.get("gold_response"),
    )
