import json
import re
from datetime import timedelta
from typing import Any

import pydantic
import mistralai.workflows as workflows
from mistralai.workflows import Depends
from mistralai.workflows.core.auth import RunAs
from mistralai.workflows.plugins.mistralai import get_mistral_client
from mistralai.workflows.plugins.mistralai.connectors import (
    ToolCallClient,
    connector,
    uses_connectors,
)

github_connector = connector("github_app")
slack_connector = connector("slack")

MAX_PRS_PER_SECTION = 20
SUMMARY_MODEL = "mistral-large-latest"
SEARCH_FIELDS = [
    "number",
    "title",
    "body",
    "html_url",
    "user",
    "created_at",
    "updated_at",
]


class DigestInput(pydantic.BaseModel):
    repo: str
    since: str
    slack_user_id: str = ""

    @pydantic.field_validator("repo")
    @classmethod
    def _repo_handle(cls, value: str) -> str:
        value = value.strip().strip("/")
        if not re.fullmatch(r"[^/\s]+/[^/\s]+", value):
            raise ValueError("repo must be a handle like 'owner/repo'")
        return value

    @pydantic.field_validator("since")
    @classmethod
    def _since_date(cls, value: str) -> str:
        value = value.strip()
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            raise ValueError("since must be an ISO date like '2026-01-31'")
        return value


class PullRequestEntry(pydantic.BaseModel):
    number: int
    title: str
    url: str
    author: str
    summary: str


class DigestOutput(pydantic.BaseModel):
    repo: str
    since: str
    merged_count: int
    open_count: int
    slack_permalink: str


def _extract_payload(result: Any) -> Any:
    if isinstance(result, dict) and isinstance(result.get("content"), list):
        for block in result["content"]:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text", "")
                try:
                    return json.loads(text)
                except (json.JSONDecodeError, TypeError):
                    return text
        return result["content"]
    return result


def _find_slack_user_id(payload: Any) -> str:
    if isinstance(payload, dict):
        for key, value in payload.items():
            if (
                key in ("id", "user_id")
                and isinstance(value, str)
                and value.startswith("U")
            ):
                return value
        for value in payload.values():
            found = _find_slack_user_id(value)
            if found:
                return found
    elif isinstance(payload, list):
        for item in payload:
            found = _find_slack_user_id(item)
            if found:
                return found
    return ""


@workflows.activity(
    name="fetch-pull-requests", start_to_close_timeout=timedelta(seconds=60)
)
async def fetch_pull_requests(
    owner: str,
    repo: str,
    query: str,
    github: ToolCallClient = Depends(github_connector),
) -> list[dict[str, Any]]:
    result = await github.call_tool(
        tool_name="search_pull_requests",
        arguments={
            "query": query,
            "owner": owner,
            "repo": repo,
            "fields": SEARCH_FIELDS,
            "order": "desc",
            "perPage": MAX_PRS_PER_SECTION,
            "page": 1,
        },
    )
    payload = _extract_payload(result)
    items = payload.get("items", []) if isinstance(payload, dict) else []
    return [item for item in items if isinstance(item, dict)][:MAX_PRS_PER_SECTION]


@workflows.activity(
    name="resolve-slack-user-id", start_to_close_timeout=timedelta(seconds=30)
)
async def resolve_slack_user_id(
    slack_user_id: str,
    slack: ToolCallClient = Depends(slack_connector),
) -> str:
    if slack_user_id:
        return slack_user_id
    result = await slack.call_tool(tool_name="slack_read_user_profile", arguments={})
    user_id = _find_slack_user_id(_extract_payload(result))
    if not user_id:
        raise ValueError(
            "Could not resolve the current Slack user ID; pass slack_user_id as input."
        )
    return user_id


@workflows.activity(
    name="post-slack-digest", start_to_close_timeout=timedelta(seconds=30)
)
async def post_slack_digest(
    channel_id: str,
    message: str,
    slack: ToolCallClient = Depends(slack_connector),
) -> str:
    result = await slack.call_tool(
        tool_name="slack_send_message",
        arguments={"channel_id": channel_id, "message": message},
    )
    payload = _extract_payload(result)
    if isinstance(payload, dict):
        for key in ("permalink", "message_link", "link"):
            if isinstance(payload.get(key), str):
                return payload[key]
    return ""


def _pr_line(entry: PullRequestEntry) -> str:
    return f"• #{entry.number} {entry.title} — {entry.summary} (<{entry.url}|Link>, von @{entry.author})"


@workflows.activity(
    name="summarize-pull-request", start_to_close_timeout=timedelta(seconds=120)
)
async def summarize_pull_request(pr: dict[str, Any]) -> PullRequestEntry:
    user = pr.get("user") or {}
    author = user.get("login") if isinstance(user, dict) else "unbekannt"
    body = (pr.get("body") or "")[:2000]
    client = get_mistral_client(run_as=RunAs.EXECUTOR)
    response = await client.chat.complete_async(
        model=SUMMARY_MODEL,
        messages=[
            {
                "role": "user",
                "content": (
                    "Fasse den folgenden GitHub-Pull-Request in genau einem deutschen Satz "
                    "(maximal 140 Zeichen) zusammen. Antworte nur mit dem Satz, ohne Präfix, "
                    "ohne Anführungszeichen.\n\n"
                    f"Titel: {pr.get('title', '')}\nAutor: {author}\nBeschreibung: {body}"
                ),
            }
        ],
    )
    summary = (response.choices[0].message.content or "").strip() or (
        pr.get("title") or ""
    )
    return PullRequestEntry(
        number=int(pr.get("number", 0)),
        title=pr.get("title", ""),
        url=pr.get("html_url", ""),
        author=author or "unbekannt",
        summary=summary[:200],
    )


@workflows.workflow.define(name="github-pr-digest", on_behalf_of=True)
@uses_connectors(github_connector, slack_connector)
class GitHubPrDigestWorkflow:
    @workflows.workflow.entrypoint
    async def run(self, prompt: DigestInput) -> DigestOutput:
        owner, repo = prompt.repo.split("/", 1)

        merged_raw = await fetch_pull_requests(
            owner, repo, f"repo:{prompt.repo} is:merged merged:>={prompt.since}"
        )
        open_raw = await fetch_pull_requests(owner, repo, f"repo:{prompt.repo} is:open")

        merged_entries = [await summarize_pull_request(pr) for pr in merged_raw]
        open_entries = [await summarize_pull_request(pr) for pr in open_raw]

        lines = [
            f"*GitHub-PR-Digest für `{prompt.repo}`*",
            f"Gemerged seit {prompt.since}: {len(merged_entries)} · Wartet auf Review: {len(open_entries)}",
            "",
            f"*Gemerged seit {prompt.since}*",
        ]
        lines += [_pr_line(entry) for entry in merged_entries] or ["• keine"]
        lines += ["", "*Wartet auf Review*"]
        lines += [_pr_line(entry) for entry in open_entries] or ["• keine"]
        message = "\n".join(lines)

        slack_user_id = await resolve_slack_user_id(prompt.slack_user_id)
        permalink = await post_slack_digest(slack_user_id, message)

        return DigestOutput(
            repo=prompt.repo,
            since=prompt.since,
            merged_count=len(merged_entries),
            open_count=len(open_entries),
            slack_permalink=permalink,
        )
