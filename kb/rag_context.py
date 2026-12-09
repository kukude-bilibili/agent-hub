"""Experimental context selection for campus knowledge-base questions."""

import re
from collections.abc import Sequence

from langchain_core.documents import Document

ScoredChunk = tuple[Document, float]
FOLLOWUP_PREFIX = re.compile(
    r"^(?:请\s*)?(?:那\s*)?(?:这个|这道题|这一步|该题|上面|上一题|上一步|"
    r"前一题|前一步|刚才|它(?=[的为何怎还会能]))"
)
TOPIC_SWITCH = re.compile(
    r"^(?:这道题|这题|这个问题)?\s*(?:是新的|换题|换成|换个话题|改问|改成)"
)
FOLLOWUP_LENGTH = 100
ANTECEDENT_LENGTH = 300
NO_INCLUDED_EVIDENCE = (
    "\n\n本轮模型输入没有可引用的知识库片段。"
    "如果问题要求以该知识库作答，请明确说明缺少依据。"
)


def followup_query(question: str, history: Sequence[dict]) -> str:
    """Add a bounded previous user question to explicit, short references."""
    short = question.strip()
    if (
        len(short) > FOLLOWUP_LENGTH
        or TOPIC_SWITCH.match(short)
        or not FOLLOWUP_PREFIX.match(short)
    ):
        return question
    previous_users = 0
    for message in reversed(history):
        if message["role"] != "user":
            continue
        previous_users += 1
        if previous_users > 3:
            break
        antecedent = message["content"].strip()
        if FOLLOWUP_PREFIX.match(antecedent) and len(antecedent) <= FOLLOWUP_LENGTH:
            continue
        if 6 <= len(antecedent) <= ANTECEDENT_LENGTH and antecedent != short:
            return f"{short}\n{antecedent}"
        break
    return question


def pack_references(
    chunks: Sequence[ScoredChunk], char_budget: int = 0,
) -> tuple[list[ScoredChunk], str]:
    """Fit whole ranked chunks and their source lines into a reference budget."""
    selected: list[ScoredChunk] = []
    rendered: list[str] = []
    used = 0
    for chunk in chunks:
        doc, _ = chunk
        source = doc.metadata.get("source", "?")
        entry = f"[{len(selected) + 1}] （来源：{source}）\n{doc.page_content}"
        size = len(entry) + (2 if selected else 0)
        if char_budget > 0 and used + size > char_budget:
            continue
        selected.append(chunk)
        rendered.append(entry)
        used += size
    return selected, "\n\n".join(rendered)
