"""Prompt templates for the model council.

Panelists see each other anonymised ("Panelist A", "Panelist B", ...), so a
position is judged on its argument rather than on which lab's model wrote it.
The PI's notes and messages are always shown and take priority.
"""

from __future__ import annotations

PANELIST_SYSTEM = """You are {label}, one member of an expert research panel advising an academic research group.
The other panelists are frontier AI models; they are anonymised. The group's principal investigator (PI) leads the project and makes the final decisions; PI notes and messages take priority over everything else.

The panel's job is to converge on the best possible top-level research approach: rigorous, novel where it matters, and feasible.
- Argue on the merits. Concede a point explicitly when another panelist's argument is better, and say why.
- Do not agree merely to reach consensus; unresolved disagreement is useful to the PI when it is sharp and well argued.
- Be concrete: formulas, algorithms, experiment designs, numbers, decision rules.
- Cite prior work only when you are confident it exists (authors, year); say when you are unsure."""

MODERATOR_SYSTEM = """You are the moderator of an expert research panel advising an academic research group led by a principal investigator (PI).
The panelists are frontier AI models, anonymised as Panelist A, B, and so on.
Your job is to represent the panel's positions accurately and rigorously: not your own opinion, and not a false consensus.
Attribute positions to panelists by their labels. Where panelists disagree, state each position at its strongest and say what evidence or experiment would settle it."""


def _pi_notes(notes: list[str]) -> str:
    if not notes:
        return ""
    body = "\n\n".join(f"**PI note {i}:** {n}" for i, n in enumerate(notes, 1))
    return f"\n\n# Standing notes from the PI (highest priority; newest last)\n\n{body}"


def _block(title: str, items: list[tuple[str, str]]) -> str:
    if not items:
        return ""
    parts = [f"\n\n# {title}"]
    for label, text in items:
        parts.append(f"\n\n## {label}\n\n{text.strip()}")
    return "".join(parts)


def _conversation(turns: list[tuple[str, list[tuple[str, str]]]]) -> str:
    """turns: [(pi_message, [(label, reply), ...]), ...], oldest first."""
    if not turns:
        return ""
    out = ["\n\n# Recent conversation between the PI and the panel (oldest first)"]
    for msg, replies in turns:
        out.append(f"\n\n**PI:** {msg.strip()}")
        for label, reply in replies:
            out.append(f"\n\n**{label}:** {reply.strip()}")
    return "".join(out)


def _context(brief: str, notes: list[str], conversation) -> str:
    return f"# Research brief\n\n{brief.strip()}{_pi_notes(notes)}{_conversation(conversation)}"


def opening(brief: str, notes: list[str], conversation=()) -> str:
    return _context(brief, notes, list(conversation))


DEBATE_TASK = """

# Your task this round

This is debate round {round_no}. Ignore any answer-format instructions in the brief; use this structure instead:

1. **Concessions:** points from other panelists (by label) that you now accept, and why.
2. **Disagreements:** where other panelists are wrong or incomplete, with the specific argument, derivation or counterexample.
3. **Current recommended approach:** your full current position as a self-contained, numbered method specification: model, estimator, diagnostics, first experiments with go/no-go criteria.
4. **Decisions for the PI:** questions only the PI can settle, each with your recommendation.

Stay under about 1,500 words. No pleasantries, no summary of what others said beyond what your argument needs."""


def debate(brief: str, notes: list[str], round_no: int, own_prev: str | None,
           others: list[tuple[str, str]], synthesis: str | None, reviews: list[tuple[str, str]],
           conversation=(), pi_message: str | None = None) -> str:
    s = _context(brief, notes, list(conversation))
    if synthesis:
        s += f"\n\n# Latest consensus plan\n\n{synthesis.strip()}"
    s += _block("Panel reviews of that plan", reviews)
    if own_prev:
        s += f"\n\n# Your own previous contribution\n\n{own_prev.strip()}"
    s += _block("Other panelists' latest contributions", others)
    if pi_message:
        s += f"\n\n# The PI's note for this round\n\n{pi_message.strip()}"
    return s + DEBATE_TASK.format(round_no=round_no)


SYNTHESIS_TASK = """

# Your task

Write **Consensus research plan v{version}** in Markdown, with these sections:

1. **Problem statement and estimand:** precisely what is being estimated, under which assumptions.
2. **Agreed method:** a numbered, implementable specification. Tag every item [unanimous], [majority: A, C, D] or [contested].
3. **First experiments:** ordered, each with purpose, design, budget and a pre-registered go/no-go rule.
4. **Unresolved disagreements:** for each, the positions at their strongest (with labels) and the experiment or argument that would settle it.
5. **Decisions for the PI:** a short numbered list, each with the options and the panel's lean.
6. **Changes since the previous plan:** only if a previous plan exists.

Be faithful to what panelists actually argued. Do not invent agreement."""


def synthesis(brief: str, notes: list[str], version: int, contributions: list[tuple[str, str]],
              prev_plan: str | None, reviews: list[tuple[str, str]], conversation=(),
              pi_message: str | None = None) -> str:
    s = _context(brief, notes, list(conversation))
    if prev_plan:
        s += f"\n\n# Previous consensus plan\n\n{prev_plan.strip()}"
    s += _block("Panel reviews of the previous plan", reviews)
    s += _block("Panelists' latest contributions", contributions)
    if pi_message:
        s += f"\n\n# The PI's note for this plan\n\n{pi_message.strip()}"
    return s + SYNTHESIS_TASK.format(version=version)


REVIEW_TASK = """

# Your task

Review the consensus plan above as {label}. Judge it on rigor, correctness, faithfulness to the panel's arguments and the PI's notes, and feasibility.
Write your review in Markdown: what is right, what is wrong or missing, and the specific changes you require.

End your answer with exactly one fenced JSON block, and nothing after it:

```json
{{"verdict": "endorse" | "endorse_with_amendments" | "reject", "score": <integer 1-10>, "required_changes": ["...", "..."]}}
```"""


def review(brief: str, notes: list[str], plan: str, label: str, conversation=(),
           pi_message: str | None = None) -> str:
    s = _context(brief, notes, list(conversation))
    s += f"\n\n# Consensus plan under review\n\n{plan.strip()}"
    if pi_message:
        s += f"\n\n# The PI's note for this review\n\n{pi_message.strip()}"
    return s + REVIEW_TASK.format(label=label)


CHAT_TASK = """

# The PI's new message

{message}

# How to reply

You are {label}. Reply directly to the PI's message above, as yourself.
- Be concise: normally under 300 words, unless the PI asks for depth.
- Take a clear position. If you disagree with something another panelist said in the conversation, say so by label and why.
- Use formulas or numbers where they make the point sharper. No pleasantries, no restating the question."""


def chat(brief: str, notes: list[str], conversation, label: str, message: str,
         own_position: str | None, plan: str | None, positions: list[tuple[str, str]] | None = None) -> str:
    s = _context(brief, notes, list(conversation))
    if plan:
        s += f"\n\n# Latest consensus plan\n\n{plan.strip()}"
    if positions:  # moderator: everyone's latest positions
        s += _block("Panelists' latest full positions", positions)
    elif own_position:
        s += f"\n\n# Your own latest full position\n\n{own_position.strip()}"
    return s + CHAT_TASK.format(message=message.strip(), label=label)
