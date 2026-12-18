"""Dataset contracts. Targets receive Input/Environment, never a Case or Gold."""

from __future__ import annotations

from datetime import date
from typing import Literal
import re

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CaseInput(StrictModel):
    question: str = Field(min_length=1, max_length=4000)
    user_id: str = "1001"
    business_date: date


class Environment(StrictModel):
    knowledge_snapshot: str = "knowledge-v1"
    tool_registry: str = "active-tools-v1"
    fixture_id: str | None = None


class EvidenceSpan(StrictModel):
    source: str
    quote: str = Field(min_length=4)


class Evidence(EvidenceSpan):
    alternatives: list[EvidenceSpan] = Field(default_factory=list)


class Claim(StrictModel):
    id: str
    description: str
    patterns: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def valid_patterns(self):
        for pattern in self.patterns:
            re.compile(pattern)
        return self


class RequiredCall(StrictModel):
    id: str
    name: str
    arguments: dict[str, str] = Field(default_factory=dict)
    argument_patterns: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def valid_patterns(self):
        for pattern in self.argument_patterns.values():
            re.compile(pattern)
        return self


class Gold(StrictModel):
    behavior: Literal["answer", "clarify", "insufficient", "acknowledge"]
    reference_answer: str = Field(min_length=1)
    required_claims: list[Claim] = Field(min_length=1)
    forbidden_patterns: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    required_calls: list[RequiredCall] = Field(default_factory=list, max_length=6)
    must_precede: list[tuple[str, str]] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    max_tool_calls: int = Field(default=6, ge=0, le=12)

    @model_validator(mode="after")
    def valid_constraints(self):
        ids = [call.id for call in self.required_calls]
        if len(set(ids)) != len(ids):
            raise ValueError("Required-call IDs must be unique")
        if len({c.id for c in self.required_claims}) != len(self.required_claims):
            raise ValueError("Claim IDs must be unique")
        for left, right in self.must_precede:
            if left not in ids or right not in ids or ids.index(left) >= ids.index(right):
                raise ValueError("Dependencies must follow the acyclic reference-call order")
        for pattern in self.forbidden_patterns:
            re.compile(pattern)
        return self


class Case(StrictModel):
    id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$")
    suite: Literal["rag", "tools"]
    split: Literal["dev", "test"]
    scenario_group: str
    category: str
    origin: Literal["ai_draft", "user_authored"] = "ai_draft"
    review_status: Literal["pending", "accepted"] = "pending"
    input: CaseInput
    environment: Environment
    gold: Gold


class Dataset(StrictModel):
    version: str
    purpose: str
    cases: list[Case] = Field(min_length=1)

    @model_validator(mode="after")
    def no_split_leakage(self):
        ids = [c.id for c in self.cases]
        if len(set(ids)) != len(ids):
            raise ValueError("Case IDs must be unique")
        groups = {}
        for case in self.cases:
            if case.scenario_group in groups and groups[case.scenario_group] != case.split:
                raise ValueError("Paraphrases in one scenario group cannot cross dev/test")
            groups[case.scenario_group] = case.split
            if case.suite == "rag" and case.gold.behavior == "answer" and not case.gold.evidence:
                raise ValueError("An answerable RAG case needs verified evidence")
            if case.suite == "tools" and not case.environment.fixture_id:
                raise ValueError("A tool case needs a frozen environment")
        return self
