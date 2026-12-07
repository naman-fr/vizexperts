from __future__ import annotations

from typing import Protocol

from cadcheck.config import RulesCfg
from cadcheck.decide.rules_fallback import Verdict, decide_rules
from cadcheck.evidence.extract import PartFeatures


class Decider(Protocol):
    name: str

    def decide(self, f: PartFeatures, role: str, cls: str) -> Verdict: ...


class RulesDecider:
    name = "rules_fallback"

    def __init__(self, cfg: RulesCfg) -> None:
        self.cfg = cfg

    def decide(self, f: PartFeatures, role: str, cls: str) -> Verdict:
        return decide_rules(f, role, cls, self.cfg)
