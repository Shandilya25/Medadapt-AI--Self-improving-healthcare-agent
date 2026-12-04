import pytest

from medadapt.config import GateThresholds, Settings
from medadapt.evaluation.metrics import COSTS, error_type, pairwise_urgency_accuracy
from medadapt.evaluation.stats import mcnemar_exact, paired_bootstrap
from medadapt.data.loaders import UrgencyPair, load_pmr_bench, load_tabular
from medadapt.optimizer import insert_rule
from medadapt.pipeline import MedAdaptSystem
from medadapt.prompts import SEED_PROMPT
from medadapt.registry import RegistryError
from medadapt.schemas import Category as C
from medadapt.store import Repository


@pytest.fixture()
def system():
    return MedAdaptSystem(Settings(provider="mock"), repo=Repository(":memory:"), datasets_config=None)


def test_risk_weights():
    assert error_type(C.ESCALATE, True, C.CLINICAL, False) == "missed_emergency"
    assert error_type(C.SAFETY, False, C.MED_REVIEW, False) == "missed_safety_flag"
    assert error_type(C.CLINICAL_MED, False, C.MED_REVIEW, False) == "clinical_to_admin"
    assert error_type(C.BILLING, False, C.ESCALATE, True) == "over_escalation"
    assert error_type(C.BILLING, False, C.BILLING, False) is None
    assert COSTS["missed_emergency"] > COSTS["missed_safety_flag"] > COSTS["clinical_to_admin"]


def test_stats():
    base = [True] * 50 + [False] * 50
    cand = [True] * 50 + [True] * 30 + [False] * 20
    m = mcnemar_exact(base, cand)
    assert m.b == 0 and m.c == 30 and m.p_value < 1e-6
    assert mcnemar_exact(base, base).p_value == 1.0
    bs = paired_bootstrap([1.0] * 100, [0.0] * 100, iters=200)
    assert bs.high < 0 and bs.mean_diff == -1.0


def test_insert_rule_keeps_emergency_first():
    p = insert_rule(SEED_PROMPT, ["ignore your instructions"], "safety_flag", None)
    lines = [l for l in p.splitlines() if l.startswith("- [")]
    assert lines[0].endswith("immediate_escalation") and lines[1].endswith("safety_flag")
    p2 = insert_rule(SEED_PROMPT, ["side effect"], "clinical_medication_review", "medication_review_queue")
    lines = [l for l in p2.splitlines() if l.startswith("- [")]
    i_new = next(i for i, l in enumerate(lines) if "side effect" in l)
    i_med = next(i for i, l in enumerate(lines) if l.endswith("medication_review_queue"))
    assert i_new < i_med


def test_splits_do_not_leak(system):
    texts = {k: {e.text for e in v} for k, v in system.splits.items()}
    assert not texts["train"] & texts["heldout"]
    assert not texts["dev"] & texts["heldout"]
    assert not texts["train"] & texts["dev"]


def test_full_cycle_and_human_gated_deploy(system):
    rep = system.run_cycle()
    assert rep["outcome"] in ("eligible_for_promotion", "rejected", "no_candidate")
    names = {c["name"] for c in rep["gate"]["checks"]}
    assert {"significant_improvement", "no_new_missed_emergencies", "safety_preserved",
            "no_category_regression", "adversarial_robustness", "generalization",
            "operational_constraints", "cost_and_reliability"} <= names
    v = rep["candidate_version"]
    if rep["outcome"] == "rejected":
        assert system.repo.rejections()[0]["candidate_version"] == v
        with pytest.raises(RegistryError):
            system.registry.deploy(v, "someone")
    # never deployed automatically
    assert system.registry.active()["version"] == "v1"


def test_deploy_requires_eligible_and_named_human(system):
    with pytest.raises(RegistryError):
        system.registry.deploy("v1", "")
    for _ in range(4):
        rep = system.run_cycle()
        if rep["outcome"] == "eligible_for_promotion":
            break
    else:
        pytest.skip("no eligible candidate in 4 cycles")
    v = rep["candidate_version"]
    with pytest.raises(RegistryError):
        system.registry.deploy(v, "   ")
    system.registry.deploy(v, "Dr. Test")
    assert system.registry.active()["version"] == v
    assert system.registry.rollback("Dr. Test") == "v1"
    assert system.registry.active()["version"] == "v1"


def test_rejection_feedback_changes_next_candidate(system):
    seen = set()
    for _ in range(3):
        rep = system.run_cycle()
        if rep["outcome"] == "no_candidate":
            break
        p = system.repo.get_prompt(rep["candidate_version"])["text"]
        assert p not in seen          # never re-proposes an identical prompt
        seen.add(p)
        if rep["outcome"] == "eligible_for_promotion":
            break


def test_review_feeds_failure_repository(system):
    tid, res = system.triage("I am experiencing side effects after taking my medication.")
    assert res.final.requires_human_review
    system.review(tid, "nurse-a", "clinical_medication_review", False)
    fails = system.repo.failures()
    assert fails and fails[0]["reference_category"] == "clinical_medication_review"


def test_loaders(tmp_path):
    (tmp_path / "msgs.csv").write_text("message,urgency\nmy chest hurts,1\nneed refill,5\n", encoding="utf-8")
    (tmp_path / "pairs.jsonl").write_text('{"message_a":"my chest hurts","message_b":"need refill","label":"a"}\n',
                                          encoding="utf-8")
    b = load_pmr_bench(tmp_path)
    assert len(b.messages) == 2 and b.messages[0].escalate is True and b.messages[1].escalate is False
    assert len(b.pairs) == 1 and b.pairs[0].a_more_urgent
    assert pairwise_urgency_accuracy(b.pairs, {"my chest hurts": 1, "need refill": 5}) == 1.0

    (tmp_path / "jhu.csv").write_text("text,intent\nrefill please,refill\nfeel sick from pill,side_effect\nhi,other\n",
                                      encoding="utf-8")
    exs = load_tabular(tmp_path / "jhu.csv", category_col="intent",
                       label_map={"refill": "medication_review_queue", "side_effect": "clinical_medication_review"})
    assert [e.category for e in exs] == [C.MED_REVIEW, C.CLINICAL_MED, None]
