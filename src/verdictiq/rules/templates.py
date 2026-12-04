"""Deterministic rule templates. Each template turns one Rule + case data into RuleResults.

No LLM here: plain Python comparisons only. Amendments are NOT applied by `compare`;
the investigation step handles them later.
"""
from __future__ import annotations

from typing import Any, Literal

from verdictiq.models import (
    CaseBundle, Contract, Evidence, Invoice, InvoiceLine, RateLine, Rule, RuleResult,
)
from verdictiq.rules.normalize import company, invoice_no, lane_key, money

Status = Literal["pass", "fail", "cannot_check"]


# --------------------------------------------------------------------------- helpers

def within_tolerance(expected: float, actual: float,
                     abs_tol: float | None = None, pct_tol: float | None = None) -> bool:
    """True if |actual-expected| is within abs_tol OR within pct_tol percent of expected.

    With no tolerance given, requires exact equality (to the cent).
    """
    diff = abs(money(actual) - money(expected))
    if abs_tol is None and pct_tol is None:
        return diff < 0.005
    if abs_tol is not None and diff <= abs_tol + 1e-9:
        return True
    if pct_tol is not None and diff <= abs(expected) * pct_tol / 100 + 1e-9:
        return True
    return False


def _result(rule: Rule, status: Status, **kw: Any) -> RuleResult:
    return RuleResult(
        rule_id=rule.id, template=rule.template, description=rule.description,
        status=status, investigable=rule.investigable, **kw,
    )


def _no_contract(rule: Rule, bundle: CaseBundle) -> list[RuleResult]:
    inv = bundle.invoice
    return [_result(
        rule, "cannot_check",
        calculation="no matching contract found for this invoice",
        evidence=[Evidence(doc_id=inv.doc_id, field="contract_number",
                           text=f"contract_number={inv.contract_number!r}")],
    )]


def _line_ev(inv: Invoice, line: InvoiceLine, text: str) -> Evidence:
    return Evidence(doc_id=inv.doc_id, line_id=line.line_id, text=text)


class RuleTemplate:
    """Base class: subclasses implement evaluate()."""
    name: str = ""
    needs_contract: bool = False

    def evaluate(self, rule: Rule, bundle: CaseBundle, contract: Contract | None) -> list[RuleResult]:
        if self.needs_contract and contract is None:
            return _no_contract(rule, bundle)
        return self.check(rule, bundle, contract)

    def check(self, rule: Rule, bundle: CaseBundle, contract: Contract | None) -> list[RuleResult]:
        raise NotImplementedError


# --------------------------------------------------------------------------- compare

class CompareTemplate(RuleTemplate):
    """Billed rate per line must not exceed the base contract rate (+ tolerance_pct)."""
    name = "compare"
    needs_contract = True

    def check(self, rule: Rule, bundle: CaseBundle, contract: Contract | None) -> list[RuleResult]:
        assert contract is not None
        tol_pct = float(rule.params.get("tolerance_pct", 0.0))
        rates = {lane_key(r.lane, r.service): r for r in contract.rates}
        inv = bundle.invoice
        out: list[RuleResult] = []
        for line in inv.lines:
            rl = rates.get(lane_key(line.lane, line.service))
            out.append(self._line(rule, inv, contract, line, rl, tol_pct))
        return out

    def _line(self, rule: Rule, inv: Invoice, contract: Contract, line: InvoiceLine,
              rl: RateLine | None, tol_pct: float) -> RuleResult:
        if rl is None:
            return _result(
                rule, "cannot_check", line_id=line.line_id, actual=money(line.rate),
                calculation=f"no contract rate for lane {line.lane} / {line.service}",
                evidence=[_line_ev(inv, line, f"{line.lane} {line.service} billed {money(line.rate):.2f}")],
            )
        billed, agreed = money(line.rate), money(rl.rate)
        ok = billed <= agreed * (1 + tol_pct / 100) + 1e-9
        overcharge = round((billed - agreed) * line.quantity, 2)
        pct = (billed - agreed) / agreed * 100 if agreed else 0.0
        calc = (f"billed {billed:.2f} vs contract {agreed:.2f} ({pct:+.2f}%, tolerance {tol_pct:g}%) "
                f"x qty {line.quantity:g} = overcharge {overcharge:.2f}")
        return _result(
            rule, "pass" if ok else "fail", line_id=line.line_id,
            expected=agreed, actual=billed, difference=overcharge, calculation=calc,
            evidence=[
                Evidence(doc_id=contract.doc_id, clause=rl.clause, field="rate",
                         text=f"{rl.lane} {rl.service} rate {agreed:.2f} {rl.currency}/{rl.unit}"),
                _line_ev(inv, line, f"{line.lane} {line.service} billed {billed:.2f} x {line.quantity:g}"),
            ],
        )


# --------------------------------------------------------------------------- tolerance (stub)

class ToleranceTemplate(RuleTemplate):
    """Stub: tolerances are applied inside compare/calculation via within_tolerance()."""
    name = "tolerance"

    def check(self, rule: Rule, bundle: CaseBundle, contract: Contract | None) -> list[RuleResult]:
        # TODO: standalone tolerance rules (e.g. per-pack global tolerance) if a pack needs them.
        return []


# --------------------------------------------------------------------------- calculation

class CalculationTemplate(RuleTemplate):
    """Arithmetic checks: line_amount (qty*rate == amount) or invoice_total (sum+tax == total)."""
    name = "calculation"

    def check(self, rule: Rule, bundle: CaseBundle, contract: Contract | None) -> list[RuleResult]:
        mode = rule.params.get("mode", "line_amount")
        tol = float(rule.params.get("tolerance_abs", 0.0))
        if mode == "line_amount":
            return [self._line(rule, bundle.invoice, ln, tol) for ln in bundle.invoice.lines]
        if mode == "invoice_total":
            return [self._total(rule, bundle.invoice, tol)]
        raise ValueError(f"calculation: unknown mode {mode!r}")

    def _line(self, rule: Rule, inv: Invoice, line: InvoiceLine, tol: float) -> RuleResult:
        expected = money(line.quantity * line.rate)
        actual = money(line.amount)
        diff = round(actual - expected, 2)
        ok = within_tolerance(expected, actual, abs_tol=tol)
        calc = (f"{line.quantity:g} x {money(line.rate):.2f} = {expected:.2f}; billed amount {actual:.2f} "
                f"(diff {diff:+.2f}, tolerance {tol:.2f})")
        return _result(rule, "pass" if ok else "fail", line_id=line.line_id, expected=expected,
                       actual=actual, difference=diff, calculation=calc,
                       evidence=[_line_ev(inv, line, f"qty {line.quantity:g} rate {money(line.rate):.2f} "
                                                     f"amount {actual:.2f}")])

    def _total(self, rule: Rule, inv: Invoice, tol: float) -> RuleResult:
        lines_sum = money(sum(ln.amount for ln in inv.lines))
        expected = money(lines_sum + inv.tax)
        actual = money(inv.total)
        diff = round(actual - expected, 2)
        ok = within_tolerance(expected, actual, abs_tol=tol)
        calc = (f"sum of lines {lines_sum:.2f} + tax {money(inv.tax):.2f} = {expected:.2f}; "
                f"invoice total {actual:.2f} (diff {diff:+.2f}, tolerance {tol:.2f})")
        return _result(rule, "pass" if ok else "fail", expected=expected, actual=actual,
                       difference=diff, calculation=calc,
                       evidence=[Evidence(doc_id=inv.doc_id, field="total", text=f"total {actual:.2f}")])


# --------------------------------------------------------------------------- uniqueness

class UniquenessTemplate(RuleTemplate):
    """Invoice number must not already be in the ledger for the same vendor."""
    name = "uniqueness"

    def check(self, rule: Rule, bundle: CaseBundle, contract: Contract | None) -> list[RuleResult]:
        inv = bundle.invoice
        key = (company(inv.vendor), invoice_no(inv.invoice_number))
        hit = next((e for e in bundle.ledger
                    if (company(e.vendor), invoice_no(e.invoice_number)) == key), None)
        inv_ev = Evidence(doc_id=inv.doc_id, field="invoice_number",
                          text=f"invoice {inv.invoice_number} from {inv.vendor}")
        if hit is None:
            return [_result(rule, "pass", expected="not in ledger", actual=inv.invoice_number,
                            calculation=f"{inv.invoice_number} not found among {len(bundle.ledger)} ledger entries",
                            evidence=[inv_ev])]
        return [_result(
            rule, "fail", expected="not in ledger", actual=inv.invoice_number,
            calculation=f"{inv.invoice_number} already processed on {hit.invoice_date.isoformat()}",
            evidence=[inv_ev, Evidence(doc_id="ledger", field="invoice_number",
                                       text=f"ledger: {hit.vendor} invoice {hit.invoice_number} "
                                            f"dated {hit.invoice_date.isoformat()}")],
        )]


# --------------------------------------------------------------------------- date_window

class DateWindowTemplate(RuleTemplate):
    """Invoice date must fall within the contract term (inclusive)."""
    name = "date_window"
    needs_contract = True

    def check(self, rule: Rule, bundle: CaseBundle, contract: Contract | None) -> list[RuleResult]:
        assert contract is not None
        inv = bundle.invoice
        start, end, d = contract.effective_from, contract.effective_to, inv.invoice_date
        ok = start <= d <= end
        window = f"{start.isoformat()} to {end.isoformat()}"
        return [_result(
            rule, "pass" if ok else "fail", expected=window, actual=d.isoformat(),
            calculation=f"invoice date {d.isoformat()} {'within' if ok else 'outside'} contract term {window}",
            evidence=[Evidence(doc_id=contract.doc_id, field="effective_from/effective_to", text=f"term {window}"),
                      Evidence(doc_id=inv.doc_id, field="invoice_date", text=f"invoice date {d.isoformat()}")],
        )]


# --------------------------------------------------------------------------- must_exist

class MustExistTemplate(RuleTemplate):
    """params.field on the invoice must be present and non-empty."""
    name = "must_exist"

    def check(self, rule: Rule, bundle: CaseBundle, contract: Contract | None) -> list[RuleResult]:
        field = rule.params.get("field", "")
        inv = bundle.invoice
        value = getattr(inv, field, None)
        ok = value is not None and str(value).strip() != ""
        return [_result(
            rule, "pass" if ok else "fail", expected=f"{field} present", actual=value,
            calculation=f"invoice.{field} = {value!r} -> {'present' if ok else 'missing'}",
            evidence=[Evidence(doc_id=inv.doc_id, field=field, text=f"{field}: {value!r}")],
        )]


# --------------------------------------------------------------------------- cross_doc_match

class CrossDocMatchTemplate(RuleTemplate):
    """Invoice vendor must match contract vendor (normalised)."""
    name = "cross_doc_match"
    needs_contract = True

    def check(self, rule: Rule, bundle: CaseBundle, contract: Contract | None) -> list[RuleResult]:
        assert contract is not None
        inv = bundle.invoice
        a, b = company(inv.vendor), company(contract.vendor)
        ok = a == b
        return [_result(
            rule, "pass" if ok else "fail", expected=contract.vendor, actual=inv.vendor,
            calculation=f"normalised '{a}' {'==' if ok else '!='} '{b}'",
            evidence=[Evidence(doc_id=contract.doc_id, field="vendor", text=f"contract vendor {contract.vendor}"),
                      Evidence(doc_id=inv.doc_id, field="vendor", text=f"invoice vendor {inv.vendor}")],
        )]


# --------------------------------------------------------------------------- lookup (stub)

class LookupTemplate(RuleTemplate):
    """Stub: invoice vendor must be in params.allowed (normalised)."""
    name = "lookup"

    def check(self, rule: Rule, bundle: CaseBundle, contract: Contract | None) -> list[RuleResult]:
        allowed = rule.params.get("allowed")
        if not allowed:
            # TODO: look up an external vendor master / approved list instead of inline params.
            return []
        inv = bundle.invoice
        names = {company(x) for x in allowed}
        ok = company(inv.vendor) in names
        return [_result(rule, "pass" if ok else "fail", expected=list(allowed), actual=inv.vendor,
                        calculation=f"'{company(inv.vendor)}' {'in' if ok else 'not in'} allowed list",
                        evidence=[Evidence(doc_id=inv.doc_id, field="vendor", text=f"vendor {inv.vendor}")])]


TEMPLATES: dict[str, RuleTemplate] = {
    t.name: t for t in (
        CompareTemplate(), ToleranceTemplate(), CalculationTemplate(), UniquenessTemplate(),
        DateWindowTemplate(), MustExistTemplate(), CrossDocMatchTemplate(), LookupTemplate(),
    )
}
