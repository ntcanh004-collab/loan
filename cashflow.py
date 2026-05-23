"""
Cashflow calculation engine for Loan Management Tool.

Supports:
- Simple interest, Actual/365 day convention
- Periodic principal repayment (equal principal each period)
- Grace period with annuity (PMT) after grace ends
- Multiple rate changes with effective dates (mid-period splits)
- Early repayment (truncates schedule, prorates last period)

All monetary amounts are VND (integer, no decimals). Rates are annual %, float.

Python 3.9+ compatible.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from typing import List, Optional, Tuple
from dateutil.relativedelta import relativedelta


# --- Data classes ---------------------------------------------------------

@dataclass
class RateRecord:
    """A rate record with effective date. The first record's effective_date == loan.start_date."""
    effective_date: date
    rate1: float  # annual %, e.g. 5.5 means 5.5%
    rate2: float
    frequency: str  # 'monthly' | 'quarterly' | 'yearly' | 'other'
    custom_days: Optional[int] = None  # used when frequency == 'other'
    yearly_payment_month: Optional[int] = None  # 1-12; when set with frequency='yearly', align period ends to that calendar month

    @property
    def total_rate(self) -> float:
        return self.rate1 + self.rate2

    @property
    def rate_decimal(self) -> float:
        """Annual rate as decimal, e.g. 0.055"""
        return self.total_rate / 100.0


@dataclass
class Loan:
    code: str
    start_date: date
    term_years: float
    amount: int  # VND
    loan_type: str  # 'CTV1'|'CTV2'|'CTV3'|'Normal'
    repayment_method: str  # 'periodic' | 'grace'
    grace_years: int = 0
    interest_payment_day: int = 1  # 1..31
    early_repay_enabled: bool = False
    early_repay_date: Optional[date] = None
    name: str = ""
    payment_date_convention: str = 'following'  # 'preceding' | 'following' — weekend adjustment
    principal_start_mode: str = 'auto'  # 'auto' | 'custom' | 'previous_period'
    principal_start_date: Optional[date] = None  # used when mode=='custom'

    @property
    def maturity_date(self) -> date:
        """Maturity = start + term_years * 365 days."""
        days = int(round(self.term_years * 365))
        return self.start_date + timedelta(days=days)

    @property
    def effective_end_date(self) -> date:
        """Effective end = early repay date if set, else maturity."""
        if self.early_repay_enabled and self.early_repay_date:
            return self.early_repay_date
        return self.maturity_date


@dataclass
class CashflowRow:
    period_num: int
    period_start: date
    period_end: date
    days: int
    opening_balance: int
    rate1: float
    rate2: float
    interest: int
    principal_paid: int
    total_payment: int
    closing_balance: int
    payment_date: date
    note: str = ""
    penalty: int = 0

    @property
    def total_rate(self) -> float:
        return self.rate1 + self.rate2


@dataclass
class PartialPayment:
    """A partial principal prepayment on a specific date, with an optional flat penalty rate.
    Penalty fee = amount × penalty_rate / 100 (flat, not annualised)."""
    date: date
    amount: int  # VND of principal to repay on that date
    penalty_rate: float = 0.0  # % applied flat on amount

    @property
    def penalty_amount(self) -> int:
        return int(round(self.amount * (self.penalty_rate or 0) / 100.0))


# --- Helper functions ------------------------------------------------------

def round_vnd(value: float) -> int:
    """Round to nearest VND (no decimals), half up."""
    return int(Decimal(str(value)).quantize(Decimal('1'), rounding=ROUND_HALF_UP))


def next_yearly_fixed(d: date, month: int, day: int) -> date:
    """Next date strictly after d that falls on (month, day).
    Clamps day to 1..28 to avoid month-end edge cases (matches interest_payment_day validation)."""
    safe_day = max(1, min(day, 28))
    safe_month = max(1, min(month, 12))
    candidate = date(d.year, safe_month, safe_day)
    if candidate <= d:
        candidate = date(d.year + 1, safe_month, safe_day)
    return candidate


def _last_day_of_month(d: date) -> int:
    return (d.replace(day=1) + relativedelta(months=1) - timedelta(days=1)).day


def period_advance(d: date, frequency: str, custom_days: Optional[int] = None,
                   payment_day: Optional[int] = None) -> date:
    """Advance date by one period. If payment_day is provided (1-31), the resulting
    date is snapped to that day of the target month (clamped to last-day-of-month
    when the target month has fewer days). Does not apply to 'other' frequency."""
    if frequency == 'other':
        if not custom_days or custom_days <= 0:
            raise ValueError("custom_days required for 'other' frequency")
        return d + timedelta(days=custom_days)
    if frequency == 'monthly':
        candidate = d + relativedelta(months=1)
    elif frequency == 'quarterly':
        candidate = d + relativedelta(months=3)
    elif frequency == 'yearly':
        candidate = d + relativedelta(years=1)
    else:
        raise ValueError(f"Unknown frequency: {frequency}")
    if payment_day:
        safe_day = max(1, min(payment_day, _last_day_of_month(candidate)))
        candidate = candidate.replace(day=safe_day)
    return candidate


def periods_per_year(frequency: str, custom_days: Optional[int] = None) -> float:
    if frequency == 'monthly':
        return 12.0
    if frequency == 'quarterly':
        return 4.0
    if frequency == 'yearly':
        return 1.0
    if frequency == 'other':
        return 365.0 / custom_days
    raise ValueError(f"Unknown frequency: {frequency}")


def get_rate_at(rate_records: List[RateRecord], d: date) -> RateRecord:
    """Get the rate record in effect on date d. Requires rate_records sorted by effective_date."""
    applicable = None
    for r in rate_records:
        if r.effective_date <= d:
            applicable = r
        else:
            break
    if applicable is None:
        # Fallback to first record
        return rate_records[0]
    return applicable


def days_between(d1: date, d2: date) -> int:
    return (d2 - d1).days


def compute_interest(opening_balance: int, rate_percent: float, days: int) -> float:
    """Interest = opening × rate% × days / 365 (simple interest, Actual/365)."""
    return opening_balance * (rate_percent / 100.0) * days / 365.0


def annuity_pmt(principal: float, rate_per_period: float, n_periods: int) -> float:
    """PMT formula: P * r / (1 - (1+r)^-n). If r == 0, returns P/n."""
    if n_periods <= 0:
        return 0.0
    if rate_per_period == 0:
        return principal / n_periods
    return principal * rate_per_period / (1 - (1 + rate_per_period) ** (-n_periods))


def _shift_to_business_day(d: date, convention: str = 'following') -> date:
    """Shift d off weekends per the chosen convention. Holidays not handled."""
    if convention == 'preceding':
        while d.weekday() >= 5:  # Sat=5, Sun=6
            d -= timedelta(days=1)
    else:  # 'following' (default)
        while d.weekday() >= 5:
            d += timedelta(days=1)
    return d


def compute_payment_date(period_end: date, payment_day: int,
                         convention: str = 'following') -> date:
    """Compute scheduled payment date: payment_day (1-31) of the month that contains
    period_end (or the following month if period_end has already passed that day).
    Clamps to the last valid day of the target month, then shifts off weekends per
    the convention ('preceding' or 'following' business day)."""
    safe_this = min(payment_day, _last_day_of_month(period_end))
    if period_end.day <= safe_this:
        candidate = period_end.replace(day=safe_this)
    else:
        nxt = period_end + relativedelta(months=1)
        safe_nxt = min(payment_day, _last_day_of_month(nxt))
        candidate = nxt.replace(day=safe_nxt)
    return _shift_to_business_day(candidate, convention)


# --- Main engine -----------------------------------------------------------

def generate_cashflow(loan: Loan, rate_records: List[RateRecord],
                      partial_payments: Optional[List[PartialPayment]] = None) -> List[CashflowRow]:
    """
    Generate cashflow rows for a loan.

    Algorithm:
    1. Sort rate_records by effective_date.
    2. Build period boundaries using each period's applicable frequency.
    3. For each period, split at rate-change dates to produce sub-rows if needed.
    4. Compute principal based on repayment_method:
       - periodic: principal_per_period = amount / total_periods (same every period)
       - grace: 0 during grace, annuity after
    5. Apply early repayment: truncate at early_repay_date, prorate last period,
       and pay off remaining principal fully on that date.
    """
    if not rate_records:
        raise ValueError("At least one rate record (initial) is required")

    # Sort rate records by effective date
    rates = sorted(rate_records, key=lambda r: r.effective_date)
    if rates[0].effective_date > loan.start_date:
        raise ValueError("First rate record's effective_date must be <= loan start_date")

    end_date = loan.effective_end_date
    rows: List[CashflowRow] = []

    # Step 1: Build the "natural" period boundaries up to MATURITY (not effective_end).
    # This keeps periodic principal amounts stable regardless of early repayment
    # (per PRD US-4.4: periods up to early-repay date are kept on their original schedule,
    # and remaining principal is paid in full on the early-repay date).
    natural_boundaries: List[date] = [loan.start_date]
    cur = loan.start_date
    safety = 0
    while cur < loan.maturity_date and safety < 2000:
        r = get_rate_at(rates, cur)
        nxt = period_advance(cur, r.frequency, r.custom_days,
                             payment_day=loan.interest_payment_day)
        if nxt > loan.maturity_date:
            nxt = loan.maturity_date
        natural_boundaries.append(nxt)
        cur = nxt
        safety += 1
    if natural_boundaries[-1] != loan.maturity_date:
        natural_boundaries.append(loan.maturity_date)
    natural_boundaries = sorted(set(natural_boundaries))

    # Total periods across the full term — used for periodic principal amount.
    total_periods = len(natural_boundaries) - 1

    # Apply early-repay truncation: drop any natural boundary after early_repay_date,
    # and inject early_repay_date as the final boundary.
    if loan.early_repay_enabled and loan.early_repay_date and loan.early_repay_date < loan.maturity_date:
        boundaries = [b for b in natural_boundaries if b < loan.early_repay_date]
        boundaries.append(loan.early_repay_date)
    else:
        boundaries = list(natural_boundaries)

    # Partial repayments — inject each partial date as a period boundary so interest
    # accrues up to that date and the partial principal is applied on that row.
    partial_payments = partial_payments or []
    partial_by_date = {}
    for pp in sorted(partial_payments, key=lambda p: p.date):
        if loan.start_date < pp.date <= boundaries[-1]:
            partial_by_date[pp.date] = pp
    for pd in partial_by_date:
        if pd not in boundaries:
            boundaries.append(pd)
    boundaries = sorted(set(boundaries))

    natural_boundaries = sorted(set(natural_boundaries))
    natural_boundary_set = set(natural_boundaries)

    

    def _remaining_natural_payments(end_date: date, is_partial_date: bool) -> int:
        if is_partial_date:
            return sum(1 for nb in natural_boundaries[1:] if nb > end_date)
        return sum(1 for nb in natural_boundaries[1:] if nb >= end_date)

    # Compute periodic principal per natural period
    # For 'periodic' method: principal_per_period is recalculated after each partial
    # payment using remaining principal divided by remaining natural payments.
    # For 'grace' method: grace periods pay 0 principal, post-grace uses annuity

    # Determine grace-end date if grace method
    grace_end_date: Optional[date] = None
    grace_mode = 'auto'
    if loan.repayment_method == 'grace' and loan.grace_years > 0:
        default_grace_end = loan.start_date + relativedelta(years=loan.grace_years)
        grace_mode = (loan.principal_start_mode or 'auto').lower()
        if grace_mode == 'custom' and loan.principal_start_date:
            grace_end_date = loan.principal_start_date
            # Inject as boundary so this date is the start of the first post-grace period.
            if loan.start_date < grace_end_date < boundaries[-1] and grace_end_date not in boundaries:
                boundaries.append(grace_end_date)
                boundaries = sorted(set(boundaries))
        elif grace_mode == 'previous_period':
            # The largest natural boundary that is < default_grace_end becomes the
            # period_start of the first principal-paying period; pay_date for that
            # row is overridden below to equal that period_start.
            less = [b for b in natural_boundaries if b < default_grace_end]
            grace_end_date = less[-1] if less else default_grace_end
        else:
            grace_end_date = default_grace_end
            grace_mode = 'auto'

    # Count natural-periods that are fully post-grace
    post_grace_period_count = 0
    if grace_end_date:
        for i in range(len(boundaries) - 1):
            if boundaries[i] >= grace_end_date:
                post_grace_period_count += 1

    # Compute annuity PMT at grace end (uses rate at grace_end_date and its frequency)
    # This is simplification: annuity assumes constant rate post-grace. If rate changes
    # post-grace, recompute PMT at each rate-change date (but for v1 keep it simple:
    # recompute at start of each post-grace natural period).

    # Precompute per-period index for each natural period
    # We'll iterate and compute as we go.
    opening = float(loan.amount)
    period_num = 0

    # For early repayment: we'll detect when we're in the final period
    total_partial_paid = 0
    # Track the next partial repayment index
    partial_dates = sorted(partial_by_date.keys())
    next_partial_idx = 0
    # For each period, determine if we are before, at, or after a partial repayment
    post_partial_info = None  # (start_idx, even, remainder, periods_left)
    for i in range(len(boundaries) - 1):
        p_start = boundaries[i]
        p_end = boundaries[i + 1]
        if p_end <= p_start:
            continue
        split_dates = [r.effective_date for r in rates if p_start < r.effective_date < p_end]
        sub_boundaries = [p_start] + split_dates + [p_end]
        sub_boundaries = sorted(set(sub_boundaries))
        
        principal_this_period = 0.0
        period_penalty = 0
        is_last_period = (i == len(boundaries) - 2)
        is_early_truncated = (
            loan.early_repay_enabled and loan.early_repay_date is not None and p_end == loan.early_repay_date)
        is_partial = (p_end in partial_by_date) and not is_early_truncated

        # If this is a partial repayment period
        if is_partial:
            partial = partial_by_date[p_end]
            principal_this_period = min(float(partial.amount), opening)
            period_penalty = int(round(principal_this_period * (partial.penalty_rate or 0) / 100.0))
            total_partial_paid += principal_this_period
            # Setup post-partial info for the next periods
            # periods remaining AFTER this partial period: total_periods - (i+1)
            periods_left = (len(boundaries) - 1) - (i + 1)
            if periods_left > 0:
                # Remaining principal after applying this partial = opening - principal_this_period
                remain = opening - principal_this_period
                even = round_vnd(remain / periods_left)
                remainder = int(remain - even * (periods_left - 1))
                post_partial_info = {
                    'start_idx': i + 1,
                    'even': even,
                    'remainder': remainder,
                    'periods_left': periods_left,
                }
                
            else:
                post_partial_info = None
        # If after a partial repayment, use the new principal schedule
        elif loan.repayment_method == 'periodic' and post_partial_info and i >= post_partial_info['start_idx']:
            idx_in_block = i - post_partial_info['start_idx']
            if idx_in_block < post_partial_info['periods_left'] - 1:
                principal_this_period = post_partial_info['even']
            else:
                principal_this_period = post_partial_info['remainder']
        elif loan.repayment_method == 'periodic':
            if is_early_truncated:
                principal_this_period = opening
            else:
                remaining_payments = _remaining_natural_payments(p_end, is_partial_date=False)
                principal_this_period = opening / remaining_payments if remaining_payments > 0 else opening
                if is_last_period:
                    principal_this_period = opening
        elif loan.repayment_method == 'grace':
            if is_early_truncated:
                principal_this_period = opening
            elif grace_end_date and p_start < grace_end_date:
                principal_this_period = 0
            else:
                total_post_grace_periods = sum(1 for nb in natural_boundaries[:-1] if nb >= grace_end_date)
                if total_post_grace_periods <= 0:
                    principal_this_period = opening
                else:
                    principal_this_period = loan.amount / total_post_grace_periods
                if is_last_period:
                    principal_this_period = opening

        principal_this_period = max(0, min(principal_this_period, opening))

        # Compute interest for each sub-row
        total_interest_this_period = 0.0
        sub_row_data = []  # (sub_start, sub_end, days, rate_rec, interest_val)
        for j in range(len(sub_boundaries) - 1):
            s_start = sub_boundaries[j]
            s_end = sub_boundaries[j + 1]
            s_days = days_between(s_start, s_end)
            if s_days <= 0:
                continue
            # Rate applicable in this sub-range: get rate at s_start
            r_sub = get_rate_at(rates, s_start)
            sub_interest = compute_interest(int(round(opening)), r_sub.total_rate, s_days)
            total_interest_this_period += sub_interest
            sub_row_data.append((s_start, s_end, s_days, r_sub, sub_interest))

        # Now emit sub-rows. Principal is paid at the END of the natural period, so:
        # - All sub-rows except last: principal=0, interest=sub_interest
        # - Last sub-row: principal=principal_this_period, interest=sub_interest
        for k, (s_start, s_end, s_days, r_sub, sub_interest) in enumerate(sub_row_data):
            is_last_sub = (k == len(sub_row_data) - 1)
            interest_rounded = round_vnd(sub_interest)
            if is_last_sub:
                principal_r = round_vnd(principal_this_period)
            else:
                principal_r = 0

            closing = opening - principal_r if is_last_sub else opening
            period_num += 1

            note_parts = []
            if loan.repayment_method == 'grace' and grace_end_date and s_start < grace_end_date:
                note_parts.append("Grace period")
            if len(sub_row_data) > 1:
                note_parts.append("Rate change mid-period")
            if is_early_truncated and is_last_sub:
                note_parts.append("Early repayment — full principal paid")
            if is_partial and is_last_sub:
                note_parts.append(f"Partial prepayment {partial_by_date[p_end].amount:,} VND")
            if is_last_period and is_last_sub and not is_early_truncated and not is_partial:
                note_parts.append("Final period")

            row_penalty = period_penalty if is_last_sub else 0
            # For grace modes 'previous_period' / 'custom', the FIRST post-grace row
            # has its pay_date set to the period_start (= grace_end_date) instead of
            # period_end — i.e. principal is recorded on the day grace ends rather
            # than at the end of the first principal period.
            is_first_post_grace_row = (
                grace_mode in ('previous_period', 'custom')
                and grace_end_date is not None
                and is_last_sub
                and p_start == grace_end_date
                and principal_r > 0
            )
            if is_first_post_grace_row:
                pay_date = _shift_to_business_day(grace_end_date, loan.payment_date_convention)
            else:
                pay_date = compute_payment_date(s_end, loan.interest_payment_day, loan.payment_date_convention)
            row = CashflowRow(
                period_num=period_num,
                period_start=s_start,
                period_end=s_end,
                days=s_days,
                opening_balance=int(round(opening)),
                rate1=r_sub.rate1,
                rate2=r_sub.rate2,
                interest=interest_rounded,
                principal_paid=principal_r,
                total_payment=interest_rounded + principal_r + row_penalty,
                closing_balance=int(round(closing)),
                payment_date=pay_date,
                note="; ".join(note_parts),
                penalty=row_penalty,
            )
            rows.append(row)
            if is_last_sub:
                opening = closing

        if is_early_truncated:
            break
        # If the loan has been fully repaid via partial payments, stop emitting zero rows.
        if opening <= 0:
            break

    return rows


def summary_for_loan(rows: List[CashflowRow]) -> dict:
    """Aggregate: total interest, total principal, total payment, avg rate (weighted)."""
    if not rows:
        return {
            'total_interest': 0,
            'total_principal': 0,
            'total_payment': 0,
            'weighted_avg_rate': 0.0,
            'start': None,
            'end': None,
        }
    total_interest = sum(r.interest for r in rows)
    total_principal = sum(r.principal_paid for r in rows)
    total_payment = total_interest + total_principal
    # Weighted avg rate by opening * days
    numerator = sum(r.opening_balance * r.total_rate * r.days for r in rows)
    denominator = sum(r.opening_balance * r.days for r in rows)
    avg_rate = numerator / denominator if denominator > 0 else 0.0
    return {
        'total_interest': total_interest,
        'total_principal': total_principal,
        'total_payment': total_payment,
        'weighted_avg_rate': round(avg_rate, 4),
        'start': rows[0].period_start,
        'end': rows[-1].period_end,
    }


def annual_aggregate(all_loans_with_rows: List[Tuple[Loan, List[CashflowRow]]]) -> List[dict]:
    """Aggregate all loans' cashflows by calendar year of payment_date.

    Returns list of dicts: {year, total_principal, total_interest, total_interest1,
                            total_interest2, total_payment, weighted_avg_rate, num_loans}.
    interest1 / interest2 are the rate1- and rate2-derived components computed from
    each row's opening_balance × rate_n% × days / 365 (same formula as engine)."""
    by_year = {}
    for loan, rows in all_loans_with_rows:
        for r in rows:
            y = r.payment_date.year
            if y not in by_year:
                by_year[y] = {
                    'year': y,
                    'total_principal': 0,
                    'total_interest': 0,
                    'total_interest1': 0,
                    'total_interest2': 0,
                    'total_payment': 0,
                    '_weighted_num': 0.0,
                    '_weighted_den': 0.0,
                    'loans': set(),
                }
            int1 = int(round(r.opening_balance * r.rate1 / 100.0 * r.days / 365.0))
            int2 = int(round(r.opening_balance * r.rate2 / 100.0 * r.days / 365.0))
            by_year[y]['total_principal'] += r.principal_paid
            by_year[y]['total_interest'] += r.interest
            by_year[y]['total_interest1'] += int1
            by_year[y]['total_interest2'] += int2
            by_year[y]['total_payment'] += r.total_payment
            by_year[y]['_weighted_num'] += r.opening_balance * r.total_rate * r.days
            by_year[y]['_weighted_den'] += r.opening_balance * r.days
            by_year[y]['loans'].add(loan.code)

    out = []
    for y in sorted(by_year):
        rec = by_year[y]
        avg = rec['_weighted_num'] / rec['_weighted_den'] if rec['_weighted_den'] > 0 else 0
        out.append({
            'year': y,
            'total_principal': rec['total_principal'],
            'total_interest': rec['total_interest'],
            'total_interest1': rec['total_interest1'],
            'total_interest2': rec['total_interest2'],
            'total_payment': rec['total_payment'],
            'weighted_avg_rate': round(avg, 4),
            'num_loans': len(rec['loans']),
        })
    return out
