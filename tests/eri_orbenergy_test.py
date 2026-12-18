from adcgen.eri_orbenergy import EriOrbenergy
from adcgen.expression import ExprContainer, import_from_sympy_latex

from sympy import S, cancel


def _build(num: str, brackets: list[str], eri: str, target: str
           ) -> ExprContainer:
    def imp(latex: str):
        return import_from_sympy_latex(latex, convert_default_names=True)

    expr = imp(num) * imp(eri)
    for bracket in brackets:
        expr /= imp(bracket).inner
    expr.make_real()
    expr.set_target_idx(target)
    return expr


def _is_equal(expr: ExprContainer, other: ExprContainer) -> bool:
    return cancel(expr.inner - other.inner) is S.Zero


class TestCancelOrbEnergyFrac:
    def test_num_sum_of_brackets(self):
        # num = D1 + D2, but the indices of the longer bracket D4 also all
        # occur in the numerator. Cancelling D4 first leaves e_b - e_j.
        # (from the 4th order ph/pphh MVP)
        expr = _build(
            num=(r"{e_{b}} + {e_{c}} + {e_{d}} + {e_{e}} - {e_{j}} - {e_{k}}"
                 r" - {e_{l}} - {e_{m}}"),
            brackets=[
                r"{e_{b}} + {e_{c}} - {e_{j}} - {e_{k}}",
                r"{e_{d}} + {e_{e}} - {e_{l}} - {e_{m}}",
                r"{e_{d}} + {e_{e}} - {e_{m}} - {e_{n}}",
                r"{e_{c}} + {e_{d}} + {e_{e}} - {e_{k}} - {e_{l}} - {e_{m}}",
            ],
            eri=(r"{Y^{ab}_{ij}} {V^{jk}_{bc}} {V^{kl}_{nc}} {V^{lm}_{de}}"
                 r" {V^{mn}_{de}}"),
            target="ia"
        )
        res = EriOrbenergy(expr).cancel_orb_energy_frac()
        assert len(res) == 2
        assert all(EriOrbenergy(t).num.inner.is_number for t in res.terms)
        assert _is_equal(res, expr)

    def test_partial_cancellation_keeps_remainder(self):
        # num = D1 + e_k - e_c: D2 can not be cancelled
        expr = _build(
            num=r"{e_{i}} + {e_{j}} + {e_{k}} - {e_{a}} - {e_{b}} - {e_{c}}",
            brackets=[r"{e_{i}} + {e_{j}} - {e_{a}} - {e_{b}}",
                      r"{e_{k}} + {e_{l}} - {e_{c}} - {e_{d}}"],
            eri=r"{V^{ij}_{ab}} {V^{ab}_{kl}} {V^{kl}_{cd}} {V^{cd}_{ij}}",
            target=""
        )
        res = EriOrbenergy(expr).cancel_orb_energy_frac()
        assert _is_equal(res, expr)
