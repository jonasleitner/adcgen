from adcgen.expression import import_from_sympy_latex


class TestOrder:
    def test_exponent(self):
        # the exponent of an object has to be taken into account
        cases = {
            r"{V^{ij}_{ab}}": 1,
            r"{V^{ij}_{ab}}^{2}": 2,
            r"{t1^{ab}_{ij}}^{2}": 2,
            r"{t2^{ab}_{ij}}^{2} {V^{kl}_{cd}}": 5,
            r"{t2eri1^{ij}_{ka}}^{2}": 4,
        }
        for latex, order in cases.items():
            expr = import_from_sympy_latex(latex, convert_default_names=True)
            assert expr.terms[0].order == order, latex
