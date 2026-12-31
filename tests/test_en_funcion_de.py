"""El conjunto de soluciones en función de unas variables (Sección 12.3 del libro)."""
import itertools
import sympy
import pytest
from nacal import *
from nacal.nacal import TEXTOS_DE_SALIDA   # no se exporta

q = lambda a, b: fracc(a, b)


def segundo_ejemplo():
    A = Matrix([[1, 2, -1, 1], [-1, -2, 3, 5], [-1, -2, -1, -7]])
    return SEL(A, Vector([1, 5, -7]))


def test_problema_de_microeconomia():
    A = Matrix([[1, 0, -4, 0], [0, 1, 0, -3], [0, 0, 1, 1]])
    S = SEL(A, Vector([0, 0, 80]))
    E = S.en_funcion_de((1,))
    assert E.v == Vector([0, 240, 0, 80])
    assert E.S.base == Sistema([Vector([1, q(-3, 4), q(1, 4), q(-1, 4)])])
    assert E == S.eafin
    assert E.pasos == [[], [T([(q(-1, 4), 1), (-320, 1, 2)])]]
    assert S.en_funcion_de(1) == E and S.en_funcion_de([1]).v == E.v      # un índice o una lista
    assert S.en_funcion_de((4,)).pasos == [[], []]                        # ya lo estaba


def test_segundo_ejemplo_del_libro():
    S = segundo_ejemplo()
    E = S.en_funcion_de((1, 2))
    assert E.v == Vector([0, 0, 0, 1])
    assert E.S.base == Sistema([Vector([1, 0, q(3, 4), q(-1, 4)]), Vector([0, 1, q(3, 2), q(-1, 2)])])
    assert S.en_funcion_de((1, 4)).v == Vector([0, 2, 3, 0])
    assert S.en_funcion_de((1, 3)).S.base == Sistema([Vector([1, q(-1, 2), 0, 0]), Vector([0, q(2, 3), 1, q(-1, 3)])])
    assert isinstance(E, EAfin) and E.tex.count('xrightarrow') == len(E.pasos[1]) == 2


def test_coincide_con_las_formulas_de_la_proposicion():
    """N' = N (λ|N)^-1  y  s' = s - N'(λ|s), con cualquier orden de la lista"""
    S = segundo_ejemplo()
    N, s = Matrix(S.base), S.solP
    imposibles = []
    for l in itertools.permutations(range(1, 5), 2):
        if (l|N).es_singular():
            imposibles.append(l)
            with pytest.raises(ValueError, match='no se puede expresar'):
                S.en_funcion_de(l)
            continue
        E  = S.eafin.en_funcion_de(l)
        N1 = N * (l|N)**-1
        assert Matrix(E.S.base) == N1 and E.v == s - N1*(l|s)
        assert (l|N1) == I(2) and (l|E.v) == V0(2)
        assert E == S.eafin
        assert (Matrix(S.base).amplia(s).apila(Matrix([[0, 0, 1]])) & T(E.pasos[1])) \
            == N1.amplia(E.v).apila(Matrix([[0, 0, 1]]))
    assert imposibles == [(3, 4), (4, 3)]


def test_espacio_afin_cualquiera():
    """No hace falta que venga de un SEL, ni que el generador sea una base"""
    G = Sistema([Vector([0, 1, 0]), Vector([2, 1, 3]), Vector([2, 2, 3])])
    E = EAfin(G, Vector([1, 1, 1]))
    F = E.en_funcion_de((2, 3))
    assert F == E and ((2, 3)|Matrix(F.S.base)) == I(2) and ((2, 3)|F.v) == V0(2)
    with pytest.raises(ValueError, match='no se puede expresar'):
        E.en_funcion_de((1, 3))


def test_solucion_unica_y_sin_solucion():
    U = SEL(Matrix([[1, 2], [3, 4]]), Vector([5, 6]))
    E = U.en_funcion_de(())
    assert E == U.eafin and E.v == U.solP and E.pasos == [[], []]
    with pytest.raises(ValueError, match='tantas como parámetros'):
        U.en_funcion_de((1,))
    with pytest.raises(ValueError, match='no tiene solución'):
        SEL(Matrix([[1, 2], [2, 4]]), Vector([1, 3])).en_funcion_de((1,))


@pytest.mark.parametrize('lista', [(1, 1), (0, 2), (1, 5), (1.0, 2), ('x', 'y')])
def test_indices_incorrectos(lista):
    with pytest.raises(ValueError, match='enteros distintos entre 1 y 4'):
        segundo_ejemplo().en_funcion_de(lista)


def test_numero_de_indices():
    S = segundo_ejemplo()
    for lista in [(1,), (1, 2, 3), 3]:
        with pytest.raises(ValueError) as error:
            S.en_funcion_de(lista)
        assert str(error.value) == ('Hay que indicar 2 variables (tantas como parámetros) y se han indicado %d'
                                    % len(lista if isinstance(lista, tuple) else [lista]))


def test_espacio_afin_de_matrices():
    # desde la 0.5.68 funciona: las variables son las componentes, en el orden de vec
    E = EAfin(Sistema([Matrix([[1, 0], [0, 1]]), Matrix([[0, 1], [1, 0]])]), Matrix([[0, 1], [0, 0]]))
    F = E.en_funcion_de((1, 2))
    assert F == E and F.libres == (1, 2) and all(isinstance(g, Matrix) for g in F.S.sgen)
    assert F.S.sgen.lista == [Matrix([[1, 0], [0, 1]]), Matrix([[0, 1], [1, 0]])] and F.v == Matrix([[0, 1], [0, 0]])
    tex = E.EcDespejadas(libres=(1, 2))
    assert 'm_{12}&={}&1' in tex and 'm_{21}' in tex and 'm_{22}&={}&&&m_{11}' in tex
    assert 'A_{12}' in E.repre('A').EcDespejadas(libres=(1, 2))
    with pytest.raises(ValueError):
        E.en_funcion_de((1, 4))            # m_11 y m_22 no se pueden elegir libremente


def test_espacio_afin_de_polinomios():
    t = sympy.symbols('t')
    E = EAfin(Sistema([Polinomio(1 + t), Polinomio(t**2)]), Polinomio(t))
    F = E.en_funcion_de((1, 3))
    assert F == E and all(isinstance(g, Polinomio) for g in F.S.sgen) and isinstance(F.v, Polinomio)
    assert E.EcDespejadas(libres=(1, 3)) == 'v_{2}=1 + v_{1}'
    with pytest.raises(ValueError):
        E.en_funcion_de((1, 2))


def test_muestra_los_pasos_tambien_si_no_se_puede(monkeypatch):
    import nacal.nacal as modulo
    vistos = []
    monkeypatch.setattr(modulo, 'display', lambda objeto: vistos.append(objeto))
    monkeypatch.setattr(modulo, 'en_un_notebook', lambda: True)
    S = segundo_ejemplo()
    S.en_funcion_de((1, 2), 1)
    assert len(vistos) == 1
    with pytest.raises(ValueError):
        S.en_funcion_de((3, 4), rep=1)
    assert len(vistos) == 2


def test_mensajes_en_ingles():
    S = segundo_ejemplo()
    try:
        idioma('en')
        with pytest.raises(ValueError) as error:
            S.en_funcion_de((3, 4))
        assert str(error.value).startswith('The solution set cannot be expressed in terms of the variables (3, 4)')
        with pytest.raises(ValueError) as error:
            S.en_funcion_de((1,))
        assert str(error.value) == 'You must give 2 variables (as many as parameters) and 1 were given'
    finally:
        idioma('es')
    assert set(TEXTOS_DE_SALIDA['es']) == set(TEXTOS_DE_SALIDA['en'])


def test_el_error_lleva_la_eliminacion():
    a, b, c = Vector([-1, 1]), Vector([0, 1]), Vector([-1, 1])
    A = Matrix([c, b, a + c, a - b])
    S = SEL(A, A*Vector([-1, 0, 1, 1]))
    with pytest.raises(ValueError) as info:
        S.en_funcion_de((2, 4))
    assert 'xrightarrow' in info.value.tex or info.value.pasos == [[], []]
    assert info.value.pasos[0] == []
    with pytest.raises(ValueError) as info:
        S.EcDespejadas(libres=(2, 4))
    assert hasattr(info.value, 'tex')
