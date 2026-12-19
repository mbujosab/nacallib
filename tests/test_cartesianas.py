"""Clase Cartesianas: de las ecuaciones paramétricas a las cartesianas."""
import pytest
import sympy

import nacal.nacal as modulo
from nacal import (Cartesianas, EAfin, SubEspacio, Sistema, Vector, Matrix, Polinomio, T,
                   desarrollo, idioma, fracc)


N4 = Sistema([Vector([1, 2, 0, -2]), Vector([0, 0, 1, 3])])
S4 = Vector([0, 2, 0, 5])

# las tres rectas de los exámenes de 10/11 (generador, punto, ecuación)
RECTAS = [
    ([3, -2], [2, 2], '2 x + 3 y=10'),
    ([1,  1], [2, 4], '- x + y=2'),
    ([1, -2], [0, 1], '2 x + y=1'),
]


def test_ejemplo_del_libro():
    C = Cartesianas(N4, S4, resalta=False)
    assert C.tex == (
        r'\left[ \begin{array}{cccc}1&2&0&-2\\0&0&1&3\\ \hline\hline x&y&z&w\\ \hline 0&2&0&5\\ \end{array} \right]'
        r'\xrightarrow{\underset{\begin{subarray}{c} \left[\left(-2\right)\mathbf{1}+\mathbf{2} \right]'
        r'\\\left[\left(2\right)\mathbf{1}+\mathbf{4} \right]\end{subarray}}{\pmb{\tau}}}'
        r'\left[ \begin{array}{cccc}1&0&0&0\\0&0&1&3\\ \hline\hline x&- 2 x + y&z&2 x + w\\ \hline 0&2&0&5\\ \end{array} \right]'
        r'\xrightarrow{\underset{\begin{subarray}{c} \left[\left(-3\right)\mathbf{3}+\mathbf{4} \right]\end{subarray}}{\pmb{\tau}}}'
        r'\left[ \begin{array}{cccc}1&0&0&0\\0&0&1&0\\ \hline\hline x&- 2 x + y&z&2 x - 3 z + w\\ \hline 0&2&0&5\\ \end{array} \right]')
    assert C.ecuaciones == r'\left\{\begin{aligned}- 2 x + y&=2\\2 x - 3 z + w&=5\end{aligned}\right.'
    assert C.columnas_nulas == [2, 4]
    assert C.cart == Matrix([[-2, 1, 0, 0], [2, 0, -3, 1]]) and C.b == Vector([2, 5])


@pytest.mark.parametrize('n, s, ecuacion', RECTAS)
def test_rectas_de_los_examenes(n, s, ecuacion):
    C = Cartesianas(Sistema([Vector(n)]), Vector(s))
    assert C.ecuaciones == ecuacion
    assert C.cart*Vector(s) == C.b                       # el punto cumple la ecuación
    assert C.cart*(Vector(s) + 7*Vector(n)) == C.b       # y cualquier otro de la recta


def test_las_ecuaciones_son_las_de_EAfin():
    """La tabla es la eliminación con la que SubEspacio calcula cart"""
    for N, s in [(N4, S4), (Sistema([Vector([2, 1, 3]), Vector([0, 3, 1])]), Vector([1, 1, 1])),
                 (Sistema([Vector([1, 2, 3]), Vector([2, 4, 6]), Vector([0, 1, 1])]), Vector([1, 0, 0]))]:
        C, E = Cartesianas(N, s), EAfin(N, s, 1)
        assert C.cart == E.S.cart
        assert C.EcCartesianas() == E.EcCartesianas()
        assert C.EcCartesianas(vector='x') == E.EcCartesianas(vector='x')
        assert C.eafin == E and C.subespacio == E.S
        assert C.pasos == (~Matrix(N)).K().pasos


def test_resaltado():
    C = Cartesianas(N4, S4)
    ultimo = C.tex.trozos[-1]
    assert ultimo.count(r'{\color{red}{0}}') == 4           # dos columnas nulas de dos filas
    assert r'{\color{blue}{2 x - 3 z + w}}' in ultimo and r'{\color{blue}{5}}' in ultimo
    assert 'color' not in C.tex.trozos[0]                   # al principio no hay columnas nulas
    assert C.tex.trozos[2].count('color') == 4              # en el paso intermedio, solo la segunda

    D = Cartesianas(N4, S4, resalta=(r'\HLr', r'\HLa'))
    assert r'\HLr{0}' in D.tex and r'\HLa{- 2 x + y}' in D.tex and 'color' not in D.tex
    D = Cartesianas(N4, S4, resalta=(None, 'blue'))
    assert 'red' not in D.tex and D.tex.count(r'\color{blue}') == 6
    assert 'color' not in Cartesianas(N4, S4, resalta=False).tex
    for malo in ('blue', ('red',), ('red', 'blue', 'green'), ('red', 3), ('', 'blue')):
        with pytest.raises(ValueError):
            Cartesianas(N4, S4, resalta=malo)


def test_el_desarrollo_se_puede_recomponer():
    C = Cartesianas(N4, S4)
    assert C.tex.trozos == modulo.trozos_del_desarrollo(str(C.tex))
    assert desarrollo(C) == C.tex
    en_lineas = desarrollo(C, por_linea=2, ceros=False)
    assert en_lineas.count(r'\hline\hline') == 3 and en_lineas.count('[1ex]') == 1
    # los ceros se quitan por franjas: la doble raya cuenta como una sola marca de corte
    sin_ceros = desarrollo(Cartesianas(N4, S4, resalta=False), ceros=(3, None))
    assert r'\hline\hline x&y&z&w\\ \hline &2&&5\\' in sin_ceros and r'1&2&0&-2' in sin_ceros


def test_nombres_de_las_incognitas():
    v2, v5 = Sistema([Vector([1, 2])]), Sistema([Vector([1, 2, 3, 4, 5])])
    assert Cartesianas(v2).incognitas == ['x', 'y']
    assert Cartesianas(N4).incognitas == ['x', 'y', 'z', 'w']
    assert Cartesianas(v5).incognitas == ['x_{%d}' % i for i in range(1, 6)]
    assert Cartesianas(v2, variables='x').incognitas == ['x_{1}', 'x_{2}']
    assert Cartesianas(v2, variables=r'\alpha').incognitas == [r'\alpha_{1}', r'\alpha_{2}']
    assert Cartesianas(v2, variables='a, b').incognitas == ['a', 'b']
    assert Cartesianas(v2, variables=sympy.symbols('u v')).incognitas == ['u', 'v']
    assert Cartesianas(Sistema([Vector([0])]), variables='t').incognitas == ['t']
    assert Cartesianas(v2, variables='u v').ecuaciones == '- 2 u + v=0'
    with pytest.raises(ValueError, match='2 nombres'):
        Cartesianas(v2, variables='a b c')
    idioma('en')
    try:
        with pytest.raises(ValueError, match='2 names'):
            Cartesianas(v2, variables=['a'])
    finally:
        idioma('es')


def test_subespacios_y_casos_extremos():
    C = Cartesianas(Sistema([Vector([1, 2, 3]), Vector([2, 4, 6])]))
    assert C.b == Vector([0, 0]) and C.tex.count(r'\hline') == 4          # sin fila del punto
    assert C.ecuaciones == r'\left\{\begin{aligned}- 2 x + y&=0\\- 3 x + z&=0\end{aligned}\right.'
    assert C.cart == SubEspacio(Sistema([Vector([1, 2, 3])])).cart

    todo = Cartesianas(Sistema([Vector([1, 0]), Vector([0, 1])]), Vector([1, 1]))     # todo R^2
    assert todo.columnas_nulas == [] and todo.ecuaciones == '0=0'
    assert todo.cart == Matrix([[0, 0]]) and todo.b == Vector([0]) and 'xrightarrow' not in todo.tex

    punto = Cartesianas(Sistema([Vector([0, 0, 0])]), Vector([1, 2, 3]))             # un solo punto
    assert punto.ecuaciones == r'\left\{\begin{aligned}x&=1\\y&=2\\z&=3\end{aligned}\right.'
    assert punto.columnas_nulas == [1, 2, 3]


def test_otras_maneras_de_indicar_el_conjunto():
    E = EAfin(N4, S4, 1)
    assert Cartesianas(E).tex == Cartesianas(N4, S4).tex
    assert Cartesianas(E.S).tex == Cartesianas(N4).tex
    assert Cartesianas(Matrix(N4), S4).tex == Cartesianas(N4, S4).tex     # las columnas son los generadores
    for malo in (lambda: Cartesianas(E, S4), lambda: Cartesianas(Sistema([])), lambda: Cartesianas([[1, 2]]),
                 lambda: Cartesianas(Sistema([Vector([1, 2])]), Vector([1, 2, 3])),
                 lambda: Cartesianas(Sistema([Vector([1, 2]), Matrix([[1, 2]])]))):
        with pytest.raises(ValueError):
            malo()


def test_matrices():
    G = Sistema([Matrix([[1, 0], [0, 1]]), Matrix([[0, 1], [1, 0]])])
    P = Matrix([[1, 2], [3, 4]])
    C = Cartesianas(G, P)
    assert C.incognitas == ['x_{11}', 'x_{21}', 'x_{12}', 'x_{22}']               # como en vec
    assert C.cart == EAfin(G, P, 1).S.cart and C.b == C.cart*P.vec()
    assert C.EcCartesianas() == EAfin(G, P, 1).EcCartesianas()
    assert Cartesianas(G, P, variables='m').incognitas == ['m_{11}', 'm_{21}', 'm_{12}', 'm_{22}']
    D = Cartesianas(G, P, variables='a b c d')                                    # nombres dados por filas
    assert D.incognitas == ['a', 'c', 'b', 'd']
    assert D.ecuaciones == r'\left\{\begin{aligned}- c + b&=-1\\- a + d&=3\end{aligned}\right.'


def test_polinomios():
    x = sympy.symbols('x')
    C = Cartesianas(Sistema([Polinomio(1 + x), Polinomio(x + x**2)]), Polinomio(x**3))
    assert C.incognitas == ['a_{0}', 'a_{1}', 'a_{2}', 'a_{3}']
    assert C.ecuaciones == r'\left\{\begin{aligned}a_{0} - a_{1} + a_{2}&=0\\a_{3}&=1\end{aligned}\right.'
    assert C.cart == Matrix([[1, -1, 1, 0], [0, 0, 0, 1]]) and C.b == Vector([0, 1])
    assert C.eafin == EAfin(Sistema([Vector([1, 1, 0, 0]), Vector([0, 1, 1, 0])]), Vector([0, 0, 0, 1]), 1)


def test_coeficientes_simbolicos_y_fracciones():
    a = sympy.symbols('a')
    C = Cartesianas(Sistema([Vector([1, 1 - a, 3])]), Vector([1, 1, 1]))
    assert C.ecuaciones == r'\left\{\begin{aligned}\left(a - 1\right) x + y&=a\\- 3 x + z&=-2\end{aligned}\right.'
    C = Cartesianas(Sistema([Vector([1, a, 3])]), Vector([1, 1, 1]), sust=[(a, 2)])
    assert C.ecuaciones == r'\left\{\begin{aligned}- 2 x + y&=-1\\- 3 x + z&=-2\end{aligned}\right.'

    combinacion = modulo.combinacion_tex
    assert combinacion([0, 0], ['x', 'y']) == '0'
    assert combinacion([1, -1, 0, fracc(-3, 2)], ['x', 'y', 'z', 'w']) == r'x - y - \frac{3}{2} w'
    assert combinacion([-a, a/2], ['x', 'y']) == r'- a x + \frac{a}{2} y'


def test_repr_y_latex():
    C = Cartesianas(Sistema([Vector([3, -2])]), Vector([2, 2]))
    assert repr(C) == '{ v | Matrix([Vector([2]), Vector([3])])*v == Vector([10]) }'
    assert C.latex() == C.EcCartesianas() and C.latex() in C._repr_html_()


def test_una_marca_de_corte_doble_es_una_sola_marca():
    """El retoque de un sistema ya escrito admite la doble raya"""
    tex = r'\left[ \begin{array}{cc}1&0\\ \hline\hline 0&1\\ \hline 0&2\\ \end{array} \right]'
    _, filas, _ = modulo.componentes_del_tex(tex)
    assert [f[0] for f in filas] == ['', r' \hline\hline ', r' \hline ']
    assert modulo.retoca_tex(tex, ceros=(2, None)) == tex.replace(r'\hline\hline 0&1', r'\hline\hline &1')
    assert modulo.retoca_tex(tex, resalta={'blue': (3, 1)}) == tex.replace(r'\hline 0&2', r'\hline {\color{blue}{0}}&2')
