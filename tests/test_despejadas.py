"""EcDespejadas: las variables dependientes despejadas en función de las libres (0.5.33)."""
import pytest
import sympy
from nacal import *
from nacal.nacal import celdas_de_sumandos, combinacion_tex

A = Matrix([[1, 2, 4], [0, 1, 3], [1, 3, 7], [2, 2, 2]])   # 23/24 E, ejercicio 4
E = EAfin(Sistema([Vector([-4, 3, -1, 1])]), Vector([320, 0, 80, 0]), 1)


def test_ejemplo_del_encargo():
    tex = r'\left\{\begin{alignedat}{4}b_{3}&={}&&&b_{1}&{}+{}&b_{2}\\b_{4}&={}&&&2 b_{1}&{}-{}&2 b_{2}\end{alignedat}\right.'
    F = EAfin(SubEspacio(A.sis()), V0(4), 1).en_funcion_de((1, 2))
    assert F.libres == (1, 2)
    assert F.EcDespejadas(incognitas='b') == tex
    assert SubEspacio(A.sis()).EcDespejadas(libres=(1, 2), incognitas='b') == tex
    # el orden de la lista no importa: las libres se escriben por su índice
    assert SubEspacio(A.sis()).EcDespejadas(libres=(2, 1), incognitas='b') == tex

def test_termino_independiente_y_con_libres():
    assert E.EcDespejadas(libres=4, incognitas='x y z w') == \
        r'\left\{\begin{alignedat}{3}x&={}&320&{}-{}&4 w\\y&={}&&&3 w\\z&={}&80&{}-{}&w\end{alignedat}\right.'
    assert E.EcDespejadas(libres=4, incognitas='x y z w', con_libres=True).endswith(r'\\w&={}&&&w\end{alignedat}\right.')
    tex = SubEspacio(A.sis()).EcDespejadas(libres=(1, 2), incognitas='b', con_libres=True)
    assert tex.startswith(r'\left\{\begin{alignedat}{4}b_{1}&={}&&&b_{1}&&\\b_{2}&={}&&&&&b_{2}\\')

def test_nombres_por_defecto_y_una_sola_linea():
    S = EAfin(Sistema([Vector([1, 0, 2])]), Vector([0, 0, 1]))
    assert S.EcDespejadas(libres=1, incognitas='x').startswith(r'\left\{\begin{alignedat}{3}x_{2}&={}&')
    plano = EAfin(Sistema([Vector([1, 0, 1]), Vector([0, 1, -1])]), Vector([0, 0, 5]), 1)
    assert plano.EcDespejadas(libres=(1, 2)) == 'v_{3}=5 + v_{1} - v_{2}'
    assert plano.EcDespejadas(libres=(1, 2), incognitas='x y z') == 'z=5 + x - y'

def test_dependiente_constante_y_simbolos():
    P = EAfin(Sistema([Vector([1, 0, 0])]), Vector([0, -3, 0]))
    assert P.EcDespejadas(libres=1) == r'\left\{\begin{alignedat}{3}v_{2}&={}&- 3&&\\v_{3}&={}&0&&\end{alignedat}\right.'
    a = sympy.Symbol('alpha')
    tex = EAfin(Sistema([Vector([1, a, 0])]), Vector([0, a + 1, 2])).EcDespejadas(libres=1)
    assert r'v_{2}&={}&\alpha + 1&{}+{}&\alpha v_{1}' in tex

def test_SEL():
    S = SEL(Matrix([[1, 0, -4, 0], [0, 1, 0, -3], [0, 0, 1, 1]]), Vector([0, 0, 80]))
    assert S.EcDespejadas(libres=(1,)) == S.en_funcion_de((1,)).EcDespejadas()
    with pytest.raises(ValueError):
        SEL(Matrix([[1, 1], [1, 1]]), Vector([1, 2])).EcDespejadas(libres=(1,))

def test_errores():
    with pytest.raises(ValueError, match='Hay que indicar las variables libres'):
        E.EcDespejadas()
    with pytest.raises(ValueError, match='Todas las variables son libres'):
        EAfin(Sistema([Vector([1, 0]), Vector([0, 1])]), V0(2)).EcDespejadas(libres=(1, 2))
    # con con_libres=True sí se escriben
    assert EAfin(Sistema([Vector([1, 0]), Vector([0, 1])]), V0(2)).EcDespejadas(libres=(1, 2), con_libres=True)
    with pytest.raises(ValueError):           # las de en_funcion_de
        E.EcDespejadas(libres=(1, 2))
    idioma('en')
    try:
        with pytest.raises(ValueError, match='You must give the free variables'):
            E.EcDespejadas()
    finally:
        idioma('es')

def test_ayudantes():
    assert combinacion_tex([3, -1], [None, 'x']) == '3 - x'
    assert combinacion_tex([-2, 0], [None, 'x']) == '- 2'
    assert celdas_de_sumandos([0, 2, -1], ['x', 'y', 'z']) == ['', '', '2 y', '{}-{}', 'z']
