"""Argumentos uniformes entre funciones equivalentes (etapa 2 de la revisión de coherencia)."""
import pytest
import sympy

from nacal import *

a = sympy.symbols('a')
A = Matrix([[1, a], [0, 2]])
N = Matrix([[0, 2, 2], [1, -2, -8], [1, 1, 1]])

def test_inversa_admite_sust_como_InvMat():
    regla = [(a, 3)]
    por_metodo, por_clase = A.inversa(sust=regla), InvMat(A, sust=regla)
    assert por_metodo == por_clase == Matrix([[1, 3], [0, 2]]).inversa()
    assert por_metodo.tex == por_clase.tex
    assert A.inversa(0, regla, 1).tex == InvMat(A, 0, regla, 1).tex
    assert type(por_metodo) is Matrix

def test_inversa_sin_sust_no_cambia():
    assert N.inversa() == InvMat(N)
    assert N.inversa().tex == InvMat(N).tex

def test_Determinante_usa_rep_como_las_demas_clases():
    assert Determinante(N, rep=0).valor == Determinante(N, 0).valor == Determinante(N).valor
    with pytest.raises(TypeError):
        Determinante(N, disp=0)          # desde la 0.5.64 solo se llama rep
    assert Determinante(N, rep=0).tex == Determinante(N).tex
    assert Determinante(A, 0, [(a, 3)]).valor == Determinante(A, sust=[(a, 3)], rep=0).valor == 2

def test_la_diagonalizacion_por_semejanza_no_admite_sust():
    # el método parte de los autovalores: con un parámetro se sustituye antes,
    # o se dan los autovalores en función de él (decisión del 2026-12-31)
    B = Matrix([[2, 1], [1, a]])
    E = DiagonalizaS(Matrix([[2, 1], [1, 2]]), [1, 3])
    D = DiagonalizaS(B.subs([(a, 2)]), [1, 3])
    assert D == E and D.S == E.S and D == B.subs([(a, 2)]).diagonalizaS([1, 3])
    for llamada in (lambda: DiagonalizaS(B, [1, 3], sust=[(a, 2)]), lambda: B.diagonalizaS([1, 3], sust=[(a, 2)]),
                    lambda: B.diagonalizaO([1, 3], sust=[(a, 2)]), lambda: DiagonalizaS(B, [1, 3], repsust=1)):
        with pytest.raises(TypeError):
            llamada()
    C = Matrix([[a, 1], [1, a]])
    assert C.diagonalizaS([a + 1, a - 1]) == Matrix([[a - 1, 0], [0, a + 1]]) == C.diagonalizaO([a + 1, a - 1])
    Q = DiagonalizaO(C, [a + 1, a - 1])
    assert (~Q.Q * C * Q.Q - Q).es_nulo()


def test_argumentos_por_defecto_mutables_vigilados():
    """La comprobación de conftest.py encuentra los argumentos `sust=[]` y están vacíos"""
    from conftest import argumentos_por_defecto_mutables
    mutables = argumentos_por_defecto_mutables()
    assert len(mutables) >= 50
    assert all(not valor for nombre, valor in mutables)
