"""Órdenes que los alumnos copian de las pistas de los Notebooks (Lecciones 1, 2, 5 y 7).

Las pistas de las celdas vacías contienen el código que el alumno copia.
Ejecutar los Notebooks no detecta que una de estas órdenes cambie de nombre o
de argumentos, porque la celda está vacía; estas pruebas sí. Las listas son las
de los avisos de la sesión de los Notebooks del 2026-12-05 (Lecciones 1 y 2)
del 2026-12-08 (Lección 5) y del 2026-12-19 (Lección 7). Todas funcionan igual en la 0.2.2 (la de PyPI)
y deben seguir haciéndolo.

Cada orden se prueba una sola vez, en la primera lección que la usa: al
llegar una lección nueva solo se añaden las órdenes que aún no están aquí.
Así el fichero crece con las órdenes de NAcAL que usan las pistas y no con
el número de lecciones.
"""
from nacal import *

A = Matrix([[1, 2, 3], [4, 5, 6]])
b = Vector([1, 2, 3])

def test_Vector():
    assert Vector([1, 2, 3]) == Vector((1, 2, 3)) == b
    h = Vector([1, 2, 3], rpr='h')
    assert h == b and h.rpr == 'h'

def test_Matrix_con_lista_de_vectores_y_con_lista_de_listas():
    assert Matrix([Vector([1, 4]), Vector([2, 5]), Vector([3, 6])]) == A
    columna = Matrix([A|1])
    assert (columna.m, columna.n) == (2, 1) and columna|1 == Vector([1, 4])
    fila = Matrix([2|A])                 # una lista con un vector: es una columna
    assert (fila.m, fila.n) == (3, 1) and fila|1 == Vector([4, 5, 6])

def test_V0_M0_I_fracc():
    assert V0(3) == Vector([0, 0, 0])
    assert M0(2, 3) == Matrix([[0, 0, 0], [0, 0, 0]])
    assert I(2) == Matrix([[1, 0], [0, 1]])
    assert fracc(1, 2) + fracc(1, 2) == 1 and fracc(2, 4) == fracc(1, 2)

def test_selectores_transpuesta_y_opuesto():
    assert A|2 == Vector([2, 5])
    assert 2|A == Vector([4, 5, 6])
    assert 2|A|3 == 6
    assert ~A == Matrix([[1, 4], [2, 5], [3, 6]])
    assert -A == Matrix([[-1, -2, -3], [-4, -5, -6]])
    N = Matrix([[0, 1], [-1, 0]])
    assert ~N == -N                      # así se comprueba la antisimetría

def test_m_n_diag():
    assert (A.m, A.n) == (2, 3)
    assert A.diag() == Vector([1, 5])

def test_es_diagonal_es_simetrica_es_triangularSup_es_cuadrada():
    T = Matrix([[1, 2], [0, 3]])
    S = Matrix([[1, 2], [2, 3]])
    assert I(2).es_diagonal() and not T.es_diagonal()
    assert S.es_simetrica() and not T.es_simetrica()
    assert T.es_triangularSup() and not S.es_triangularSup()
    assert T.es_cuadrada() and not A.es_cuadrada()

def test_producto_con_el_escalar_a_la_derecha():
    assert b*5 == 5*b == Vector([5, 10, 15])
    assert A*5 == 5*A == Matrix([[5, 10, 15], [20, 25, 30]])


# Lección 5 (aviso del 2026-12-08)

B  = Matrix([[1, 1, 1], [1, 2, 2], [1, 2, 3]])
Bi = Matrix([[2, -1, 0], [-1, 2, -1], [0, -1, 1]])
S  = Matrix([[1, 2], [2, 4]])                       # singular
Tr = T([(-1, 1, 2), (-1, 1, 3)])

def test_inversa_de_una_matriz():
    assert B**-1 == B**(-1) == InvMat(B) == InvMat(B, 1) == B.inversa() == Bi
    assert InvMatF(B, 1) == InvMatFC(B, 1) == Bi    # apartado opcional

def test_inversa_de_una_matriz_singular_da_error():
    import pytest
    with pytest.raises(Exception):                  # celdas del 5.1 que fallan a propósito
        S**-1
    with pytest.raises(Exception):
        InvMat(S)

def test_inversa_y_espejo_de_una_secuencia_de_transformaciones():
    assert Tr**-1 == Tr**(-1) == T([(1, 1, 3), (1, 1, 2)])
    assert T((-1, 1, 2))**-1 == T([(1, 1, 2)])
    assert Tr.espejo() == T([(-1, 2, 1), (-1, 3, 1)])
    assert (Tr**-1).espejo() == T([(1, 3, 1), (1, 2, 1)])
    assert ((Tr**-1).espejo() & I(3)) == (I(3) & Tr)**-1     # impreso en la Sección 5.B del libro

def test_rango():
    assert B.rango() == 3 and S.rango() == 1
    assert (~S).rango() == 1 and (B*B).rango() == 3

def test_transformaciones_por_la_derecha_y_por_la_izquierda():
    assert Matrix(B) & Tr == Matrix([[1, 0, 0], [1, 1, 1], [1, 1, 2]])
    assert I(3) & Tr == Matrix([[1, -1, -1], [0, 1, 0], [0, 0, 1]])
    assert Tr & I(3) == Matrix([[1, 0, 0], [-1, 1, 0], [-1, 0, 1]])

def test_eliminacion_y_sus_transformaciones():
    L = Matrix([[1, 0, 0], [1, 1, 0], [1, 1, 1]])
    assert Elim(B, 1) == B.elim(1) == B.elim(1, rep=True) == L
    assert ElimGJ(B, 1) == I(3)
    assert ElimGF(B, 1) == ~L
    for X in (Elim(B), ElimGJ(B), B.elim()):
        assert Matrix(B) & X.TrC == X               # .TrC guarda las transformaciones aplicadas
        assert T(X.TrC, rpr='h') == X.TrC

def test_apila_la_identidad_y_elimina():
    E = Elim(B.apila(I(3), 1), 1)
    assert (E.m, E.n) == (6, 3)
    assert E == Matrix(B.apila(I(3), 1)) & Elim(B).TrC

def test_matriz_con_letras():
    import sympy
    c = sympy.symbols('c')
    Ac = Matrix([[1, c], [c, 16]])
    assert Ac.subs((c, 4)) == Matrix([[1, 4], [4, 16]])
    assert Ac.subs((c, 4)).rango() == 1
    a = sympy.symbols('a', nonzero=True)
    assert Elim(Matrix([[a, 1], [a, 2]])).rango() == 2


# Lección 7 (aviso del 2026-12-19). ElimGJ ya está en la Lección 5.

M7 = Matrix([[1, 2, 0, 1], [2, 4, 1, 4], [3, 6, 1, 5]])     # rango 2: dos soluciones especiales

def test_homogenea_guardada_con_un_nombre():
    J = Homogenea(M7, 1)                            # «guarde el resultado con otro nombre»
    assert len(J.sgen) == 2 and not J.determinado
    for v in J.sgen:
        assert M7*v == V0(3)
    assert (J.sgen|1) + (J.sgen|2) in J.enulo       # «(E|3) + (E|4) in H.enulo»
    assert Vector([1, 1, 1, 1]) not in J.enulo
    assert Homogenea(I(3)).sgen == Sistema([V0(3)])  # sin soluciones especiales: el vector nulo

def test_apila_la_identidad_y_transforma():
    Tr = T([(-2, 1, 2), (-1, 1, 4)])
    P  = M7.apila(I(4), 1) & Tr                     # «Q.apila( I(3), 1 ) & T( ... )»
    assert (P.m, P.n) == (7, 4)
    assert P == Matrix(M7.apila(I(4), 1)) & Tr
    K, E = Matrix(M7) & Tr, I(4) & Tr               # «A1*E1 == K1»
    assert M7*E == K
    assert (E|(2, 4)) == Matrix([E|2, E|4])

def test_combinacion_de_dos_vectores_con_un_producto():
    u, w = Vector([-2, 1, 0, 0]), Vector([-1, 0, -2, 1])
    assert Matrix([u, w]) * Vector([3, -1]) == 3*u - w
