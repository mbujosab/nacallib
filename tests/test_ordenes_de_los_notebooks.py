"""Órdenes que los alumnos copian de las pistas de los Notebooks de las Lecciones 1 y 2.

Las pistas de las celdas vacías contienen el código que el alumno copia.
Ejecutar los Notebooks no detecta que una de estas órdenes cambie de nombre o
de argumentos, porque la celda está vacía; estas pruebas sí. La lista es la
del aviso de la sesión de los Notebooks del 2026-12-05. Todas funcionan igual
en la 0.2.2 (la de PyPI) y deben seguir haciéndolo.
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
