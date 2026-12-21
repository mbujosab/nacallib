"""La función ecuaciones, el método ecuaciones de SEL y la opción desarrolladas de EcCartesianas (0.5.30)."""
import pytest
import sympy
from nacal import *
from nacal.nacal import ecuaciones_alineadas, nombres_de_incognitas


def test_sistema_alineado_por_incognitas():
    # sumandos nulos: hueco; coeficientes 1 y -1 sin el número
    assert ecuaciones(Matrix([[1, 0, -1], [2, 1, 0]]), Vector([0, 3])) == \
        r'\left\{\begin{alignedat}{3}x&&&{}-{}&z&=0\\2 x&{}+{}&y&&&=3\end{alignedat}\right.'
    # el primer sumando lleva su signo delante; los demás, en su columna
    assert ecuaciones(Matrix([[1, -2, 6], [-2, 3, -11]]), Vector([1, -3]), 'a b c') == \
        r'\left\{\begin{alignedat}{3}a&{}-{}&2 b&{}+{}&6 c&=1\\- 2 a&{}+{}&3 b&{}-{}&11 c&=-3\end{alignedat}\right.'
    # una ecuación con todos los coeficientes nulos
    assert r'&&0&=0\\' in ecuaciones(Matrix([[0, 0], [1, 1]]))

def test_una_sola_ecuacion_sin_llave():
    assert ecuaciones(Matrix([[1, 0, 0]]), Vector([1])) == 'x=1'
    assert ecuaciones(Matrix([[2, -1]]), [5], 'a b') == '2 a - b=5'

def test_nombres_de_las_incognitas():
    A = Matrix([[1, 1], [1, -1]])
    assert 'x&{}+{}&y' in ecuaciones(A)
    assert 'b_{1}&{}+{}&b_{2}' in ecuaciones(A, incognitas='b')
    assert ecuaciones(A, incognitas=['p', r'\mu']) == ecuaciones(A, incognitas='p, \\mu')
    assert ecuaciones(A, incognitas=sympy.symbols('s t')) == ecuaciones(A, incognitas='s t')
    # más de cuatro incógnitas: con subíndices
    assert 'x_{5}' in ecuaciones(Matrix([[1, 1, 1, 1, 1]]))
    assert nombres_de_incognitas('x', 1) == ['x']
    with pytest.raises(ValueError, match='Hay que indicar 2 nombres'):
        ecuaciones(A, incognitas='a b c')

def test_coeficientes_y_lados_simbolicos():
    alpha = sympy.Symbol('alpha')
    tex = ecuaciones(Matrix([[1, 0], [alpha + 1, -alpha]]), Vector([2*alpha, 0]))
    assert tex == r'\left\{\begin{alignedat}{2}x&&&=2 \alpha\\\left(\alpha + 1\right) x&{}-{}&\alpha y&=0\end{alignedat}\right.'

def test_errores():
    with pytest.raises(ValueError, match='tantas componentes como filas'):
        ecuaciones(Matrix([[1, 2], [3, 4]]), Vector([1, 2, 3]))
    with pytest.raises(ValueError):       # una matriz de matrices no es una Matrix
        ecuaciones(Sistema([Matrix([[1, 0], [0, 1]]), Matrix([[0, 1], [1, 0]])]))
    idioma('en')
    try:
        with pytest.raises(ValueError, match='as many components as'):
            ecuaciones(Matrix([[1, 2]]), Vector([1, 2]))
    finally:
        idioma('es')

def test_metodo_de_SEL():
    A, b = Matrix([[1, 2, 0], [0, 1, -1]]), Vector([1, 0])
    assert SEL(A, b).ecuaciones() == ecuaciones(A, b)
    assert SEL(A, b).ecuaciones('a b c') == ecuaciones(A, b, 'a b c')
    # varios lados derechos: el código de cada sistema
    dos = SEL(A, Sistema([Vector([1, 0]), Vector([0, 1])]))
    assert dos.ecuaciones() == (ecuaciones(A, Vector([1, 0])), ecuaciones(A, Vector([0, 1])))
    # combinaciones de matrices: no hay coeficientes numéricos
    with pytest.raises(ValueError, match='números o símbolos'):
        SEL(Sistema([Matrix([[1, 0], [0, 1]]), Matrix([[0, 1], [1, 0]])]), Matrix([[1, 2], [2, 1]])).ecuaciones()

def test_cartesianas_desarrolladas():
    E = EAfin(Sistema([Vector([1, 0, 1])]), Vector([0, 2, 0]))
    ini, fin = r'\left\{ \boldsymbol{v}\in\mathbb{R}^3\ \left|\ ', r'\right.\right\}'
    # por defecto no cambia
    assert E.EcCartesianas() == E.EcCartesianas(desarrolladas=False)
    assert r'\boldsymbol{v}=\begin{pmatrix}' in E.EcCartesianas()
    assert E.EcCartesianas(desarrolladas=True) == ini + r'v_{2}=2,\quad - v_{1} + v_{3}=0' + fin
    assert E.EcCartesianas(desarrolladas='apiladas') == \
        ini + r'\begin{alignedat}{3}&&v_{2}&&&=2\\- v_{1}&&&{}+{}&v_{3}&=0\end{alignedat}' + fin
    # la letra del vector da la de las incógnitas, salvo que se indiquen
    assert 'x_{2}=2' in E.EcCartesianas(vector='x', desarrolladas=True)
    assert 'y=2,' in E.EcCartesianas(desarrolladas=True, incognitas='x y z')
    assert 'v_{2}=2' in E.EcCartesianas(vector=r'\Vect{x}', desarrolladas=True)
    # una sola ecuación: apiladas es lo mismo que en una línea
    R = SubEspacio(Sistema([Vector([0, 1, 0]), Vector([2, 1, 3])]))
    assert R.EcCartesianas(desarrolladas='apiladas') == R.EcCartesianas(desarrolladas=True)
    # sin ecuaciones (todo el espacio)
    assert '0=0' in SubEspacio(Sistema([Vector([1, 0]), Vector([0, 1])])).EcCartesianas(desarrolladas=True)
    with pytest.raises(ValueError, match='apiladas'):
        E.EcCartesianas(desarrolladas='en columna')

def test_cartesianas_desarrolladas_de_matrices_y_de_la_clase_Cartesianas():
    A, B, C = Matrix([[1, 0], [0, 1]]), Matrix([[0, 1], [1, 0]]), Matrix([[0, 0], [0, 1]])
    M = EAfin(Sistema([A, B]), C, 1)
    assert M.EcCartesianas(desarrolladas=True) == \
        r'\left\{ \mathsf{\pmb{M}}\in\mathbb{R}^{2\times2}\ \left|\ - m_{21} + m_{12}=0,\quad - m_{11} + m_{22}=1\right.\right\}'
    # nombres por filas, como en Cartesianas
    assert '- c + b=0,\\quad - a + d=1' in M.EcCartesianas(desarrolladas=True, incognitas='a b c d')
    K = Cartesianas(Sistema([A, B]), C, variables='a b c d')
    assert K.EcCartesianas(desarrolladas=True, incognitas='a b c d') == M.EcCartesianas(desarrolladas=True, incognitas='a b c d')
    N = Sistema([Vector([1, 2, 0, -2]), Vector([0, 0, 1, 3])])
    assert Cartesianas(N).EcCartesianas(desarrolladas=True) == SubEspacio(N).EcCartesianas(desarrolladas=True)
