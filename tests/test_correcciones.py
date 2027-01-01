"""Pruebas de los fallos corregidos en noviembre de 2026."""
import warnings
import pytest
import sympy
from nacal import *
from nacal.nacal import trozos_del_desarrollo, TEXTOS_DE_SALIDA   # no se exportan

r2 = sympy.sqrt(2)
x, a = sympy.symbols('x a')


# --- detección de ceros "disfrazados"
def test_es_cero():
    assert es_cero(0) and es_cero(0.0) and es_cero(sympy.S(0))
    assert es_cero(sympy.sin(x)**2 + sympy.cos(x)**2 - 1)
    assert es_cero(sympy.Add(-3, -2*r2, (1 + r2)**2, evaluate=False))
    assert es_cero((a + 1)**2 - a**2 - 2*a - 1)
    assert not es_cero(a) and not es_cero(r2) and not es_cero(a**2 - 1)
    assert not es_cero(sympy.pi - 3) and not es_cero(1/a)

def test_rango_con_radicales():
    A = Matrix([[0, 1], [(1 + r2)**2 - 3 - 2*r2, 1]])
    assert A.rango() == 1
    assert A.K() == Matrix([[0, 1], [0, 1]])

def test_rango_con_identidad_trigonometrica():
    B = Matrix([[sympy.sin(x)**2 + sympy.cos(x)**2, 1], [1, 1]])
    assert B.rango() == 1
    assert B.es_singular()
    with pytest.raises(ValueError):
        B.inversa()

def test_es_nulo():
    assert Vector([0, sympy.sin(x)**2 + sympy.cos(x)**2 - 1]).es_nulo()
    assert Vector([0, a]).no_es_nulo()
    assert Vector([0, a]).es_nulo([(a, 0)])
    assert M0(2, 3).es_nulo() and I(2).no_es_nulo()
    assert Sistema([]).es_nulo()
    assert Sistema([V0(2), M0(2)]).es_nulo()


# --- comprobaciones que no se ejecutaban
def test_potencia_de_matriz_no_cuadrada():
    with pytest.raises(ValueError, match='cuadrada'):
        Matrix([[1, 2, 3], [4, 5, 6]]) ** 2

def test_diagonalizaS_de_matriz_no_cuadrada():
    with pytest.raises(ValueError, match='cuadrada'):
        Matrix([[1, 2, 3], [4, 5, 6]]).diagonalizaS([1, 2])

def test_variante_de_eliminacion_no_valida():
    A = Matrix([[1, 2], [3, 4]])
    for variante in (8, 50, 3.5, -1):
        with pytest.raises(ValueError):
            A.elim(variante)
    for variante in (0, 1, 2, 3, 4, 7, 10, 14, 20, 24, 26, 32, 36, 100, 120, 137):
        A.elim(variante)


# --- igualdad y productos con objetos de otro tipo
def test_igualdad_con_otros_tipos():
    v = Vector([1, 2])
    assert not v == 3
    assert not v == None
    assert v != [1, 2]
    assert v == Sistema([1, 2])
    assert not T({1, 2}) == 3
    assert T({1, 2}) == T({1, 2})

def test_producto_no_definido_lanza_error():
    A = Matrix([[1, 2], [3, 4]])
    with pytest.raises(TypeError):
        A * 'x'
    with pytest.raises(TypeError):
        'x' * A
    with pytest.raises(TypeError):
        A * BlockV(['a', 'b'])
    assert a * A == A * a


# --- espacios afines
def test_interseccion_de_espacios_afines():
    v, w = Vector([1, 2, 3]), Vector([2, 0, -1])
    E1 = EAfin(Sistema([v, w]), Vector([1, 1, 1]))
    E2 = EAfin(Sistema([v, Vector([0, 0, 1])]), Vector([0, 1, 0]))
    F  = E1 & E2
    assert F.S.dim == 1
    assert F.v in E1 and F.v in E2
    assert F.contenido_en(E1) and F.contenido_en(E2)
    G = E1 & SubEspacio(Sistema([v, Vector([0, 0, 1])]))
    assert G.contenido_en(E1)

def test_pertenencia_a_EAfin_de_matrices_no_cuadradas():
    M = Matrix([[1, 2, 3], [4, 5, 6]])
    E = EAfin(Sistema([M]), M0(2, 3))
    assert M in E
    assert M1(2, 3) not in E


# --- funciones lineales
def test_imagen_de_un_punto_fuera_del_dominio():
    f = FuncionLineal([Vector([1, 0, 0])], [Vector([1, 1])])
    assert f.imagen_de(Vector([2, 0, 0])) == Vector([2, 2])
    with pytest.raises(ValueError, match='dominio'):
        f.imagen_de(Vector([0, 1, 0]))
    with pytest.raises(ValueError, match='imagen'):
        f.preimagen_de(Vector([1, 0]))


# --- compatibilidad con versiones futuras de Python
def test_el_modulo_compila_sin_avisos():
    import nacal.nacal as modulo
    with open(modulo.__file__, encoding='utf8') as f:
        fuente = f.read()
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        compile(fuente, modulo.__file__, 'exec')


# --- concatenación de vectores
def test_concatenar_vectores_da_un_vector():
    v = Vector([1, 2]).concatena(Vector([3]))
    assert isinstance(v, Vector) and v == Vector([1, 2, 3]) and v.n == 3
    assert isinstance(Vector([1, 2]).amplia(3), Vector)
    assert isinstance(Vector([1, 2]).amplia([3, 4]), Vector)
    assert Vector([1, 2]).concatena(Vector([3]), 1).corteSistema == {2}
    # si lo añadido no son números el resultado es un Sistema genérico
    assert type(Vector([1, 2]).concatena(Sistema(['a']))) is Sistema
    assert type(Vector([1, 2]).concatena(Sistema([Vector([1])]))) is Sistema

def test_latex_no_oculta_errores():
    class Roto:
        def latex(self):
            raise RuntimeError('fallo al representar')
    with pytest.raises(RuntimeError):
        latex(Roto())
    assert latex(sympy.Rational(1, 2)) == r'\frac{1}{2}'
    assert latex('hola') == sympy.latex('hola')


# --- los float se convierten en racionales exactos
def test_float_a_racional():
    R = sympy.Rational
    assert racional(0.1) == R(1, 10) and racional(-0.75) == R(-3, 4) and racional(2.0) == 2
    assert racional(3) == 3 and racional('a') == 'a' and racional(a) == a
    assert racional(0.5*a + 0.25) == a/2 + R(1, 4)
    assert Vector([0.5, 1]).lista == [R(1, 2), 1]
    assert (0.5 * Vector([1, 2])) == Vector([R(1, 2), 1])
    assert (Vector([1, 2]) * 0.1) == Vector([R(1, 10), R(1, 5)])
    assert Vector([a, 1]).subs([(a, 0.5)]) == Vector([R(1, 2), 1])
    assert T((0.5, 1)).abreviaturas == [(R(1, 2), 1)]
    assert fracc(0.5, 2) == R(1, 4)

def test_rango_con_decimales():
    A = Matrix([[0.1, 0.2, 0.3], [0.2, 0.4, 0.6], [0.3, 0.6, 0.9]])
    assert A.rango() == 1
    assert Matrix([[0.5, 1], [1, 1]]).inversa() == Matrix([[-2, 2], [2, -1]])
    assert SEL(Matrix([[0.5, 1], [1, 1]]), Vector([1, 2])).solP == Vector([2, 0])


# --- presentación de las soluciones de un sistema de matrices
def test_latex_de_SEL():
    S = Sistema([Matrix([[1, 0], [0, 0]]), Matrix([[0, 1], [1, 0]]),
                 Matrix([[1, 1], [1, 0]]), Matrix([[0, 0], [0, 1]])])
    B = Matrix([[2, 3], [3, 5]])
    s = SEL(S, B)
    assert s.latex() == s.EcCombinacion() + r'\; = \;' + s.eafin.EcParametricas()
    assert latex(S) + r'\boldsymbol{v}=' + latex(B) in s.latex()
    # determinado
    d = SEL(S | (1, 2, 4), B)
    assert d.determinado and d.latex().startswith(d.EcCombinacion())
    # incompatible
    assert SEL(S, Matrix([[2, 3], [4, 5]])).latex() == r'\emptyset'
    # con vectores la representación no cambia
    A = Matrix([[1, 2], [2, 4]])
    assert SEL(A, Vector([1, 2])).latex() == SEL(A, Vector([1, 2])).eafin.EcParametricas()
    assert SEL(Sistema([Vector([1, 2]), Vector([2, 4])]), Vector([1, 2])).latex() == SEL(A, Vector([1, 2])).latex()
    assert SEL(I(2), Vector([1, 2])).latex() == r'\left\{\ ' + latex(Vector([1, 2])) + r'\ \right\}'


# --- presentación de los desarrollos: varias líneas, compactos o abreviados
def _desarrollos():
    a, b, c, d = sympy.symbols('a b c d')
    A = Matrix([[a, b], [c, d]])
    M = Matrix([[0, 2, 2], [1, -2, -8], [1, 1, 1]])
    return [SEL(Sistema([A**0, A]), A**2), ElimGJ(M), ElimGJF(M), InvMat(M),
            Determinante(M), Homogenea(Matrix([[1, 2, 3], [2, 4, 6]])), ElimG(Elim(M))]

def test_desarrollo_por_defecto_no_cambia_nada():
    for objeto in _desarrollos():
        trozos = trozos_del_desarrollo(objeto.tex)
        assert ''.join(trozos) == objeto.tex
        assert desarrollo(objeto) == desarrollo(objeto.tex) == objeto.tex
        assert len(trozos) == 2*objeto.tex.count('xrightarrow') + 1
        assert all(f.startswith('\\xrightarrow') for f in trozos[1::2])
        assert not any('xrightarrow' in s for s in trozos[0::2])

def test_desarrollo_por_lineas():
    E = ElimGJ(Matrix([[0, 2, 2], [1, -2, -8], [1, 1, 1]]))     # 5 pasos: 6 matrices
    for por_linea, lineas in [(1, 6), (2, 3), (3, 2), (4, 2), (5, 2), (6, 1), (9, 1)]:
        tex = desarrollo(E, por_linea=por_linea)
        assert tex.count('\\\\[1ex]') == lineas - 1
        if lineas > 1:      # todas las líneas llevan por_linea matrices, salvo quizá la última
            cuerpo = tex.replace('\\begin{aligned}{}&', '').replace('\\end{aligned}', '')
            flechas = [l.count('xrightarrow') for l in cuerpo.split('\\\\[1ex]&')]
            assert flechas[0] == por_linea - 1 and all(f == por_linea for f in flechas[1:-1])
        assert tex.replace('\\begin{aligned}{}&', '').replace('\\\\[1ex]&', '').replace('\\end{aligned}', '') == E.tex
    with pytest.raises(ValueError):
        desarrollo(E, por_linea=0)

def test_desarrollo_compacto():
    E = ElimGJ(Matrix([[0, 2, 2], [1, -2, -8], [1, 1, 1]]))
    assert desarrollo(E, compacto=True) == '{\\setlength{\\arraycolsep}{2pt}' + E.tex + '}'
    assert desarrollo(E, compacto=1.5).startswith('{\\setlength{\\arraycolsep}{1.5pt}')

def test_desarrollo_abreviado():
    E = ElimGJ(Matrix([[0, 2, 2], [1, -2, -8], [1, 1, 1]]))     # 5 pasos
    sistemas, flechas = trozos_del_desarrollo(E.tex)[0::2], trozos_del_desarrollo(E.tex)[1::2]
    puntos = '\\xrightarrow{\\ \\cdots\\ }'
    assert desarrollo(E, pasos=[], omitidos='puntos') == sistemas[0] + puntos + sistemas[-1]
    assert desarrollo(E, pasos=[1, -2], omitidos='puntos') == sistemas[0] + flechas[0] + sistemas[1] + puntos + sistemas[4] + flechas[4] + sistemas[5]
    assert desarrollo(E, pasos=[1, 2, 3, 4]) == E.tex
    with pytest.raises(ValueError):
        desarrollo(E, pasos=[6])

def test_desarrollo_abreviado_con_transformaciones():
    M = Matrix([[0, 2, 2], [1, -2, -8], [1, 1, 1]])
    E = ElimGJ(M)                                               # 5 pasos por la derecha
    sistemas, flechas = trozos_del_desarrollo(E.tex)[0::2], trozos_del_desarrollo(E.tex)[1::2]
    rotulos = [f[len('\\xrightarrow{'):-1] for f in flechas]
    assert desarrollo(E, pasos=[]) == sistemas[0] + '\\xrightarrow{' + ''.join(rotulos) + '}' + sistemas[-1]
    assert desarrollo(E, pasos=[2]) == sistemas[0] + '\\xrightarrow{' + ''.join(rotulos[:2]) + '}' + sistemas[2] \
                                                   + '\\xrightarrow{' + ''.join(rotulos[2:]) + '}' + sistemas[5]
    F = ElimGJF(M)                                              # pasos por la izquierda: orden inverso
    flechasF = trozos_del_desarrollo(F.tex)[1::2]
    inferiores = [f[len('\\xrightarrow['):-len(']{}')] for f in flechasF]
    assert all(f.endswith(']{}') for f in flechasF)
    assert desarrollo(F, pasos=[]).count('\\xrightarrow[' + ''.join(reversed(inferiores)) + ']{}') == 1
    D = Determinante(M)                                         # rótulos arriba y abajo
    assert desarrollo(D, pasos=[1, 2, 3]) == D.tex
    with pytest.raises(ValueError):
        desarrollo(E, pasos=[], omitidos='nada')


# --- idioma de los textos de salida
def test_idioma():
    A, b = Matrix([[1, 2], [2, 4]]), Vector([1, 2])
    en_espanol = [repr(SEL(A, b)), repr(Homogenea(A)), repr(Determinante(I(2)))]
    assert idioma() == 'es'
    assert en_espanol[0] == 'Vector([1, 0]) + Combinaciones lineales de (Sistema([Vector([-2, 1]);]))'
    assert en_espanol[2] == 'Valor del determinante: 1'
    try:
        idioma('en')
        assert idioma() == 'en'
        assert repr(SEL(A, b)) == 'Vector([1, 0]) + Linear combinations of (Sistema([Vector([-2, 1]);]))'
        assert repr(Homogenea(A)) == 'Linear combinations of (Sistema([Vector([-2, 1]);]))'
        assert repr(Determinante(I(2))) == 'Value of the determinant: 1'
        assert SEL(A, b).tex == (idioma('es'), SEL(A, b).tex, idioma('en'))[1]
        with pytest.raises(ValueError):
            idioma('fr')
        assert idioma() == 'en'
    finally:
        idioma('es')
    assert [repr(SEL(A, b)), repr(Homogenea(A)), repr(Determinante(I(2)))] == en_espanol
    assert set(TEXTOS_DE_SALIDA['es']) == set(TEXTOS_DE_SALIDA['en'])


def test_desarrollo_compila_con_mathtools(tmp_path):
    """Con mathtools, \\begin{aligned}& seguido de un array no compila"""
    import shutil, subprocess
    if not shutil.which('pdflatex'):
        pytest.skip('no hay pdflatex')
    a, b, c, d = sympy.symbols('a b c d')
    A = Matrix([[a, b], [c, d]])
    S = SEL(Sistema([A**0, A]), A**2)
    E = ElimGJ(Matrix([[0, 2, 2], [1, -2, -8], [1, 1, 1]]))
    formulas = [desarrollo(S, por_linea=1, compacto=1.5), desarrollo(E, por_linea=2),
                desarrollo(E, por_linea=1, pasos=[2]), desarrollo(E, pasos=[], omitidos='puntos', compacto=True)]
    for paquete in ('mathtools', 'amsmath'):
        fuente = tmp_path / (paquete + '.tex')
        fuente.write_text('\\documentclass{book}\\usepackage{' + paquete + '}\\begin{document}\\footnotesize\n'
                          + '\n'.join('\\[' + f + '\\]' for f in formulas) + '\n\\end{document}\n', encoding='utf-8')
        orden = ['pdflatex', '-interaction=batchmode', '-halt-on-error', fuente.name]
        assert subprocess.run(orden, cwd=tmp_path, capture_output=True).returncode == 0, paquete


# --- fallos corregidos al documentar la inversa y SEL
def test_inversa_de_matriz_singular():
    S = Matrix([[1, 2], [2, 4]])
    for inversa in (InvMat, InvMatF, InvMatFC, lambda M: M.inversa()):
        with pytest.raises(ValueError, match='singular'):
            inversa(S)
    A = Matrix([[5, 0], [2, -2]])
    assert InvMat(A) == InvMatF(A) == InvMatFC(A) == A.inversa()
    assert A*InvMatF(A) == I(2)
    a = sympy.symbols('a')
    P = Matrix([[1, 2], [2, a]])
    with pytest.raises(ValueError, match='singular'):
        InvMatF(P, sust=[(a, 4)])

def test_SEL_sin_solucion():
    N = SEL(Matrix([[1, 2], [2, 4]]), Vector([1, 3]))
    assert repr(N) == 'set()' and N.solP == set() and N.latex() == '\\emptyset'

def test_extDiag_rechaza_lo_que_no_es_BlockM():
    with pytest.raises(ValueError):
        I(2).extDiag([3])
    assert I(1).extDiag(I(1)) == I(2)


# --- regresión de la 0.3.0 detectada con el banco de pruebas del material (examen final de mayo de 2026)
def test_SEL_con_sistemas_simbolicos():
    u, h, p = (VectorSimbol(I(5)|i, n) for i, n in ((1, 'u'), (2, 'h'), (3, 'p')))
    B = Sistema([u, h, p])
    a = sympy.symbols(r'\alpha')
    coordenadas = Matrix([Vector([1, 2, 0]), Vector([0, -1, 1]), Vector([1, a, 0])])
    solucion = SEL(B*coordenadas, B*Vector([2, 1, 2]), sust=[(a, 1)])
    assert solucion.solP == Vector([1, 2, 1])            # como con la versión 0.2.2
    assert (u - u).es_nulo() and (2*u).no_es_nulo()
    assert u.no_es_nulo() and not u.es_nulo() and u.no_es_nulo([(a, 1)])


def test_fracciones_escritas_como_division_de_python():
    """1/3 en Python es un float; se convierte en un tercio, no en su escritura decimal"""
    R = sympy.Rational
    assert Vector([1/3, 2/3, 1/7]).lista == [R(1, 3), R(2, 3), R(1, 7)]
    assert (1/3) * Vector([3, 6]) == Vector([1, 2])
    assert Matrix([[1/3, 1], [1, 3]]).rango() == 1
    assert racional(sympy.Float(1/3) * sympy.Symbol('a')) == sympy.Symbol('a') / 3
    # los decimales exactos siguen igual
    assert Vector([0.1, 0.999, 2.25, 0.75]).lista == [R(1, 10), R(999, 1000), R(9, 4), R(3, 4)]
    assert racional(0.1234567) == R(1234567, 10**7)
    # sin fracción sencilla se lee la escritura decimal, como antes
    assert racional(2**0.5) == R('1.4142135623730951')
    assert racional(0.1 + 0.2) == R('0.30000000000000004')


def test_es_antisimetrica():
    assert Matrix([[0, 2], [-2, 0]]).es_antisimetrica()
    assert not Matrix([[1, 2], [-2, 0]]).es_antisimetrica()      # diagonal no nula
    assert not Matrix([[0, 2], [2, 0]]).es_antisimetrica()       # simétrica
    assert not Matrix([[0, 1, 2], [-1, 0, 3]]).es_antisimetrica()  # no cuadrada
    assert M0(3).es_antisimetrica() and M0(3).es_simetrica()

def test_suma_con_un_numero_a_la_izquierda_da_un_mensaje_en_castellano():
    import pytest
    a, b = Vector([1, 2, 3]), Vector([4, 5, 6])
    for expresion in (lambda: 3 + a, lambda: 3 - a, lambda: a|3 + b|3, lambda: 3 + Matrix([[1]])):
        with pytest.raises(ValueError, match='Solo se (suman|restan) Sistemas'):
            expresion()
    with pytest.raises(ValueError, match='use paréntesis'):
        a|3 + b|3
    assert (a|3) + (b|3) == 9
    # lo que ya funcionaba sigue igual
    assert a + b == Vector([5, 7, 9]) and a - b == Vector([-3, -3, -3])
    assert sum([a, b], V0(3)) == Vector([5, 7, 9])
    x = sympy.Symbol('x')
    assert x * a == Vector([x, 2*x, 3*x])

def test_mensajes_de_suma_y_resta_traducidos():
    """Encargo de los Notebooks (2026-12-04): a|3 + b|3 con idioma('en')"""
    import pytest
    import nacal
    a, b = Vector([1, 4, 9, 2]), Vector([1, 2, 1, 0])
    A, B = Matrix([[1, 2], [3, 4]]), Matrix([[1, 0], [0, 1]])
    aviso = {'es': ('Si quería operar con componentes, use paréntesis; por ejemplo, '
                    '(a|1) + (b|1), pues Python calcula a|1 + b|1 como a|(1 + b)|1'),
             'en': ('If you meant to operate with components, use parentheses; for example, '
                    '(a|1) + (b|1), since Python computes a|1 + b|1 as a|(1 + b)|1')}
    suma  = {'es': 'Solo se suman Sistemas del mismo tipo y misma longitud',
             'en': 'Only systems of the same type and the same length can be added'}
    resta = {'es': 'Solo se restan Sistemas del mismo tipo y misma longitud',
             'en': 'Only systems of the same type and the same length can be subtracted'}
    previo = nacal.idioma()
    try:
        for lengua in ('es', 'en'):
            nacal.idioma(lengua)
            for expresion, mensaje in [
                    (lambda: a|3 + b|3, suma[lengua]  + '. ' + aviso[lengua]),
                    (lambda: A|2 + B|2, suma[lengua]  + '. ' + aviso[lengua]),
                    (lambda: a|3 - b|3, resta[lengua] + '. ' + aviso[lengua]),
                    (lambda: a + Vector([1, 2]), suma[lengua]),
                    (lambda: a - A,              resta[lengua])]:
                with pytest.raises(ValueError) as error:
                    expresion()
                assert str(error.value) == mensaje
    finally:
        nacal.idioma(previo)


def test_error_de_producto_con_numeros_y_traducido():
    """El mensaje dice qué se multiplica y los números que no coinciden"""
    A = Matrix([[1, 2, 3], [4, 5, 6]])
    casos = [
        (lambda: Vector([1, 2, 3]) * Vector([1, 2]),
         'No se pueden multiplicar: el vector de la izquierda tiene 3 componentes y el vector de la derecha tiene 2 componentes',
         'Cannot multiply: the vector on the left has 3 components and the vector on the right has 2 components'),
        (lambda: A * Vector([1, 2]),
         'No se pueden multiplicar: la matriz de la izquierda tiene 3 columnas y el vector de la derecha tiene 2 componentes',
         'Cannot multiply: the matrix on the left has 3 columns and the vector on the right has 2 components'),
        (lambda: A * A,
         'No se pueden multiplicar: la matriz de la izquierda tiene 3 columnas y la matriz de la derecha tiene 2 filas',
         'Cannot multiply: the matrix on the left has 3 columns and the matrix on the right has 2 rows'),
        (lambda: Vector([1]) * A,
         'No se pueden multiplicar: el vector de la izquierda tiene 1 componente y la matriz de la derecha tiene 2 filas',
         'Cannot multiply: the vector on the left has 1 component and the matrix on the right has 2 rows'),
        (lambda: Sistema([A, A, A]) * Vector([1, 2]),
         'No se pueden multiplicar: el sistema de la izquierda tiene 3 elementos y el vector de la derecha tiene 2 componentes',
         'Cannot multiply: the system on the left has 3 elements and the vector on the right has 2 components'),
    ]
    try:
        for codigo, columna in (('es', 1), ('en', 2)):
            idioma(codigo)
            for caso in casos:
                with pytest.raises(ValueError) as error:
                    caso[0]()
                assert str(error.value) == caso[columna]
    finally:
        idioma('es')
    assert Vector([1, 2, 3]) * Vector([1, 1, 1]) == 6
    assert A * Vector([1, 1, 1]) == Vector([6, 15])


def test_simplify_factor_expand_de_una_T():
    """Solo cambian los coeficientes: los intercambios siguen siendo conjuntos"""
    A = Matrix([[1, 2], [3, 4]])
    for funcion in (simplify, factor, expand):
        t = funcion(T([{1, 2}, (a*(a + 1) - a, 2), (2, 1, 2)]))
        assert isinstance(t, T)
        assert isinstance(t.abreviaturas[0], set)
        assert [type(indice) for indice in t.abreviaturas[2][1:]] == [int, int]
        # un intercambio simplificado sigue intercambiando
        assert Matrix(A) & funcion(T({1, 2})) == Matrix([[2, 1], [4, 3]])
    assert simplify(T((a*(a + 1) - a, 2))).abreviaturas == [(a**2, 2)]
    assert factor(T((a**2 - 1, 2))).abreviaturas == [((a - 1)*(a + 1), 2)]
    assert expand(T(((a - 1)*(a + 1), 2, 1))).abreviaturas == [(a**2 - 1, 2, 1)]
    # como métodos hacen lo mismo que las funciones, y devuelven la T
    assert T((a*(a + 1) - a, 2)).simplify().abreviaturas == [(a**2, 2)]
    assert T((a**2 - 1, 2)).factor().abreviaturas == [((a - 1)*(a + 1), 2)]
    assert T(((a - 1)*(a + 1), 2, 1)).expand().abreviaturas == [(a**2 - 1, 2, 1)]
    t = T((a**2 - 1, 2))
    assert t.factor() is t


def test_metodos_simplify_factor_expand_de_un_Sistema_devuelven_el_Sistema():
    """A.factor() modifica A y lo devuelve, igual que factor(A)"""
    A = Matrix([[a**2 - 1, 1], [0, a*(a + 1) - a]])
    assert A.factor() is A
    assert (1|A|1) == (a - 1)*(a + 1)
    assert A.expand() is A and (1|A|1) == a**2 - 1
    assert A.simplify() is A
    v = Vector([a*(a + 1) - a, 1])
    assert v.simplify() is v and (v|1) == a**2


def test_error_de_T_sin_errata_y_traducido():
    """Los tres mensajes de una abreviatura que no es una transformación elemental"""
    import nacal
    previo = nacal.idioma()
    try:
        for abreviatura, forma in [((0, 2), '(0, i)'), ((-1, 2, 2), '(a, i, i)')]:
            nacal.idioma('es')
            with pytest.raises(ValueError) as error:
                T(abreviatura)
            assert str(error.value) == 'T( ' + forma + ' ) no es una transformación elemental'
            nacal.idioma('en')
            with pytest.raises(ValueError) as error:
                T(abreviatura)
            assert str(error.value) == 'T( ' + forma + ' ) is not an elementary operation'
        for lengua, mensaje in [('es', 'El conjunto debe tener uno o dos índices para ser un intercambio'),
                                ('en', 'The set must have one or two indices to be an interchange')]:
            nacal.idioma(lengua)
            with pytest.raises(ValueError) as error:
                T({1, 2, 3})
            assert str(error.value) == mensaje
    finally:
        nacal.idioma(previo)


def test_errores_de_la_inversa_explicados_y_traducidos():
    """Matrix no cuadrada y Matrix singular: el mismo mensaje por todos los caminos"""
    import nacal
    R = Matrix([[1, 2, 3], [4, 5, 6]])
    S = Matrix([[1, 2], [2, 4]])
    no_cuadrada = {'es': 'La matriz no es cuadrada: tiene 2 filas y 3 columnas',
                   'en': 'The matrix is not square: it has 2 rows and 3 columns'}
    singular = {'es': 'La matriz es singular: no tiene inversa (su rango es 1 y su orden es 2)',
                'en': 'The matrix is singular: it has no inverse (its rank is 1 and its order is 2)'}
    inversas = (InvMat, InvMatF, InvMatFC, lambda M: M.inversa(), lambda M: M**-1)
    cuadradas = inversas + (lambda M: M**2, lambda M: M.det(), lambda M: M.determinante(),
                            Determinante, lambda M: M.es_singular(), lambda M: M.es_invertible())
    previo = nacal.idioma()
    try:
        for lengua in ('es', 'en'):
            nacal.idioma(lengua)
            for orden in cuadradas:
                with pytest.raises(ValueError) as error:
                    orden(R)
                assert str(error.value) == no_cuadrada[lengua]
            for orden in inversas:
                with pytest.raises(ValueError) as error:
                    orden(S)
                assert str(error.value) == singular[lengua]
        nacal.idioma('en')
        with pytest.raises(ValueError) as error:
            Matrix([[1], [2]]).inversa()
        assert str(error.value) == 'The matrix is not square: it has 2 rows and 1 column'
    finally:
        nacal.idioma(previo)


def test_las_inversas_muestran_los_pasos_antes_del_error(monkeypatch):
    """Con rep=1 y una matriz singular se ven los pasos y después llega el error"""
    import nacal.nacal as modulo
    vistos = []
    monkeypatch.setattr(modulo, 'display', lambda objeto: vistos.append(objeto))
    monkeypatch.setattr(modulo, 'en_un_notebook', lambda: True)
    S = Matrix([[1, 2], [2, 4]])
    for inversa in (InvMat, InvMatF, InvMatFC, lambda M, rep: M.inversa(rep)):
        vistos.clear()
        with pytest.raises(ValueError, match='singular'):
            inversa(S, 1)
        assert len(vistos) == 1
    A = Matrix([[5, 0], [2, -2]])
    B = InvMat(A)
    assert B == A.inversa() and B.tex == A.inversa().tex and B.pasos == A.inversa().pasos
    # InvMatFC muestra además el producto de los dos bloques, que es la inversa
    vistos.clear()
    D = Matrix([[2, -1, 0], [-1, 2, -1], [0, -1, 2]])
    R = InvMatFC(D, 1)
    assert len(vistos) == 2
    assert R.C * R.F == R == D.inversa()
    assert R.texProducto == latex(R.C) + latex(R.F) + '=' + latex(D.inversa())
    assert R.texProducto not in R.tex and R.tex == InvMatFC(D).tex
    for inversa in (InvMat, InvMatF):
        vistos.clear()
        inversa(D, 1)
        assert len(vistos) == 1
    a = sympy.symbols('a')
    P = Matrix([[1, 2], [2, a]])
    assert InvMat(P, sust=[(a, 5)]) == Matrix([[1, 2], [2, 5]]).inversa()


# --- índices del selector: el 0 es el último, y un mensaje claro si no existe (0.5.13)
def test_indices_cero_y_negativos_del_selector():
    v = Vector([10, 20, 30]); A = Matrix([[1, 2, 3], [4, 5, 6]]); S = Sistema([10, 20, 30])
    assert (v|1, v|3, v|0, v|-1, v|-2) == (10, 30, 30, 20, 10)
    assert S|0 == 30 and S|-1 == 20
    assert A|0 == Vector([3, 6]) and A|-1 == Vector([2, 5])
    assert 0|A == Vector([4, 5, 6]) and -1|A == Vector([1, 2, 3])
    assert v|(0, 1) == Vector([30, 10]) and (0, 1)|A == Matrix([[4, 5, 6], [1, 2, 3]])

def test_mensaje_del_selector_cuando_el_indice_no_existe():
    import nacal
    v = Vector([10, 20, 30]); A = Matrix([[1, 2, 3], [4, 5, 6]]); S = Sistema([10, 20, 30])
    B = BlockM([['Hola', 2, 3], [1, 2, 5]])
    casos = [
        (lambda: v|4,       'El vector tiene 3 componentes: no existe la componente 4',
                            'The vector has 3 components: there is no component 4'),
        (lambda: v|-3,      'El vector tiene 3 componentes: no existe la componente -3',
                            'The vector has 3 components: there is no component -3'),
        (lambda: Vector([7])|2, 'El vector tiene 1 componente: no existe la componente 2',
                            'The vector has 1 component: there is no component 2'),
        (lambda: A|4,       'La matriz tiene 3 columnas: no existe la columna 4',
                            'The matrix has 3 columns: there is no column 4'),
        (lambda: 3|A,       'La matriz tiene 2 filas: no existe la fila 3',
                            'The matrix has 2 rows: there is no row 3'),
        (lambda: -2|A,      'La matriz tiene 2 filas: no existe la fila -2',
                            'The matrix has 2 rows: there is no row -2'),
        (lambda: (1, 3)|A,  'La matriz tiene 2 filas: no existe la fila 3',
                            'The matrix has 2 rows: there is no row 3'),
        (lambda: A|[1, 4],  'La matriz tiene 3 columnas: no existe la columna 4',
                            'The matrix has 3 columns: there is no column 4'),
        (lambda: S|-3,      'El sistema tiene 3 elementos: no existe el elemento -3',
                            'The system has 3 elements: there is no element -3'),
        (lambda: Sistema([])|1, 'El sistema tiene 0 elementos: no existe el elemento 1',
                            'The system has 0 elements: there is no element 1'),
        (lambda: 3|B,       'El sistema tiene 2 filas: no existe la fila 3',
                            'The system has 2 rows: there is no row 3'),
    ]
    previo = nacal.idioma()
    try:
        for lengua in ('es', 'en'):
            nacal.idioma(lengua)
            for orden, es, en in casos:
                with pytest.raises(IndexError) as error:
                    orden()
                assert str(error.value) == {'es': es, 'en': en}[lengua]
    finally:
        nacal.idioma(previo)


# --- Homogenea conserva las marcas de la concatenación (0.5.14)
def test_homogenea_conserva_las_marcas_de_la_concatenacion():
    A = Matrix([Vector([0, 1, 1]), Vector([0, -1, 1])])
    B = Matrix([Vector([1, 0, 2]), Vector([-1, 0, 2])])
    C = A.concatena(B, 1)
    H = Homogenea(C)
    matrices = H.tex.count('\\begin{array}')
    # línea vertical entre A y B, y dos horizontales (sobre la identidad y dentro de ella), en todos los pasos
    assert H.tex.count('\\begin{array}{cc|cc}') == matrices
    assert H.tex.count('\\hline') == 2*matrices
    assert H.tex.startswith('\\left[ \\begin{array}{cc|cc}0&0&1&-1\\\\1&-1&0&0\\\\1&1&2&2\\\\ \\hline '
                            '1&0&0&0\\\\0&1&0&0\\\\ \\hline 0&0&1&0\\\\0&0&0&1\\\\ \\end{array}')
    assert C.corteSistema == {2} and C.corteElementos == set()     # el argumento no cambia
    assert H.sgen == Homogenea(A.concatena(B)).sgen
    # sin marcas, el dibujo es el de siempre
    sin = Homogenea(A.concatena(B)).tex
    assert '|' not in sin and sin.count('\\hline') == sin.count('\\begin{array}')
    # tres bloques
    tres = Homogenea(A.junta([B, A], 1)).tex
    assert tres.count('\\begin{array}{cc|cc|cc}') == tres.count('\\begin{array}')
    assert tres.count('\\hline') == 3*tres.count('\\begin{array}')


# --- Interseccion: base de la intersección con una sola eliminación (0.5.15)
def test_interseccion_de_dos_subespacios():
    A = Matrix([Vector([0, 1, 1]), Vector([0, -1, 1])])
    B = Matrix([Vector([1, 0, 2]), Vector([-1, 0, 2])])
    S = Interseccion(A, B)
    assert S.X == Matrix([[-2], [-2]]) and S.Y == Matrix([[1], [1]])
    assert A*S.X == -B*S.Y
    assert S.sgen == Sistema([Vector([0, 0, -4])]) and S.base == S.sgen and S.dim == 1
    assert S.subespacio == A.span() & B.span()
    assert S.tex == Homogenea(A.concatena(B, 1)).tex and '{cc|cc}' in S.tex
    assert S.latex().startswith('\\mathcal{L}')
    # con sistemas de vectores (Ejercicio 54 del libro)
    A = Sistema([Vector([1, 0, 1, 0]), Vector([0, -1, 0, -1])])
    B = Sistema([Vector([1, 1, 1, 1]), Vector([1, 0, 0, 0])])
    S = Interseccion(A, B)
    assert S.sgen == Sistema([Vector([-1, -1, -1, -1])])
    assert S.subespacio == SubEspacio(A) & SubEspacio(B)

def test_interseccion_nula_y_sistemas_dependientes():
    S = Interseccion(Matrix([[1], [0]]), Matrix([[0], [1]]))
    assert S.dim == 0 and S.base == Sistema([]) and S.sgen == Sistema([V0(2)])
    assert S.X == Matrix([]) and S.Y == Matrix([]) and S.latex().startswith('\\left\\{')
    # si los sistemas son dependientes, AX genera la intersección pero no es una base
    D = Matrix([Vector([1, 0, 0]), Vector([2, 0, 0]), Vector([0, 1, 0])])
    S = Interseccion(D, D)
    assert len(S.sgen) == 4 and S.dim == 2 and len(S.base) == 2
    assert S.subespacio == D.span()
    a = sympy.symbols('a')
    assert Interseccion(Matrix([[1], [a]]), Matrix([[1], [1]])).dim == 0
    assert Interseccion(Matrix([[1], [a]]), Matrix([[1], [1]]), sust=[(a, 1)]).dim == 1
    for argumentos in [(D, Matrix([[1], [0]])), (D, 3), (Sistema([]), D)]:
        with pytest.raises(ValueError):
            Interseccion(*argumentos)

def test_interseccion_de_subespacios_con_el_subespacio_nulo():
    Z = SubEspacio(Sistema([V0(3)]))
    P = SubEspacio(Sistema([Vector([1, 0, 0]), Vector([0, 1, 0])]))
    assert (Z & P).dim == 0 and (P & Z).dim == 0 and (Z & Z).dim == 0
    assert (Z & P) == Z


# --- SEL con varios lados derechos y aplicaPasos (0.5.16)
def test_SEL_con_varios_lados_derechos():
    """Ejemplo de la Sección 8.3 del libro: el primer sistema tiene solución y el segundo no"""
    A = Matrix([[1, 1, 2], [2, 2, 4], [3, 1, 4], [4, 1, 5]])
    b, c = Vector([5, 10, 1, -1]), Vector([5, -1, 1, -1])
    S = SEL(A, Matrix([b, c]))
    assert S.soluciones.lista == [SEL(A, b).eafin, set()] and S.solP == set()
    assert S.sgen == SEL(A, b).sgen and not S.determinado
    assert repr(S) == '(' + repr(SEL(A, b)) + ', set())'
    # las columnas de los lados derechos solo reciben: ninguna hace de pivote
    assert all(op[1] <= A.n for paso in S.pasos[1] for op in paso.abreviaturas if len(op) == 3)
    # la matriz final del libro
    final = Matrix([[1, 0, 0, 0, 0], [2, 0, 0, 0, 11], [3, -2, 0, 0, 0], [4, -3, 0, 0, 0],
                    [1, -1, -1, -2, -2], [0, 1, -1, 7, 7], [0, 0, 1, 0, 0],
                    [0, 0, 0, 1, 0], [0, 0, 0, 0, 1]])
    assert S.tex.endswith(latex(final.csis({3, 4}).cele({4, 7, 8})))
    assert S.tex.count('{ccc|c|c}') == S.tex.count('\\begin{array}{')
    with pytest.raises(ValueError):
        S.en_funcion_de((1,))

def test_SEL_con_varios_lados_derechos_coincide_con_cada_sistema():
    A = Matrix([[1, 6, 1], [0, 2, 3], [1, 5, 0]])
    M = Matrix([Vector([48, 24, 33]), Vector([44, 28, 33]), Vector([44, 24, 37])])
    S = SEL(A, M)
    assert A*S.solP == M and S.determinado
    assert all(SEL(A, v).solP == (S.solP|j) for j, v in enumerate(M, 1))
    assert SEL(A, I(3)).solP == InvMat(A)
    # con normalización de cada lado derecho y sistemas incompatibles entre los compatibles
    B = Matrix([[1, 2], [2, 4]])
    lados = [Vector([1, 3]), Vector([1, 4]), Vector([1, 2])]
    S = SEL(B, Matrix(lados))
    assert S.soluciones.lista == [SEL(B, v).eafin for v in lados]
    assert S.soluciones.lista[:2] == [set(), set()] and S.solP == set()
    X = SEL(Matrix([[7, -2, 0], [6, 4, 2]]), Matrix([Vector([4, 12]), Vector([7, 6]), Vector([8, 24])]))
    assert X.solP == Matrix([Vector([1, fracc(3, 2), 0]), Vector([1, 0, 0]), Vector([2, 3, 0])])
    assert X.pasos[1][-1] == T([(fracc(1, 14), 4), (fracc(1, 7), 6)])
    # un solo lado derecho: como siempre, y con el atributo soluciones
    U = SEL(B, Vector([1, 2]))
    assert isinstance(U.soluciones, Sistema) and U.soluciones.lista == [U.eafin] and U == SEL(B, Matrix([Vector([1, 2])]))

def test_SEL_con_un_sistema_de_matrices_y_varios_lados_derechos():
    S = Sistema([Matrix([[1, 0], [0, 0]]), Matrix([[0, 1], [1, 0]]),
                 Matrix([[1, 1], [1, 0]]), Matrix([[0, 0], [0, 1]])])
    B = Matrix([[2, 3], [3, 5]])
    assert SEL(S, B).solP == Vector([2, 3, 0, 5])      # una matriz es un único lado derecho
    D = SEL(S, Sistema([B, 2*B]))
    assert D.solP == Matrix([Vector([2, 3, 0, 5]), Vector([4, 6, 0, 10])])

def test_aplicaPasos():
    A = Matrix([[1, 2], [3, 4]])
    pasos = [T((-2, 1, 2)), T((fracc(-1, 2), 2))]
    B = aplicaPasos(A, pasos)
    assert B == Matrix([[1, 0], [3, 1]]) and A == Matrix([[1, 2], [3, 4]])
    assert B.pasos == [[], pasos] and B.TrC == T(pasos) and B.TrF == T([])
    assert B.tex == rprElim(A, [[], pasos]) and isinstance(B, Matrix)
    assert aplicaPasos(A, A.K().pasos) == A.K() and aplicaPasos(A, A.K().pasos).tex == A.K().tex
    assert aplicaPasos(A, A.U().pasos) == A.U() and aplicaPasos(A, A.U().pasos).tex == A.U().tex
    # una sola transformación, y pasos que se añaden a los de una eliminación previa
    assert aplicaPasos(A, T((-2, 1, 2))).pasos == [[], [T([(-2, 1, 2)])]]
    C = aplicaPasos(A.K(), [[T((-3, 1, 2))], []])
    assert C == Matrix([[1, 0], [0, -2]])
    assert C.pasos == [[T([(-3, 1, 2)])], [T([(-2, 1, 2)])]] and C.tex.startswith(A.K().tex)
    assert desarrollo(B, por_linea=2).startswith('\\begin{aligned}')

# --- agrupaPasos (0.5.20)

def test_agrupaPasos():
    import pytest
    A = Matrix([[1, 2, 4], [0, 1, 3], [1, 3, 7], [2, 2, 2]])
    b = Vector(sympy.symbols('b_1:5'))
    b_1, b_2 = b|1, b|2
    directo = Elim(A.amplia(-b, 1))
    E2 = Elim(aplicaPasos(A.amplia(-b, 1), Elim(A).pasos))     # eliminación en dos etapas
    p = [T([(-2, 1, 2), (-4, 1, 3)]), T((-3, 2, 3)), T((b_1, 1, 4)), T((b_2, 2, 4))]
    assert E2.pasos == [[], p] and E2 == directo
    assert E2.tex == rprElim(A.amplia(-b, 1), [[], p])
    sueltos = [T((-2, 1, 2)), T((-4, 1, 3)), T((-3, 2, 3)), T((b_1, 1, 4)), T((b_2, 2, 4))]
    assert agrupaPasos(p) == [T(sueltos)]
    assert agrupaPasos(p, 1) == sueltos
    assert agrupaPasos(p, 2) == [T(sueltos[0:2]), T(sueltos[2:4]), T(sueltos[4:])]
    assert agrupaPasos(p, 7) == [T(sueltos)]
    assert agrupaPasos(p, [3]) == [T(sueltos[:3]), T(sueltos[3:])]
    assert agrupaPasos(p, [2, 3]) == [T(sueltos[:2]), T(sueltos[2:3]), T(sueltos[3:])]
    assert agrupaPasos(p, [2, 5]) == [T(sueltos[:2]), T(sueltos[2:])]      # un corte al final no añade nada
    assert agrupaPasos(p, []) == [T(sueltos)] and agrupaPasos(T(sueltos), 1) == sueltos
    assert agrupaPasos([[], p], [3]) == [[], [T(sueltos[:3]), T(sueltos[3:])]]
    assert agrupaPasos([], 1) == [] and agrupaPasos([[], []]) == [[], []]
    assert p == [T([(-2, 1, 2), (-4, 1, 3)]), T((-3, 2, 3)), T((b_1, 1, 4)), T((b_2, 2, 4))]   # no se modifica
    # el orden no cambia: el sistema final es el mismo con cualquier reparto
    for cortes in (None, 1, 2, [3], [2, 3], [1, 2, 3, 4]):
        R = aplicaPasos(A.amplia(-b, 1), agrupaPasos(E2.pasos, cortes))
        assert R == directo and R.tex.count('xrightarrow') == len(agrupaPasos(p, cortes))
    for malos in ([3, 2], [0], [6], [2, 2], [1.5], 0, -1):
        with pytest.raises(ValueError):
            agrupaPasos(p, malos)
    with pytest.raises(ValueError):
        agrupaPasos([[T((2, 1))], p], 1)
    idioma('en')
    try:
        with pytest.raises(ValueError, match='between 1 and 5'):
            agrupaPasos(p, [9])
    finally:
        idioma('es')


# --- el selector con un dato que no es un índice da un TypeError claro (0.5.17)
def test_mensaje_del_selector_cuando_el_dato_no_es_un_indice():
    import nacal
    v = Vector([2, 3, 6]); A = Matrix([[1, 2, 3], [4, 5, 6]]); S = Sistema([10, 20, 30])
    dcha_es = ('A la derecha de | debe ir un número entero o una lista de números enteros '
               '(los índices de lo que se selecciona), y se ha recibido ')
    izda_es = dcha_es.replace('la derecha', 'la izquierda')
    dcha_en = ('To the right of | there must be an integer or a list of integers '
               '(the indices of what is selected), and ')
    izda_en = dcha_en.replace('the right', 'the left')
    aviso_es = ('. Si quería multiplicar componentes, use paréntesis; por ejemplo, '
                '(a|1)*(b|2), pues Python calcula a|1*b|2 como a|(1*b)|2')
    aviso_en = ('. If you meant to multiply components, use parentheses; for example, '
                '(a|1)*(b|2), since Python computes a|1*b|2 as a|(1*b)|2')
    casos = [
        (lambda: v|v,              dcha_es + 'un objeto de la clase Vector' + aviso_es,
                                   dcha_en + 'an object of class Vector was given' + aviso_en),
        (lambda: v|3 == v|1*v|2,   dcha_es + 'un objeto de la clase Vector' + aviso_es,
                                   dcha_en + 'an object of class Vector was given' + aviso_en),
        (lambda: A|1*A|2,          dcha_es + 'un objeto de la clase Matrix' + aviso_es,
                                   dcha_en + 'an object of class Matrix was given' + aviso_en),
        (lambda: v|'a',            dcha_es + "'a'",  dcha_en + "'a' was given"),
        (lambda: v|2.5,            dcha_es + '2.5',  dcha_en + '2.5 was given'),
        (lambda: A|None,           dcha_es + 'None', dcha_en + 'None was given'),
        (lambda: S|[1, 2.5],       dcha_es + '2.5',  dcha_en + '2.5 was given'),
        (lambda: 2.5|v,            izda_es + '2.5',  izda_en + '2.5 was given'),
        (lambda: [1, 'a']|v,       izda_es + "'a'",  izda_en + "'a' was given"),
        (lambda: 'a'|A,            izda_es + "'a'",  izda_en + "'a' was given"),
        (lambda: [1, 2.5]|A,       izda_es + '2.5',  izda_en + '2.5 was given'),
        (lambda: S|A,              izda_es + 'un objeto de la clase Sistema' + aviso_es,
                                   izda_en + 'an object of class Sistema was given' + aviso_en),
    ]
    previo = nacal.idioma()
    try:
        for lengua in ('es', 'en'):
            nacal.idioma(lengua)
            for orden, es, en in casos:
                with pytest.raises(TypeError) as error:
                    orden()
                assert str(error.value) == (es if lengua == 'es' else en)
    finally:
        nacal.idioma(previo)
    # lo que ya funcionaba sigue igual
    assert (v|3) == (v|1)*(v|2)
    assert v|(1, 2) == Vector([2, 3]) and v|[3] == Vector([6])
    assert (1, 2)|A == A and A|slice(1, 2) == Matrix([[1, 2], [4, 5]])


# --- ceros en blanco y componentes resaltadas (0.5.21)

def _objetos_para_retocar():
    A = Matrix([[1, 2, 4], [0, 1, 3], [1, 3, 7], [2, 2, 2]])
    return [A, I(3), Vector([1, 0, 2]), Vector([1, 0, 2], rpr='h'), A.apila(I(3), 1),
            A.amplia(Vector([1, 2, 3, 4]), 1), Matrix([[fracc(1, 2), 0], [0, 1]]),
            Vector([fracc(1, 2), 0]), Sistema([1, 0, 2]), Sistema([Vector([1, 0]), Vector([0, 1])]),
            Matrix([]), Vector([]), BlockM([Vector([1, 0]), Vector([0, 1])]), sympy.Rational(1, 2), 0]

def test_sin_opciones_el_codigo_no_cambia():
    from nacal.nacal import retoca_tex, componentes_del_tex
    for o in _objetos_para_retocar():
        tex = o.latex() if hasattr(o, 'latex') else sympy.latex(o)
        assert latex(o) == tex and latex(o, ceros=True, resalta=None) == tex and latex(o, resalta={}) == tex
        partes = componentes_del_tex(tex)
        if partes:                       # la separación en componentes no pierde nada
            cabecera, filas, cierre = partes
            assert cabecera + ''.join(p + '&'.join(f) + s for p, f, s in filas) + cierre == tex
    A = Matrix([[0, 2, 2], [1, -2, -8], [1, 1, 1]])
    for E in (ElimGJ(A), SEL(A, Vector([1, 2, 3])), InvMat(A), Determinante(A), Homogenea(A)):
        assert desarrollo(E, ceros=True, resalta=None) == E.tex == desarrollo(E, resalta={})
    assert retoca_tex('x^2 + 1', ceros=False, resalta={'blue': (1, 1)}) == 'x^2 + 1'

def test_ceros_en_blanco():
    P = Matrix([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    assert latex(P, ceros=False) == '\\left[ \\begin{array}{ccc}&1&\\\\&&1\\\\1&&\\\\ \\end{array} \\right]'
    A = Matrix([[10, 0], [0, -fracc(1, 2)]])
    assert latex(A, ceros=False) == latex(A).replace('&0', '&').replace('0&', '&').replace('1&', '10&')
    M = Matrix([[2, 0], [0, 1]]).apila(I(2), 1)          # las marcas de corte se conservan
    assert latex(M, ceros=False).count('\\hline') == 1 and latex(M, ceros=False).count('0') == 0
    assert latex(M.amplia(Vector([0, 0, 0, 0]), 1), ceros=False).startswith('\\left[ \\begin{array}{cc|c}')
    # en un vector suelto solo si se pide; en un desarrollo, nunca
    assert latex(Vector([1, 0, 2]), ceros=False) == '\\begin{pmatrix}1\\\\\\\\ 2\\end{pmatrix}'
    E = Elim(Sistema([Vector([1, 0]), Vector([2, 0])]))
    assert desarrollo(E, ceros=False) == E.tex
    S = SEL(Matrix([[2, 4], [1, 3]]), Vector([2, 2]))
    sin = desarrollo(S, ceros=False)
    assert sin.count('xrightarrow') == S.tex.count('xrightarrow') and sin.count('\\hline') == S.tex.count('\\hline')
    assert '&0' not in sin and '0&' not in sin and len(sin) < len(S.tex)
    assert desarrollo(S, ceros=False, por_linea=2).startswith('\\begin{aligned}')

def test_resalta():
    import pytest
    A = Matrix([[1, 2], [3, 4]])
    assert latex(A, resalta={'\\HLa': (2, 2)}) == '\\left[ \\begin{array}{cc}1&2\\\\3&\\HLa{4}\\\\ \\end{array} \\right]'
    assert latex(A, resalta={'\\HLa': [(2, 2)]}) == latex(A, resalta={'\\HLa': (2, 2)})
    assert latex(A, resalta={'blue': (1, None)}) == \
        '\\left[ \\begin{array}{cc}{\\color{blue}{1}}&{\\color{blue}{2}}\\\\3&4\\\\ \\end{array} \\right]'
    assert latex(A, resalta={'\\HLa': (None, 1), '\\HLr': (1, 2)}) == \
        '\\left[ \\begin{array}{cc}\\HLa{1}&\\HLr{2}\\\\\\HLa{3}&4\\\\ \\end{array} \\right]'
    assert latex(A, resalta={'\\HLa': (5, 5)}) == latex(A)             # posición que no existe
    # filas numeradas de arriba abajo en una matriz apilada, con sus marcas
    M = A.apila(I(2), 1)
    assert latex(M, resalta={'\\HLr': (4, 2)}).endswith('\\\\ \\hline 1&0\\\\0&\\HLr{1}\\\\ \\end{array} \\right]')
    # vectores: basta el índice, en vertical y en horizontal; las fracciones conservan su separación
    assert latex(Vector([5, 7]), resalta={'\\HLa': 2}) == '\\begin{pmatrix}5\\\\ \\HLa{7}\\end{pmatrix}'
    assert latex(Vector([5, 7], rpr='h'), resalta={'\\HLa': 2}) == '\\begin{pmatrix}5,& \\HLa{7},\\end{pmatrix}'
    assert latex(Vector([fracc(1, 2), 7]), resalta={'\\HLa': 1}) == \
        '\\begin{pmatrix}\\HLa{\\frac{1}{2}}\\\\[0.6ex] 7\\end{pmatrix}'
    assert latex(Sistema([1, 2]), resalta={'\\HLa': 2}) == '\\left[ \\begin{array}{cc}1;& \\HLa{2};\\end{array} \\right]'
    # un cero resaltado se escribe aunque se pida ceros=False
    assert latex(I(2), ceros=False, resalta={'\\HLa': (1, 2)}) == \
        '\\left[ \\begin{array}{cc}1&\\HLa{0}\\\\&1\\\\ \\end{array} \\right]'
    for malo in ({'\\HLa': 'x'}, {'\\HLa': [(1, 2, 3)]}, {'\\HLa': (None, None)}, {'': (1, 1)},
                 {'\\HLa': [1.5]}, [(1, 1)], {'\\HLa': 2}):
        with pytest.raises(ValueError):
            latex(A, resalta=malo)

def test_resalta_en_un_desarrollo():
    import pytest
    from nacal.nacal import trozos_del_desarrollo
    S = SEL(Matrix([[2, 4], [1, 3]]), Vector([2, 2]))
    n = len(trozos_del_desarrollo(S.tex)[0::2])
    assert n == 3
    todos = desarrollo(S, resalta={'\\HLa': (2, 2)})
    assert todos.count('\\HLa{') == n and todos.replace('\\HLa{3}', '3').replace('\\HLa{1}', '1') == S.tex
    dos = desarrollo(S, resalta={0: {'\\HLa': (2, 2)}, 1: {'\\HLa': (2, 2)}})
    assert dos.count('\\HLa{') == 2 and '\\HLa{3}' in dos and '\\HLa{1}' in dos
    ultimo = desarrollo(S, resalta={-1: {'\\HLr': (None, 3)}, '\\HLa': (1, 1)})
    assert ultimo.count('\\HLr{') == 5 and ultimo.count('\\HLa{') == n
    assert trozos_del_desarrollo(ultimo)[0::2][0].count('\\HLr{') == 0
    # los sistemas se numeran en la cadena completa, antes de elegir pasos
    assert desarrollo(S, pasos=[], resalta={1: {'\\HLa': (2, 2)}}).count('\\HLa{') == 0
    assert desarrollo(S, pasos=[], resalta={0: {'\\HLa': (2, 2)}}).count('\\HLa{') == 1
    assert desarrollo(S.tex + '', resalta={'\\HLa': (2, 2)}) == todos          # también con una cadena
    for malo in ({3: {'\\HLa': (2, 2)}}, {-4: {'\\HLa': (2, 2)}}, {0: [(2, 2)]}, {'\\HLa': 2}):
        with pytest.raises(ValueError):
            desarrollo(S, resalta=malo)
    idioma('en')
    try:
        with pytest.raises(ValueError, match='row, column'):
            latex(Matrix([[1, 2], [3, 4]]), resalta={'\\HLa': 2})
    finally:
        idioma('es')


# --- ceros en blanco solo en algunos bloques (0.5.22)

def test_ceros_en_blanco_por_bloques():
    import pytest
    from nacal.nacal import trozos_del_desarrollo
    A = Matrix([[2, 0], [0, 3]])
    M = A.apila(I(2), 1)
    abajo = '\\left[ \\begin{array}{cc}2&0\\\\0&3\\\\ \\hline 1&\\\\&1\\\\ \\end{array} \\right]'
    assert latex(M, ceros=(2, None)) == abajo == latex(M, ceros=[(2, None)])
    assert latex(M, ceros=(1, None)) == '\\left[ \\begin{array}{cc}2&\\\\&3\\\\ \\hline 1&0\\\\0&1\\\\ \\end{array} \\right]'
    assert latex(M, ceros=[(1, None), (2, None)]) == latex(M, ceros=False) == latex(M, ceros=(None, 1))
    assert latex(M, ceros=(3, None)) == latex(M) == latex(M, ceros=True) == latex(M, ceros=None)
    assert latex(A, ceros=(1, 1)) == latex(A, ceros=False)             # sin marcas hay un solo bloque
    # franjas de columnas: matriz ampliada y apilada, con cuatro bloques
    B = A.amplia(Vector([0, 0]), 1).apila(I(3), 1)
    assert latex(B).startswith('\\left[ \\begin{array}{cc|c}')
    assert latex(B, ceros=(None, 2)) == latex(B).replace('&0\\\\', '&\\\\')
    solo = latex(B, ceros=(2, 1))
    assert solo.count('0') == latex(B).count('0') - 4 and '2&0&0\\\\0&3&0\\\\' in solo
    assert latex(B, ceros=[(2, 1), (2, 2), (1, None)]) == latex(B, ceros=False)
    # con resalta, y en un desarrollo (las marcas no cambian de sitio)
    assert latex(M, ceros=(2, None), resalta={'\\HLa': (3, 2)}).endswith('\\hline 1&\\HLa{0}\\\\&1\\\\ \\end{array} \\right]')
    H = Homogenea(Matrix([[1, 0, 2], [0, 1, 3]]))
    antes, despues = trozos_del_desarrollo(H.tex)[0::2], trozos_del_desarrollo(desarrollo(H, ceros=(2, None)))[0::2]
    assert len(antes) == len(despues) > 1
    for a, d in zip(antes, despues):
        arriba_a, abajo_a = a.split('\\hline'); arriba_d, abajo_d = d.split('\\hline')
        assert arriba_a == arriba_d and '0' in abajo_a and '0' not in abajo_d
    # en un desarrollo los vectores no se tocan
    E = Elim(Sistema([Vector([1, 0]), Vector([2, 0])]))
    assert desarrollo(E, ceros=(1, None)) == E.tex
    for malo in (0, 1, 'no', (1, 2, 3), (None, None), [(0, 1)], [1, 2], (1.5, None), {(1, 1)}):
        with pytest.raises(ValueError):
            latex(M, ceros=malo)
    with pytest.raises(ValueError):
        desarrollo(H, ceros=3)


# --- matrices por bloques: símbolos que no conmutan (0.5.23)

def _bloques():
    A, B = simbolosMatriz('A B')
    b1, b2 = simbolosVector('b_1 b_2')
    return A, B, b1, b2

def test_simbolos_de_matrices_y_de_vectores():
    import copy, pickle
    from nacal.nacal import SimboloMatriz, SimboloVector, es_bloque_vector, no_conmuta
    A, B, b1, b2 = _bloques()
    assert isinstance(A, SimboloMatriz) and isinstance(b1, SimboloVector) and isinstance(A, sympy.Symbol)
    assert A.is_commutative is False and b1.is_commutative is False
    assert A*B != B*A and A*A**-1 == 1 and A**-1*A == 1 and sympy.expand(A*(B + A) - A*B - A**2) == 0
    assert simbolosMatriz('A') is A and simbolosMatriz('A') == A
    assert simbolosVector('A') != A and sympy.Symbol('A') != A and sympy.Symbol('A', commutative=False) != A
    assert copy.deepcopy(A) == A and type(pickle.loads(pickle.dumps(b1))) is SimboloVector
    assert simbolosVector('b_1:3') == (b1, b2) and simbolosMatriz('A, B') == (A, B)
    assert str(A**-1*B) == 'A**(-1)*B' and repr(b1) == 'b_1'
    assert latex(A) == '\\boldsymbol{\\mathsf{A}}' and latex(b1) == '\\boldsymbol{b}_{1}'
    assert latex(A**-1*b1) == '\\boldsymbol{\\mathsf{A}}^{-1} \\boldsymbol{b}_{1}'
    assert latex(simbolosMatriz('A_1')) == '\\boldsymbol{\\mathsf{A}}_{1}'
    assert latex(simbolosMatriz('Sigma')) == '\\boldsymbol{\\mathsf{\\Sigma}}'
    # vector: el último factor de los sumandos es un símbolo de vector
    assert es_bloque_vector(b1) and es_bloque_vector(-b1) and es_bloque_vector(A**-1*b1 - A**-1*B*A**-1*b2)
    assert es_bloque_vector(A**-1*(b1 - B*A**-1*b2))
    assert not es_bloque_vector(A) and not es_bloque_vector(A**-1*B) and not es_bloque_vector(2) and not es_bloque_vector(sympy.Symbol('x'))
    assert no_conmuta(A) and no_conmuta(2*A**-1) and no_conmuta(Vector([1, A])) and no_conmuta(Matrix([[1, 2], [3, b1]]))
    assert not no_conmuta(2) and not no_conmuta(sympy.Symbol('x')) and not no_conmuta(Matrix([[1, 2], [3, 4]]))
    assert not no_conmuta('hola') and not no_conmuta(Sistema(['hola', 2])) and not no_conmuta(Sistema([]))

def test_el_factor_de_una_transformacion_multiplica_por_su_lado():
    A, B, b1, b2 = _bloques()
    M = Matrix([[A, B], [0, A]])
    # columnas: por la derecha
    assert M.fullcopy() & T((A**-1, 2)) == Matrix([[A, B*A**-1], [0, 1]])
    assert M.fullcopy() & T((B, 1, 2)) == Matrix([[A, sympy.factor(A*B + B)], [0, A]])
    # filas: por la izquierda
    assert T((A**-1, 1)) & M.fullcopy() == Matrix([[1, A**-1*B], [0, A]])
    assert T((B, 2, 1)) & M.fullcopy() == Matrix([[A, sympy.factor(B + B*A)], [0, A]])
    # un Sistema que no es una matriz: sus elementos se multiplican por la derecha
    assert Sistema([A, B]) & T((B, 1)) == Sistema([A*B, B])
    assert Vector([A, B]) & T((B, 1, 2)) == Vector([A, sympy.factor(A*B + B)])
    # con un factor que conmuta no importa el lado, tampoco si los elementos no conmutan
    x = sympy.Symbol('x')
    assert M.fullcopy() & T((x, 2)) == Matrix([[A, x*B], [0, x*A]]) == ~(T((x, 2)) & (~M))
    assert M.fullcopy() & T((2, 1, 2)) == Matrix([[A, sympy.factor(2*A + B)], [0, A]])
    # una transformación y su inversa
    p = T([(A**-1, 1), (-B*A**-1, 1, 2), {1, 2}, (b1, 2)])
    assert M.fullcopy() & p & p**-1 == M
    # también con símbolos de SymPy declarados no conmutativos
    C, D = sympy.symbols('C D', commutative=False)
    assert Matrix([[C, D], [0, C]]) & T((C**-1, 2)) == Matrix([[C, D*C**-1], [0, 1]])

def test_productos_con_bloques():
    A, B, b1, b2 = _bloques()
    M = Matrix([[A, B], [0, A]])
    assert Vector([A, B])*b1 == Vector([A*b1, B*b1]) and b1*Vector([A, B]) == Vector([b1*A, b1*B])
    assert M*B == Matrix([[A*B, B**2], [0, A*B]]) and B*M == Matrix([[B*A, B**2], [0, B*A]])
    assert M*Vector([b1, b2]) == Vector([A*b1 + B*b2, A*b2])
    N = Matrix([[A**-1, -A**-1*B*A**-1], [0, A**-1]])
    assert M*N == I(2) == N*M
    assert M*M == Matrix([[A**2, sympy.factor(A*B + B*A)], [0, A**2]])
    assert Vector([A, B])*Vector([b1, b2]) == A*b1 + B*b2
    # con números, como siempre
    v = Vector([1, 2])
    assert v*3 == 3*v == Vector([3, 6]) and Matrix([[1, 2], [3, 4]])*2 == Matrix([[2, 4], [6, 8]])

def test_eliminacion_por_bloques_con_pasos_dados():
    A, B, b1, b2 = _bloques()
    M  = Matrix([[A, B], [0, A]])
    MB = M.amplia(Vector([-b1, -b2]), 1).apila(I(2).amplia(V0(2), 1), 1)
    p  = [T([(A**-1, 1), (A**-1, 2)]), T((-B*A**-1, 1, 2)), T([(b1, 1, 3), (b2, 2, 3)])]
    R  = aplicaPasos(MB, p)
    assert (1, 2)|R == I(2).amplia(V0(2), 1)
    y, z = (3, 4)|R|3
    assert sympy.expand(y - (A**-1*b1 - A**-1*B*A**-1*b2)) == 0 and z == A**-1*b2
    assert M*Vector([y, z]) == Vector([b1, b2])
    inversa = (3, 4)|R|(1, 2)
    assert inversa == Matrix([[A**-1, -A**-1*B*A**-1], [0, A**-1]]) and M*inversa == I(2) == inversa*M
    assert R.pasos == [[], p] and R.tex == rprElim(MB, [[], p]) and R.tex.count('xrightarrow') == 3
    assert I(2) & T(p[:2]) == inversa
    assert aplicaPasos(MB, agrupaPasos(p, 1)) == R
    # lo mismo por filas (se aplican empezando por la última de la lista)
    q = [T((A**-1, 1)), T((-B, 2, 1)), T((A**-1, 2))]
    assert aplicaPasos(M, [q, []]) == I(2) and aplicaPasos(I(2), [q, []]) == inversa
    # el caso del encargo, con símbolos de SymPy: lo que antes salía mal
    C, D, c1, c2 = sympy.symbols('A B b_1 b_2', commutative=False)
    S = aplicaPasos(Matrix([[C, D, -c1], [0, C, -c2]]).apila(I(3), 1),
                    [T((C**-1, 1)), T((C**-1, 2)), T((-D*C**-1, 1, 2)), T((c1, 1, 3)), T((c2, 2, 3))])
    assert (1, 2)|S == Matrix([[1, 0, 0], [0, 1, 0]])
    assert sympy.expand((3|S|3) - (C**-1*c1 - C**-1*D*C**-1*c2)) == 0 and 4|S|3 == C**-1*c2

# --- eliminación automática de matrices por bloques (0.5.25)

def _valor_de_un_bloque(e, valores, n=2):
    """Valor de la expresión e (con símbolos que no conmutan) al sustituir
    cada símbolo por la matriz de SymPy indicada; un número c vale c por
    la identidad"""
    e = sympy.sympify(e)
    if e in valores:
        return valores[e]
    if e.is_Add:
        return sum((_valor_de_un_bloque(t, valores, n) for t in e.args), sympy.zeros(n))
    if e.is_Mul:
        producto = sympy.eye(n)
        for t in e.args:
            producto = producto * _valor_de_un_bloque(t, valores, n)
        return producto
    if e.is_Pow:
        return _valor_de_un_bloque(e.base, valores, n) ** int(e.exp)
    return e * sympy.eye(n)

def _matriz_de_bloques(M, valores, n=2):
    return sympy.Matrix(sympy.BlockMatrix([[_valor_de_un_bloque(i|M|j, valores, n) for j in range(1, M.n + 1)]
                                           for i in range(1, M.m + 1)]))

def test_la_eliminacion_automatica_de_una_matriz_por_bloques():
    from nacal.nacal import SimboloMatriz, SimboloMatrizInvertible
    A = simbolosMatriz('A', invertible=True)
    B = simbolosMatriz('B')
    b1, b2 = simbolosVector('b_1 b_2')
    assert isinstance(A, SimboloMatrizInvertible) and isinstance(A, SimboloMatriz) and A.is_commutative is False
    assert A != simbolosMatriz('A') and latex(A) == latex(simbolosMatriz('A'))
    assert all(isinstance(s, SimboloMatrizInvertible) for s in simbolosMatriz('P Q', invertible=True))
    M = Matrix([[A, B], [0, A]])
    inversa = Matrix([[A**-1, -A**-1*B*A**-1], [0, A**-1]])
    # por columnas el factor es el inverso del pivote por la izquierda: p**-1*a
    K = M.K()
    assert K == Matrix([[A, 0], [0, A]]) and K.pasos == [[], [T((-A**-1*B, 1, 2))]]
    assert M.elim(1).pasos == K.pasos and Elim(M) == K and aplicaPasos(M, K.pasos) == K
    assert M.R() == I(2) and ElimGJ(M) == I(2) and aplicaPasos(M, M.R().pasos) == I(2)
    # por filas el factor es el inverso del pivote por la derecha: a*p**-1
    N = Matrix([[A, 0], [B, A]])
    U = N.U()
    assert U == Matrix([[A, 0], [0, A]]) and U.pasos == [[T((-B*A**-1, 1, 2))], []]
    assert aplicaPasos(N, U.pasos) == U and N.UR() == I(2) and ElimGJF(N) == I(2)
    assert aplicaPasos(M, M.UR().pasos) == I(2)
    # la inversa, por columnas, por filas y por ambos lados
    for inv in (InvMat(M), InvMatF(M), InvMatFC(M)):
        assert inv == inversa
    assert all(sympy.expand(e) == (1 if i == j else 0)
               for i, fila in enumerate(~(M*inversa)) for j, e in enumerate(fila))
    # el sistema del examen 17/18 F 5(a)
    solucion = SEL(M, Vector([b1, b2])).solP
    assert sympy.expand((1|solucion) - (A**-1*b1 - A**-1*B*A**-1*b2)) == 0 and 2|solucion == A**-1*b2
    # la matriz no se modifica, y con números entre los bloques (2 es 2I) también se opera
    assert M == Matrix([[A, B], [0, A]])
    P = Matrix([[2, B], [4, A]])
    assert P.elim(1).pasos == [[], [T((-B/2, 1, 2))]] and P.elim(1) == Matrix([[2, 0], [4, A - 2*B]])
    assert Elim(Sistema([A, B])) == Sistema([A, 0]) and Elim(Vector([1, A])) == Vector([1, 0])
    # la escritura del proceso usa los bloques I y 0
    assert '\\boldsymbol{\\mathsf{I}}' in InvMat(M).tex and '\\boldsymbol{\\mathsf{0}}' in InvMat(M).tex

def test_el_pivote_de_una_matriz_por_bloques_ha_de_tener_inversa():
    import pytest
    from nacal.nacal import tiene_inversa
    A = simbolosMatriz('A', invertible=True)
    B, C, D = simbolosMatriz('B C D')
    b1 = simbolosVector('b_1')
    x = sympy.Symbol('x')
    invertibles(None)
    # qué bloques tienen inversa
    assert all(tiene_inversa(e) for e in (A, A**-1, A**2, 2*A, -A, x*A, A*A, 1, 2, x, sympy.Rational(1, 2)))
    assert not any(tiene_inversa(e) for e in (B, A*B, B*A, A + B, A + 1, B**-1, b1, A*b1, 0, x - x,
                                              sympy.Symbol('E', commutative=False)))
    # sin saber que el pivote tiene inversa no se elimina, y el error dice qué bloque es
    for orden, bloque in ((lambda: Matrix([[B, A], [0, A]]).K(), 'bloque B '),
                          (lambda: InvMat(Matrix([[B, A], [0, A]])), 'bloque B '),
                          (lambda: Matrix([[A, B], [C, D]]).R(), r'bloque -C\*A\*\*\(-1\)\*B \+ D '),
                          (lambda: InvMat(Matrix([[A, B], [C, D]])), r'bloque -C\*A\*\*\(-1\)\*B \+ D '),
                          (lambda: Matrix([[b1, A]]).K(), 'bloque b_1 '),
                          (lambda: Matrix([[2, B], [4, A]]).R(), r'bloque A - 2\*B |bloque -2\*B \+ A '),
                          (lambda: Elim(Matrix([[sympy.Symbol('E', commutative=False), 1], [0, 1]])), 'bloque E '),
                          (lambda: Homogenea(Matrix([[A, B]])), 'tenga inversa')):
        with pytest.raises(ValueError, match=bloque):
            orden()
    idioma('en')
    try:
        with pytest.raises(ValueError, match='the block B to be invertible'):
            Elim(Matrix([[B, A], [0, A]]))
    finally:
        idioma('es')
    # si con el pivote no hay nada que anular no se exige la inversa; al normalizar, sí
    Q = Matrix([[B, 0], [0, A]])
    assert Q.K() == Q and Q.K().pasos == [[], []] and Q.U() == Q
    with pytest.raises(ValueError, match='bloque B '):
        Q.R()
    # el determinante no se calcula: el producto de los pivotes no lo es
    for orden in (lambda: Determinante(Matrix([[A, B], [0, A]])), lambda: Matrix([[A, B], [0, A]]).determinante()):
        with pytest.raises(ValueError, match='determinante de una matriz por bloques'):
            orden()
    # los símbolos normales, como siempre
    assert Elim(Matrix([[x, 1], [1, x]])).pasos[1] and Determinante(Matrix([[x, 1], [1, x]])).valor == x**2 - 1

def test_invertibles_declara_bloques_con_inversa():
    import pytest, random
    from nacal.nacal import tiene_inversa
    A = simbolosMatriz('A', invertible=True)
    B, C, D = simbolosMatriz('B C D')
    S = D - C*A**-1*B
    N = Matrix([[A, B], [C, D]])
    invertibles(None)
    try:
        assert invertibles() == [] and invertibles(S) is None and invertibles() == [S]
        invertibles(S, B)
        assert invertibles() == [S, B]                       # sin repetidos
        assert all(tiene_inversa(e) for e in (S, -S, 3*S, sympy.expand(-2*S), S**-1, A*S, B, B**-1*A))
        assert not any(tiene_inversa(e) for e in (C, D, S + 1, D + C*A**-1*B, C*A**-1*B))
        invertibles(None)
        assert invertibles() == [] and not tiene_inversa(S) and not tiene_inversa(B)
        for no_valido in (3, sympy.Symbol('x'), 'x + 1'):
            with pytest.raises(ValueError, match='invertibles espera'):
                invertibles(no_valido)
        assert invertibles() == []
        # la inversa de una matriz 2 por 2 por bloques, con el complemento de Schur
        invertibles(S)
        assert N.K() == Matrix([[A, 0], [C, S]]) and N.U() == Matrix([[A, B], [0, S]]) and N.R() == I(2)
        por_columnas, por_filas = InvMat(N), InvMatF(N)
        assert 2|por_columnas|2 == S**-1 and 2|por_filas|2 == S**-1
        random.seed(20261218)
        azar = lambda: sympy.Matrix(2, 2, lambda i, j: random.randint(-4, 4))
        for _ in range(5):
            valores = {A: azar(), B: azar(), C: azar(), D: azar()}
            while valores[A].det() == 0 or (valores[D] - valores[C]*valores[A].inv()*valores[B]).det() == 0:
                valores = {A: azar(), B: azar(), C: azar(), D: azar()}
            grande = _matriz_de_bloques(N, valores)
            for inversa in (por_columnas, por_filas):
                assert grande * _matriz_de_bloques(inversa, valores) == sympy.eye(4)
    finally:
        invertibles(None)

def test_escritura_de_las_matrices_por_bloques():
    A, B, b1, b2 = _bloques()
    ID, CERO, VCERO = '\\boldsymbol{\\mathsf{I}}', '\\boldsymbol{\\mathsf{0}}', '\\boldsymbol{0}'
    AA, BB = '\\boldsymbol{\\mathsf{A}}', '\\boldsymbol{\\mathsf{B}}'
    M = Matrix([[A, B], [0, A]])
    assert latex(M) == '\\left[ \\begin{array}{cc}' + AA + '&' + BB + '\\\\' + CERO + '&' + AA + '\\\\ \\end{array} \\right]'
    N = Matrix([[1, -1, 2, fracc(1, 2)], [A, 0, 0, 0]])
    assert latex(N) == ('\\left[ \\begin{array}{cccc}' + ID + '&-' + ID + '&2' + ID + '&\\frac{1}{2}' + ID
                        + '\\\\[0.6ex]' + AA + '&' + CERO + '&' + CERO + '&' + CERO + '\\\\ \\end{array} \\right]')
    # en una columna de vectores el cero es el vector nulo
    MB = M.amplia(Vector([-b1, 0]), 1).apila(I(2).amplia(V0(2), 1), 1)
    filas = latex(MB).split('\\\\')
    assert filas[0].endswith('&- \\boldsymbol{b}_{1}') and filas[1] == CERO + '&' + AA + '&' + VCERO
    assert filas[2] == ' \\hline ' + ID + '&' + CERO + '&' + VCERO and latex(MB).startswith('\\left[ \\begin{array}{cc|c}')
    assert latex(Matrix([[A**-1*b1, A], [0, 0]])).count(VCERO) == 1
    # los símbolos de SymPy no conmutativos son matrices
    C = sympy.Symbol('C', commutative=False)
    assert latex(Matrix([[C, 1], [0, C]])) == '\\left[ \\begin{array}{cc}C&' + ID + '\\\\' + CERO + '&C\\\\ \\end{array} \\right]'
    # una matriz sin estos símbolos se escribe como siempre, y las de Python también
    x = sympy.Symbol('x')
    assert latex(Matrix([[x, 1], [0, 1]])) == '\\left[ \\begin{array}{cc}x&1\\\\0&1\\\\ \\end{array} \\right]'
    assert str(M) == '|A B|\n|0 A|' and repr(M) == 'Matrix([Vector([A, 0]), Vector([B, A])])'
    # ceros en blanco y resaltado
    assert latex(M, ceros=False) == latex(M).replace(CERO, '')
    assert latex(MB, ceros=False).count('0') == 0 and latex(MB, ceros=(2, None)).count(CERO) == 1
    assert latex(M, resalta={'\\HLa': (2, 1)}) == latex(M).replace(CERO, '\\HLa{' + CERO + '}')
    # en un desarrollo
    p = [T([(A**-1, 1), (A**-1, 2)]), T((-B*A**-1, 1, 2))]
    tex = rprElim(M.apila(I(2), 1), [[], p], metodo=expand)
    assert tex.count(ID) == 2*3 and '1&' not in tex and '&0' not in tex
    assert tex.endswith(AA + '^{-1}&- ' + AA + '^{-1} ' + BB + ' ' + AA + '^{-1}\\\\' + CERO + '&' + AA + '^{-1}\\\\ \\end{array} \\right]')
    assert desarrollo(tex, ceros=False).count(CERO) == 0


# --- texto delante y detrás de un desarrollo, y ceros por sistema (0.5.24)

def test_antes_y_despues_en_un_desarrollo():
    A = Matrix([[0, 2, 2], [1, -2, -8], [1, 1, 1]])
    E = ElimGJ(A)                                               # 6 matrices
    antes, despues = '\\Mat{A}=', '=\\Mat{R}'
    assert desarrollo(E, antes=antes, despues=despues) == antes + E.tex + despues
    assert desarrollo(E, antes=antes) == antes + E.tex and desarrollo(E, despues=despues) == E.tex + despues
    assert desarrollo(E, antes='', despues='') == E.tex
    # con por_linea cada texto va en la línea de su matriz, dentro del entorno aligned
    sin = desarrollo(E, por_linea=2)
    con = desarrollo(E, por_linea=2, antes=antes, despues=despues)
    abre, cierra = '\\begin{aligned}{}&', '\\end{aligned}'
    assert sin.startswith(abre) and sin.endswith(cierra)
    assert con == abre + antes + sin[len(abre):-len(cierra)] + despues + cierra
    assert con.count('\\\\[1ex]&\\xrightarrow') == 2            # las demás líneas, como siempre
    # una sola línea aunque se pida por_linea, pasos elegidos y compacto
    assert desarrollo(E, por_linea=9, antes=antes, despues=despues) == antes + E.tex + despues
    corto = desarrollo(E, pasos=[], antes=antes, despues=despues)
    assert corto.startswith(antes + latex(A)) and corto.endswith(latex(I(3)) + despues) and corto.count('xrightarrow') == 1
    assert desarrollo(E, compacto=True, antes=antes, despues=despues) == \
        '{\\setlength{\\arraycolsep}{2pt}' + antes + E.tex + despues + '}'
    # el texto no se retoca
    assert desarrollo(E, ceros=False, antes='0=').startswith('0=\\left[')
    assert desarrollo(E.tex + '', antes=antes) == antes + E.tex   # también con una cadena

def test_ceros_por_sistema_en_un_desarrollo():
    import pytest
    from nacal.nacal import trozos_del_desarrollo
    A = Matrix([[1, 2, 0], [0, 1, 1], [0, 0, 1]])
    R = ElimGJ(A.apila(I(3), 1))
    antes = trozos_del_desarrollo(R.tex)[0::2]
    n = len(antes)
    assert n == 3
    despues = trozos_del_desarrollo(desarrollo(R, ceros={0: (2, None), -1: (1, None)}))[0::2]
    assert despues[0] == latex(A.apila(I(3), 1), ceros=(2, None))
    assert despues[1] == antes[1]                                # las no indicadas, con sus ceros
    assert despues[2].split('\\hline')[0].count('0') == 0 and despues[2].split('\\hline')[1] == antes[2].split('\\hline')[1]
    assert desarrollo(R, ceros={}) == R.tex == desarrollo(R, ceros={1: True})
    assert desarrollo(R, ceros={0: False, 1: False, 2: False}) == desarrollo(R, ceros=False)
    assert desarrollo(R, ceros={-1: False, 2: (1, None)}) == desarrollo(R, ceros={2: (1, None)})
    assert desarrollo(R, ceros={n-1: False}) == desarrollo(R, ceros={-1: False})
    # con resalta, con pasos elegidos (se numera en la cadena completa) y con por_linea
    assert desarrollo(R, ceros={0: (2, None)}, resalta={0: {'\\HLa': (1, 1)}}).startswith(
        '\\left[ \\begin{array}{ccc}\\HLa{1}&2&0\\\\0&1&1\\\\0&0&1\\\\ \\hline 1&&\\\\')
    assert desarrollo(R, pasos=[], ceros={1: False}) == desarrollo(R, pasos=[])
    assert desarrollo(R, por_linea=2, ceros={-1: (1, None)}).endswith(despues[2] + '\\end{aligned}')
    for malo in ({3: False}, {-4: False}, {'0': False}, {0: 5}, {True: False}, {0: {0: False}}):
        with pytest.raises(ValueError):
            desarrollo(R, ceros=malo)
    with pytest.raises(ValueError):
        latex(A, ceros={0: False})                               # solo vale en un desarrollo

# --- ecuaciones paramétricas con un parámetro por vector (0.5.26)

def test_ecuaciones_parametricas_con_un_parametro_por_vector():
    import pytest, sympy
    S = Sistema([Vector([0, 1, 0]), Vector([2, 1, 3])])
    E = EAfin(S, Vector([1, 1, 1]))
    punto = latex(E.v)
    v1, v2 = (latex(v) for v in S)
    ini = r'\left\{ \boldsymbol{v}\in\mathbb{R}^3\ \left|\ '
    fin = r'\right. \right\}'
    # por defecto, la matriz por el vector de parámetros (aquí, con el cuantificador)
    assert E.EcParametricas(palabras=False) == E.EcParametricas(palabras=False, parametros=None) == \
        ini + r'\exists\boldsymbol{p}\in\mathbb{R}^2,\; \boldsymbol{v}= ' + punto + '+' + latex(Matrix(S)) + r'\boldsymbol{p}' + fin
    # nombres en una cadena (con espacios o comas) o en una lista
    con_ab = ini + r'\exists a,b\in\mathbb{R},\; \boldsymbol{v}= ' + punto + '+a' + v1 + '+b' + v2 + fin
    assert E.EcParametricas(palabras=False, parametros='a b') == E.EcParametricas(palabras=False, parametros='a, b') == con_ab
    assert E.EcParametricas(palabras=False, parametros=['a', 'b']) == E.EcParametricas(palabras=False, parametros=sympy.symbols('a b')) == con_ab
    assert E.EcParametricas(palabras=False, parametros=[r'\lambda', sympy.Symbol('mu')]) == \
        ini + r'\exists\lambda,\mu\in\mathbb{R},\; \boldsymbol{v}= ' + punto + r'+\lambda' + v1 + r'+\mu' + v2 + fin
    # un solo nombre: con subíndices; True es el nombre p
    assert E.EcParametricas(palabras=False, parametros='a') == \
        ini + r'\exists a_{1},a_{2}\in\mathbb{R},\; \boldsymbol{v}= ' + punto + '+a_{1}' + v1 + '+a_{2}' + v2 + fin
    assert E.EcParametricas(palabras=False, parametros=True) == E.EcParametricas(palabras=False, parametros='p')
    assert E.EcParametricas(palabras=False, parametros=sympy.Symbol('t')) == E.EcParametricas(palabras=False, parametros='t')
    # en un subespacio no se suma el vector nulo
    assert SubEspacio(S).EcParametricas(palabras=False, parametros='a b') == \
        ini + r'\exists a,b\in\mathbb{R},\; \boldsymbol{v}= a' + v1 + '+b' + v2 + fin
    # un solo parámetro no lleva subíndice
    R = EAfin(Sistema([Vector([1, 0, 1])]), Vector([1, 2, 3]), 1)
    assert R.EcParametricas(palabras=False, parametros=True) == \
        ini + r'\exists p\in\mathbb{R},\; \boldsymbol{v}= ' + latex(R.v) + '+p' + latex(Vector([1, 0, 1])) + fin
    # número de nombres equivocado
    for malos in ('a b c', ['a'], []):
        with pytest.raises(ValueError, match='Hay que indicar 2 nombres'):
            E.EcParametricas(palabras=False, parametros=malos)
    with pytest.raises(ValueError, match='Hay que indicar 1 nombre '):
        R.EcParametricas(palabras=False, parametros='a b')

def test_ecuaciones_parametricas_de_dimension_cero_y_de_matrices():
    import pytest
    # dimensión cero: ni parámetros ni cuantificador
    P = EAfin(Sistema([Vector([0, 0])]), Vector([1, 2]))
    solo = r'\left\{ \boldsymbol{v}\in\mathbb{R}^2\ \left|\ \boldsymbol{v}= ' + latex(Vector([1, 2])) + r'\right. \right\}'
    assert P.EcParametricas(parametros=True) == P.EcParametricas(parametros='a', palabras=True) == solo
    assert P.EcParametricas(palabras=False, parametros=[]) == solo
    assert latex(V0(3)) in SubEspacio(Sistema([V0(3)])).EcParametricas(palabras=False, parametros=True)
    with pytest.raises(ValueError):
        P.EcParametricas(palabras=False, parametros=['a'])
    assert P.EcParametricas(palabras=False) == \
        r'\left\{ \boldsymbol{v}\in\mathbb{R}^2\ \left|\ \exists\boldsymbol{p}\in\mathbb{R}^1,\; \boldsymbol{v}= ' \
        + latex(Vector([1, 2])) + '+' + latex(Matrix([V0(2)])) + r'\boldsymbol{p}\right. \right\}'
    # subespacios de matrices
    A, B = Matrix([[1, 0], [0, 1]]), Matrix([[0, 1], [1, 0]])
    M = SubEspacio(Sistema([A, B]))
    assert M.EcParametricas(palabras=False, parametros='a b') == \
        r'\left\{ \pmb{\mathsf{M}}\in\mathbb{R}^{2\times2}\ \left|\ \exists a,b\in\mathbb{R},\; \mathsf{\pmb{M}}= a' \
        + latex(A) + '+b' + latex(B) + r'\right. \right\}'
    C = Matrix([[0, 0], [0, 1]])
    assert ('= ' + latex(C) + '+a' + latex(A) + '+b' + latex(B)) in EAfin(Sistema([A, B]), C, 1).EcParametricas(palabras=False, parametros='a b')

def test_ecuaciones_parametricas_con_palabras():
    import pytest
    S = Sistema([Vector([0, 1, 0]), Vector([2, 1, 3])])
    E = EAfin(S, Vector([1, 1, 1]))
    R = EAfin(Sistema([Vector([1, 0, 1])]), Vector([1, 2, 3]))
    con_simbolo = E.EcParametricas(parametros='a b', palabras=False)
    # desde la 0.5.29, palabras=True es el valor por defecto
    assert E.EcParametricas(parametros='a b') == E.EcParametricas(parametros='a b', palabras=True)
    assert E.EcParametricas() == E.EcParametricas(palabras=True)
    assert E.EcParametricas(parametros='a b', palabras=True) == \
        con_simbolo.replace(r'\exists a,b\in\mathbb{R},\; ', r'\text{existen}\ a,b\in\mathbb{R}\ \text{tales que}\ ')
    assert r'\text{existe}\ a\in\mathbb{R}\ \text{tal que}\ ' in R.EcParametricas(parametros='a', palabras=True)
    # también con la matriz y el vector p (uno solo: en singular)
    assert E.EcParametricas(palabras=True) == \
        E.EcParametricas(palabras=False).replace(r'\exists\boldsymbol{p}\in\mathbb{R}^2,\; ', r'\text{existe}\ \boldsymbol{p}\in\mathbb{R}^2\ \text{tal que}\ ')
    idioma('en')
    try:
        assert r'\text{there exist}\ a,b\in\mathbb{R}\ \text{such that}\ ' in E.EcParametricas(parametros='a b', palabras=True)
        assert r'\text{there exists}\ a\in\mathbb{R}\ \text{such that}\ ' in R.EcParametricas(parametros='a', palabras=True)
        with pytest.raises(ValueError, match='You must give 2 names'):
            E.EcParametricas(parametros='a b c')
    finally:
        idioma('es')
    # la representación de los objetos usa el valor por defecto
    assert E.latex() == E.EcParametricas() + '\\; = \\;' + E.EcCartesianas()

# --- letras del vector y del vector de parámetros en las ecuaciones de un conjunto (0.5.27)

def test_letra_del_vector_en_las_ecuaciones():
    from nacal.nacal import letra_en_negrita
    S = Sistema([Vector([0, 1, 0]), Vector([2, 1, 3])])
    E = EAfin(S, Vector([1, 1, 1]))
    v, p, x, t = (r'\boldsymbol{' + c + '}' for c in 'vpxt')
    # sin los argumentos, o con None, las letras de siempre
    assert E.EcParametricas(vector=None, vector_parametros=None) == E.EcParametricas()
    assert E.EcCartesianas(vector=None) == E.EcCartesianas()
    assert E.EcParametricas().count(v) == 2 and E.EcParametricas().count(p) == 2 and E.EcCartesianas().count(v) == 2
    # un nombre se escribe en negrita y sustituye a la letra en todos los sitios
    assert E.EcParametricas(vector='x') == E.EcParametricas().replace(v, x)
    assert E.EcParametricas(vector_parametros='t') == E.EcParametricas().replace(p, t)
    assert E.EcParametricas(vector='x', vector_parametros='t') == E.EcParametricas().replace(v, x).replace(p, t)
    assert E.EcCartesianas(vector='x') == E.EcCartesianas().replace(v, x)
    assert E.EcParametricas(vector=sympy.Symbol('x')) == E.EcParametricas(vector='x')
    # con las otras escrituras
    assert E.EcParametricas(parametros='a b', vector='x') == E.EcParametricas(parametros='a b').replace(v, x)
    assert E.EcParametricas(palabras=True, vector='x', vector_parametros='t') == \
        E.EcParametricas(palabras=True).replace(v, x).replace(p, t)
    # con parametros no hay vector de parámetros: su letra no se usa
    assert E.EcParametricas(parametros='a b', vector_parametros='t') == E.EcParametricas(parametros='a b')
    # el código LaTeX (con barra invertida) se copia tal cual
    assert E.EcParametricas(vector=r'\Vect{x}', vector_parametros=r'\Vect{t}') == \
        E.EcParametricas().replace(v, r'\Vect{x}').replace(p, r'\Vect{t}')
    assert E.EcCartesianas(vector=r'\Vect{x}') == E.EcCartesianas().replace(v, r'\Vect{x}')
    # en un subespacio, igual
    A = SubEspacio(S)
    assert A.EcParametricas(vector='x', vector_parametros='t') == A.EcParametricas().replace(v, x).replace(p, t)
    assert A.EcCartesianas(vector='x') == A.EcCartesianas().replace(v, x)
    # la función auxiliar
    assert letra_en_negrita(None, 'd') == 'd' and letra_en_negrita('x', 'd') == x
    assert letra_en_negrita('X', 'd', True) == r'\pmb{\mathsf{X}}' and letra_en_negrita(r'\Mat{X}', 'd', True) == r'\Mat{X}'
    # la representación de los objetos no cambia
    assert E.latex() == E.EcParametricas() + '\\; = \\;' + E.EcCartesianas()

def test_letra_de_la_matriz_y_del_vector_de_SEL():
    A, B = Matrix([[1, 0], [0, 1]]), Matrix([[0, 1], [1, 0]])
    M = SubEspacio(Sistema([A, B]))
    X = r'\pmb{\mathsf{X}}'
    assert M.EcParametricas(vector='X') == M.EcParametricas().replace(r'\pmb{\mathsf{M}}', X).replace(r'\mathsf{\pmb{M}}', X)
    assert M.EcParametricas(parametros='a b', vector='X').count(X) == 2
    assert M.EcCartesianas(vector='X') == M.EcCartesianas().replace(r'\mathsf{\pmb{M}}', X)
    assert 'vec(' + X + ')=' in M.EcCartesianas(vector='X')
    s = SEL(Matrix([[1, 2], [2, 4]]), Vector([1, 2]))
    assert s.EcCombinacion(vector=None) == s.EcCombinacion()
    assert s.EcCombinacion(vector='x') == s.EcCombinacion().replace(r'\boldsymbol{v}', r'\boldsymbol{x}')
    assert s.EcCombinacion().count(r'\boldsymbol{v}') == 2
    assert s.eafin.EcParametricas(vector='x', vector_parametros='t').count(r'\boldsymbol{x}') == 2

# --- mensaje de un Vector con algo que no es un número (0.5.32)

def test_mensaje_de_un_vector_con_algo_que_no_es_un_numero():
    import pytest, sympy
    y, z = sympy.symbols('y z')
    x = Vector([1, 2, 3])                     # un nombre de letra reutilizado
    with pytest.raises(ValueError, match='La componente 1 del vector no es un número ni un parámetro: es de tipo Vector'):
        Matrix([[1, 2, 3], [4, 5, 6]]) * Vector([x, y, z])
    with pytest.raises(ValueError, match='componente 2 .* tipo str'):
        Vector([1, 'a'])
    with pytest.raises(ValueError, match='no con algo de tipo int'):
        Vector(5)
    assert Vector([y, z, sympy.Rational(1, 2)]).n == 3
    idioma('en')
    try:
        with pytest.raises(ValueError, match='Component 2 of the vector .* type Vector'):
            Vector([y, x])
    finally:
        idioma('es')


# 0.5.34: fallos encontrados en la revisión de la documentación

def test_normalizada_por_filas():
    A = Matrix([[3, 0], [4, 5]])
    assert A.normalizada('Filas') == ~((~A).normalizada())
    assert A.normalizada('Filas') != A.normalizada()
    assert 1|A.normalizada('Filas') == Vector([1, 0])

def test_InvMatF_e_InvMatFC_aplican_sust():
    a = sympy.Symbol('a')
    M = Matrix([[a, 1], [0, 1]])
    inversa = InvMat(M, sust=[(a, 2)])
    assert inversa == Matrix([[sympy.Rational(1, 2), -sympy.Rational(1, 2)], [0, 1]])
    assert InvMatF(M, sust=[(a, 2)]) == inversa
    assert InvMatFC(M, sust=[(a, 2)]) == inversa

def test_fullcopy_no_comparte_la_lista_ni_las_marcas():
    v = Vector([1, 2, 3])
    w = v.fullcopy()
    w.lista[0] = 99
    w.corteSistema.add(1)
    assert v == Vector([1, 2, 3]) and v.corteSistema == set()

def test_la_suma_no_cambia_el_primer_sumando():
    A, B = Vector([1, 2]), Vector([3, 4])
    B.corteSistema = {1}
    assert (A + B).corteSistema == {1} and (A - B).corteSistema == {1}
    assert A.corteSistema == set()

def test_concatena_matrices_de_distinto_numero_de_filas():
    with pytest.warns(UserWarning, match='distinto número de filas'):
        S = Matrix([[1, 2], [3, 4]]).concatena(Matrix([[1], [2], [3]]))
    assert type(S) is Sistema
    assert type(Matrix([[1, 2], [3, 4]]).concatena(Matrix([[5], [6]]))) is Matrix
    assert type(Vector([1, 2]).concatena(Vector([3]))) is Vector

def test_ayuda_de_la_suma():
    assert 'sumar dos Sistemas' in Sistema.__add__.__doc__

def test_mensaje_del_producto_con_el_sistema_de_la_izquierda():
    with pytest.raises(ValueError, match='sistema de la izquierda'):
        Sistema([1, Vector([1])]) * Vector([1, 1])

def test_SEL_sin_solucion_no_es_determinado():
    assert SEL(Matrix([[1, 0], [0, 1], [1, 1]]), Vector([1, 1, 0])).determinado is False
    assert SEL(Matrix([[1, 2], [3, 4]]), Vector([5, 6])).determinado is True
    A = Matrix([[1, 0], [0, 1], [1, 1]])
    assert SEL(A, Sistema([Vector([1, 1, 2]), Vector([1, 1, 0])])).determinado is False
    assert SEL(A, Sistema([Vector([1, 1, 2]), Vector([1, 0, 1])])).determinado is True


def test_subs_de_T_conserva_rpr():
    assert T((2, 1), rpr='h').subs([]).rpr == 'h'
    assert T((2, 1)).subs([]).rpr == 'v'


def test_espectro_con_valores_que_no_son_autovalores():
    A = Matrix([[2, 1], [1, 2]])
    with pytest.raises(ValueError, match=r'no son autovalores de la matriz: \[2\]'):
        DiagonalizaS(A, [1, 2])


def test_csis_sin_argumentos_quita_las_marcas():
    S = Sistema([1, 2, 3])
    assert latex(S.copy().csis({1}).csis()) == latex(S)


def test_mensajes_del_espectro_en_los_dos_idiomas():
    A = Matrix([[2, 1], [1, 2]])
    casos = [((1, 3), 'una lista', 'a list'),
             ([1], 'número inadecuado', 'wrong number'),
             ([1, 1], 'lista correcta', 'correct list')]
    try:
        for espectro, es, en in casos:
            idioma('es')
            with pytest.raises(ValueError, match=es):
                DiagonalizaS(A, espectro)
            idioma('en')
            with pytest.raises(ValueError, match=en):
                DiagonalizaS(A, espectro)
    finally:
        idioma('es')


def test_rep_fuera_de_un_notebook_no_escribe_nada(capsys):
    SEL(Matrix([[1, 2], [3, 4]]), Vector([1, 1]), 1)
    Elim(Matrix([[1, 2], [3, 4]]), 1)
    assert capsys.readouterr().out == ''


def test_combinacion_tex():
    assert combinacion_tex([3, -2, 0], ['a', 'b', 'c']) == '3 a - 2 b'
    assert combinacion_tex([3, -2, 0], ['a', 'b', 'c'], ceros=True) == '3 a - 2 b + 0 c'
    a, b = sympy.symbols('a b')
    assert combinacion_tex([a + b, -1], [sympy.Symbol('u'), 'v']) == r'\left(a + b\right) u - v'
    assert combinacion_tex([0, 0], ['x', 'y']) == '0'


def test_nucleo_de_una_funcion_lineal_no_inyectiva():
    f = FuncionLineal(Sistema([Vector([1, 0]), Vector([0, 1])]),
                      Sistema([Vector([1, 1]), Vector([2, 2])]))
    assert f.nucleo == SubEspacio(Sistema([Vector([-2, 1])]))
    assert Vector([1, 1]) in f.preimagen_de(Vector([3, 3]))
    g = FuncionLineal(Sistema([Vector([1, 0, 0]), Vector([0, 1, 0]), Vector([0, 0, 1])]),
                      Sistema([Vector([1, 0]), Vector([0, 1]), Vector([1, 1])]))
    assert g.nucleo.dim == 1 and Vector([1, 1, -1]) in g.nucleo
    h = FuncionLineal(Sistema([Vector([1, 0]), Vector([0, 1])]),
                      Sistema([Vector([1, 1]), Vector([0, 2])]))
    assert h.nucleo.dim == 0 and h.es_invertible()


def test_errores_de_quien_empieza():
    try:
        for lengua, tupla, falta_T, numero in (
                ('es', r'escriba T\(\(2, 1, 3\)\)', r'escriba T\(\(2, 1, 2\)\)', r'A - 6\*I\(A.n\)'),
                ('en', r'write T\(\(2, 1, 3\)\)', r'write T\(\(2, 1, 2\)\)', r'A - 6\*I\(A.n\)')):
            idioma(lengua)
            with pytest.raises(ValueError, match=tupla):
                T(2, 1, 3)
            with pytest.raises(ValueError, match=falta_T):
                I(2) & (2, 1, 2)
            with pytest.raises(ValueError, match=falta_T):
                (2, 1, 2) & I(2)
            with pytest.raises(ValueError, match=numero):
                I(2) - 6
            with pytest.raises(ValueError, match=numero):
                I(2) + 6
            with pytest.raises(ValueError):
                T(5)
    finally:
        idioma('es')
    assert T((2, 1, 3)).abreviaturas == [(2, 1, 3)]
    assert T([(2, 1), {1, 2}]).abreviaturas == [(2, 1), {1, 2}]


def test_repsust_hace_lo_mismo_en_todas_las_ordenes_con_sust():
    """Con `sust`, el desarrollo conserva los símbolos salvo que se pida `repsust=1`

    Hasta la 0.5.45, `Homogenea`, `SEL`, `Interseccion` y `Cartesianas`
    dibujaban siempre el desarrollo con la sustitución hecha y `repsust`
    no tenía efecto, al contrario que en `K`, `Elim` e `InvMat`.
    """
    z = sympy.symbols('zeta')
    B, b = Matrix([[1, z], [1, 2]]), Vector([1, z])
    ordenes = [lambda **k: B.K(sust=[(z, 2)], **k),
               lambda **k: InvMat(B, sust=[(z, 3)], **k),
               lambda **k: Homogenea(B, sust=[(z, 2)], **k),
               lambda **k: SEL(B, b, sust=[(z, 3)], **k),
               lambda **k: SEL(B, Matrix([b, 2*b]), sust=[(z, 3)], **k),
               lambda **k: Interseccion(B, B, sust=[(z, 2)], **k),
               lambda **k: Cartesianas(Sistema([Vector([1, z, 0])]), Vector([1, 1, z]), sust=[(z, 2)], **k)]
    for orden in ordenes:
        assert 'zeta' in str(orden().tex)
        assert 'zeta' not in str(orden(repsust=1).tex)
    # el resultado no depende de repsust
    assert SEL(B, b, sust=[(z, 3)]).solP == SEL(B, b, sust=[(z, 3)], repsust=1).solP == SEL(B.subs((z, 3)), b.subs((z, 3))).solP
    assert Homogenea(B, sust=[(z, 2)]).sgen == Homogenea(B.subs((z, 2))).sgen
    # con repsust=1 el desarrollo es el de la matriz ya sustituida
    assert str(SEL(B, b, sust=[(z, 3)], repsust=1).tex) == str(SEL(B.subs((z, 3)), b.subs((z, 3))).tex)
    assert str(Homogenea(B, sust=[(z, 2)], repsust=1).tex) == str(Homogenea(B.subs((z, 2))).tex)


def test_repsust_en_determinante_y_diagonalizaciones():
    """Con sust se calcula con el valor; el desarrollo se dibuja con el
    símbolo salvo que se pida repsust (como en la eliminación)."""
    # la diagonalización por semejanza no admite sust desde la 0.5.63 (véase test_argumentos.py)
    z = sympy.symbols('zeta')
    A = Matrix([[1, z], [z, 4]])
    S = Matrix([[z, 0], [1, 3]])
    ordenes = [
        (lambda **k: Determinante(A, **k),         lambda: Determinante(A.subs([(z, 2)]))),
        (lambda **k: DiagonalizaC(A, **k),         lambda: DiagonalizaC(A.subs([(z, 2)]))),
    ]
    for orden, con_el_valor in ordenes:
        simbolo = orden(sust=[(z, 2)])
        valor   = orden(sust=[(z, 2)], repsust=1)
        assert 'zeta' in simbolo.tex
        assert 'zeta' not in valor.tex
        assert valor.tex == con_el_valor().tex
        assert getattr(simbolo, 'valor', simbolo) == getattr(valor, 'valor', valor)
    assert A.determinante(sust=[(z, 2)]) == 0
    assert A.determinante(sust=[(z, 2)], repsust=1) == 0


def test_repre_elige_la_letra_del_vector_en_subespacios_y_espacios_afines():
    A = Matrix([[1, 1, 1], [1, 2, 3]])
    E = SEL(A, Vector([1, 2])).eafin
    S = SubEspacio(A)
    x, v = r'boldsymbol{x}', r'boldsymbol{v}'
    for C in (E, S):
        X = C.repre('x')
        for tex in (latex(X), X.latex(), X.EcParametricas(), X.EcCartesianas(), C.latex(vector='x')):
            assert x in tex and v not in tex
        for tex in (latex(C), C.EcParametricas(), C.EcCartesianas(), latex(X.repre())):
            assert v in tex and x not in tex
        assert X == C
        assert 'boldsymbol{y}' in X.EcParametricas(vector='y')


def test_fracciones_pequenas_y_parentesis_con_barra_inclinada():
    Ae = Matrix([[1, 2, -1, 1], [-1, -2, 3, 5], [-1, -2, -1, -7]])
    be = Vector([1, 5, -7])
    A  = Matrix([[fracc(1, 2), 0], [fracc(1, 2), fracc(9, 10)]])
    despejadas = lambda: SEL(Ae, be).EcDespejadas(libres=(1, 4), incognitas='x y z w')
    antes, matriz = despejadas(), latex(A)
    try:
        for nombre in ('pequeñas', 'pequenas'):
            fracciones(nombre)
            assert fracciones() == 'pequeñas'
            assert r'\tfrac{1}{2} x' in despejadas() and r'\frac{' not in despejadas()
            assert ecuaciones(Matrix([[fracc(3, 4), 1]]), Vector([fracc(1, 2)])) == r'\tfrac{3}{4} x + y=\tfrac{1}{2}'
            assert latex(A) == matriz.replace(r'\frac{', r'\tfrac{')      # conserva la separación de filas
            assert r'\frac{' not in SEL(A, Vector([1, fracc(1, 3)])).tex
        fracciones('inclinadas')
        assert r'\left(1 / 2\right) x' in despejadas()
        assert combinacion_tex([fracc(1, 2), 2], ['x', None]) == r'\left(1 / 2\right) x + 2'
        with pytest.raises(ValueError):
            fracciones('enormes')
    finally:
        fracciones('separadas')
    assert despejadas() == antes and latex(A) == matriz


def test_apila_dice_por_que_no_se_puede_apilar():
    import pytest
    from nacal import Matrix, Vector, I, idioma
    A = Matrix([[1, 2], [3, 4]])
    with pytest.raises(ValueError, match='distinto número de columnas .2 y 3.'):
        A.apila(I(3))
    with pytest.raises(ValueError, match='tipo Vector'):
        A.apila(Vector([1, 2]))
    with pytest.raises(ValueError, match='distinto número de columnas'):
        A.apila([I(2), I(3)])
    idioma('en')
    try:
        with pytest.raises(ValueError, match='different numbers of columns'):
            A.apila(I(3))
    finally:
        idioma('es')
    assert A.apila([I(2), I(2)], 1).m == 6


# --- versión 0.5.52: lo que encontró el cotejo de la documentación con el código
def test_transformacion_con_un_indice_que_no_existe():
    A = Matrix([[1, 2, 3], [4, 5, 6]])
    for t in (T((1, 1, 5)), T((5, 4)), T((1, 5, 1)), T({1, 5})):
        with pytest.raises(IndexError, match='3 columnas: no existe la columna'):
            Matrix(A) & t
    for t in (T((1, 1, 3)), T((5, 3)), T((1, 3, 1)), T({1, 3})):
        with pytest.raises(IndexError, match='2 filas: no existe la fila 3'):
            t & Matrix(A)
    with pytest.raises(IndexError, match='2 componentes: no existe la componente 3'):
        Vector([1, 2]) & T((2, 3))
    # una transformación que no se puede aplicar no modifica la matriz
    B = Matrix(A)
    with pytest.raises(IndexError):
        B & T([(2, 1), (1, 1, 5)])
    assert (Matrix(A) & T((2, 1))) == B


def test_TrC_y_TrF_son_T_en_todas_las_ordenes():
    M = Matrix([[1, 1, 1], [1, 2, 2], [1, 2, 3]]);  F = Matrix([[2, 4], [1, 5]])
    for X in (M.K(), InvMat(M), InvMatF(M), InvMatFC(M), M**-1, M.inversa(),
              DiagonalizaS(F, [6, 1]), DiagonalizaC(Matrix([[1, 2], [2, 1]]))):
        assert isinstance(X.TrC, T) and isinstance(X.TrF, T)
    assert I(3) & InvMat(M).TrC == M**-1
    assert InvMatF(M).TrF & I(3) == M**-1
    assert I(3) & (M**-1).TrC**-1 == M
    D = DiagonalizaS(F, [6, 1])
    assert D.TrF & Matrix(F) & D.TrC == D and I(2) & D.TrC == D.S
    assert all(isinstance(t, T) for t in InvMat(M).TrC) and isinstance(InvMat(M).pasos[1], list)


def test_base_de_un_subespacio_con_sust():
    k = sympy.symbols('k')
    Z = Sistema([Vector([1, k, 0]), Vector([k, 1, 0])])
    S = SubEspacio(Z, sust=[(k, 1)])
    assert S.dim == 1 and S.base == Sistema([Vector([1, 1, 0])])
    assert all(v in S for v in S.base)
    assert Z == Sistema([Vector([1, k, 0]), Vector([k, 1, 0])])       # no modifica los datos
    assert SubEspacio(Z).base == Z


def test_repre_en_las_cartesianas_desarrolladas_de_un_espacio_afin():
    E = SEL(Matrix([[1, 2, 0], [0, 1, 1]]), Vector([3, 1])).eafin
    assert 'x_{1} + 2 x_{2}=3' in E.repre('x').EcCartesianas(desarrolladas=True)
    assert 'v_{1} + 2 v_{2}=3' in E.EcCartesianas(desarrolladas=True)
    assert 'y_{1} + 2 y_{2}=3' in E.repre('x').EcCartesianas(desarrolladas=True, vector='y')


def test_amplia_avisa_si_el_resultado_no_es_una_matriz():
    A = Matrix([[1, 2, 3], [4, 5, 6]])
    with pytest.warns(UserWarning, match='no es un Vector de 2 componentes'):
        assert type(A.amplia(V1(3))) is Sistema
    with pytest.warns(UserWarning):
        A.amplia(I(2))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert isinstance(A.amplia(V1(2)), Matrix)
        assert isinstance(A.amplia([V1(2), V0(2)]), Matrix)
        Sistema([1, 2]).amplia(3)


def test_det_de_orden_uno_con_sust_y_es_triangular_con_ceros_sin_simplificar():
    k = sympy.symbols('k')
    assert Matrix([[k]]).det(sust=[(k, 2)]) == 2 and Matrix([[k]]).det() == k
    assert Matrix([[1, 2], [(a+1)**2 - a**2 - 2*a - 1, 3]]).es_triangularSup()
    assert not Matrix([[1, 2], [a, 3]]).es_triangularSup()
    assert Matrix([[1, 0], [0, 3]]).es_diagonal() and not Matrix([[1, 0], [2, 3]]).es_diagonal()


def test_indices_nulos_y_no_nulos():
    k = sympy.symbols('k')
    K = Matrix([[1, 0, 0], [2, 0, 3]])
    assert K.indices_nulos() == [2] and K.indices_no_nulos() == [1, 3]
    assert K | K.indices_no_nulos() == Matrix([[1, 0], [2, 3]])
    assert Vector([0, 5, 0]).indices_nulos() == [1, 3] and Sistema([]).indices_nulos() == []
    Mk = Matrix([[1, k - 1], [0, 0]])
    assert Mk.indices_no_nulos() == [1, 2] and Mk.indices_no_nulos(sust=[(k, 1)]) == [1]
    G = Matrix([[1, 2, 0], [1, 2, 1], [0, 0, 1]]).GS()
    assert G.indices_nulos() == [2] and (G | G.indices_no_nulos()).normalizada().n == 2
    A = Matrix([[1, 2, 3], [2, 4, 7], [1, 3, 5]])
    assert len(A.K().indices_no_nulos()) == A.rango()


def test_GS_guarda_el_desarrollo():
    """Desde la 0.5.53 GS guarda pasos, TrC, TrF y tex (con los coeficientes del libro)"""
    for M in (Matrix([[1, 1, 0], [1, 0, 1], [0, 1, 1]]),
              Matrix([[1, 2, 0], [1, 2, 1], [0, 0, 1]]),      # la segunda columna queda nula
              Matrix([[1], [2]]),
              Matrix([[0, 1], [0, 1]])):
        G = M.GS()
        assert Matrix(M) & G.TrC == G
        assert G.TrF == T([]) and len(G.pasos[1]) == max(M.n - 1, 0)
        assert G.tex.count('xrightarrow') == sum(1 for paso in G.pasos[1] if paso.abreviaturas)
    G = Matrix([[1, 2, 0], [1, 2, 1], [0, 0, 1]]).GS()
    assert r'\boldsymbol{z}_{2}=\boldsymbol{0}' in G.tex          # columna anterior nula: sin coeficiente
    assert r'a_{1}=\frac{\boldsymbol{y}_{2}\cdot\boldsymbol{z}_{1}}{\boldsymbol{z}_{1}\cdot\boldsymbol{z}_{1}}=\frac{4}{2}=2' in G.tex
    assert G.tex.startswith(r'\begin{aligned}') and Matrix([[1], [2]]).GS().tex.count('aligned') == 0


def test_simetrica_y_antisimetrica_con_letras():
    """Comprueban que la diferencia (o la suma) con la transpuesta es nula, no la escritura"""
    a = sympy.symbols('a')
    assert Matrix([[1, (a+1)**2], [a**2+2*a+1, 1]]).es_simetrica()
    assert Matrix([[0, (a+1)**2], [-a**2-2*a-1, 0]]).es_antisimetrica()
    assert not Matrix([[1, 2], [3, 4]]).es_simetrica()
    assert not Matrix([[1, 2, 3], [2, 1, 1]]).es_simetrica()          # no cuadrada
    assert not Matrix([[1, 2], [-2, 0]]).es_antisimetrica()
    assert Matrix([[1, 2], [2, 5]]).es_simetrica() and Matrix([[0, 2], [-2, 0]]).es_antisimetrica()


def test_el_selector_de_un_Polinomio_conserva_la_variable():
    t = sympy.symbols('t')
    p = Polinomio(1 + 2*t + 3*t**2)
    assert (p | (1, 3)).variable == t and (p | slice(1, 2)).variable == t
    assert (p | (1, 3)) + p == Polinomio(2 + 5*t + 3*t**2)
    assert (p | 2) == 2 and (p | 7) == 0


def test_det_no_calcula_con_bloques():
    """det() da el mismo error que determinante() con símbolos que no conmutan"""
    Ai = simbolosMatriz('A', invertible=True)
    M = Matrix([[Ai, Ai], [0*Ai, Ai]])
    with pytest.raises(ValueError):
        M.det()
    with pytest.raises(ValueError):
        M.determinante()
    assert Matrix([[1, 2], [3, 4]]).det() == -2


def test_espejo_de_una_transformacion():
    t = T([(2, 1, 3), (5, 2)])
    assert t.espejo() == T([(2, 3, 1), (5, 2)])
    assert t.espejo() & I(3) == I(3) & t


# --- flechas en DiagonalizaC y aplicaPasos, y agrupaPasos con dos lados (0.5.55)

def test_flechas_de_DiagonalizaC():
    q = sympy.symbols('q')
    A = Matrix([[1, 2, 0], [2, 1, 3], [0, 3, q]])
    D = DiagonalizaC(A)
    assert D.tex == rprElimFyC(A, D.pasos) == A.diagonalizaC().tex == DiagonalizaC(A, flechas='juntas').tex
    assert D.tex.count('xrightarrow') == 2
    S = DiagonalizaC(A, flechas='separadas')
    assert S.tex == rprElimCF(A, D.pasos) and S.tex.count('xrightarrow') == 4
    C = DiagonalizaC(A, flechas='con_identidad')
    assert C.tex == rprElimFyC(A.apila(I(3), 1), D.pasos)
    assert S == D == C and S.B == D.B == C.B and ~D.B * A * D.B == D
    # con sust, el desarrollo lleva la letra salvo que se pida repsust
    assert 'q' in DiagonalizaC(A, sust=[(q, 7)]).tex
    assert 'q' not in DiagonalizaC(A, sust=[(q, 7)], repsust=1).tex
    assert 'q' not in DiagonalizaC(A, sust=[(q, 7)], repsust=1, flechas='con_identidad').tex
    for orden in (lambda: DiagonalizaC(A, flechas='otra'), lambda: A.diagonalizaC(flechas=1)):
        with pytest.raises(ValueError):
            orden()


def test_flechas_de_aplicaPasos():
    A = Matrix([[0, 1, 2, 1], [1, 0, 1, 3], [2, 1, 0, 1], [1, 3, 1, 2]])
    D = DiagonalizaC(A)
    R = aplicaPasos(A, D.pasos, flechas='juntas')
    assert R == D and R.tex == D.tex and R.pasos == D.pasos
    assert aplicaPasos(A, D.pasos).tex == aplicaPasos(A, D.pasos, flechas='separadas').tex == rprElim(A, D.pasos)
    # con la identidad debajo, y continuando un desarrollo anterior
    assert aplicaPasos(A.apila(I(4), 1), D.pasos, flechas='juntas').tex == DiagonalizaC(A, flechas='con_identidad').tex
    mitad = [D.pasos[0][2:], D.pasos[1][:2]]
    resto = [D.pasos[0][:2], D.pasos[1][2:]]
    dos = aplicaPasos(aplicaPasos(A, mitad, flechas='juntas'), resto, flechas='juntas')
    assert dos == D and dos.tex == D.tex and dos.pasos == D.pasos
    # con repsust, también la matriz inicial lleva el valor
    q = sympy.symbols('q')
    B = Matrix([[1, q], [q, 1]])
    p = [[T((-2, 1, 2))], [T((-2, 1, 2))]]
    assert 'q' in aplicaPasos(B, p, sust=[(q, 2)], flechas='juntas').tex
    assert 'q' not in aplicaPasos(B, p, sust=[(q, 2)], repsust=1, flechas='juntas').tex
    with pytest.raises(ValueError):
        aplicaPasos(A, D.pasos, flechas='con_identidad')
    with pytest.raises(ValueError):
        aplicaPasos(A, [[], D.pasos[1]], flechas='juntas')      # distinto número de pasos


def test_agrupaPasos_con_dos_lados():
    A = Matrix([[0, 1, 2, 1], [1, 0, 1, 3], [2, 1, 0, 1], [1, 3, 1, 2]])
    D = DiagonalizaC(A)
    n = len(D.TrC.abreviaturas)
    assert n == 13
    for cortes, flechas in ((None, 1), (1, 13), (2, 7), (3, 5), ([4], 2), ([1, 5], 3)):
        g = agrupaPasos(D.pasos, cortes)
        assert len(g[0]) == len(g[1]) == flechas
        R = aplicaPasos(A, g, flechas='juntas')
        assert R == D and R.tex.count('xrightarrow') == flechas
    # las formas que se escribían a mano
    p = T(D.pasos[1])
    ab = p.abreviaturas
    assert agrupaPasos(D.pasos) == [[T(D.pasos[0])], [T(D.pasos[1])]]
    assert agrupaPasos([[~p], [p]], [4]) == [[~T(ab[:4]), ~T(ab[4:])][::-1], [T(ab[:4]), T(ab[4:])]]
    # solo por la izquierda
    U = Matrix([[1, 2, 3], [2, 5, 7], [1, 1, 4]]).U()
    assert U.pasos[0] and not U.pasos[1]
    for cortes in (None, 1, 2, [1]):
        g = agrupaPasos(U.pasos, cortes)
        assert g[1] == [] and aplicaPasos(Matrix([[1, 2, 3], [2, 5, 7], [1, 1, 4]]), g) == U
    assert [t.abreviaturas for t in agrupaPasos(U.pasos, 1)[0]] == [[x] for x in T(U.pasos[0]).abreviaturas]
    with pytest.raises(ValueError, match='por la izquierda'):
        agrupaPasos([[T((2, 1))], D.pasos[1]], 1)


def test_posiciones_pivotes():
    k = sympy.symbols('k')
    K = Matrix([[0, 0, 1], [2, 0, 0], [2, 0, 3]])
    assert K.posiciones_pivotes() == [(1, 2), (3, 1)]                 # (columna, fila)
    assert [i | K | j for j, i in K.posiciones_pivotes()] == [2, 1]
    assert list(K.posiciones_pivotes()[0]) == primer_no_nulo(K)
    assert M0(2, 3).posiciones_pivotes() == [] and I(3).posiciones_pivotes() == [(1, 1), (2, 2), (3, 3)]
    # lo que se escribía con primer_no_nulo()
    A = Matrix([[1, 2, 0, 1], [2, 4, 0, 2], [1, 3, 1, 0]])
    L = A.L()
    assert L.posiciones_pivotes() == [(j, (L | j).primer_no_nulo()[0]) for j in L.indices_no_nulos()]
    assert L.posiciones_pivotes() == [(1, 1), (2, 3)] and sorted(i for j, i in L.posiciones_pivotes()) == [1, 3]      # un pivote fuera de la diagonal
    assert len(A.K().posiciones_pivotes()) == A.rango()
    # con un parámetro
    Mk = Matrix([[1, 0], [2, k - 1]])
    assert Mk.posiciones_pivotes() == [(1, 1), (2, 2)] and Mk.posiciones_pivotes(sust=[(k, 1)]) == [(1, 1)]
    with pytest.raises(ValueError):
        Vector([1, 2]).posiciones_pivotes()
    # un Sistema de matrices: la posición completa de cada pivote
    S = Sistema([Matrix([[0, 1], [1, 0]]), Matrix([[0, 0], [0, 1]])])
    assert S.posiciones_pivotes() == [(1, 1, 2), (2, 2, 2)] == [tuple([j] + primer_no_nulo(M)) for j, M in enumerate(S, 1)]


def test_SubEspacio_de_polinomios_de_distinto_grado():
    t = sympy.symbols('t')
    P = SubEspacio(Sistema([Polinomio(1 + t), Polinomio(t + t**2), Polinomio(1 + 2*t + t**2)]))
    assert P.dim == 2 and P.Rn == 3 and P.cart == Matrix([[1, -1, 1]])
    assert Polinomio(1 - t**2) in P and Polinomio(1 + t) in P
    assert Polinomio(t) not in P and Polinomio(1 + t**3) not in P and Polinomio(2, variable=t) not in P
    assert Polinomio([1, 0, -1, 0, 0], variable=t) in P            # coeficientes nulos de más
    # igual que con todos los polinomios escritos con la misma longitud
    assert P == SubEspacio(Sistema([Polinomio([1, 1, 0], variable=t), Polinomio(t + t**2)]))
    # operaciones entre subespacios de distinto grado máximo
    P1 = SubEspacio(Sistema([Polinomio(1 + t)]))
    P3 = SubEspacio(Sistema([Polinomio(1 + t), Polinomio(t**3)]))
    assert P1.contenido_en(P) and not P.contenido_en(P1) and P != P3 and P + P1 == P
    assert (P + P3).dim == 3 and (P & P3) == P1 and (P1 & P) == P1
    # se puede representar, y el subespacio nulo es de polinomios
    assert 'mathbb{R}^3' in latex(P)
    Z = SubEspacio(Sistema([Polinomio(0*t)]))
    assert Z.dim == 0 and Polinomio(0, variable=t) in Z and Polinomio(t) not in Z and (P & Z).dim == 0


def test_SubEspacio_de_matrices_por_ecuaciones():
    def E(i, j):
        return Matrix([[1 if (r, c) == (i, j) else 0 for c in range(1, 4)] for r in range(1, 4)])
    U = ~SubEspacio(Sistema([E(2, 1), E(3, 1), E(3, 2)]))           # triangulares superiores
    S = ~SubEspacio(Sistema([E(1, 2) - E(2, 1), E(1, 3) - E(3, 1), E(2, 3) - E(3, 2)]))   # simétricas
    assert (U.dim, S.dim, (U & S).dim, (U + S).dim) == (6, 6, 3, 9)
    assert U == SubEspacio(Sistema([E(i, j) for i in range(1, 4) for j in range(i, 4)]))
    A = Matrix([[1, 2, 3], [0, 4, 5], [0, 0, 6]])
    assert A in U and A not in S and (A + ~A) in S and all(B.es_diagonal() for B in (U & S).base)


def test_pasos_heredados_no_cuentan_como_propios():
    B = Matrix([[1, 2], [3, 4]])
    # la inversa de un resultado es la de ese resultado
    assert (B**-1)**-1 == B and InvMat(InvMat(B)) == B and (B**-1).inversa() == B
    for X in (B.K(), B.L(), B.R(), B.GS(), B**-1, aplicaPasos(B, [T((-2, 1, 2))]), 2*B.K(), B.K() - 3*I(2)):
        for inversa in (X**-1, InvMat(X), InvMatF(X), InvMatFC(X), X.inversa()):
            assert X * inversa == I(2) and inversa == Matrix(X)**-1
        assert InvMat(X).tex == InvMat(Matrix(X)).tex
    # el espacio nulo de un resultado es el de ese resultado
    N = Matrix([[1, 2], [2, 4]]).K()
    assert N == Matrix([[1, 0], [2, 0]])
    assert SubEspacio(N) == SubEspacio(Matrix(N)) and N.espacio_nulo() == Matrix(N).espacio_nulo()
    assert all((N * v).es_nulo() for v in SubEspacio(N).sgen) and all((N * v).es_nulo() for v in N.espacio_nulo().sgen)
    assert N.sel(Vector([1, 2])) == SEL(N, Vector([1, 2])).eafin
    # el encadenado del desarrollo se conserva, y la matriz de partida no cambia
    K = B.K()
    antes = (K.pasos, K.tex)
    K**-1, SubEspacio(K), K.espacio_nulo()
    assert (K.pasos, K.tex) == antes
    assert B.K().L().tex.count('xrightarrow') == B.K().tex.count('xrightarrow') + Matrix(B.K()).L().tex.count('xrightarrow')


def test_la_suma_y_el_producto_por_un_numero_no_arrastran_el_desarrollo():
    B = Matrix([[1, 2], [3, 4]])
    K = B.K()
    for X in (K + I(2), K - I(2), 2*K, K*2, -K, fracc(1, 2)*K):
        assert not hasattr(X, 'pasos') and not hasattr(X, 'tex')
    assert hasattr(K, 'pasos') and hasattr(K, 'tex')                 # K no cambia
    M = K - I(2)
    assert M.L().tex == Matrix(M).L().tex and M.L().pasos == Matrix(M).L().pasos
    v = Vector([1, 2]) + Vector([1, 1])                              # sin desarrollo, como siempre
    assert v == Vector([2, 3])


def test_sel_es_el_eafin_de_SEL_tambien_con_sust():
    a = sympy.symbols('a')
    M, b = Matrix([[1, 2], [2, a]]), Vector([1, 2])
    assert M.sel(b, 0, [(a, 4)]) == SEL(M, b, sust=[(a, 4)]).eafin == EAfin(Sistema([Vector([-2, 1])]), Vector([1, 0]), 1)
    bk = Vector([1, a])                                             # la letra en el lado derecho
    assert isinstance(Matrix([[1, 2], [2, 4]]).sel(bk, sust=[(a, 2)]), EAfin)
    assert Matrix([[1, 2], [2, 4]]).sel(Vector([1, 3])) == set()
    S = Sistema([Vector([1, 2]), Vector([2, 4]), Vector([0, 1])])   # un Sistema que no es Matrix
    assert S.sel(Vector([1, 2])) == SEL(S, Vector([1, 2])).eafin


def test_conjunto_ortogonal_a_un_EAfin():
    E = EAfin(Sistema([Vector([1, 0, 1])]), Vector([1, 1, 1]))
    P = ~E
    assert P == SubEspacio(Sistema([Vector([-1, 0, 1])]))
    # sus vectores son perpendiculares a los de E (al punto y a la dirección)
    assert all(w * E.v == 0 and all(w * g == 0 for g in E.S.sgen) for w in P.base)
    assert (~E.S).dim == 2                                   # las direcciones normales siguen en ~E.S
    # si pasa por el origen es el complemento ortogonal del subespacio
    S = SubEspacio(Sistema([Vector([1, 0, 1]), Vector([0, 1, 0])]))
    assert ~EAfin(S, V0(3)) == ~S
    # un punto solo (subespacio nulo) y un espacio afín de matrices
    assert (~EAfin(Sistema([V0(2)]), Vector([1, 2]))) == SubEspacio(Sistema([Vector([-2, 1])]))
    Em = EAfin(Sistema([Matrix([[1, 0], [0, 0]])]), Matrix([[0, 0], [0, 1]]))
    assert (~Em).dim == 2 and all(isinstance(M, Matrix) for M in (~Em).base)


def test_EcDespejadas_y_en_funcion_de_conservan_la_letra_de_repre():
    A = Matrix([[1, 2], [2, 4]])
    E = SEL(A, Vector([1, 2])).eafin
    assert E.repre('x').EcDespejadas(libres=(2,)) == E.EcDespejadas(libres=(2,), incognitas='x')
    assert 'v_{1}' in E.EcDespejadas(libres=(2,))                       # por defecto, v
    assert 'y_{1}' in E.repre('x').EcDespejadas(libres=(2,), incognitas='y')   # el argumento manda
    F = E.repre('x').en_funcion_de((2,))
    assert 'boldsymbol{x}' in latex(F) and 'x_{1}' in F.EcDespejadas()
    S = SubEspacio(Sistema([Vector([1, 2, 1])]))
    assert 'x_{1}' in S.repre('x').EcDespejadas(libres=(2,)) and 'v_{1}' in S.EcDespejadas(libres=(2,))


def test_EAfin_con_polinomios_de_distinto_grado():
    x = sympy.Symbol('x')
    E = EAfin(Sistema([Polinomio(1 + x)]), Polinomio(x**2))
    assert E.Rn == 3 and isinstance(E.v, Polinomio)
    assert Polinomio(1 + x + x**2) in E and Polinomio(x**2) in E
    assert Polinomio(x**3) not in E and Polinomio(1 + x) not in E
    # el mismo espacio afín escrito con más coeficientes
    assert E == EAfin(Sistema([Polinomio(1 + x + 0*x**3)]), Polinomio(x**2))
    assert E.contenido_en(SubEspacio(Sistema([Polinomio(1 + x), Polinomio(x**2), Polinomio(x**3)])))


def test_la_interseccion_de_espacios_afines_conserva_la_clase_de_los_elementos():
    x = sympy.Symbol('x')
    E1 = EAfin(Sistema([Polinomio(1 + x), Polinomio(x**2)]), Polinomio(x))
    E2 = EAfin(Sistema([Polinomio(x), Polinomio(1 + x**2)]), Polinomio(1))
    R = E1 & E2
    assert isinstance(R.v, Polinomio) and all(isinstance(g, Polinomio) for g in R.S.sgen)
    assert R == (E2 & E1) and R.contenido_en(E1) and R.contenido_en(E2) and (E1 & E1) == E1
    assert Polinomio(1 + 2*x) in R and Polinomio(2 + 3*x + x**2) in R
    M1 = EAfin(Sistema([Matrix([[1, 0], [0, 0]]), Matrix([[0, 1], [1, 0]])]), Matrix([[0, 0], [0, 1]]))
    M2 = EAfin(Sistema([Matrix([[1, 1], [1, 0]]), Matrix([[0, 0], [0, 1]])]), M0(2, 2))
    R = M1 & M2
    assert isinstance(R.v, Matrix) and all(isinstance(g, Matrix) for g in R.S.sgen)
    assert R == EAfin(Sistema([Matrix([[1, 1], [1, 0]])]), Matrix([[0, 0], [0, 1]]))
    assert isinstance((M1 & M2.S).v, Matrix) and isinstance((M2.S & M1).v, Matrix) and (M1 & M1) == M1
    # vacía, y con vectores de Rn como hasta ahora
    assert (EAfin(Sistema([Polinomio(1 + x)]), Polinomio(x)) & EAfin(Sistema([Polinomio(1 + x)]), Polinomio(2*x))) == set()
    V = EAfin(Sistema([Vector([1, 0, 1])]), Vector([1, 1, 1])) & SubEspacio(Sistema([Vector([0, 1, 0]), Vector([1, 0, 1])]))
    assert isinstance(V.v, Vector) and not isinstance(V.v, Polinomio) and V.S.dim == 1


def test_polinomios_y_vectores_no_se_mezclan_en_los_subespacios():
    x, y = sympy.symbols('x y')
    P, R2 = SubEspacio(Sistema([Polinomio(1 + x)])), SubEspacio(Sistema([Vector([1, 1])]))
    for mezcla in (lambda: P == R2, lambda: P + R2, lambda: P & R2, lambda: R2.contenido_en(P),
                   lambda: Vector([1, 1]) in P, lambda: Polinomio(1 + x) in R2,
                   lambda: EAfin(Sistema([Polinomio(1 + x)]), Vector([1, 2])),
                   lambda: EAfin(Sistema([Vector([1, 1])]), Polinomio(1 + x)),
                   lambda: SubEspacio(Sistema([Polinomio(1 + x), Vector([1, 1])])),
                   lambda: EAfin(P, Polinomio(x)) == EAfin(R2, Vector([0, 1]))):
        with pytest.raises(ValueError):
            mezcla()
    # polinomios de distinta variable
    Py = SubEspacio(Sistema([Polinomio(1 + y)]))
    for mezcla in (lambda: P == Py, lambda: P + Py, lambda: P & Py, lambda: Polinomio(1 + y) in P,
                   lambda: SubEspacio(Sistema([Polinomio(1 + x), Polinomio(1 + y)])),
                   lambda: EAfin(P, Polinomio(y))):
        with pytest.raises(ValueError):
            mezcla()
    # un polinomio constante (sin variable indicada) vale con cualquiera
    assert Polinomio(0) in P and Polinomio(3) not in P
    assert SubEspacio(Sistema([Polinomio(1), Polinomio(y)])) == SubEspacio(Sistema([Polinomio(1 + y), Polinomio(1 - y)]))
    assert EAfin(Py, Polinomio(1)).v.variable == y


def test_el_complemento_ortogonal_no_esta_definido_con_polinomios():
    x = sympy.Symbol('x')
    P = SubEspacio(Sistema([Polinomio(1 + x)]))
    with pytest.raises(ValueError):
        ~P
    with pytest.raises(ValueError):
        ~EAfin(P, Polinomio(x))
    S = SubEspacio(Sistema([Matrix([[1, 0], [0, 1]])]))          # con matrices sigue como estaba
    assert (~S).dim == 3 and all(isinstance(M, Matrix) for M in (~S).base)


def test_Homogenea_con_un_Vector_es_la_del_Sistema_de_sus_componentes():
    v = Vector([1, 2, 3])
    H = Homogenea(v)
    assert H.sgen == Homogenea(Sistema([1, 2, 3])).sgen == v.espacio_nulo().sgen
    assert len(H.sgen) == 2 and all(v * x == 0 for x in H.sgen)
    assert Homogenea(V0(2)).sgen == Sistema([Vector([1, 0]), Vector([0, 1])])
    assert Homogenea(Vector([0, 5])).sgen == Homogenea(Sistema([0, 5])).sgen == Sistema([Vector([1, 0])])
    assert Homogenea(Sistema([0, 1, 2])).sgen == Sistema([0, 1, 2]).espacio_nulo().sgen
    B = BlockV([I(2), 2*I(2)])
    assert Homogenea(B).sgen == Homogenea(Sistema([I(2), 2*I(2)])).sgen == Sistema([Vector([-2, 1])])


def test_escalonar_un_Sistema_que_no_es_Matrix():
    import random
    x = sympy.Symbol('x')
    SV = Sistema([Vector([0, 0]), Vector([1, 2]), Vector([3, 4])])
    assert SV.L() == ElimG(SV) == Sistema([Vector([1, 2]), Vector([0, -2]), Vector([0, 0])])
    assert SV.R() == ElimGJ(SV) == Sistema([Vector([1, 0]), Vector([0, 1]), Vector([0, 0])])
    assert not isinstance(SV.L(), Matrix)
    assert SV.elim(120) == Sistema([Vector([0, 0]), Vector([-1, 0]), Vector([3, 4])])   # hacia atrás: los nulos, delante
    assert Sistema([Polinomio(x + x**2), Polinomio(1 + x), Polinomio(2 + 2*x)]).L() \
        == Sistema([Polinomio(1 - x**2), Polinomio(x + x**2), Polinomio(0*x**2)])
    assert Sistema([0, 2, 4]).R() == Sistema([1, 0, 0])
    random.seed(11)
    for _ in range(40):
        m, n = random.randint(1, 4), random.randint(1, 5)
        columnas = [[random.choice([0, 0, 1, -1, 2, 3]) for _ in range(m)] for _ in range(n)]
        S, M = Sistema([Vector(c) for c in columnas]), Matrix([Vector(c) for c in columnas])
        for variante in (20, 22, 32, 120, 132):
            # un Sistema de vectores: el mismo resultado y los mismos pasos que la Matrix
            a, b = S.elim(variante), M.elim(variante)
            assert list(a) == list(b) and repr(a.pasos) == repr(b.pasos)
        f, c = random.randint(1, 3), random.randint(1, 3)
        matrices = [Matrix([[random.choice([0, 0, 1, -1, 2]) for _ in range(c)] for _ in range(f)])
                    for _ in range(random.randint(1, 5))]
        SM, MV = Sistema(matrices), Matrix([A.vec() for A in matrices])
        for variante in (20, 32, 120):
            # un Sistema de matrices: lo mismo que la Matrix de sus vec
            a, b = SM.elim(variante), MV.elim(variante)
            assert [A.vec() for A in a] == list(b) and repr(a.pasos) == repr(b.pasos)
        L = SM.L()
        posiciones = [primer_no_nulo(A) for A in L]
        no_nulas   = [p for p in posiciones if p]
        assert posiciones[:len(no_nulas)] == no_nulas == sorted(no_nulas)       # en escalera, y las nulas al final
        assert len(set(map(tuple, no_nulas))) == len(no_nulas)
        assert SubEspacio(Sistema(list(L))) == SubEspacio(SM)                   # generan lo mismo
        assert L == (SM.copy() & T(L.pasos[1]))                                 # los pasos reproducen el resultado


def test_comparaciones_de_SubEspacio_y_EAfin():
    S = SubEspacio(Sistema([Vector([1, 0, 0]), Vector([0, 1, 0])]))
    # el mismo conjunto, escrito como espacio afín con un punto no nulo
    E = EAfin(Sistema([Vector([1, 0, 0]), Vector([0, 1, 0])]), Vector([2, 3, 0]), 1)
    C = Cartesianas(Sistema([Vector([1, 0, 0]), Vector([0, 1, 0])]), Vector([2, 3, 0])).eafin
    assert E == S and S == E and S.contenido_en(E) and E.contenido_en(S) and C == S and not (S != E)
    F = EAfin(S, Vector([0, 0, 1]))
    assert S != F and F != S and not S.contenido_en(F)
    assert SubEspacio(Sistema([Vector([1, 0, 0])])).contenido_en(E)
    # con raíces: el mismo punto escrito de dos maneras
    r2 = sympy.sqrt(2)
    G = EAfin(Sistema([Vector([0, 1])]), Vector([1/(1 + r2), 0]), 1)
    assert Vector([r2 - 1, 0]) in G and Vector([r2 - 1, 5]) in G and Vector([r2, 0]) not in G
    assert G == EAfin(Sistema([Vector([0, 1])]), Vector([r2 - 1, 0]), 1)
    M = EAfin(Sistema([Matrix([[1, 0], [0, 0]])]), Matrix([[0, 1/(1 + r2)], [0, 0]]), 1)
    assert Matrix([[3, r2 - 1], [0, 0]]) in M and Matrix([[3, r2], [0, 0]]) not in M
    # con objetos de otro tipo: False, sin error
    for X in (S, E):
        assert not (X == 3) and X != 3 and X != None and X != set() and not (set() == X) and X != [1]
        assert X in [1, X] and X not in [1, 'a', set()]
    B = Matrix([[1, 2], [2, 4]])
    assert SEL(B, Vector([1, 3])) != SEL(B, Vector([1, 2])) and SEL(B, Vector([1, 2])) == SEL(2*B, Vector([2, 4]))
    assert SEL(B, Vector([1, 3])) == SEL(B, Vector([0, 1])) and SEL(B, Vector([1, 2])) != 3
    # con subconjuntos de otro espacio sigue dando un error
    with pytest.raises(ValueError):
        S == SubEspacio(Sistema([Vector([1, 0])]))
    with pytest.raises(ValueError):
        E != EAfin(Sistema([Vector([1, 0])]), Vector([0, 1]))


def test_sust_en_Cartesianas_rprElim_rango_y_subs():
    a, b = sympy.symbols('a b')
    # Cartesianas sustituye también en el punto
    C = Cartesianas(Sistema([Vector([1, a])]), Vector([b, 1]), sust=[(a, 2), (b, 3)])
    assert C.cart == Matrix([[-2, 1]]) and C.b == Vector([-5]) and C.eafin.v == Vector([3, 1])
    assert C.eafin == EAfin(Sistema([Vector([1, 2])]), Vector([3, 1]))
    assert C.ecuaciones == Cartesianas(Sistema([Vector([1, a])]), Vector([b, 1]), sust=[(a, 2), (b, 3)], repsust=1).ecuaciones \
        == Cartesianas(Sistema([Vector([1, 2])]), Vector([3, 1])).ecuaciones
    assert 'b' in C.tex                                   # sin repsust, el desarrollo se muestra con las letras
    assert Cartesianas(Sistema([Vector([1, a])]), Vector([b, 1])).b == Vector([1 - a*b])      # sin sust, como estaba
    # rprElimCF y rprElimFyC escriben la matriz inicial con las sustituciones hechas, como rprElim
    A = Matrix([[a, 1], [1, 1]])
    pasos = A.K().pasos
    inicial = latex(Matrix([[10, 1], [1, 1]]))
    assert rprElim(A, pasos, sust=[(a, 10)]).startswith(inicial)
    assert rprElimCF(A, [pasos[1], pasos[1]], sust=[(a, 10)]).startswith(inicial)
    assert rprElimFyC(A, [pasos[1], pasos[1]], sust=[(a, 10)]).startswith(inicial)
    assert rprElimCF(A, [pasos[1], pasos[1]]).startswith(latex(A))
    # el argumento se llama sust en todas partes
    assert A.subs(sust=[(a, 1)]) == Matrix([[1, 1], [1, 1]]) == A.subs([(a, 1)])
    assert T((a, 1)).subs(sust=[(a, 2)]) == T((2, 1))
    assert Vector([a, 3]).primer_no_nulo(sust=[(a, 0)]) == [2] and Vector([3, a]).ultimo_no_nulo(sust=[(a, 0)]) == [1]
    # rango, es_singular y es_invertible admiten sust
    assert A.rango() == 2 and A.rango(sust=[(a, 1)]) == 1 and A.rango([(a, 5)]) == 2
    assert A.es_singular(sust=[(a, 1)]) and not A.es_singular() and A.es_invertible() and not A.es_invertible([(a, 1)])


def test_cinco_cuestiones_menores_de_la_auditoria():
    k = sympy.Symbol('k')
    A = Matrix([[k, 1], [1, 1]])
    # sust como diccionario o como un solo par
    assert A.subs({k: 1}) == A.subs([(k, 1)]) == A.subs((k, 1)) == Matrix([[1, 1], [1, 1]])
    assert A.K(sust={k: 1}) == A.K(sust=[(k, 1)]) and A.rango(sust={k: 1}) == 1
    assert A.determinante(sust={k: 3}) == 2 and A.det(sust={k: 3}) == 2
    assert T((k, 1)).subs({k: 2}) == T((2, 1))
    # determinante de la matriz vacía
    assert Matrix([]).det() == 1 == Determinante(Matrix([])).valor
    # GS solo para números reales
    with pytest.raises(ValueError):
        Matrix([[1, sympy.I], [sympy.I, 1]]).GS()
    assert Matrix([[1, 1], [0, 1]]).GS() == Matrix([[1, 0], [0, 1]])
    assert Matrix([[1, k], [0, 1]]).GS() == Matrix([[1, 0], [0, 1]])          # con letras sigue funcionando
    # la división de un Sistema da un mensaje que dice cómo se escribe
    for division in (lambda: Vector([2, 4])/2, lambda: A/2, lambda: Sistema([Vector([1, 2])])/3):
        with pytest.raises(TypeError, match='fracc'):
            division()
    assert Vector([2, 4])*fracc(1, 2) == Vector([1, 2])


# ---------------------------------------------------------------------------
# Versión 0.5.66: correcciones menores de la auditoría general
# ---------------------------------------------------------------------------

def test_DiagonalizaC_reconoce_un_cero_sin_simplificar():
    a = sympy.symbols('a')
    cero = (a + 1)**2 - a**2 - 2*a - 1
    for M in (Matrix([[cero, 1], [1, 0]]),
              Matrix([[cero, 0, 1], [0, 2, 0], [1, 0, 0]])):
        D = DiagonalizaC(M)
        assert D.es_diagonal() if hasattr(D, 'es_diagonal') else all(
            es_cero_(i | D | j) for i in range(1, D.m + 1) for j in range(1, D.n + 1) if i != j)
        assert (~D.B * M * D.B).subs([]) == Matrix(D)


def es_cero_(x):
    return sympy.simplify(x) == 0


def test_normalizada_no_distingue_mayusculas_y_rechaza_otra_opcion():
    A = Matrix([[3, 0], [4, 5]])
    assert A.normalizada('columnas') == A.normalizada() == A.normalizada('Columnas')
    assert A.normalizada('filas') == A.normalizada('Filas')
    assert A.normalizada('filas') != A.normalizada()
    with pytest.raises(ValueError):
        A.normalizada('cols')


def test_el_exponente_de_R_va_entre_llaves_si_tiene_mas_de_una_cifra():
    assert r'\mathbb{R}^{12}' in SubEspacio(I(12).sis()).EcParametricas()
    assert r'\mathbb{R}^{12}' in SubEspacio(I(12).sis()).EcCartesianas()
    assert r'\mathbb{R}^3\ ' in SubEspacio(I(3).sis()).EcParametricas()     # sin cambio con una cifra


def test_parametricas_de_polinomios_con_parentesis_y_punto_en_coordenadas():
    t = sympy.symbols('t')
    gen = Sistema([Polinomio(1 + t), Polinomio(t + t**2)])
    tex = SubEspacio(gen).EcParametricas(parametros=True)
    assert r'p_{1}\left(1 + t\right)+p_{2}\left(t + t^{2}\right)' in tex
    tex = EAfin(gen, Polinomio(5*t**2)).EcParametricas()
    assert r'\begin{pmatrix}0\\ 0\\ 5\end{pmatrix}+' in tex and 't^{2}' not in tex
    # con vectores no cambia
    tex = EAfin(Sistema([Vector([-1, 2])]), Vector([0, 1])).EcParametricas(parametros=True)
    assert r'+p\begin{pmatrix}-1\\ 2\end{pmatrix}' in tex


def test_SEL_trata_un_Vector_como_el_sistema_de_sus_numeros():
    esperado = SEL(Matrix([[1, 2, 3]]), Vector([6])).eafin
    for sistema in (Sistema([1, 2, 3]), Vector([1, 2, 3])):
        s = SEL(sistema, 6)
        assert s.eafin == esperado
        assert s.sistema == Sistema([1, 2, 3]) and s.b == 6
    assert SEL(Sistema([0, 0]), 1).eafin == set()
    assert Homogenea(Vector([1, 2, 3])).enulo == Homogenea(Sistema([1, 2, 3])).enulo


# ---------------------------------------------------------------------------
# Versión 0.5.67: arreglos a medias que encontró la segunda auditoría
# ---------------------------------------------------------------------------

def test_SEL_de_numeros_escribe_su_ecuacion():
    for sistema in (Vector([1, 2, 3]), Sistema([1, 2, 3])):
        assert SEL(sistema, 6).ecuaciones() == ecuaciones(Matrix([[1, 2, 3]]), Vector([6]))


def test_sel_con_varios_lados_derechos_da_las_soluciones_de_cada_uno():
    A, B = Matrix([[1, 2], [3, 4]]), Matrix([[5, 1], [6, 0]])
    S = A.sel(B)
    assert isinstance(S, Sistema) and S == SEL(A, B).soluciones
    assert r'\frac{9}{2}' in S.latex()            # se ve cada conjunto, no su escritura de Python
    # un sistema sin solución entre los lados derechos
    S = Matrix([[1, 2], [2, 4]]).sel(Matrix([[1, 1], [2, 3]]))
    assert S.lista[1] == set() and S.latex()
    assert A.sel(B | 1) == SEL(A, B | 1).eafin


def test_polinomios_constantes_con_polinomios_de_otra_longitud():
    t, y = sympy.symbols('t y')
    S1 = SubEspacio(Sistema([Polinomio(1)]))
    S2 = SubEspacio(Sistema([Polinomio(t)]))
    St = SubEspacio(Sistema([Polinomio(t), Polinomio(1 + t)]))
    assert S1 != St and S1.contenido_en(St) and S1 + S2 == St
    assert (S1 & St) == S1
    E = EAfin(S1, Polinomio(t))
    assert E == E and E == EAfin(S1, Polinomio(1 + t)) and Polinomio(3 + t) in E
    with pytest.raises(ValueError):
        S2 == SubEspacio(Sistema([Polinomio(y)]))      # distinta variable: sigue el error


def test_InvMatF_no_cuenta_los_pasos_heredados():
    A = Matrix([[1, 2], [3, 4]])
    K = A.U()
    G, H = InvMatF(K), InvMatF(Matrix(K))
    assert G == H and G.pasos == H.pasos and G.tex == H.tex
    assert (T(G.TrF) & I(2)) == G


def test_SubEspacio_de_un_Vector_pide_que_se_diga_cual():
    v = Vector([1, 2, 3])
    for intento in (lambda: SubEspacio(v), lambda: SubEspacio(Sistema([1, 2, 3])), lambda: EAfin(v, Vector([0, 0, 0]))):
        with pytest.raises(ValueError, match='espacio_nulo'):
            intento()
    assert SubEspacio(Sistema([v])).dim == 1 and v.espacio_nulo().dim == 2
    assert v.espacio_nulo() == Homogenea(v).enulo == ~SubEspacio(Sistema([v]))

def test_sust_como_tupla_de_pares_vale_como_la_lista():
    a, b = sympy.symbols('a b')
    A = Matrix([[a, b], [2, 4]])
    assert A.rango(sust=((a, 1), (b, 2))) == A.rango(sust=[(a, 1), (b, 2)]) == 1
    assert A.subs(((a, 1), (b, 2))) == A.subs([(a, 1), (b, 2)]) == A.subs({a: 1, b: 2})
    assert A.subs((a, 1)) == Matrix([[1, b], [2, 4]])            # un par suelto sigue valiendo


# ---------------------------------------------------------------------------
# Versión 0.5.68: entradas mal escritas que no avisaban (segunda auditoría)
# ---------------------------------------------------------------------------

def test_Matrix_con_una_lista_de_numeros_da_un_error_que_dice_como_se_escribe():
    with pytest.raises(ValueError, match=r'Matrix\(\[\[0, 1\]\]\)'):
        Matrix([0, 1])
    assert Matrix([[0, 1]]).m == 1 and Matrix([[]]) == Matrix([Vector([])])


def test_T_rechaza_las_abreviaturas_que_no_son_transformaciones():
    for abreviatura in ((1, 2, 3, 4), (5,), ()):
        with pytest.raises(ValueError):
            T(abreviatura)
    assert T({1}).abreviaturas == [{1}]            # el intercambio de un elemento consigo mismo


def test_T_con_algo_que_no_es_un_Sistema_ni_una_T():
    with pytest.raises(TypeError, match='escriba T'):
        T({1, 2}) & {1, 3}
    with pytest.raises(TypeError):
        T({1, 2}) & 5


def test_T_subs_deja_los_indices_como_estan():
    a = sympy.symbols('a')
    t = T([{1, 3}, (2, 1), (a, 1, 2)])
    assert (I(3) & t.subs()) == (I(3) & T([{1, 3}, (2, 1)]) & T((a, 1, 2)))
    assert (I(3) & t.subs([(a, 7)])) == (I(3) & T([{1, 3}, (2, 1), (7, 1, 2)]))
    assert (I(3) & t.subs({a: 7})) == (I(3) & t.subs([(a, 7)]))


def test_el_corte_llega_hasta_el_indice_indicado_tambien_si_es_0_o_negativo():
    v = Vector([10, 20, 30])
    assert v | slice(1, 0) == v                       # el 0 es el último
    assert v | slice(1, -1) == Vector([10, 20])       # el -1, el penúltimo
    assert v | slice(2, 3) == Vector([20, 30]) and v | slice(0, 0) == Vector([30])


def test_los_enteros_de_SymPy_valen_como_indices_y_exponentes():
    A, n = Matrix([[1, 2], [3, 4]]), sympy.Integer(2)
    assert A**n == A*A and A**sympy.Integer(-1) == A**-1
    assert A | n == A | 2 and n | A == 2 | A and A | (n, sympy.Integer(1)) == A | (2, 1)
    assert T((2, 1))**n == T((2, 1))**2
    r = sympy.Integer(A.rango())
    assert A | r == A | 2


# ---------------------------------------------------------------------------
# Versión 0.5.70
# ---------------------------------------------------------------------------

def test_la_diagonalizacion_admite_una_matriz_con_la_letra_x():
    x, k = sympy.symbols('x k')
    for s in (x, k):
        A = Matrix([[s, 0], [0, 1]])
        Ds = DiagonalizaS(A, [s, 1])
        assert Ds.S**-1 * A * Ds.S == Matrix(Ds) and Matrix(Ds).es_diagonal()
    B = Matrix([[x, 1], [1, x]])
    assert Matrix(DiagonalizaO(B, [x + 1, x - 1])).es_diagonal()
    with pytest.raises(ValueError):
        DiagonalizaS(Matrix([[x, 0], [0, 1]]), [x, 2])           # 2 no es autovalor


def test_SEL_con_un_lado_derecho_de_otro_orden_lo_dice():
    A = Matrix([[1, 2], [3, 4]])
    with pytest.raises(ValueError, match='3 componentes .* 2 filas'):
        SEL(A, Vector([1, 2, 3]))
    with pytest.raises(ValueError, match='3 componentes .* 2 filas'):
        A.sel(Vector([1, 2, 3]))
    with pytest.raises(ValueError, match='2 filas'):
        SEL(A, Matrix([[1, 2], [3, 4], [5, 6]]))
    assert SEL(A, Matrix([[5, 1], [6, 0]])).solP == Matrix([Vector([-4, fracc(9, 2)]), Vector([-2, fracc(3, 2)])])


# ---------------------------------------------------------------------------
# Versión 0.5.71: print de los subespacios y espacios afines
# ---------------------------------------------------------------------------

def test_print_de_un_subespacio_y_de_un_espacio_afin_escribe_las_ecuaciones():
    gen = Sistema([Vector([1, 1, 0]), Vector([0, 1, 1])])
    S, E = SubEspacio(gen), EAfin(gen, Vector([1, 0, 0]))
    assert str(S) == '{ v en R^3 | v = a*(1, 1, 0,) + b*(0, 1, 1,) }  =  { v en R^3 | v1 - v2 + v3 = 0 }'
    assert str(E) == '{ v en R^3 | v = (0, 0, 1,) + a*(1, 1, 0,) + b*(0, 1, 1,) }  =  { v en R^3 | v1 - v2 + v3 = 1 }'
    assert repr(S) == 'SubEspacio(Sistema([Vector([1, 1, 0]), Vector([0, 1, 1])]))'      # repr no cambia
    assert str(SubEspacio(I(2).sis())).endswith('=  R^2')
    assert str(SubEspacio(Sistema([V0(2)]))) == '{ v en R^2 | v = (0, 0,) }  =  { v en R^2 | v1 = 0,  v2 = 0 }'
    k = sympy.symbols('k')
    assert '(-k - 1)*v1 + v2 = 0' in str(SubEspacio(Sistema([Vector([1, k + 1])])))


def test_print_de_SEL_y_Homogenea_es_el_de_su_conjunto():
    A = Matrix([[1, 2, 0], [2, 4, 1]])
    assert str(SEL(A, Vector([1, 3]))) == str(A.sel(Vector([1, 3])))
    assert str(Homogenea(A)) == str(A.espacio_nulo())
    assert str(SEL(Matrix([[1, 1], [1, 1]]), Vector([1, 2]))) == 'set()'             # sin solución


def test_print_con_matrices_o_polinomios_es_el_de_repr():
    for S in (SubEspacio(Sistema([Polinomio([1, 2])])), SubEspacio(Sistema([Matrix([[1, 2], [3, 4]])]))):
        assert str(S) == repr(S)


# ---------------------------------------------------------------------------
# Versión 0.5.72: escritura de los vectores con nombre y print de las matrices por bloques
# ---------------------------------------------------------------------------

def test_VectorSimbol_se_escribe_en_el_orden_de_la_base_y_con_el_coeficiente_delante():
    u, h, p = (VectorSimbol(I(5)|i, n) for i, n in ((1, 'u'), (2, 'h'), (3, 'p')))
    a = sympy.symbols('a')
    C = Sistema([u, h, p]) * Matrix([Vector([1, 2, 0]), Vector([0, -1, 1]), Vector([1, a, 0])])
    assert [latex(c) for c in C] == [r'\boldsymbol{u} + 2 \boldsymbol{h}', r'- \boldsymbol{h} + \boldsymbol{p}',
                                     r'\boldsymbol{u} + a \boldsymbol{h}']
    assert latex(C.elim(0)|3) == r'\left(a - 2\right) \boldsymbol{p}'
    assert repr(2*h + u) == 'VectorSimbol(Vector([1, 2, 0, 0, 0]), "u + 2*h")'
    assert repr(u - u) == 'VectorSimbol(Vector([0, 0, 0, 0, 0]), "0")'
    assert (u + h).sistema == Vector([1, 1, 0, 0, 0])            # el atributo sigue a las operaciones
    copia = (u + h).copy()
    assert repr(copia) == repr(u + h) and latex(copia + p) == r'\boldsymbol{u} + \boldsymbol{h} + \boldsymbol{p}'


def test_MatrixSimbol_se_escribe_igual():
    A, D = MatrixSimbol(Matrix([[1, 1], [1, 1]]), 'A'), MatrixSimbol(I(2), 'D')
    assert repr(D + 2*A) == 'MatrixSimbol(Matrix([Vector([3, 2]), Vector([2, 3])]), "2*A + D")'
    assert latex(D - A) == r'- \boldsymbol{\mathsf{A}} + \boldsymbol{\mathsf{D}}'


def test_print_de_una_matriz_por_bloques_pone_los_bloques_uno_al_lado_de_otro():
    B = Matrix([[1, 2], [3, 4]])
    assert str(BlockM([[B, I(2)]])) == '|1 2| |1 0|\n|3 4| |0 1|'
    assert str(BlockM([[B*10, I(2)], [M0(2), B]])) == '|10 20| |1 0|\n|30 40| |0 1|\n\n|0 0|   |1 2|\n|0 0|   |3 4|'
    assert str(B) == '|1 2|\n|3 4|'                               # una matriz de números, como antes


# ---------------------------------------------------------------------------
# Versión 0.5.73: True y False no son índices ni exponentes
# ---------------------------------------------------------------------------

def test_True_no_vale_como_indice_ni_como_exponente():
    A, v = Matrix([[1, 2], [3, 4]]), Vector([1, 2])
    for seleccion in (lambda: A | True, lambda: v | True, lambda: A | (1, True), lambda: Polinomio([1, 2]) | True):
        with pytest.raises(TypeError, match='derecha'):
            seleccion()
    for seleccion in (lambda: True | A, lambda: True | v, lambda: (True, 1) | A):
        with pytest.raises(TypeError, match='izquierda'):
            seleccion()
    for potencia in (lambda: A**True, lambda: T((2, 1))**True):
        with pytest.raises(ValueError):
            potencia()
    assert A | 1 == Vector([1, 3]) and 1 | A == Vector([1, 2]) and A**1 == A
