"""Módulo nacal: Notación Asociativa para un curso de Álgebra Lineal (NAcAL)"""
import warnings
from os.path import join

import sympy
from IPython.display import display, Math, display_png

NumberTypes = (int, float, complex, sympy.Basic)
def es_numero(x):
    """Indica si x es un número (int, float, complex o una expresión de SymPy); True y False no lo son"""
    return isinstance(x, NumberTypes) and not isinstance(x, bool)
def es_funcion_racional(x):
    """Indica si la expresión x es una función racional de sus símbolos
    con coeficientes racionales"""
    return x.is_rational_function(*x.free_symbols)                      \
        and all(a.is_Symbol or a.is_Rational for a in x.atoms())        \
        and all(p.exp.is_Integer for p in x.atoms(sympy.Pow))

def no_conmuta(x):
    """Indica si x es una expresión con símbolos que no conmutan (como los
    que representan matrices), o un Sistema que contiene alguna"""
    if isinstance(x, Sistema):
        return any(no_conmuta(e) for e in x)
    return getattr(x, 'is_commutative', True) is False

def enteros_de_python(x):
    """Uso interno: x con los enteros de SymPy convertidos en enteros de Python
    (también dentro de una lista o una tupla); lo demás, sin cambios

    Así un índice o un exponente que sale de una cuenta (un rango, una
    dimensión) vale lo mismo que el número escrito a mano."""
    if isinstance(x, sympy.Integer):
        return int(x)
    if isinstance(x, (list, tuple)):
        return type(x)(enteros_de_python(e) for e in x)
    return x

def exponente_tex(n):
    """Uso interno: un número escrito como superíndice de LaTeX (entre llaves si tiene más de una cifra)"""
    return latex(n) if len(str(n)) == 1 else '{' + latex(n) + '}'

def es_cero(x):
    """Indica si es cierto que el número (o la expresión simbólica) x es cero"""
    if not isinstance(x, sympy.Basic):
        return x == 0
    if x.is_Number:
        return bool(x == 0)
    if not isinstance(x, sympy.Expr):
        return False
    if es_funcion_racional(x):
        return sympy.fraction(sympy.together(x))[0].expand() == 0
    if x.is_zero is not None:
        return bool(x.is_zero)
    simplificada = sympy.simplify(x)
    return bool(simplificada == 0 or simplificada.is_zero)

def racional(x):
    """Convierte los números en coma flotante en racionales exactos:
    en la fracción sencilla que coincide con el número (0.1 se convierte
    en 1/10 y 1/3 en un tercio) o, si no la hay, leyendo su escritura
    decimal. Cualquier otro objeto se devuelve sin cambios"""
    def exacto(valor, escritura):
        # una fracción sencilla que sea exactamente ese número en coma
        # flotante (1/3 es Rational(1,3)); si no la hay, su escritura decimal
        from fractions import Fraction
        sencilla = Fraction(valor).limit_denominator(10**6)
        if float(sencilla) == valor:
            return sympy.Rational(sencilla.numerator, sencilla.denominator)
        return sympy.Rational(escritura)

    if isinstance(x, float):
        return exacto(x, repr(x)) if x == x and abs(x) != float('inf') else x
    elif isinstance(x, sympy.Basic) and not x.is_Rational and not x.is_Symbol:
        flotantes = x.atoms(sympy.Float)
        return x.xreplace({f: exacto(float(f), str(f)) for f in flotantes}) if flotantes else x
    else:
        return x
        
def fracc(a,b):
    """Transforma la fracción a/b en un número racional si ello es posible

    En Python 1/3 es un número con decimales (0.3333333333333333);
    fracc(1,3) es la fracción exacta, y con ella se hacen las cuentas sin
    redondeos. Si a o b no son números (un símbolo, por ejemplo), devuelve
    el cociente a/b.

    >>> fracc(2,6)
    1/3
    >>> fracc(1,3) + fracc(1,6)
    1/2
    >>> Vector([1,2]) * fracc(1,2)
    Vector([1/2, 1])
    >>> fracc(sympy.Symbol('a'), 2)
    a/2
    """
    a, b = racional(a), racional(b)
    if all( [ isinstance(i, (int, sympy.Rational) ) for i in (a,b) ] ):
        return sympy.Rational(a, b)
    else:
        return a/b
    
def numer(a,b):
    """Devuelve el numerador de a/b si la fracción es un número racional,
       si no devuelve a/b"""
    if all( [ isinstance(i, (int, float, sympy.Rational) ) for i in (a,b) ] ):
        return fracc(a,b).p
    else:
        return a/b 

def denom(a,b):
    """Devuelve el denominador de a/b si la fracción es un número
       racional, si no devuelve 1"""
    if all( [ isinstance(i, (int, float, sympy.Rational) ) for i in (a,b) ] ):
        return fracc(a,b).q
    else:
        return 1


def html(TeX):
    """ Plantilla HTML para insertar comandos LaTeX """
    return "<p style=\"text-align:center;\">$" + TeX + "$</p>"
    

def latex(a, ceros=True, resalta=None):
    """Método latex general

    Parámetros opcionales (para matrices, vectores y otros sistemas):
        ceros:   si es False, las componentes nulas se dejan en blanco;
                 si es un bloque o una lista de bloques, solo en ellos
        resalta: diccionario {macro o color: posiciones} con las
                 componentes que se resaltan; cada posición es
                 (fila, columna), (fila, None), (None, columna) o,
                 en un vector, un índice

    Ejemplos:
    >>> latex(Matrix([[0,1],[1,0]]), ceros=False).count('0')
    0
    >>> 'color{blue}{7}' in latex(Vector([5,7]), resalta={'blue': 2})
    True
    """
    if ceros is not True or resalta:
        return retoca_tex(latex(a), ceros, resalta)
    if hasattr(a, 'latex'):
        return a.latex()
    elif fracciones_en_uso[0] == 'inclinadas':
        return sympy.latex(a, fold_short_frac=True)
    elif fracciones_en_uso[0] == 'pequeñas':
        return sympy.latex(a).replace('\\frac{', '\\tfrac{')
    else:
        return sympy.latex(a)
    

def pinta(data):
    """Muestra en Jupyter la representación latex de data"""
    display(Math(latex(data)))

def en_un_notebook():
    """Indica si el módulo se usa en un Notebook (con un núcleo de Jupyter)"""
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    ip = get_ipython()
    return ip is not None and getattr(ip, 'kernel', None) is not None

def muestra_tex(tex):
    """Muestra el código LaTeX en Jupyter (lo que hace rep=1)

    Fuera de un Notebook (en un programa de Python, en la terminal o
    con PythonTeX) no escribe nada: allí display solo escribiría
    <IPython.core.display.Math object>. Los pasos siguen en el
    atributo tex del resultado.
    """
    if en_un_notebook():
        display(Math(tex))


def CreaLista(t):
    """Devuelve t si t es una lista; si no devuelve la lista [t]"""
    return t if isinstance(t, list) else [t]

def lista_de_reglas(sust):
    """Uso interno: las reglas de sustitución como lista de pares (símbolo, valor)

    Admite una lista (o una tupla) de pares, un solo par o un diccionario
    {símbolo: valor}.
    """
    if isinstance(sust, dict):
        return list(sust.items())
    if isinstance(sust, tuple) and sust and all(isinstance(par, (tuple, list)) and len(par) == 2 for par in sust):
        return list(sust)        # una tupla de pares, y no un par suelto
    return CreaLista(sust)


def CreaSistema(t):
    """Devuelve t si t es un Sistema; si no devuelve un Sistema que contiene t"""
    return t if isinstance(t, Sistema) else Sistema(CreaLista(t))


def primer_no_nulo(s):
    """Posición del primer elemento no nulo de un sistema de sistemas de números

    Devuelve la lista de sus índices (en una Matrix, [columna, fila]);
    [] si el sistema es nulo.

    >>> primer_no_nulo(Matrix([[0,0,0],[0,3,4],[0,5,6]]))
    [2, 2]
    """
    c = [] if es_numero(s) else s.primer_no_nulo()
    return c + primer_no_nulo(CreaSistema(s)|c[0]) if c!=[] else []

def ultimo_no_nulo(s):
    """Posición del último elemento no nulo de un sistema de sistemas de números

    Devuelve la lista de sus índices (en una Matrix, [columna, fila]);
    [] si el sistema es nulo.

    >>> ultimo_no_nulo(Matrix([[0,0,0],[0,3,4],[0,5,6]]))
    [3, 3]
    """
    c = [] if es_numero(s) else s.ultimo_no_nulo()
    return c + ultimo_no_nulo(CreaSistema(s)|c[0]) if c!=[] else []

def elementoPivote(s):
    """Primer elemento no nulo"""
    if es_numero(s):
        return s
    elif CreaSistema(s).elementoPivote():
        return elementoPivote(CreaSistema(s).extractor(CreaSistema(s).primer_no_nulo()))
    else:
        return None

def elementoAntiPivote(s):
    """Último elemento no nulo"""
    if es_numero(s):
        return s
    elif CreaSistema(s).elementoAntiPivote():
        return elementoAntiPivote(CreaSistema(s).extractor(CreaSistema(s).ultimo_no_nulo()))
    else:
        return None


def particion(s,n):
    """ genera la lista de particionamiento a partir de un conjunto y un número
    >>> particion({1,3,5},7)
    [[1], [2, 3], [4, 5], [6, 7]]
    """
    s = {e for e in s if e<=n}
    p = sorted(list(s | set([0,n])))
    return [ list(range(p[k]+1,p[k+1]+1)) for k in range(len(p)-1) ]
    
def estructura(S):
    """Uso interno: tipos (y tamaños) de los elementos de un Sistema, para comprobar que dos sistemas tienen la misma forma"""
    if isinstance(S, Sistema):
        c = [type(S)]
        for item in S:
            if not isinstance(item, Sistema):
                if es_numero(item):
                    c = c + [('num',)]
                else:
                    c = c + [(type(item),)]
            else:
                c = c + [item.estructura()]
    else:
        if es_numero(S):
            c = [('num',)]
        else:
            c = [(type(S),)]

    return c

TEXTOS_DE_SALIDA = {
    'es': { 'combinaciones':  'Combinaciones lineales de',
            'determinante':   'Valor del determinante:',
            'pares':          'Pares (dominio, imagen) tras la eliminación:',
            'no_autovalores': 'Estos valores no son autovalores de la matriz: {0}; quítelos de la lista',
            'espectro_no_es_lista': 'El argumento espectro tiene que ser una lista de autovalores',
            'espectro_mal_tamano': 'La lista proporcionada tiene un número inadecuado de autovalores',
            'espectro_incorrecto': 'Introduzca una lista correcta de autovalores (cada uno tantas veces como su multiplicidad algebraica)',
            'producto_imposible': 'No se pueden multiplicar: {} de la izquierda tiene {} y {} de la derecha tiene {}',
            'no_es_transformacion': 'T( {} ) no es una transformación elemental',
            'no_es_intercambio': 'El conjunto debe tener uno o dos índices para ser un intercambio',
            'cortes_no_validos': 'Los cortes tienen que ser posiciones crecientes entre 1 y {}',
            'grupo_no_positivo': 'El tamaño de los grupos tiene que ser un entero positivo',
            'resalta_no_valido': 'resalta tiene que ser un diccionario {macro o color: posiciones}; cada posición es (fila, columna), (fila, None), (None, columna) o, en un vector, un índice',
            'pivote_sin_inversa': 'La eliminación necesita que el bloque {0} tenga inversa, y no se sabe si la tiene. Si la tiene, indíquelo con invertibles({0}), o cree el símbolo con simbolosMatriz(..., invertible=True)',
            'bloque_no_valido': 'invertibles espera expresiones con símbolos que no conmutan (bloques), o None para olvidar los declarados',
            'sistema_izquierda_no_uniforme': 'Los elementos del sistema de la izquierda deben ser del mismo tipo y de la misma longitud',
            'concatena_irregular': 'Las matrices tienen distinto número de filas ({} y {}): el resultado no es una Matrix, sino un Sistema de columnas de distinta longitud',
            'amplia_irregular': 'Algún elemento añadido a la Matrix no es un Vector de {} componentes (para poner una matriz a la derecha de otra se usa concatena)',
            'apila_no_blockm': 'Solo se pueden apilar matrices (BlockM) y se ha indicado un objeto de tipo {}',
            'apila_distinto_n': 'No se pueden apilar: tienen distinto número de columnas ({} y {})',
            'determinante_por_bloques': 'No se calcula el determinante de una matriz por bloques (con símbolos que no conmutan): el producto de los pivotes no es su determinante',
            'ceros_no_valido': 'ceros tiene que ser True, False, un bloque o una lista de bloques; cada bloque es (franja de filas, franja de columnas), (franja de filas, None) o (None, franja de columnas). En desarrollo puede ser además un diccionario {número de sistema: valor}',
            'posicion_de_vector': 'En una matriz cada posición tiene que ser (fila, columna): un índice suelto solo vale en un vector',
            'pasos_por_los_dos_lados': 'Hay {} transformaciones por la izquierda y {} por la derecha: para agruparlas juntas tiene que haber las mismas en cada lado',
            'flechas_no_validas': 'El argumento flechas tiene que ser {}',
            'posiciones_pivotes_sin_columnas': 'posiciones_pivotes es para una Matrix (o un Sistema cuyos elementos sean Sistemas)',
            'no_cuadrada':    'La matriz no es cuadrada: tiene {} y {}',
            'singular':       'La matriz es singular: no tiene inversa (su rango es {} y su orden es {})',
            'no_en_funcion_de': 'El conjunto de soluciones no se puede expresar en función de las variables {}: al eliminar queda una columna con ceros en todas esas filas',
            'numero_de_variables': 'Hay que indicar {} (tantas como parámetros) y se han indicado {}',
            'faltan_variables_libres': 'Hay que indicar las variables libres con libres=(...), salvo que el espacio afín sea el resultado de en_funcion_de',
            'sin_variables_dependientes': 'Todas las variables son libres: no hay ninguna que despejar (con con_libres=True se escriben todas)',
            'numero_de_parametros': 'Hay que indicar {} (tantos como vectores generadores) y se han indicado {}',
            'numero_de_incognitas': 'Hay que indicar {} (uno por incógnita: tantos como columnas tiene la tabla) y se han indicado {}',
            'generadores_no_validos': 'El primer argumento debe ser un Sistema no vacío de vectores con el mismo número de componentes, de matrices del mismo orden o de polinomios (o un EAfin o un SubEspacio), y el punto debe ser del mismo tipo',
            'punto_de_mas': 'Un EAfin o un SubEspacio ya indican el conjunto: no hay que añadir un punto',
            'resalta_de_cartesianas': 'resalta tiene que ser True, False o un par (columnas nulas, ecuaciones) con la macro o el color de cada cosa (o None)',
            'incognitas_del_sistema': 'Hay que indicar {} (uno por incógnita) y se han indicado {}',
            'coeficientes_del_sistema': 'Las ecuaciones solo se escriben si los coeficientes son números o símbolos (no vectores, matrices ni polinomios)',
            'lado_derecho_del_sistema': 'El lado derecho tiene que tener tantas componentes como filas la matriz de coeficientes: la matriz tiene {} y el lado derecho {}',
            'desarrolladas_no_valido': "desarrolladas tiene que ser False, True o 'apiladas'",
            'existe':         ('existe', 'existen'),
            'tal_que':        ('tal que', 'tales que'),
            'indices_de_variables': 'Los índices de las variables deben ser números enteros distintos entre 1 y {}',
            'GS_solo_reales': 'GS es para matrices de números reales: el producto punto de un vector complejo no nulo por sí mismo puede ser cero',
            'opcion_de_normalizada': "La opción de normalizada debe ser 'Columnas' o 'Filas', y se ha indicado {!r}",
            'en_el_espacio': 'en',
            'lado_derecho_de_otro_orden': 'El lado derecho tiene {} componentes y la matriz de coeficientes tiene {} filas: tienen que coincidir',
            'subespacio_de_numeros': 'Con un Vector v hay que decir qué subespacio se quiere: SubEspacio(Sistema([v])) es el que genera v, y v.espacio_nulo() el de los vectores perpendiculares a v',
            'matriz_de_numeros': 'Una matriz se escribe con una lista por cada fila: para una matriz de una fila escriba Matrix([{0}])',
            'division_de_sistema': 'Un Sistema (un Vector, una Matrix) no se divide: multiplique por el inverso del número; por ejemplo, v*fracc(1, 2)',
            'polinomios_y_otros': 'No se pueden mezclar polinomios con vectores o matrices: son elementos de espacios distintos',
            'polinomios_de_distinta_variable': 'Los polinomios tienen que ser de la misma variable, y hay unos con la variable {} y otros con la variable {}',
            'ortogonal_de_polinomios': 'El complemento ortogonal no está definido para subespacios de polinomios (entre polinomios no hay un producto escalar fijado)',
            'sin_solucion':   'El sistema no tiene solución',
            'varios_lados_derechos': 'Hay varios lados derechos: use el método en_funcion_de del conjunto de soluciones de uno de ellos (atributo soluciones)',
            'solo_se_suman':  'Solo se suman Sistemas del mismo tipo y misma longitud',
            'solo_se_restan': 'Solo se restan Sistemas del mismo tipo y misma longitud',
            'indice_inexistente': '{} tiene {}: no existe {} {}',
            'la_componente':  'la componente',
            'componente_no_numero': 'La componente {} del vector no es un número ni un parámetro: es de tipo {}',
            'vector_no_ristra': 'Un Vector se crea con una lista, una tupla o un Sistema de números o parámetros, no con algo de tipo {}',
            'la_columna':     'la columna',
            'la_fila':        'la fila',
            'el_elemento':    'el elemento',
            'no_es_indice':   ('A {} de | debe ir un número entero o una lista de números enteros '
                               '(los índices de lo que se selecciona), y se ha recibido {}'),
            'la_derecha':     'la derecha',
            'la_izquierda':   'la izquierda',
            'objeto_de_la_clase': 'un objeto de la clase {}',
            # Python calcula los productos antes que el selector |
            'aviso_de_precedencia_del_producto': ('Si quería multiplicar componentes, use paréntesis; '
                                     'por ejemplo, (a|1)*(b|2), pues Python calcula a|1*b|2 como a|(1*b)|2'),
            # Python calcula las sumas y las restas antes que el selector |
            'numero_y_sistema': ('No se suma ni se resta un número a un Sistema; si quería sumar o '
                                 'restar un múltiplo de la matriz identidad, escriba, por ejemplo, A - 6*I(A.n)'),
            'tupla_sin_parentesis': ('T({0}) no es válido: escriba T(({0})), con la tupla entre paréntesis '
                                     '(o una lista de tuplas: T([(a, i), (b, j, k)]))'),
            'abreviatura_no_valida': ('{0} no es una abreviatura de una transformación elemental: use una tupla '
                                      '(a, i) o (a, i, j), un conjunto {{i, j}}, una lista de ellas o una T'),
            'T_con_otro_objeto': 'Una T solo se compone con otra T o se aplica a un Sistema, y se ha recibido un objeto de tipo {}',
            'falta_la_T': ('Las transformaciones elementales se escriben con T: escriba T({0}) en lugar de {0}'),
            'aviso_de_precedencia': ('Si quería operar con componentes, use paréntesis; '
                                     'por ejemplo, (a|1) + (b|1), pues Python calcula a|1 + b|1 como a|(1 + b)|1'),
            'variables':      ('variable', 'variables'),
            'nombres':        ('nombre', 'nombres'),
            'vector':         'el vector',
            'matriz':         'la matriz',
            'sistema':        'el sistema',
            'componentes':    ('componente', 'componentes'),
            'columnas':       ('columna', 'columnas'),
            'filas':          ('fila', 'filas'),
            'elementos':      ('elemento', 'elementos') },
    'en': { 'combinaciones':  'Linear combinations of',
            'determinante':   'Value of the determinant:',
            'pares':          'Pairs (domain, image) after elimination:',
            'no_autovalores': 'These values are not eigenvalues of the matrix: {0}; remove them from the list',
            'espectro_no_es_lista': 'The argument espectro must be a list of eigenvalues',
            'espectro_mal_tamano': 'The list given has the wrong number of eigenvalues',
            'espectro_incorrecto': 'Give a correct list of eigenvalues (each one as many times as its algebraic multiplicity)',
            'producto_imposible': 'Cannot multiply: {} on the left has {} and {} on the right has {}',
            'no_es_transformacion': 'T( {} ) is not an elementary operation',
            'no_es_intercambio': 'The set must have one or two indices to be an interchange',
            'cortes_no_validos': 'The cuts must be increasing positions between 1 and {}',
            'grupo_no_positivo': 'The size of the groups must be a positive integer',
            'resalta_no_valido': 'resalta must be a dictionary {macro or colour: positions}; each position is (row, column), (row, None), (None, column) or, in a vector, an index',
            'pivote_sin_inversa': 'Elimination needs the block {0} to be invertible, and it is not known whether it is. If it is, say so with invertibles({0}), or create the symbol with simbolosMatriz(..., invertible=True)',
            'bloque_no_valido': 'invertibles expects expressions with non-commutative symbols (blocks), or None to forget the declared ones',
            'sistema_izquierda_no_uniforme': 'The elements of the system on the left must be of the same type and the same length',
            'concatena_irregular': 'The matrices have different numbers of rows ({} and {}): the result is not a Matrix but a Sistema of columns of different lengths',
            'amplia_irregular': 'Some element added to the Matrix is not a Vector with {} components (to put a matrix to the right of another one, use concatena)',
            'apila_no_blockm': 'Only matrices (BlockM) can be stacked, and an object of type {} was given',
            'apila_distinto_n': 'They cannot be stacked: they have different numbers of columns ({} and {})',
            'determinante_por_bloques': 'The determinant of a block matrix (with non-commutative symbols) is not computed: the product of the pivots is not its determinant',
            'ceros_no_valido': 'ceros must be True, False, a block or a list of blocks; each block is (band of rows, band of columns), (band of rows, None) or (None, band of columns). In desarrollo it can also be a dictionary {number of the system: value}',
            'posicion_de_vector': 'In a matrix each position must be (row, column): a single index is only valid in a vector',
            'pasos_por_los_dos_lados': 'There are {} transformations on the left and {} on the right: to group them together there must be the same number on each side',
            'flechas_no_validas': 'The argument flechas must be {}',
            'posiciones_pivotes_sin_columnas': 'posiciones_pivotes is for a Matrix (or a Sistema whose elements are Sistemas)',
            'no_cuadrada':    'The matrix is not square: it has {} and {}',
            'singular':       'The matrix is singular: it has no inverse (its rank is {} and its order is {})',
            'no_en_funcion_de': 'The solution set cannot be expressed in terms of the variables {}: elimination leaves a column with zeros in all those rows',
            'numero_de_variables': 'You must give {} (as many as parameters) and {} were given',
            'faltan_variables_libres': 'You must give the free variables with libres=(...), unless the affine space is the result of en_funcion_de',
            'sin_variables_dependientes': 'All the variables are free: there is none to solve for (with con_libres=True all of them are written)',
            'numero_de_parametros': 'You must give {} (as many as generating vectors) and {} were given',
            'numero_de_incognitas': 'You must give {} (one per unknown: as many as columns of the table) and {} were given',
            'generadores_no_validos': 'The first argument must be a non-empty Sistema of vectors with the same number of components, of matrices of the same order or of polynomials (or an EAfin or a SubEspacio), and the point must be of the same type',
            'punto_de_mas': 'An EAfin or a SubEspacio already gives the set: do not add a point',
            'resalta_de_cartesianas': 'resalta must be True, False or a pair (null columns, equations) with the macro or the colour of each (or None)',
            'incognitas_del_sistema': 'You must give {} (one per unknown) and {} were given',
            'coeficientes_del_sistema': 'Equations are only written if the coefficients are numbers or symbols (not vectors, matrices or polynomials)',
            'lado_derecho_del_sistema': 'The right-hand side must have as many components as the coefficient matrix has rows: the matrix has {} and the right-hand side {}',
            'desarrolladas_no_valido': "desarrolladas must be False, True or 'apiladas'",
            'existe':         ('there exists', 'there exist'),
            'tal_que':        ('such that', 'such that'),
            'indices_de_variables': 'The indices of the variables must be distinct integers between 1 and {}',
            'GS_solo_reales': 'GS is for matrices of real numbers: the dot product of a nonzero complex vector with itself can be zero',
            'opcion_de_normalizada': "The option of normalizada must be 'Columnas' or 'Filas', and {!r} was given",
            'en_el_espacio': 'in',
            'lado_derecho_de_otro_orden': 'The right-hand side has {} components and the coefficient matrix has {} rows: they must match',
            'subespacio_de_numeros': 'With a Vector v you must say which subspace you want: SubEspacio(Sistema([v])) is the one spanned by v, and v.espacio_nulo() the one of the vectors perpendicular to v',
            'matriz_de_numeros': 'A matrix is written with one list per row: for a one-row matrix write Matrix([{0}])',
            'division_de_sistema': 'A Sistema (a Vector, a Matrix) is not divided: multiply by the inverse of the number; for example, v*fracc(1, 2)',
            'polinomios_y_otros': 'Polynomials cannot be mixed with vectors or matrices: they belong to different spaces',
            'polinomios_de_distinta_variable': 'The polynomials must have the same variable, and some have the variable {} and others the variable {}',
            'ortogonal_de_polinomios': 'The orthogonal complement is not defined for subspaces of polynomials (there is no fixed inner product between polynomials)',
            'sin_solucion':   'The system has no solution',
            'varios_lados_derechos': 'There are several right-hand sides: use the method en_funcion_de of the solution set of one of them (attribute soluciones)',
            'solo_se_suman':  'Only systems of the same type and the same length can be added',
            'solo_se_restan': 'Only systems of the same type and the same length can be subtracted',
            'indice_inexistente': '{} has {}: there is no {} {}',
            'la_componente':  'component',
            'componente_no_numero': 'Component {} of the vector is not a number or a parameter: it is of type {}',
            'vector_no_ristra': 'A Vector is created from a list, a tuple or a Sistema of numbers or parameters, not from something of type {}',
            'la_columna':     'column',
            'la_fila':        'row',
            'el_elemento':    'element',
            'no_es_indice':   ('To {} of | there must be an integer or a list of integers '
                               '(the indices of what is selected), and {} was given'),
            'la_derecha':     'the right',
            'la_izquierda':   'the left',
            'objeto_de_la_clase': 'an object of class {}',
            'aviso_de_precedencia_del_producto': ('If you meant to multiply components, use parentheses; '
                                     'for example, (a|1)*(b|2), since Python computes a|1*b|2 as a|(1*b)|2'),
            'numero_y_sistema': ('A number cannot be added to or subtracted from a Sistema; if you meant to add '
                                 'or subtract a multiple of the identity matrix, write, for example, A - 6*I(A.n)'),
            'tupla_sin_parentesis': ('T({0}) is not valid: write T(({0})), with the tuple in parentheses '
                                     '(or a list of tuples: T([(a, i), (b, j, k)]))'),
            'abreviatura_no_valida': ('{0} is not an abbreviation of an elementary transformation: use a tuple '
                                      '(a, i) or (a, i, j), a set {{i, j}}, a list of them or a T'),
            'T_con_otro_objeto': 'A T is only composed with another T or applied to a Sistema, and an object of type {} was received',
            'falta_la_T': ('Elementary transformations are written with T: write T({0}) instead of {0}'),
            'aviso_de_precedencia': ('If you meant to operate with components, use parentheses; '
                                     'for example, (a|1) + (b|1), since Python computes a|1 + b|1 as a|(1 + b)|1'),
            'variables':      ('variable', 'variables'),
            'nombres':        ('name', 'names'),
            'vector':         'the vector',
            'matriz':         'the matrix',
            'sistema':        'the system',
            'componentes':    ('component', 'components'),
            'columnas':       ('column', 'columns'),
            'filas':          ('row', 'rows'),
            'elementos':      ('element', 'elements') },
}

idioma_en_uso = ['es']

def idioma(codigo=None):
    """Elige el idioma de los textos de salida ('es' o 'en')

    Sin argumentos devuelve el idioma en uso. Afecta a las
    representaciones de texto, a las palabras que escribe EcParametricas
    (salvo con palabras=False) y a buena parte de los mensajes de error
    y de los avisos (los que están en TEXTOS_DE_SALIDA). No afecta a los
    nombres de las órdenes ni al resto del código LaTeX, que no contiene
    palabras.

    >>> idioma()
    'es'
    """
    if codigo is None:
        return idioma_en_uso[0]
    if codigo not in TEXTOS_DE_SALIDA:
        raise ValueError('Idiomas disponibles: ' + ', '.join(sorted(TEXTOS_DE_SALIDA)))
    idioma_en_uso[0] = codigo

def texto_de_salida(clave):
    """Texto correspondiente a la clave en el idioma en uso"""
    return TEXTOS_DE_SALIDA[idioma_en_uso[0]][clave]

def cuantos(numero, clave):
    """Número seguido del nombre en singular o en plural: '1 fila', '3 columnas'"""
    return str(numero) + ' ' + texto_de_salida(clave)[0 if numero == 1 else 1]

def error_no_cuadrada(A):
    """Mensaje de error de una operación que pide una Matrix cuadrada

    Indica el número de filas y de columnas de A, en el idioma en uso.
    """
    return texto_de_salida('no_cuadrada').format(cuantos(A.m, 'filas'),
                                                 cuantos(A.n, 'columnas'))

def error_singular(A):
    """Mensaje de error al invertir una Matrix singular

    Indica el rango y el orden de A, en el idioma en uso.
    """
    return texto_de_salida('singular').format(A.rango(), A.n)

def error_de_producto(izda, dcha):
    """Mensaje de error del producto de izda por dcha, en el idioma en uso

    Indica la clase de cada operando y los dos números que deberían
    coincidir: el número de elementos del Sistema de la izquierda y el
    número de componentes del Vector (o de filas de la Matrix) de la
    derecha.
    """
    if isinstance(izda, Vector):
        quien_izda, que_izda = 'vector', 'componentes'
    elif isinstance(izda, Matrix):
        quien_izda, que_izda = 'matriz', 'columnas'
    else:
        quien_izda, que_izda = 'sistema', 'elementos'

    if isinstance(dcha, Vector):
        quien_dcha, que_dcha, numero_dcha = 'vector', 'componentes', dcha.n
    else:
        quien_dcha, que_dcha, numero_dcha = 'matriz', 'filas', dcha.m

    return texto_de_salida('producto_imposible').format(
        texto_de_salida(quien_izda), cuantos(len(izda), que_izda),
        texto_de_salida(quien_dcha), cuantos(numero_dcha, que_dcha))

def error_de_indice(sistema, indice, filas=False):
    """Mensaje de error del selector cuando no existe el elemento indicado

    Indica la clase del sistema, cuántos elementos tiene (o cuántas
    filas, si filas es True) y el índice pedido, en el idioma en uso.
    """
    if isinstance(sistema, BlockM):
        quien = 'matriz' if isinstance(sistema, Matrix) else 'sistema'
        if filas:
            que, cual, numero = 'filas', 'la_fila', sistema.m
        else:
            que, cual, numero = 'columnas', 'la_columna', len(sistema)
    elif isinstance(sistema, Vector):
        quien, que, cual, numero = 'vector', 'componentes', 'la_componente', len(sistema)
    else:
        quien, que, cual, numero = 'sistema', 'elementos', 'el_elemento', len(sistema)

    quien = texto_de_salida(quien)
    return texto_de_salida('indice_inexistente').format(
        quien[0].upper() + quien[1:], cuantos(numero, que), texto_de_salida(cual), indice)

def comprueba_indices_de_la_transformacion(sistema, abrv, filas=False):
    """Lanza un IndexError si la transformación elemental indica un elemento que no existe

    abrv es la abreviatura de una transformación: {i,j}, (a,j) o (a,i,j).
    Los índices son números de elementos del sistema (de columnas, en
    una matriz) o, si filas es True, de filas.
    """
    if isinstance(abrv, set):
        indices = sorted(abrv)
    elif isinstance(abrv, tuple) and len(abrv) in (2, 3):
        indices = abrv[1:]
    else:
        return
    numero = sistema.m if filas else len(sistema)
    for indice in indices:
        if not 1 <= indice <= numero:
            raise IndexError(error_de_indice(sistema, indice, filas))

def transformaciones_hasta(operaciones, n):
    """T con las transformaciones de operaciones que solo actúan sobre los n primeros elementos

    Sirve para aplicar a una matriz las transformaciones de la
    eliminación de esa matriz ampliada con más columnas: las que
    modifican las columnas añadidas se dejan fuera.
    """
    indices = lambda abrv: abrv if isinstance(abrv, set) else abrv[1:]
    return T([abrv for abrv in T(operaciones).abreviaturas if all(i <= n for i in indices(abrv))])

def error_de_dato_del_selector(dato, izquierda=False):
    """Mensaje de error del selector cuando el dato no es un índice

    Indica qué debe acompañar al selector (a su derecha o, si izquierda
    es True, a su izquierda) y qué se ha recibido, en el idioma en uso.
    Si el dato es un Sistema recuerda los paréntesis, pues es lo que
    ocurre al escribir a|1*b|2 (Python calcula a|(1*b)|2).
    """
    lado = texto_de_salida('la_izquierda' if izquierda else 'la_derecha')
    if isinstance(dato, Sistema) or len(repr(dato)) > 40:
        recibido = texto_de_salida('objeto_de_la_clase').format(type(dato).__name__)
    else:
        recibido = repr(dato)
    mensaje = texto_de_salida('no_es_indice').format(lado, recibido)
    if isinstance(dato, Sistema):
        mensaje += '. ' + texto_de_salida('aviso_de_precedencia_del_producto')
    return mensaje


fracciones_en_uso = ['separadas', '0.6ex']

def fracciones(modo=None, separacion=None):
    """Elige cómo se escriben en LaTeX las fracciones

    Modos:
        'separadas':  añade espacio entre las filas de las matrices y
                      vectores que contienen alguna fracción (por defecto)
        'normal':     sin espacio añadido
        'inclinadas': fracciones con barra inclinada, como 1/2
        'pequeñas':   como 'separadas', pero con las fracciones en tamaño
                      de texto (\\tfrac) también en las fórmulas que no
                      son matrices, como las de ecuaciones y EcDespejadas
                      (se admite también 'pequenas')

    separacion es la longitud LaTeX que se añade entre filas en los modos
    'separadas' y 'pequeñas' (por defecto '0.6ex'). Sin argumentos devuelve el modo
    en uso.

    >>> fracciones()
    'separadas'
    """
    if modo is None:
        return fracciones_en_uso[0]
    if modo == 'pequenas': modo = 'pequeñas'
    if modo not in ('normal', 'separadas', 'inclinadas', 'pequeñas'):
        raise ValueError("Modos disponibles: 'normal', 'separadas', 'inclinadas' y 'pequeñas'")
    fracciones_en_uso[0] = modo
    fracciones_en_uso[1] = '0.6ex' if separacion is None else str(separacion)

def salto_de_fila(elementos):
    """Código LaTeX del salto de fila de un arreglo con dichos elementos"""
    if fracciones_en_uso[0] in ('separadas', 'pequeñas') and any('frac{' in latex(e) for e in elementos):
        return '\\\\[' + fracciones_en_uso[1] + ']'
    return '\\\\'


def filtradopasos(pasos):
    """Quita de una sucesión de transformaciones las que no cambian nada (sumar 0 veces, multiplicar por 1, intercambiar un elemento consigo mismo)"""
    abv = pasos.abreviaturas if isinstance(pasos,T) else pasos
           
    p = [T([j for j in T([abv[i]]).abreviaturas if (isinstance(j,set) and len(j)>1)\
               or (isinstance(j,tuple) and len(j)==3 and j[0]!=0)       \
               or (isinstance(j,tuple) and len(j)==2 and j[0]!=1) ])    \
                                             for i in range(0,len(abv)) ]

    abv = [ t for t in p if t.abreviaturas] # quitamos abreviaturas vacías de la lista
    
    return T(abv) if isinstance(pasos,T) else abv


def simplify(self):
    """Devuelve las expresiones simplificadas (si recibe un Sistema, lo modifica y lo devuelve)

    >>> a = sympy.symbols('a')
    >>> simplify((a**2 - 1)/(a - 1))
    a + 1
    """
    if isinstance(self, (list, tuple)):
        return type(self)([ simplify(e) for e in self ])
    elif isinstance(self, Sistema):
        self.lista=[ simplify(e) for e in self ]
        return self
    elif isinstance(self, T):
        return self.simplify()
    else:
        return (sympy.sympify(self)).simplify()
    
def factor(self):
    """Devuelve las expresiones factorizadas (si recibe un Sistema, lo modifica y lo devuelve)

    >>> a = sympy.symbols('a')
    >>> factor(a**2 - 1)
    (a - 1)*(a + 1)
    """
    if isinstance(self, (list, tuple)):
        return type(self)([ factor(e) for e in self ])
    elif isinstance(self, Sistema):
        self.lista=[ factor(e) for e in self ]
        return self
    elif isinstance(self, T):
        return self.factor()
    else:
        factorizada = sympy.factor(self)
        if not isinstance(factorizada, sympy.Expr) or factorizada.is_Number or es_funcion_racional(factorizada):
            return factorizada
        return sympy.S.Zero if es_cero(factorizada) else factorizada

def expand(self):
    """Devuelve las expresiones desarrolladas (si recibe un Sistema, lo modifica y lo devuelve)

    >>> a = sympy.symbols('a')
    >>> expand((a+1)**2)
    a**2 + 2*a + 1
    >>> expand([(a+1)*a, 2])
    [a**2 + a, 2]
    """
    if isinstance(self, (list, tuple)):
        return type(self)([ expand(e) for e in self ])
    elif isinstance(self, Sistema):
        self.lista=[ expand(e) for e in self ]
        return self
    elif isinstance(self, T):
        return self.expand()
    else:
        return sympy.expand(self)


class TexDesarrollo(str):
    """Código LaTeX de un desarrollo que recuerda sus eslabones

    Es una cadena formada por un código previo seguido de nuevos
    eslabones [flecha, sistema, flecha, sistema, ...]. El atributo
    trozos es la lista [sistema, flecha, sistema, ..., flecha, sistema]
    de todo el desarrollo."""
    def __new__(cls, previo, eslabones=()):
        eslabones = list(eslabones)
        self = super().__new__(cls, previo + ''.join(eslabones))
        self._previo, self._eslabones = previo, eslabones
        return self

    @property
    def trozos(self):
        """Uso interno: lista de los trozos del desarrollo (los del previo y el último)"""
        previo = self._previo
        return (previo.trozos if isinstance(previo, TexDesarrollo)
                else trozos_del_desarrollo(previo)) + self._eslabones


def rprElim(data, pasos, TexPasosPrev=[], sust=[], metodo=factor):
    """Escribe en LaTeX los pasos y los sucesivos sistemas

    Parámetros:
        data (Sistema): sistema de partida (no se modifica)
        pasos (list): [pasos por la izquierda, pasos por la derecha]; cada
            paso es una transformación elemental T. Los de la izquierda
            (que transforman las filas) se aplican empezando por el
            último de su lista; después se aplican los de la derecha
        TexPasosPrev (str): código LaTeX de un desarrollo previo que
            termina en data. Si se indica, el nuevo código lo continúa
        sust (list): reglas de sustitución de variables simbólicas
        metodo: función con la que se simplifica cada sistema

    Devuelve una cadena con el código LaTeX. Para obtener además el
    sistema transformado, véase aplicaPasos.

    Ejemplo:
    >>> A = Matrix([[1,2],[3,4]])
    >>> rprElim(A, [[], [T((-2,1,2))]]) == A.K().tex
    True
    """
    A     = data.fullcopy().subs(sust)
    previo, nuevos = (latex(A) if not TexPasosPrev else TexPasosPrev), []

    simplifica = lambda metodo,expresion: metodo(expresion) 
    
    # transformaciones por la izquierda
    for  _,pasoDeEliminacion in enumerate(pasos[0][::-1]):
        if data.es_arreglo_rectangular(): # entonces transforman las filas
            nuevos.append('\\xrightarrow[' + latex( pasoDeEliminacion.subs(sust) ) + ']{}')
            nuevos.append(latex( simplifica(metodo, ((pasoDeEliminacion & A).subs(sust)) ) ))
        else:  # hacen lo mismo que por la derecha
            nuevos.append('\\xrightarrow{' + latex( pasoDeEliminacion.subs(sust) ) + '}')
            nuevos.append(latex( simplifica(metodo, ((A & pasoDeEliminacion).subs(sust)) ) ))
        
    # transformaciones por la derecha
    for  _,pasoDeEliminacion in enumerate(pasos[1]):
        nuevos.append('\\xrightarrow{' + latex( pasoDeEliminacion.subs(sust) ) + '}')
        nuevos.append(latex( simplifica(metodo, ((A & pasoDeEliminacion).subs(sust)) ) ))
                
    return TexDesarrollo(previo, nuevos)


def rprElimFyC(data, pasos, TexPasosPrev=[], sust=[], metodo=factor):
    """Escribe en LaTeX los pasos y los sucesivos arreglos rectangulares

    Pone una flecha por paso, con la transformación de las filas
    debajo y la de las columnas encima. Exige el mismo número de pasos
    en las filas y en las columnas.
    """
    if not data.es_arreglo_rectangular():
        raise ValueError('El sistema tiene que ser un arreglo rectangular.')
    if len(pasos[0])!=len(pasos[1]):
        raise ValueError('Esta representación requiere el mismo número de pasos por la izquierda y la derecha')
    
    A = data.fullcopy().subs(sust)
    previo, nuevos = (latex(A) if not TexPasosPrev else TexPasosPrev), []

    simplifica = lambda metodo,expresion: metodo(expresion) 
    
    for  i,pasoDeEliminacionFilas in enumerate(pasos[0][::-1]):
        nuevos.append('\\xrightarrow' \
                + '[' + latex( (filtradopasos(pasoDeEliminacionFilas)).subs(sust) ) + ']' \
                + '{' + latex( (pasos[1][i]).subs(sust)                           ) + '}')
        nuevos.append(latex( simplifica(metodo, (( pasoDeEliminacionFilas & A & pasos[1][i] )).subs(sust)) ))
                                                               
    return TexDesarrollo(previo, nuevos)


def rprElimCF(data, pasos, TexPasosPrev=[], sust=[], metodo=factor):
    """Escribe en LaTeX los pasos y los sucesivos arreglos rectangulares

    Pone dos flechas por paso: primero la de las columnas y después
    la de las filas. Exige el mismo número de pasos en las filas y en
    las columnas.
    """
    if not data.es_arreglo_rectangular():
        raise ValueError('El sistema tiene que ser un arreglo rectangular')
    if len(pasos[0])!=len(pasos[1]):
        raise ValueError('Esta representación requiere el mismo número de pasos por la izquierda y la derecha')
    
    A = data.fullcopy().subs(sust)                                                               
    previo, nuevos = (latex(A) if not TexPasosPrev else TexPasosPrev), []

    simplifica = lambda metodo,expresion: metodo(expresion)
    
    for  i,pasoDeEliminacionFilas in enumerate(pasos[0][::-1]):
        nuevos.append('\\xrightarrow{' + latex( (pasos[1][i]).subs(sust) ) + '}')
        nuevos.append(latex( simplifica(metodo, ((A & pasos[1][i]).subs(sust))) ))
        nuevos.append('\\xrightarrow[' + latex( (pasoDeEliminacionFilas).subs(sust) ) + ']{}')
        nuevos.append(latex( simplifica(metodo, ((pasoDeEliminacionFilas & A).subs(sust))) ))
                                                               
    return TexDesarrollo(previo, nuevos)


def sin_pasos(sistema):
    """Uso interno: el mismo sistema, o una copia sin el desarrollo previo si lo trae

    Una matriz obtenida por eliminación guarda en pasos y tex cómo se
    obtuvo, y una nueva eliminación los encadena con los suyos. Las
    órdenes que calculan con los pasos de su propia eliminación (la
    inversa, el espacio nulo) parten de esta copia, para no contar como
    propios los pasos heredados."""
    if not any(hasattr(sistema, atributo) for atributo in ('pasos', 'tex', 'TrF', 'TrC')):
        return sistema
    copia = sistema.fullcopy()
    for atributo in ('pasos', 'tex', 'TrF', 'TrC'):
        copia.__dict__.pop(atributo, None)
    return copia

def texYpasos(data, pasos, rep=0, sust=[], repsust=0, flechas='separadas'):
    """Uso interno: (código LaTeX del desarrollo, pasos acumulados) tras aplicar pasos a data"""
    pasosPrevios = data.pasos if hasattr(data, 'pasos') and data.pasos else [[],[]]
    TexPasosPrev = data.tex   if hasattr(data, 'tex')   and data.tex   else []
    if flechas not in ('separadas', 'juntas'):
        raise ValueError(texto_de_salida('flechas_no_validas').format("'separadas' o 'juntas'"))
    if flechas == 'juntas':
        # filas y columnas en la misma flecha (la matriz inicial, con las sustituciones si se muestran)
        inicial = data.fullcopy().subs(sust) if repsust else data
        tex = rprElimFyC(inicial, pasos, TexPasosPrev, sust if repsust else [])
    elif repsust:
        tex = rprElim(data, pasos, TexPasosPrev, sust)
    else:
        tex = rprElim(data, pasos, TexPasosPrev)
    pasos[0] = pasos[0] + pasosPrevios[0] 
    pasos[1] = pasosPrevios[1] + pasos[1]
    
    if rep:
        muestra_tex(tex)
    
    return tex, pasos


def dispElim(self, pasos, TexPasosPrev=[], sust=[], metodo=factor):
    """Muestra en Jupyter la eliminación con los pasos indicados (el desarrollo de rprElim)"""
    display(Math(rprElim(self, pasos, TexPasosPrev, sust, metodo)))

def dispElimFyC(self, pasos, TexPasosPrev=[], sust=[], metodo=factor):
    """Muestra en Jupyter la eliminación por filas y columnas con los pasos indicados (el desarrollo de rprElimFyC)"""
    display(Math(rprElimFyC(self, pasos, TexPasosPrev, sust, metodo)))

def dispElimCF(self, pasos, TexPasosPrev=[], sust=[], metodo=factor):
    """Muestra en Jupyter la eliminación por columnas y, después, por filas (el desarrollo de rprElimCF)"""
    display(Math(rprElimCF(self, pasos, TexPasosPrev, sust, metodo)))


def aplicaPasos(sistema, pasos, rep=0, sust=[], repsust=0, flechas='separadas'):
    """Aplica a un Sistema unos pasos (transformaciones elementales) dados

    Parámetros:
        sistema (Sistema): sistema de partida (no se modifica)
        pasos: [pasos por la izquierda, pasos por la derecha], como el
            atributo pasos de un resultado de elim; o bien una lista de
            transformaciones T (o una sola T), que se aplican por la
            derecha (a las columnas si el sistema es una Matrix)
        rep:  si es True se muestran los pasos en Jupyter
        sust: lista de reglas de sustitución de variables simbólicas
        repsust: si es True los pasos se muestran tras la sustitución
        flechas: 'separadas' (por defecto), una flecha por cada paso por
            la izquierda y después una por cada paso por la derecha;
            'juntas', cada flecha lleva un paso sobre las columnas
            (encima) y un paso sobre las filas (debajo), como en la
            diagonalización por congruencia: el sistema ha de ser una
            Matrix y tiene que haber el mismo número de pasos a cada lado

    Atributos del Sistema devuelto (los mismos que con elim):
        pasos: [pasos por la izquierda (filas), pasos por la derecha]
        TrF, TrC: transformaciones aplicadas por la izquierda y por la derecha
        tex:   código LaTeX con la representación de todo el proceso

    Ejemplo:
    >>> A = Matrix([[1,2],[3,4]])
    >>> B = aplicaPasos(A, [T((-2,1,2)), T((fracc(-1,2),2))])
    >>> B
    Matrix([Vector([1, 3]), Vector([0, 1])])
    >>> B.pasos
    [[], [T([(-2, 1, 2)]), T([(-1/2, 2)])]]
    >>> S = Matrix([[1,2],[2,1]])
    >>> C = aplicaPasos(S, [[T((-2,1,2))], [T((-2,1,2))]], flechas='juntas')
    >>> C, C.tex.count('xrightarrow')
    (Matrix([Vector([1, 0]), Vector([0, -3])]), 1)
    """
    if isinstance(pasos, T):
        pasos = [[], [pasos]]
    elif len(pasos) == 2 and all(isinstance(p, list) for p in pasos):
        pasos = [list(pasos[0]), list(pasos[1])]
    else:
        pasos = [[], list(pasos)]
    pasos = [[T(p) for p in pasos[0]], [T(p) for p in pasos[1]]]

    A = sistema.fullcopy().subs(sust)
    for paso in pasos[0][::-1]:      # por la izquierda, empezando por el último
        if A.es_arreglo_rectangular():
            paso & A
        else:
            A & paso
    for paso in pasos[1]:
        A & paso

    A = factor(A.subs(sust))
    A.tex, A.pasos = texYpasos(sistema, pasos, rep, sust, repsust, flechas)
    A.TrF = T(A.pasos[0])
    A.TrC = T(A.pasos[1])
    return A


def agrupaPasos(pasos, cortes=None):
    """Reparte de otro modo en flechas unas transformaciones, sin cambiar su orden

    Parámetros:
        pasos: lista de transformaciones T (o una sola T); o bien
            [pasos por la izquierda, pasos por la derecha], como el
            atributo pasos de un resultado de elim o de DiagonalizaC.
            Si hay pasos por los dos lados, tiene que haber el mismo
            número de transformaciones en cada uno
        cortes: lista con la posición (contando desde 1) de la última
            transformación de cada grupo; o un entero n, para formar
            grupos de n transformaciones; o None (todas en un grupo).
            Las posiciones se cuentan en el orden en que se aplican
            las transformaciones; si hay pasos por los dos lados, los
            dos se cortan en los mismos sitios

    Devuelve los pasos con la misma forma en que se han dado (una lista
    de T, o [lista de T, lista de T]). Cada T se representa con una
    flecha.

    Ejemplos:
    >>> p = [T([(-2,1,2), (-4,1,3)]), T((-3,2,3)), T((5,1,4))]
    >>> agrupaPasos(p, [3])
    [T([(-2, 1, 2), (-4, 1, 3), (-3, 2, 3)]), T([(5, 1, 4)])]
    >>> agrupaPasos(p, 1)
    [T([(-2, 1, 2)]), T([(-4, 1, 3)]), T([(-3, 2, 3)]), T([(5, 1, 4)])]
    >>> agrupaPasos([[], p])
    [[], [T([(-2, 1, 2), (-4, 1, 3), (-3, 2, 3), (5, 1, 4)])]]
    >>> D = DiagonalizaC(Matrix([[1,2,0],[2,1,3],[0,3,1]]))
    >>> D.pasos
    [[T([(1, 2, 3)]), T([(-2, 1, 2)])], [T([(-2, 1, 2)]), T([(1, 2, 3)])]]
    >>> agrupaPasos(D.pasos)
    [[T([(1, 2, 3), (-2, 1, 2)])], [T([(-2, 1, 2), (1, 2, 3)])]]
    """
    con_dos_lados = (not isinstance(pasos, T) and len(pasos) == 2
                     and all(isinstance(p, list) for p in pasos))

    # Los pasos por la izquierda están guardados en orden contrario al
    # de aplicación (la lista, y también las abreviaturas de cada T)
    izquierda = T(pasos[0]).abreviaturas[::-1] if con_dos_lados else []
    derecha   = T(pasos[1] if con_dos_lados else pasos).abreviaturas
    if izquierda and derecha and len(izquierda) != len(derecha):
        raise ValueError(texto_de_salida('pasos_por_los_dos_lados').format(len(izquierda), len(derecha)))
    n = max(len(izquierda), len(derecha))

    if cortes is None:
        cortes = []
    elif isinstance(cortes, int) and not isinstance(cortes, bool):
        if cortes < 1:
            raise ValueError(texto_de_salida('grupo_no_positivo'))
        cortes = list(range(cortes, n, cortes))
    else:
        cortes = list(cortes)
        if (any(not isinstance(c, int) or isinstance(c, bool) or not 1 <= c <= n for c in cortes)
            or any(a >= b for a, b in zip(cortes, cortes[1:]))):
            raise ValueError(texto_de_salida('cortes_no_validos').format(n))

    limites  = [0] + [c for c in cortes if c < n] + [n]
    tramos   = [(i, j) for i, j in zip(limites, limites[1:]) if i < j]
    grupos   = [T(derecha[i:j]) for i, j in tramos] if derecha else []
    if not con_dos_lados:
        return grupos
    grupos_izquierda = [T(izquierda[i:j][::-1]) for i, j in tramos][::-1] if izquierda else []
    return [grupos_izquierda, grupos]


class SimboloMatriz(sympy.Symbol):
    """Símbolo que representa una matriz: no conmuta en los productos y
    se escribe en LaTeX en negrita sin remate"""
    formato = '\\boldsymbol{\\mathsf{%s}}'

    def __new__(cls, nombre, **supuestos):
        supuestos['commutative'] = False
        return super().__new__(cls, nombre, **supuestos)

    def _latex(self, printer):
        from sympy.printing.conventions import split_super_sub
        from sympy.printing.latex import translate
        nombre, superindices, subindices = split_super_sub(self.name)
        tex = self.formato % translate(nombre)
        if subindices:
            tex += '_{' + ' '.join(translate(s) for s in subindices) + '}'
        if superindices:
            tex += '^{' + ' '.join(translate(s) for s in superindices) + '}'
        return tex

class SimboloMatrizInvertible(SimboloMatriz):
    """Símbolo que representa una matriz de la que se sabe que tiene inversa"""
    invertible = True

class SimboloVector(SimboloMatriz):
    """Símbolo que representa un vector (columna): no conmuta en los
    productos y se escribe en LaTeX en negrita cursiva"""
    formato = '\\boldsymbol{%s}'

def simbolosMatriz(nombres, invertible=False):
    """Símbolos que representan matrices (los bloques de una matriz por bloques)

    Los nombres se indican como en sympy.symbols. Con un solo nombre
    devuelve el símbolo; con varios, una tupla. Con invertible=True se
    declara que esas matrices tienen inversa, y la eliminación automática
    puede usarlas como pivotes (un símbolo declarado invertible y otro
    con el mismo nombre que no lo está son símbolos distintos).

    Ejemplos:
    >>> A, B = simbolosMatriz('A B')
    >>> A*B - B*A, A*A**-1
    (A*B - B*A, 1)
    >>> Matrix([[A, B], [0, A]]) & T((A**-1, 2))      # columna 2 por A**-1, por la derecha
    Matrix([Vector([A, 0]), Vector([B*A**(-1), 1])])
    >>> A = simbolosMatriz('A', invertible=True)
    >>> InvMat(Matrix([[A, B], [0, A]]))
    Matrix([Vector([A**(-1), 0]), Vector([-A**(-1)*B*A**(-1), A**(-1)])])
    """
    return sympy.symbols(nombres, cls=SimboloMatrizInvertible if invertible else SimboloMatriz)

def simbolosVector(nombres):
    """Símbolos que representan vectores columna en una matriz por bloques

    Los nombres se indican como en sympy.symbols. Con un solo nombre
    devuelve el símbolo; con varios, una tupla.

    Ejemplo:
    >>> A = simbolosMatriz('A')
    >>> b1, b2 = simbolosVector('b_1 b_2')
    >>> Matrix([[A, -b1], [1, 0]]) & T((A**-1*b1, 1, 2))   # a la columna 2 se le suma la 1 por A**-1*b1
    Matrix([Vector([A, 1]), Vector([0, A**(-1)*b_1])])
    """
    return sympy.symbols(nombres, cls=SimboloVector)

bloques_invertibles = []

def invertibles(*bloques):
    """Declara que tienen inversa los bloques indicados (expresiones con
    símbolos que no conmutan), para que la eliminación automática de una
    matriz por bloques pueda usarlos como pivotes

    Sin argumentos devuelve la lista de los bloques declarados, y con
    invertibles(None) se olvidan todos. No hace falta declarar los
    símbolos creados con simbolosMatriz(..., invertible=True), ni las
    inversas o los productos de bloques invertibles.

    Ejemplo:
    >>> A = simbolosMatriz('A', invertible=True)
    >>> B, C, D = simbolosMatriz('B C D')
    >>> invertibles(D - C*A**-1*B)
    >>> Matrix([[A, B], [C, D]]).K()
    Matrix([Vector([A, C]), Vector([0, -C*A**(-1)*B + D])])
    >>> invertibles()
    [-C*A**(-1)*B + D]
    >>> invertibles(None)
    >>> invertibles()
    []
    """
    if not bloques:
        return list(bloques_invertibles)
    if bloques == (None,):
        bloques_invertibles.clear()
        return
    nuevos = [sympy.sympify(b) for b in bloques]
    if any(not isinstance(b, sympy.Expr) or not no_conmuta(b) for b in nuevos):
        raise ValueError(texto_de_salida('bloque_no_valido'))
    bloques_invertibles.extend(b for b in nuevos if b not in bloques_invertibles)

def tiene_inversa(x):
    """Indica si se sabe que x tiene inversa

    Si x conmuta (un número o una expresión con símbolos corrientes)
    basta con que no sea cero. Si no conmuta (un bloque) ha de ser un
    símbolo creado con invertible=True, un bloque declarado con
    invertibles (o un múltiplo suyo), o una potencia entera o un
    producto de bloques con inversa.
    """
    def es_multiplo(x, bloque):
        # x es el bloque multiplicado por un número racional no nulo
        dx, db = sympy.expand(x).as_coefficients_dict(), sympy.expand(bloque).as_coefficients_dict()
        return set(dx) == set(db) and len({sympy.Rational(dx[t])/db[t] for t in dx}) == 1

    x = sympy.sympify(x)
    if not no_conmuta(x):
        return not es_cero(x)
    if getattr(x, 'invertible', False) or any(es_multiplo(x, b) for b in bloques_invertibles):
        return True
    if x.is_Pow:
        return bool(x.exp.is_Integer) and tiene_inversa(x.base)
    if x.is_Mul:
        return all(tiene_inversa(factor_de_x) for factor_de_x in x.args)
    return False

TEX_DE_BLOQUES = {'I':        '\\boldsymbol{\\mathsf{I}}',     # bloque identidad
                  '0':        '\\boldsymbol{\\mathsf{0}}',     # bloque nulo
                  'vector 0': '\\boldsymbol{0}'}              # vector nulo

def es_bloque_vector(e):
    """Indica si la expresión e, con símbolos que no conmutan, representa
    un vector: el último factor de sus sumandos es un SimboloVector"""
    if not isinstance(e, sympy.Expr) or e.is_commutative is not False:
        return False
    if e.is_Add:
        return any(es_bloque_vector(sumando) for sumando in e.args)
    factores = e.args_cnc()[1]
    ultimo   = factores[-1] if factores else e
    return es_bloque_vector(ultimo) if ultimo.is_Add else isinstance(ultimo, SimboloVector)

def escritura_de_los_bloques(matriz):
    """Función escribe(elemento, j) con la que un BlockM escribe en LaTeX
    el elemento de su columna número j (contando desde 0)

    Si el BlockM no contiene símbolos que no conmutan es la función latex.
    Si los contiene, cada número c representa el bloque cI: el 1 se
    escribe como el bloque identidad y el 0 como el bloque nulo (o como
    el vector nulo en las columnas donde hay vectores).
    """
    if not no_conmuta(matriz):
        return lambda elemento, j: latex(elemento)

    columna_de_vectores = [any(es_bloque_vector(e) for e in columna) for columna in matriz]

    def escribe(elemento, j):
        try:
            es_un_numero = bool(sympy.sympify(elemento).is_Number)
        except (sympy.SympifyError, AttributeError):
            es_un_numero = False
        if not es_un_numero:
            return latex(elemento)
        if columna_de_vectores[j]:
            return TEX_DE_BLOQUES['vector 0'] if elemento == 0 else latex(elemento)
        if elemento == 0:
            return TEX_DE_BLOQUES['0']
        if elemento == 1:
            return TEX_DE_BLOQUES['I']
        if elemento == -1:
            return '-' + TEX_DE_BLOQUES['I']
        return latex(elemento) + TEX_DE_BLOQUES['I']

    return escribe

def fin_del_argumento(tex, inicio):
    "Posición siguiente al cierre del argumento [...] o {...} que comienza en inicio"
    cierre, nivel, k = {'[':']', '{':'}'}[tex[inicio]], 0, inicio
    while True:
        if   tex[k] == '\\': k += 1
        elif tex[k] == '{':  nivel += 1
        elif tex[k] == '}':  nivel -= 1
        if nivel == 0 and tex[k] == cierre:
            return k + 1
        k += 1

def trozos_del_desarrollo(tex):
    """Separa el código LaTeX de un desarrollo en la lista
    [sistema, flecha, sistema, ..., flecha, sistema]"""
    FLECHA = '\\xrightarrow'
    
    trozos, inicio, nivel, i = [], 0, 0, 0
    while i < len(tex):
        if nivel == 0 and tex.startswith(FLECHA, i):
            j = i + len(FLECHA)
            while j < len(tex) and tex[j] in '[{':       # rótulos de la flecha
                j = fin_del_argumento(tex, j)
            trozos += [tex[inicio:i], tex[i:j]]
            inicio  = i = j
        elif tex[i] == '\\':                             # otras órdenes (y llaves \{ \})
            i += 2
        else:
            nivel += (tex[i] == '{') - (tex[i] == '}')
            i += 1
    return trozos + [tex[inicio:]]

def flecha_resumen(flechas):
    """Flecha rotulada con la composición de las transformaciones de varias flechas"""
    def rotulos(flecha):
        "Rótulos [inferior, superior] de una flecha"
        j, encontrados = len('\\xrightarrow'), {'[':'', '{':''}
        while j < len(flecha):
            fin = fin_del_argumento(flecha, j)
            encontrados[flecha[j]] = flecha[j+1:fin-1]
            j = fin
        return [encontrados['['], encontrados['{']]
    
    inferiores, superiores = zip(*[rotulos(f) for f in flechas])
    inferior = ''.join(reversed(inferiores))   # por la izquierda: la última es la primera
    superior = ''.join(superiores)
    return '\\xrightarrow' + ('[' + inferior + ']' if inferior else '') + '{' + superior + '}'

def componentes_del_tex(tex):
    """Separa el código LaTeX de un sistema en (cabecera, filas, cierre)

    Cada fila es [prefijo, lista de componentes, salto de fila]. Devuelve
    None si el código no es el de un sistema escrito por este módulo.
    """
    inicios = [c + '\\begin{' + e + '}' for c, e in (('\\left[ ', 'array'), ('\\left( ', 'array'), ('', 'pmatrix'))]
    inicio  = [c for c in inicios if tex.startswith(c)]
    if not inicio:
        return None
    entorno = 'pmatrix' if inicio[0] == inicios[2] else 'array'
    ini     = len(inicio[0])
    if entorno == 'array':                    # el argumento con las columnas
        if not tex.startswith('{', ini):
            return None
        ini = fin_del_argumento(tex, ini)
    fin = tex.rfind('\\end{' + entorno + '}')
    if fin < ini:
        return None

    cuerpo = tex[ini:fin]
    filas, fila, celda, prefijo, nivel, i = [], [], '', '', 0, 0
    while i < len(cuerpo):
        c = cuerpo[i]
        if nivel == 0 and c == '&':
            fila.append(celda)
            celda, i = '', i + 1
        elif nivel == 0 and cuerpo.startswith('\\\\', i):
            j = i + 2
            if cuerpo.startswith('[', j):                 # salto con separación: \\[0.6ex]
                j = cuerpo.index(']', j) + 1
            fila.append(celda)
            filas.append([prefijo, fila, cuerpo[i:j]])
            fila, celda, prefijo = [], '', ''
            k = j
            while cuerpo.startswith(' ', k):
                k += 1
            if cuerpo.startswith('\\hline', k):           # marca de corte entre filas
                while cuerpo.startswith('\\hline', k):    # (sencilla o doble)
                    k += len('\\hline')
                    while cuerpo.startswith(' ', k):
                        k += 1
                prefijo, j = cuerpo[j:k], k
            i = j
        elif cuerpo.startswith('\\begin{', i):
            nivel, celda, i = nivel + 1, celda + c, i + 1
        elif cuerpo.startswith('\\end{', i):
            nivel, celda, i = nivel - 1, celda + c, i + 1
        elif c == '\\':                                   # otras órdenes (y llaves \{ \})
            celda, i = celda + cuerpo[i:i+2], i + 2
        else:
            nivel += (c == '{') - (c == '}')
            celda, i = celda + c, i + 1
    if fila or celda.strip():                             # última fila sin salto
        filas.append([prefijo, fila + [celda], ''])
        celda = ''
    return tex[:ini], filas, prefijo + celda + tex[fin:]

def posiciones_resaltadas(resalta):
    """Lista de (clave, fila, columna, es_indice) a partir del argumento resalta"""
    es_indice = lambda x: isinstance(x, int) and not isinstance(x, bool)
    if not resalta:
        return []
    if not isinstance(resalta, dict):
        raise ValueError(texto_de_salida('resalta_no_valido'))
    lista = []
    for clave, posiciones in resalta.items():
        if not isinstance(clave, str) or not clave:
            raise ValueError(texto_de_salida('resalta_no_valido'))
        if isinstance(posiciones, tuple) or es_indice(posiciones):
            posiciones = [posiciones]
        for p in posiciones:
            if es_indice(p):
                lista.append((clave, p, None, True))
            elif (isinstance(p, tuple) and len(p) == 2 and p != (None, None)
                  and all(x is None or es_indice(x) for x in p)):
                lista.append((clave, p[0], p[1], False))
            else:
                raise ValueError(texto_de_salida('resalta_no_valido'))
    return lista

def resalta_por_sistema(resalta, numero_de_sistemas):
    """Separa resalta en lo común a todos los sistemas de un desarrollo
    y un diccionario {número de sistema: lo que solo se resalta en él}"""
    if not resalta:
        return {}, {}
    if not isinstance(resalta, dict):
        raise ValueError(texto_de_salida('resalta_no_valido'))
    es_indice = lambda x: isinstance(x, int) and not isinstance(x, bool)
    comunes = {c: v for c, v in resalta.items() if not es_indice(c)}
    propios = {}
    for k, v in resalta.items():
        if es_indice(k):
            if not -numero_de_sistemas <= k < numero_de_sistemas:
                raise ValueError('El desarrollo solo tiene ' + str(numero_de_sistemas - 1) + ' pasos')
            if not isinstance(v, dict):
                raise ValueError(texto_de_salida('resalta_no_valido'))
            propios.setdefault(k % numero_de_sistemas, {}).update(v)
    return comunes, propios

def bloques_sin_ceros(ceros):
    """Lista de bloques (franja de filas, franja de columnas) donde las
    componentes nulas se dejan en blanco, a partir del argumento ceros"""
    es_indice = lambda x: isinstance(x, int) and not isinstance(x, bool) and x > 0
    if ceros is True or ceros is None:
        return []
    if ceros is False:
        return [(None, None)]
    bloques = [ceros] if isinstance(ceros, tuple) else ceros
    if (not isinstance(bloques, list)
        or any(not (isinstance(b, tuple) and len(b) == 2 and b != (None, None)
                    and all(x is None or es_indice(x) for x in b)) for b in bloques)):
        raise ValueError(texto_de_salida('ceros_no_valido'))
    return bloques

def ceros_por_sistema(ceros, numero_de_sistemas):
    """Lista con el valor del argumento ceros que corresponde a cada
    sistema de un desarrollo: el mismo para todos o, si ceros es un
    diccionario {número de sistema: valor}, el indicado para cada uno
    (y True, que es escribir los ceros, para los demás)"""
    if not isinstance(ceros, dict):
        return [ceros]*numero_de_sistemas
    valores = [True]*numero_de_sistemas
    for k, valor in ceros.items():
        if not isinstance(k, int) or isinstance(k, bool):
            raise ValueError(texto_de_salida('ceros_no_valido'))
        if not -numero_de_sistemas <= k < numero_de_sistemas:
            raise ValueError('El desarrollo solo tiene ' + str(numero_de_sistemas - 1) + ' pasos')
        bloques_sin_ceros(valor)                       # comprueba el valor
        valores[k % numero_de_sistemas] = valor
    return valores

def retoca_tex(tex, ceros=True, resalta=None, ceros_en_vectores=True):
    """Retoca las componentes en el código LaTeX de un sistema

    Parámetros:
        tex:     código LaTeX de una matriz, un vector u otro sistema
        ceros:   si es False las componentes nulas se dejan en blanco.
                 Si es un bloque o una lista de bloques, solo en ellos:
                 las marcas de corte dividen el sistema en franjas de
                 filas y de columnas, numeradas desde 1, y un bloque
                 es (p,q), (p,None) para toda la franja de filas p o
                 (None,q) para toda la franja de columnas q
        resalta: diccionario {clave: posiciones}. Si la clave empieza por
                 una barra invertida es una macro de un argumento
                 ('\\\\HLa' escribe \\HLa{a}); si no, un color ('blue'
                 escribe {\\color{blue}{a}}). Cada posición es (i,j),
                 (i,None) para la fila i, (None,j) para la columna j o,
                 en un vector, el índice de la componente; se puede dar
                 una sola posición o una lista
        ceros_en_vectores: si es False, ceros=False no afecta a un vector

    Una componente nula resaltada se escribe. Si el código no es el de
    un sistema escrito por este módulo se devuelve sin cambios.
    """
    marcas  = posiciones_resaltadas(resalta)
    bloques = bloques_sin_ceros(ceros)
    partes  = componentes_del_tex(tex) if (marcas or bloques) else None
    if partes is None:
        return tex
    cabecera, filas, cierre = partes
    m, n      = len(filas), max(len(f[1]) for f in filas)
    es_vector = not cabecera.startswith('\\left[')
    if any(indice for _, _, _, indice in marcas) and m > 1 and n > 1:
        raise ValueError(texto_de_salida('posicion_de_vector'))

    def clave_de(i, j):
        for clave, fila, columna, indice in marcas:
            if indice:
                if fila == (j if m == 1 else i):
                    return clave
            elif fila in (None, i) and columna in (None, j):
                return clave

    # franja de columnas de cada columna, según las barras del argumento del entorno array
    franja_c, q = [], 1
    for c in (cabecera[cabecera.rfind('{'):] if cabecera.endswith('}') and 'array' in cabecera else ''):
        q += (c == '|')
        franja_c += [q] if c == 'c' else []
    franja_de_columna = lambda j: franja_c[j-1] if j <= len(franja_c) else 1
    sin_cero = lambda p, q: any(a in (None, p) and b in (None, q) for a, b in bloques)

    tex, p = cabecera, 1
    for i, (prefijo, fila, salto) in enumerate(filas, 1):
        p += ('\\hline' in prefijo)
        nuevas = []
        for j, celda in enumerate(fila, 1):
            texto      = celda.strip()
            separador  = texto[-1:] if texto[-1:] in (';', ',') else ''
            contenido  = texto[:len(texto) - len(separador)]
            clave      = clave_de(i, j)
            if clave and contenido:
                espacio = celda[:len(celda) - len(celda.lstrip())]
                celda   = espacio + (clave + '{' + contenido + '}' if clave.startswith('\\')
                                     else '{\\color{' + clave + '}{' + contenido + '}}') + separador
            elif (texto in ('0', TEX_DE_BLOQUES['0'], TEX_DE_BLOQUES['vector 0']) and (ceros_en_vectores or not es_vector)
                  and sin_cero(p, franja_de_columna(j))):
                celda = ''
            nuevas.append(celda)
        tex += prefijo + '&'.join(nuevas) + salto
    return tex + cierre

def desarrollo(objeto, por_linea=None, compacto=False, pasos=None, omitidos='transformaciones',
               ceros=True, resalta=None, antes='', despues=''):
    """Código LaTeX de un proceso de eliminación con otra presentación

    Parámetros:
        objeto:    objeto con atributo tex (resultado de elim, Elim, SEL,
                   Homogenea, InvMat, Determinante...) o cadena con el código
        por_linea: número de sistemas (matrices) en cada línea. Por
                   defecto todo el desarrollo va en una única línea
        compacto:  si es True la separación entre columnas se reduce a 2pt;
                   si es un número, a dicho número de puntos (solo LaTeX)
        pasos:     lista de los pasos que se muestran además del sistema
                   inicial y el final (se numeran desde 1; los negativos
                   cuentan desde el final). Por defecto se muestran todos
        omitidos:  rótulo de la flecha que resume varios pasos omitidos:
                   'transformaciones' (por defecto) para la composición de
                   las transformaciones omitidas o 'puntos' para unos
                   puntos suspensivos
        ceros:     si es False, en las matrices se dejan en blanco las
                   componentes nulas; si es un bloque o una lista de
                   bloques, solo en ellos. Si es un
                   diccionario {k: valor}, cada valor se aplica solo al
                   sistema número k (los demás se escriben con sus ceros)
        resalta:   diccionario {macro o color: posiciones} con las
                   componentes que se resaltan en todos los sistemas;
                   cada posición es (fila, columna), (fila, None),
                   (None, columna) o, en un vector, un índice. Si una clave es un número k, su
                   valor es el diccionario del sistema número k (el
                   inicial es el 0; los negativos cuentan desde el final)
        antes:     código LaTeX que se escribe delante del sistema inicial
        despues:   código LaTeX que se escribe detrás del sistema final
                   (ambos quedan en la línea de su sistema si hay por_linea)

    Sin argumentos opcionales devuelve el código sin modificar.

    Ejemplos:
    >>> A = Matrix([ [0,2,2], [1,-2,-8], [1,1,1] ])
    >>> desarrollo(ElimGJ(A)) == ElimGJ(A).tex
    True
    >>> desarrollo(ElimGJ(A), por_linea=2).count('[1ex]')      # 6 matrices: 3 líneas
    2
    >>> desarrollo(ElimGJ(A), pasos=[]).count('xrightarrow')   # inicial y final
    1
    >>> desarrollo(ElimGJ(A), pasos=[], omitidos='puntos').count('cdots')
    1
    >>> desarrollo(ElimGJ(A), resalta={'blue': [(1,None)], -1: {'red': [(3,3)]}}).count('color')
    19
    >>> desarrollo(ElimGJ(A), antes='A=', despues='=R') == 'A=' + ElimGJ(A).tex + '=R'
    True
    >>> desarrollo(ElimGJ(A), ceros={-1: False}) == ElimGJ(A).tex[:-len(latex(I(3)))] + latex(I(3), ceros=False)
    True
    """
    tex    = objeto if isinstance(objeto, str) else objeto.tex
    trozos = tex.trozos if isinstance(tex, TexDesarrollo) else trozos_del_desarrollo(tex)
    sistemas, flechas = trozos[0::2], trozos[1::2]

    if ceros is not True or resalta:
        comunes, propios = resalta_por_sistema(resalta, len(sistemas))
        ceros_de = ceros_por_sistema(ceros, len(sistemas))
        sistemas = [retoca_tex(s, ceros_de[k], {**comunes, **propios.get(k, {})}, ceros_en_vectores=False)
                    for k, s in enumerate(sistemas)]

    if pasos is not None:
        ultimo   = len(sistemas) - 1
        if any(not -ultimo <= p <= ultimo for p in pasos):
            raise ValueError('El desarrollo solo tiene ' + str(ultimo) + ' pasos')
        elegidos = sorted({0, ultimo} | {p % (ultimo + 1) for p in pasos})
        if omitidos not in ('transformaciones', 'puntos'):
            raise ValueError("omitidos debe ser 'transformaciones' o 'puntos'")
        resumen  = flecha_resumen if omitidos == 'transformaciones' else \
                   lambda flechas: '\\xrightarrow{\\ \\cdots\\ }'
        flechas  = [flechas[p] if q == p+1 else resumen(flechas[p:q])
                    for p, q in zip(elegidos, elegidos[1:])]
        sistemas = [sistemas[p] for p in elegidos]

    eslabones     = [sistemas[0]] + [f + s for f, s in zip(flechas, sistemas[1:])]
    eslabones[0]  = antes + eslabones[0]
    eslabones[-1] = eslabones[-1] + despues

    if por_linea is not None and por_linea < 1:
        raise ValueError('por_linea debe ser un entero positivo')

    if por_linea and len(eslabones) > por_linea:
        lineas = [''.join(eslabones[k:k+por_linea])
                  for k in range(0, len(eslabones), por_linea)]
        # el grupo vacío {} evita un error del paquete mathtools cuando
        # tras \begin{aligned} van seguidos un & y un entorno array
        tex = '\\begin{aligned}{}' + '\\\\[1ex]'.join('&' + l for l in lineas) + '\\end{aligned}'
    else:
        tex = ''.join(eslabones)

    if compacto:
        separacion = 2 if compacto is True else compacto
        tex = '{\\setlength{\\arraycolsep}{' + str(separacion) + 'pt}' + tex + '}'

    return tex


class Sistema:
    """Clase para listas ordenadas con representación LaTeX
    
    Un Sistema es una lista ordenada de objetos. Los Sistemas se instancian
    con una lista, tupla u otro Sistema. 
    
    Parámetros:
        arg (list, tuple, Sistema): lista, tupla o Sistema de objetos.
    
    Atributos:
        lista       (list): lista de objetos.
        n            (int): número de elementos del sistema.
        corteSistema (set): índices de los elementos tras los que mostrar
                            una separación en la representación LaTeX
    Ejemplos:
    >>> # Crea un nuevo Sistema a partir de una lista, tupla o Sistema
    >>> Sistema( [ 10, 'hola', T({1,2}) ]  )           # con lista
    Sistema([10; 'hola'; T([{1, 2}]);])
    >>> Sistema( ( 10, 'hola', T({1,2}) )  )           # con tupla
    Sistema([10; 'hola'; T([{1, 2}]);])
    >>> Sistema( Sistema( [ 10, 'hola', T({1,2}) ] ) ) # con Sistema
    Sistema([10; 'hola'; T([{1, 2}]);])
    
    """
    
    def __init__(self, arg):
        """Inicializa un Sistema con una lista, tupla o Sistema"""
        if es_ristra(arg):
            self.lista = [racional(elemento) for elemento in arg]
        else:
            raise ValueError('El argumento debe ser una lista, tupla, o Sistema.')
        
        self.n = len(self)
        self.corteSistema = set()
    
    
    def __getitem__(self, i):
        """Devuelve el i-ésimo coeficiente del Sistema"""
        return self.lista[i]
    
    def __setitem__(self, i, nuevo_valor):
        """Modifica el i-ésimo coeficiente del Sistema"""
        self.lista[i] = nuevo_valor
            
    
    def __len__(self):
        """Número de elementos del Sistema """
        return len(self.lista)
    
    
    def copy(self):
        """ Genera un Sistema copiando la lista de otro """
        return type(self)(self.lista)
    
    
    def __eq__(self, other):
        """Indica si es cierto que dos Sistemas son iguales"""
        return isinstance(other, Sistema) and self.lista == other.lista
    
    def __ne__(self, other):
        """Indica si es cierto que dos Sistemas son distintos"""
        return not (self == other)
    
    
    def reverse(self):
        """Da la vuelta al orden de la lista del sistema"""
        self.corteSistema = {len(self)-i for i in self.corteSistema}
        self.lista.reverse()
        
    def __reversed__(self):
        """Reversed(S) devuelve una copia de S con la lista en orden inverso"""
        copia = self.fullcopy()
        copia.corteSistema = {len(self)-i for i in self.corteSistema}
        copia.lista = list(reversed(self.lista))
        return copia
        
    
    def concatena(self, other, marcas=False):
        """Sistema con los elementos de este seguidos de los de otro Sistema
    
        Con dos matrices, A.concatena(B) es la matriz que tiene a la derecha
        de las columnas de A las columnas de B. Si no tienen el mismo número
        de filas, el resultado no es una Matrix, sino un Sistema de columnas
        de distinta longitud (y se emite un aviso). Para añadir un Vector
        como última columna se usa amplia. No modifica ninguno de los dos.
    
        Parámetros:
            other (Sistema): el sistema cuyos elementos se añaden
            marcas (bool): si es cierto, en la representación se
                separan con una raya los elementos de uno y otro
    
        Ejemplos:
        >>> A = Matrix([[1,2],[3,4]]);  B = Matrix([[5],[6]])
        >>> A.concatena(B)
        Matrix([Vector([1, 3]), Vector([2, 4]), Vector([5, 6])])
        >>> Sistema([1, 2]).concatena(Sistema([3]))
        Sistema([1; 2; 3;])
        """
        
        def nuevoConjuntoMarcas(Sistema_A, Sistema_B):
            return Sistema_A.corteSistema.union(
                {len(Sistema_A)},
                {len(Sistema_A)+indice for indice in Sistema_B.corteSistema}
            )
        
        if not isinstance(other, Sistema):
            raise ValueError('Un Sistema solo se puede concatenar a otro Sistema')
    
        if self:
            sistemaAmpliado = self.fullcopy()
        else:
            return other.fullcopy()
            
        sistemaAmpliado.lista = self.lista + other.lista
        sistemaAmpliado.n = len(self) + len(other)
            
        if marcas: 
            sistemaAmpliado.corteSistema = nuevoConjuntoMarcas(self, other)
            
    
        if sistemaAmpliado.es_arreglo_rectangular():
            return sistemaAmpliado
        elif isinstance(self, Matrix) and isinstance(other, Matrix):
            warnings.warn(texto_de_salida('concatena_irregular').format(self.m, other.m), stacklevel=2)
            return Sistema(sistemaAmpliado)
        elif isinstance(self, Vector) and es_ristra_de_numeros(sistemaAmpliado.lista):
            return sistemaAmpliado     # al concatenar números a un Vector se obtiene otro Vector
        else:
            return Sistema(sistemaAmpliado)
    
    
    def junta(self, lista, marcas=False):
        """Junta una lista o tupla de Sistemas en uno solo concatenando las
        correspondientes listas de los distintos Sistemas
    
        """
        reune = lambda lista,marcas: lista[0] if len(lista)==1 else lista[0].concatena(reune(lista[1:],marcas), marcas)    
        return reune([self] + [sistema for sistema in lista], marcas)
        
    
    def amplia(self, args, marcas=False):
        """Sistema con uno o varios elementos más al final
    
        Con una Matrix, A.amplia(v) es la matriz con el Vector v como última
        columna; con una lista de vectores, cada uno es una columna más. No
        modifica el sistema. Para poner una Matrix a la derecha de otra se
        usa concatena (A.amplia(B) añadiría la matriz B entera como un
        único elemento). Si se amplía una Matrix con algo que no es un
        Vector con tantas componentes como filas tiene la matriz, se
        obtiene un aviso que lo dice.
    
        Parámetros:
            args: el elemento que se añade, o una lista de elementos
            marcas (bool): si es cierto, en la representación se separan con
                una raya los elementos añadidos (así se escribe una matriz
                ampliada)
    
        Ejemplos:
        >>> A = Matrix([[1,2],[3,4]]);  b = Vector([5,6])
        >>> A.amplia(b)
        Matrix([Vector([1, 3]), Vector([2, 4]), Vector([5, 6])])
        >>> A.amplia([b, b]).n
        4
        >>> Sistema([1, 2]).amplia(3)
        Sistema([1; 2; 3;])
        """
        A = self.fullcopy()
        nuevos = CreaLista(args)
        if isinstance(self, Matrix) and self and not all(isinstance(e, Vector) and len(e) == self.m for e in nuevos):
            warnings.warn(texto_de_salida('amplia_irregular').format(self.m), stacklevel=2)
        return A.concatena(Sistema(nuevos), marcas)
    
    def vec(self):
        """BlockV con todos los elementos del Sistema, y de los Sistemas que contenga, en orden: Sistema([1, Vector([2,3])]).vec() da (1, 2, 3)"""
        
        def vectoriza(sist):
            lista = []
            for item in sist:
                if isinstance(item, Sistema):
                    lista += vectoriza(item)                
                else:
                    lista += [item]
            return lista
        
        return BlockV(vectoriza(self))
    
    def subs(self, sust=[]):
        """Sustitución de variables simbólicas: sust es una lista de pares (símbolo, valor)
    
        Devuelve un sistema nuevo; el original no cambia. También se admite
        un solo par o un diccionario {símbolo: valor}.
    
        >>> a, b = sympy.symbols('a b')
        >>> B = Matrix([[a,1],[b,a]])
        >>> B.subs([(a,2)])
        Matrix([Vector([2, b]), Vector([1, 2])])
        >>> B.subs([(a,2), (b,0)])
        Matrix([Vector([2, 0]), Vector([1, 2])])
        >>> Vector([a, a+b]).subs((b,1))
        Vector([a, a + 1])
        """
        
        def sustitucion(elemento, regla_de_sustitucion):
            if es_numero(elemento):
                return racional(sympy.S(elemento).subs(lista_de_reglas(regla_de_sustitucion)))
            else:
                return elemento.subs(lista_de_reglas(regla_de_sustitucion))
            
        NuevoSistema = self.fullcopy()
        NuevoSistema.lista = [sustitucion(elemento, sust) for elemento in NuevoSistema]
        return NuevoSistema
        
    
    def simplify(self):
        """Simplifica las expresiones simbólicas (modifica el Sistema y lo devuelve)
    
        >>> a = sympy.symbols('a')
        >>> Vector([(a**2 - 1)/(a - 1), sympy.sin(a)**2 + sympy.cos(a)**2]).simplify()
        Vector([a + 1, 1])
        """
        self.lista = [simplify(elemento) for elemento in self.lista]
        return self
    
    def factor(self):
        """Factoriza las expresiones simbólicas (modifica el Sistema y lo devuelve)
    
        >>> a = sympy.symbols('a')
        >>> Vector([a**2 - 1, a**2 + 2*a + 1]).factor()
        Vector([(a - 1)*(a + 1), (a + 1)**2])
        """
        self.lista = [factor(elemento) for elemento in self.lista]
        return self
    
    def expand(self):
        """Desarrolla las expresiones simbólicas (modifica el Sistema y lo devuelve)
    
        >>> a = sympy.symbols('a')
        >>> Vector([(a+1)**2, a*(a-1)]).expand()
        Vector([a**2 + 2*a + 1, a**2 - a])
        """
        self.lista = [expand(elemento) for elemento in self.lista]
        return self
    
    
    
    def fullcopy(self):
        """Copia la lista de otro Sistema y sus atributos
    
        La copia tiene su propia lista y sus propias marcas de corte, así
        que cambiar una no cambia la otra (los elementos de la lista, como
        las columnas de una Matrix, son los mismos objetos)."""
        new_instance = self.copy()
        new_instance.__dict__.update(self.__dict__)
        new_instance.lista = list(self.lista)
        for nombre, valor in self.__dict__.items():
            if isinstance(valor, (set, dict)):
                setattr(new_instance, nombre, valor.copy())
        return new_instance
    
    
    def sis(self):
        """Devuelve el Sistema en su forma genérica: el mismo contenido, como Sistema
    
        Con una Matrix es el Sistema de sus columnas, y con un Vector, el de
        sus componentes. Sirve, por ejemplo, para pedir el subespacio que
        generan las columnas de una matriz: SubEspacio(A.sis()), pues
        SubEspacio(A) es el espacio nulo de A.
    
        >>> A = Matrix([[1,2],[2,4]])
        >>> A.sis()
        Sistema([Vector([1, 2]); Vector([2, 4]);])
        >>> SubEspacio(A.sis()).base, SubEspacio(A).base
        (Sistema([Vector([1, 2]);]), Sistema([Vector([-2, 1]);]))
        >>> Vector([1,2,3]).sis()
        Sistema([1; 2; 3;])
        """
        return Sistema(self.lista)
    
    
    def es_nulo(self, sust=[]):
        """Indica si es cierto que el Sistema es nulo
    
        Con sust, lo indica para los valores dados a las variables simbólicas.
    
        >>> a = sympy.symbols('a')
        >>> Vector([0,0]).es_nulo(), Vector([0,1]).es_nulo()
        (True, False)
        >>> Matrix([[a,0],[0,0]]).es_nulo(), Matrix([[a,0],[0,0]]).es_nulo(sust=[(a,0)])
        (False, True)
        """
        def nulo(elemento):
            if isinstance(elemento, Sistema):
                return elemento.es_nulo()
            elif es_numero(elemento):
                return es_cero(elemento)
            else:
                try:
                    return elemento == 0*elemento
                except (TypeError, ValueError, AttributeError, IndexError):
                    return False
                
        return all(nulo(elemento) for elemento in self.subs(sust))
    
    def no_es_nulo(self, sust=[]):
        """Indica si es cierto que el Sistema no es nulo
    
        >>> Vector([0,1]).no_es_nulo(), Vector([0,0]).no_es_nulo()
        (True, False)
        """
        return not self.es_nulo(sust)
    
    def indices_nulos(self, sust=[]):
        """Lista de los índices de los elementos nulos del Sistema
    
        En una Matrix son los índices de las columnas nulas; en un Vector,
        los de las componentes nulas. Con el selector se obtienen esos
        elementos: K|K.indices_nulos() es la matriz de las columnas nulas de
        K (si hay alguna).
    
        Parámetros:
            sust (list): reglas de sustitución de variables simbólicas
    
        Ejemplos:
        >>> K = Matrix([[1,0,0],[2,0,3]])
        >>> K.indices_nulos(), K.indices_no_nulos()
        ([2], [1, 3])
        >>> K|K.indices_no_nulos()
        Matrix([Vector([1, 2]), Vector([0, 3])])
        >>> Vector([0,5,0]).indices_nulos()
        [1, 3]
        """
        return [j for j, elemento in enumerate(self.subs(sust), 1) if Sistema([elemento]).es_nulo()]
    
    def indices_no_nulos(self, sust=[]):
        """Lista de los índices de los elementos no nulos del Sistema
    
        En una Matrix son los índices de las columnas no nulas (en una forma
        pre-escalonada, las columnas con pivote); en un Vector, los de las
        componentes no nulas. Con el selector se obtienen esos elementos:
        K|K.indices_no_nulos() es la matriz de las columnas no nulas de K.
    
        Parámetros:
            sust (list): reglas de sustitución de variables simbólicas
    
        Ejemplos:
        >>> Matrix([[1,0,0],[2,0,3]]).indices_no_nulos()
        [1, 3]
        """
        nulos = self.indices_nulos(sust)
        return [j for j in range(1, len(self)+1) if j not in nulos]
    
    def posiciones_pivotes(self, sust=[]):
        """Lista de las posiciones (columna, fila) de los pivotes de una Matrix
    
        El pivote de una columna no nula es su primera componente no nula,
        y su posición de pivote es el índice de la fila en la que está. Hay
        un par por cada columna no nula, en el orden de las columnas: el
        número de la columna y su posición de pivote. Es el orden en que se
        selecciona en un Sistema (primero el elemento, después su
        componente) y el que da la función primer_no_nulo.
    
        Con un par (j, i), el pivote es i|K|j.
    
        Si los elementos del Sistema no son vectores (un Sistema de
        matrices), cada posición tiene, tras el índice del elemento, todos
        los índices que da primer_no_nulo(elemento).
    
        Parámetros:
            sust (list): reglas de sustitución de variables simbólicas
    
        Ejemplos:
        >>> K = Matrix([[0,0,1],[2,0,0],[2,0,3]])
        >>> K.posiciones_pivotes()
        [(1, 2), (3, 1)]
        >>> sorted(i for j, i in K.posiciones_pivotes())  # filas con pivote
        [1, 2]
        >>> [i|K|j for j, i in K.posiciones_pivotes()]    # los pivotes
        [2, 1]
        >>> primer_no_nulo(K)                             # la posición del primero
        [1, 2]
        """
        sistema = self.subs(sust)
        if not all(isinstance(columna, Sistema) for columna in sistema):
            raise ValueError(texto_de_salida('posiciones_pivotes_sin_columnas'))
        return [tuple([j] + primer_no_nulo(columna))
                for j, columna in enumerate(sistema, 1) if columna.no_es_nulo()]
    
    
    def es_arreglo_rectangular(self):
        """Indica si el Sistema tiene estructura de arreglo rectangular"""
    
        def solo_contiene_sistemas(sis):
            return all([isinstance(elemento, Sistema) for elemento in sis])
    
        def elementos_con_la_misma_logitud(sis):
            primerElemento = sis|1
            return all([len(primerElemento)==len(elemento) for elemento in sis])
    
        if solo_contiene_sistemas(self) and elementos_con_la_misma_logitud(self):
            return True
        else:
            return False
    
    
    def es_de_composicion_uniforme(self):
        """Indica si es cierto que todos los elementos son del mismo tipo"""
        if all([es_numero(c) for c in self]):
            return True
        else:
            return all(type(elemento) is type(self|1) for elemento in self)
    
    
    def es_de_composicion_y_longitud_uniforme(self):
       """Indica si es cierto que todos los elementos son del mismo tipo y
       longitud
    
       """
       if self.es_de_composicion_uniforme() and es_numero(self|1):
          return True   
       elif all(isinstance(elemento, Polinomio) for elemento in self):
          return True      # polinomios de distinto grado se pueden sumar
       elif self.es_de_composicion_uniforme() and not es_numero(self|1):
          return all(len(elemento)==len(self|1) for elemento in self)
       else:
          return False
       
    
    def primer_no_nulo(self, sust=[]):
        """Lista con la posición del primer elemento no nulo; lista vacía si todos son nulos
    
        En una columna de una forma pre-escalonada, es la fila de su pivote.
    
        Ejemplos:
        >>> Vector([0,3,5]).primer_no_nulo(), V0(3).primer_no_nulo()
        ([2], [])
        """
        sistema = self.subs(sust)
        return next( ([indice] for indice, elemento in enumerate(sistema, 1) if CreaSistema(elemento).no_es_nulo()), [])
    
    def ultimo_no_nulo(self, sust=[]):
        """Devuelve una lista con la posición del último no nulo o vacía si
        todos los elementos son nulos
    
        """
        sistema = reversed(self.copy()).subs(sust)
        return next( ([len(self)-indice] for indice,elemento in enumerate(sistema) if CreaSistema(elemento).no_es_nulo()), [])
    
    def elementoPivote(self):
        """Primer elemento no nulo del sistema, o False si todos son nulos
    
        En una Matrix es la primera columna no nula (un Vector). La función
        del mismo nombre, que no se exporta, baja hasta el primer número
        no nulo.
        """
        return self.extractor(self.primer_no_nulo()) if self.primer_no_nulo() else False
    
    def elementoAntiPivote(self):
        """Último elemento no nulo del sistema, o False si todos son nulos"""
        return self.extractor(self.ultimo_no_nulo()) if self.ultimo_no_nulo() else False
    
    
    def extractor(self, listaDeIndices=[]):
        """Selección consecutiva por la derecha del sistema A empleando la
        lista de índices listaDeIndices. Ej.: con [5,1,2] devuelve A|5|1|2
    
        """
        objeto = self
        for indice in listaDeIndices:
            objeto = objeto|indice
        return objeto if listaDeIndices else []
    
       
    def reshape(self, orden=[]):
        "Reordena los elementos de un Sistema para generar un BlockM"
        if not orden or isinstance(orden, int):
            return self
        elif orden[0]*orden[1] == self.n:
            return ~BlockM(list(zip(*(iter(self.lista),)*orden[0])))
        else:
            raise ValueError('Orden incompatible con el número de elementos')
    
    
    def estructura(self):
        """Devuelve la estructura de las componentes de un Sistema"""
        if isinstance(self, Vector):
            return [(type(self), (self.n,))]
        elif isinstance(self, Matrix):
            return [(type(self), (self.n, self.m))]
        else:
            return [type(self), [estructura(item) for item in self]]
    
    
    def span(self, sust=[], Rn=[]):
        """SubEspacio generado por los elementos del Sistema (las columnas, si es una Matrix)
    
        A.span() es lo mismo que SubEspacio(A.sis()). El sistema A x = b tiene
        solución cuando b pertenece a A.span().
    
        Parámetros:
            sust (list): reglas de sustitución de variables simbólicas
            Rn (int): número de componentes; solo hace falta si el Sistema es vacío
                (con matrices es el par (filas, columnas))
    
        Ejemplos:
        >>> A = Matrix([[1,2],[2,4],[1,0]])
        >>> A.span().dim, A.span().base
        (2, Sistema([Vector([1, 2, 1]); Vector([2, 4, 0]);]))
        >>> Vector([1,2,3]) in A.span(), Vector([1,3,3]) in A.span()
        (True, False)
        """
        return SubEspacio(self.sis(), sust, Rn)
    
    
    def espacio_nulo(self, sust=[], Rn=[]):
        """SubEspacio de las soluciones de A x = 0 (el espacio nulo de una Matrix)
    
        A.espacio_nulo() es lo mismo que Homogenea(A).enulo y, si A es una
        Matrix, que SubEspacio(A) (con otro Sistema, SubEspacio es el
        subespacio que generan sus elementos).
    
        Parámetros:
            sust (list): reglas de sustitución de variables simbólicas
            Rn (int): solo para un sistema vacío, que no dice de qué espacio
                es su espacio nulo: Sistema([]).espacio_nulo(Rn=3) es R^3
    
        Ejemplos:
        >>> A = Matrix([[1,2,0],[2,4,1]])
        >>> A.espacio_nulo().base
        Sistema([Vector([-2, 1, 0]);])
        >>> A.espacio_nulo() == Homogenea(A).enulo, A*Vector([-2,1,0])
        (True, Vector([0, 0]))
        """
        if self: Rn = self.n
        K = sin_pasos(self).elim(0, False, sust)
        E = I(self.n) & T(K.pasos[1])
        lista = [E|j for j in K.indices_nulos()]
        return SubEspacio(Sistema(lista)) if lista else SubEspacio(Sistema([]), Rn=Rn)
    
    
    def sel(self, v, rep=False, sust=[]):
        """Devuelve el conjunto de las soluciones x de sistema*x=v
    
        Es SEL(sistema, v, rep, sust).eafin: un EAfin, o el conjunto vacío,
        set(), si no hay solución. Con varios lados derechos (v es una
        Matrix) es el Sistema de los conjuntos de soluciones de cada uno
        (el atributo soluciones de SEL).
    
        Parámetros:
            v (Vector): lado derecho
            rep (bool): si es cierto se muestra en Jupyter el desarrollo
            sust (list): reglas de sustitución de variables simbólicas
    
        Ejemplos:
        >>> A = Matrix([[1,2],[2,4]])
        >>> A.sel(Vector([1,2]))
        EAfin(Sistema([Vector([-2, 1])]), Vector([1, 0]), 1)
        >>> A.sel(Vector([1,3]))
        set()
        """
        soluciones = SEL(self, v, rep, sust)
        return soluciones.eafin if hasattr(soluciones, 'eafin') else soluciones.soluciones
    
    
    def __or__(self,j):
        """Extrae el j-ésimo componente del Sistema; o crea un Sistema con la
        tupla de elementos indicados
        
        Los índices comienzan por el número 1, como en el libro (y no por el 0,
        como en las listas de Python). El índice 0 selecciona el último
        elemento, y los índices negativos cuentan desde el último hacia atrás:
        -1 es el penúltimo, -2 el anterior al penúltimo, etc. ¡No coincide con
        las listas de Python, donde lista[-1] es el último elemento! Quien
        escriba v|-1 esperando la última componente obtendrá la penúltima.
        
        Si el elemento indicado no existe se obtiene un IndexError cuyo
        mensaje dice cuántos elementos hay. Si j no es un número entero ni una
        lista, tupla o slice se obtiene un TypeError (es lo que ocurre al
        escribir a|1*b|2 sin paréntesis, que Python calcula como a|(1*b)|2).
        
        Parámetros:
            j (int, list, tuple, slice): Índice (o lista de índices) del
                  elemento (o de los elementos) a seleccionar
        
        Resultado:
                  ?: Si j es int, devuelve el elemento j-ésimo del Sistema.
            Sistema: Si j es list, tuple o slice devuelve el Sistema formado por
                  los elementos indicados en la lista, tupla o slice de índices.
        
        Ejemplos:
        >>> # Extrae el j-ésimo elemento del Sistema 
        >>> Sistema([Vector([1,0]), Vector([0,2]), Vector([3,0])]) | 2
        Vector([0, 2])
        
        >>> # Sistema formado por los elementos indicados en la lista (o tupla)
        >>> Sistema([Vector([1,0]), Vector([0,2]), Vector([3,0])]) | [2,1]
        Sistema([Vector([0, 2]); Vector([1, 0]);])
        >>> Sistema([Vector([1,0]), Vector([0,2]), Vector([3,0])]) | (2,1)
        Sistema([Vector([0, 2]); Vector([1, 0]);])
        
        >>> # Sistema formado por los elementos indicados en el slice
        >>> Sistema([Vector([1,0]), Vector([0,2]), Vector([3,0])]) | slice(1,3,2)
        Sistema([Vector([1, 0]); Vector([3, 0]);])
        
        >>> # El índice 0 selecciona el último elemento, y el -1 el penúltimo
        >>> Vector([10, 20, 30]) | 0
        30
        >>> Vector([10, 20, 30]) | -1
        20
        >>> Matrix([[1,2,3],[4,5,6]]) | 0
        Vector([3, 6])
        
        """
        j = enteros_de_python(j)
        if isinstance(j, int) and not isinstance(j, bool):
            if not -len(self) < j <= len(self):
                raise IndexError(error_de_indice(self, j))
            return self[j-1]
            
        elif isinstance(j, (list,tuple) ):
            return type(self) ([ self|indice for indice in j ])
        
        elif isinstance(j, slice):
            start = None if j.start is None else j.start-1 
            # como en los índices, 0 es el último elemento y -1 el penúltimo: el corte llega hasta él
            stop  = None if (j.stop is None or j.stop == 0) else j.stop
            step  = j.step  or 1
            return type(self) (self[slice(start,stop,step)])
    
        raise TypeError(error_de_dato_del_selector(j))
    
    
    def __ror__(self,i):
        """Hace exactamente lo mismo que el método __or__ por la derecha."""
        i = enteros_de_python(i)
        for indice in (i if isinstance(i, (list,tuple)) else [i]):
            if isinstance(indice, bool) or not isinstance(indice, (int,list,tuple,slice)):
                raise TypeError(error_de_dato_del_selector(indice, izquierda=True))
        return self | i
    
    
    def __add__(self, other):
        """Devuelve el Sistema resultante de sumar dos Sistemas
        
        Parámetros: 
            other (Sistema): Otro sistema del mismo tipo y misma longitud
        
        Ejemplos:
        >>> Sistema([10, 20, 30]) + Sistema([-1, 1, 1])
        Sistema([9; 21; 31;])
        >>> Vector([10, 20, 30]) + Vector([-1, 1, 1])
        Vector([9, 21, 31])
        >>> Matrix([[1,5],[5,1]]) + Matrix([[1,0],[0,1]])
        Matrix([Vector([2, 5]), Vector([5, 2])])
        """
        if type(self) is not type(other) or len(self) != len(other):
            raise ValueError(texto_de_salida('solo_se_suman') + ('. ' + texto_de_salida('numero_y_sistema') if es_numero(other) else ''))
        suma = sin_pasos(self).fullcopy()
        suma.lista = [ (self|i) + (other|i) for i in range(1,len(self)+1) ]
        suma.corteSistema.update(other.corteSistema)
        return factor(suma)
                
    def __sub__(self, other):
        """Devuelve el Sistema resultante de restar dos Sistemas
        
        Parámetros: 
            other (Sistema): Otro sistema del mismo tipo y misma longitud
        
        Ejemplos:
        >>> Sistema([10, 20, 30]) - Sistema([1, 1, -1])
        Sistema([9; 19; 31;])
        >>> Vector([10, 20, 30]) - Vector([1, 1, -1])
        Vector([9, 19, 31])
        >>> Matrix([[1,5],[5,1]]) - Matrix([[1,0],[0,1]]) 
        Matrix([Vector([0, 5]), Vector([5, 0])])
        """
        if type(self) is not type(other) or len(self) != len(other):
            raise ValueError(texto_de_salida('solo_se_restan') + ('. ' + texto_de_salida('numero_y_sistema') if es_numero(other) else ''))
        diferencia = sin_pasos(self).fullcopy()
        diferencia.lista = [ (self|i) - (other|i) for i in range(1,len(self)+1) ]
        diferencia.corteSistema.update(other.corteSistema)
        return factor(diferencia)
    
    def __radd__(self, other):
        """Suma con algo que no es un Sistema a la izquierda (no está definida)"""
        raise ValueError(texto_de_salida('solo_se_suman') + '. ' + texto_de_salida('aviso_de_precedencia'))
    
    def __rsub__(self, other):
        """Resta con algo que no es un Sistema a la izquierda (no está definida)"""
        raise ValueError(texto_de_salida('solo_se_restan') + '. ' + texto_de_salida('aviso_de_precedencia'))
                
    
    def __rmul__(self, x):
        """Multiplica un Sistema por un número a su izquierda
        
        Parámetros:
            x (int, float o sympy.Basic): Escalar por el que se multiplica
        Resultado:
            Sistema resultante de multiplicar cada componente por x
        Ejemplo:
        >>> 3 * Sistema([10, 20, 30]) 
        Sistema([30; 60; 90;])
        """
        if es_numero(x):
            x = racional(x)
            multiplo = sin_pasos(self).fullcopy()
            multiplo.lista = [ x*(self|i) for i in range(1,len(self)+1) ]
            return factor(multiplo)
    
        return NotImplemented
    
    
    def __neg__(self):
        """Devuelve el opuesto de un Sistema"""
        return -1*self
    
    
    def __truediv__(self, x):
        """La división no está definida: da un error que dice cómo se escribe (v*fracc(1, 2))"""
        raise TypeError(texto_de_salida('division_de_sistema'))
    
    def __mul__(self,x):
        """Multiplica un Sistema por un número, Vector o una Matrix a su derecha
        
        Parámetros:
            x (int, float o sympy.Basic): Escalar por el que se multiplica
              (Vector): con tantos componentes como el Sistema
              (Matrix): con tantas filas como componentes tiene el Sistema
        
        Resultado:
            Sistema del mismo tipo: Si x es int, float o sympy.Basic, devuelve 
               el Sistema que resulta de multiplicar cada componente por x
            Objeto del mismo tipo de las componentes del Sistema: Si x es Vector,
               devuelve una combinación lineal de las componentes del Sistema, 
               donde las componentes de x son los coeficientes de la combinación.
            Sistema del mismo tipo: Si x es Matrix, devuelve un Sistema cuyas 
               componentes son combinación lineal de las componentes originales.
               
        Ejemplos:
        >>> # Producto por un número
        >>> Vector([10, 20, 30]) * 3
        Vector([30, 60, 90])
        >>> Matrix([[1,2],[3,4]]) * 10
        Matrix([Vector([10, 30]), Vector([20, 40])])
        >>> # Producto por un Vector
        >>> Vector([10, 20, 30]) * Vector([1, 1, 1])
        60
        >>> Matrix([Vector([1, 3]), Vector([2, 4])]) * Vector([1, 1])
        Vector([3, 7])
        >>> # Producto por una Matrix
        >>> Vector([1,1,1])*Matrix( ( [1,1,1], [2,4,8], [3,-1,0] ) )
        Vector([6, 4, 9])
        >>> Matrix([Vector([1, 3]), Vector([2, 4])]) * Matrix([Vector([1,1])])
        Matrix([Vector([3, 7])])
        
        """
        if es_numero(x):
            if not no_conmuta(x):
                return x*self
            multiplo = sin_pasos(self).fullcopy()          # si x no conmuta, multiplica por la derecha
            multiplo.lista = [ (self|i)*x for i in range(1,len(self)+1) ]
            return factor(multiplo)
    
        elif isinstance(x, Vector):
            if len(self) != x.n:
                raise ValueError(error_de_producto(self, x))
            if self.es_arreglo_rectangular():
                if not all([f.es_de_composicion_y_longitud_uniforme() for f in ~BlockM([BlockV([i]) for i in self])]):
                    raise ValueError(texto_de_salida('sistema_izquierda_no_uniforme'))
            elif not self.es_de_composicion_y_longitud_uniforme():
                raise ValueError(texto_de_salida('sistema_izquierda_no_uniforme'))
                
            return factor(sum([(self|j)*(x|j) for j in range(1,len(self)+1)], 0*self|1))
        
        elif isinstance(x, Matrix):
            if len(self) != x.m:
                raise ValueError(error_de_producto(self, x))
            if isinstance(self, BlockV):
                return factor(BlockV( [ self*(x|j) for j in range(1,(x.n)+1)], rpr='h' ))
            elif isinstance(self, BlockM):
                return factor(BlockM ( [ self*(x|j) for j in range(1,(x.n)+1)] ))
            else:
                return factor(type(self) ( [ self*(x|j) for j in range(1,(x.n)+1)] ))
    
        return NotImplemented
    
    
    def __and__(self, operaciones, factor_por_la_izquierda=False):
        """Transforma los elementos de un Sistema 
        
            T(abreviaturas): transformaciones a aplicar sobre un Sistema S
        
        Atención: transforma el propio Sistema (no crea uno nuevo) y lo
        devuelve. Para conservar el original, escriba S.copy() & T(...).
        
        Ejemplos:
        >>> # Intercambia los elementos 1º y 3º
        >>> Sistema([Vector([1,0]), Vector([0,2]), Vector([3,0])]) & T({1,3})
        Sistema([Vector([3, 0]); Vector([0, 2]); Vector([1, 0]);])
        
        >>> # Multiplica por 5 el primer elemento
        >>> Sistema([Vector([1,0]), Vector([0,2]), Vector([3,0])]) & T((5,1))
        Sistema([Vector([5, 0]); Vector([0, 2]); Vector([3, 0]);])
        
        >>> # Suma 5 veces el 2º elemento al 1º
        >>> Sistema([Vector([1,0]), Vector([0,2]), Vector([3,0])]) & T((5,2,1))
        Sistema([Vector([1, 10]); Vector([0, 2]); Vector([3, 0]);])
        
        >>> # Aplica la secuencia de transformaciones en el orden de la lista
        >>> Sistema([Vector([1,0]), Vector([0,2]), Vector([3,0])]) & T([{1,3},(5,1),(5,2,1)])
        Sistema([Vector([15, 10]); Vector([0, 2]); Vector([1, 0]);])
        
        """
        if not isinstance(operaciones, T):
            raise ValueError(texto_de_salida('falta_la_T').format(operaciones))
        def por(elemento, numero):
            "Producto del elemento por el factor de la transformación, en el lado que corresponde"
            if factor_por_la_izquierda or not no_conmuta(numero):
                return numero*elemento
            return elemento*numero
    
        def transformacionDelSistema(abrv):
            comprueba_indices_de_la_transformacion(self, abrv)
            if isinstance(abrv,set):
                self.lista = [ (self|max(abrv)) if k==min(abrv) else \
                               (self|min(abrv)) if k==max(abrv) else \
                               (self|k)                 for k in range(1,len(self)+1)].copy()
                
            elif isinstance(abrv,tuple) and (len(abrv) == 2):
                self.lista = [ por(self|k, abrv[0]) if k==abrv[1] else (self|k) \
                                                        for k in range(1,len(self)+1)].copy()
    
            elif isinstance(abrv,tuple) and (len(abrv) == 3):
                colPivote = abrv[1]-1
                self.lista = [ por(self.lista[colPivote], abrv[0]) + (self|k) if k==abrv[2] else (self|k)
                                                        for k in range(1,len(self)+1)].copy()
    
        for abrv in operaciones.abreviaturas:
            transformacionDelSistema(abrv)
    
        return factor(self)
            
            
    def __rand__(self, operaciones):
        """Hace exactamente lo mismo que el método __and__ por la derecha."""
        return self & operaciones
        
    
    
    def elim(self, variante=0, rep=False, sust=[], repsust=False):
        """Forma pre-escalonada de un Sistema mediante transformaciones elementales
    
        Parámetros:
            variante: suma de los números (distintos) que indican el modo de
                  proceder (por defecto 0: pre-escalona operando con los
                  elementos del sistema, de izquierda a derecha, y evitando
                  las fracciones)
                   +1 reducción rápida (solo transformaciones Tipo I)
                   +2 doble reducción (a ambos lados de cada pivote)
                   +4 por filas
                  +10 normalización de los pivotes
                  +20 escalonamiento
                 +100 de atrás hacia delante
            rep:  si es True se muestran los pasos en Jupyter
            sust: lista de reglas de sustitución de variables simbólicas
            repsust: si es True los pasos se muestran tras la sustitución
    
        Atributos del Sistema devuelto:
            pasos: [pasos por la izquierda (filas), pasos por la derecha]
            TrF, TrC: transformaciones aplicadas por la izquierda y por la derecha
            tex:   código LaTeX con la representación de todo el proceso
    
        Ejemplos:
        >>> A = Matrix([ [0,2,2], [1,-2,-8], [1,1,1] ])
        >>> A.elim()      # una forma pre-escalonada   (lo mismo que A.K())
        Matrix([Vector([0, 1, 1]), Vector([2, 0, 3]), Vector([0, 0, 6])])
        >>> A.elim(20)    # una forma escalonada       (lo mismo que A.L())
        Matrix([Vector([2, 0, 3]), Vector([0, 1, 1]), Vector([0, 0, 6])])
        >>> A.elim(32)    # forma escalonada reducida  (lo mismo que A.R())
        Matrix([Vector([1, 0, 0]), Vector([0, 1, 0]), Vector([0, 0, 1])])
        >>> A.elim().TrC  # transformaciones aplicadas a las columnas
        T([(2, 1, 2), (8, 1, 3), (-1, 2, 3)])
        """
        def metodos_auxiliares_de_la(variante):
            """Define los métodos auxiliares y el modo de actuación sobre el sistema
            en función de la variante de eliminación elegida.
        
            'variante' es la suma de los siguientes números:
                
               +1 reducción rápida (solo transformaciones tipo I)
               +2 doble reducción
               +4 por filas
              +10 normalización de los pivotes
              +20 escalonamiento
             +100 de atrás hacia delante
            
            Por defecto variante = 0 (reducción simple de delante hacia atrás,
            por columnas y evitando fracciones)
        
            """
            if 100 in analisis_opcion_elegida(variante): # recorrido de atrás hacia delante
                componentesAmodificar     = lambda    sistema:  filter(lambda x:  x < indiceXP, range(1,len(sistema)+1))
                recorrido                 = lambda    sistema:  reversed(list(enumerate(CreaSistema(sistema),1)))
                XPivote                   = lambda componente:  elementoAntiPivote(componente)
                posicionXPivote           = lambda componente:  ultimo_no_nulo(componente)
                        
            else:                                    # recorrido de delante hacia atrás
                componentesAmodificar     = lambda    sistema:  filter(lambda x:  x > indiceXP, range(1,len(sistema)+1))
                recorrido                 = lambda    sistema:  enumerate(CreaSistema(sistema),1)
                XPivote                   = lambda componente:  elementoPivote(componente)
                posicionXPivote           = lambda componente:  primer_no_nulo(componente)
                
            if 4 in analisis_opcion_elegida(variante):   # reducción de las componentes en arreglos rectangulares
                if (not self.es_arreglo_rectangular()) or (not all([item.es_de_composicion_uniforme() for item in self])):
                    raise ValueError('El sistema debe ser un arreglo rectangular con componentes de composición uniforme')
                sistema = ~self.fullcopy().subs(sust);
            else:
                sistema = self.fullcopy().subs(sust);
        
            if 2 in analisis_opcion_elegida(variante):   # doble reducción (reducción posiciones anteriores y posteriores al pivote)
                componentesAmodificar = lambda    sistema:  filter(lambda x: x != indiceXP, range(1,len(sistema)+1))
        
            return sistema, recorrido, XPivote, posicionXPivote, componentesAmodificar
        
            
        def cociente(a, p):
            if no_conmuta(a) or no_conmuta(p):
                inverso = 1/sympy.sympify(p)
                return a*inverso if por_filas else inverso*a
            return fracc(a, p)
        def numerador(a, p):
            return cociente(a, p) if no_conmuta(a) or no_conmuta(p) else numer(a, p)
        def denominador(a, p):
            return 1              if no_conmuta(a) or no_conmuta(p) else denom(a, p)
        def exige_inversa(p):
            if con_bloques and not tiene_inversa(p):
                raise ValueError(texto_de_salida('pivote_sin_inversa').format(p))
        def Reduccion(sistema):
            if 1 in analisis_opcion_elegida(variante):   # reducción rápida (solo transformaciones tipo I)
                operaciones = [ (-cociente(ValorAEliminar(indiceVAE), pivote), indiceXP, indiceVAE)  \
                                                            for indiceVAE in componentesAmodificar(sistema)]
            else:                                        # reducción sin fracciones
                operaciones = [[( denominador(ValorAEliminar(indiceVAE), pivote),           indiceVAE), \
                                (-numerador(ValorAEliminar(indiceVAE), pivote), indiceXP, indiceVAE)] \
                                                            for indiceVAE in componentesAmodificar(sistema)]
            return filtradopasos(T(operaciones))
        def Normalizacion(sistema):
            pivotes = [ (XPivote(sistema|indiceXP), indiceXP) for indiceXP,_ in recorrido(sistema) if XPivote(sistema|indiceXP)]
            for p,_ in pivotes:
                exige_inversa(p)
            return filtradopasos(T([ (cociente(1, p), indiceXP) for p, indiceXP in pivotes ]))
        def Escalonamiento(sistema):
            M = sistema.copy()
            hacia_atras = 100 in analisis_opcion_elegida(variante)   # con recorrido de atrás hacia delante
            posicion    = lambda j: posicionXPivote(M|j) if XPivote(M|j) else None   # None: elemento nulo
            # posiciones de pivote de los elementos no nulos, en el orden en que se van a colocar
            posiciones  = sorted((posicion(j) for j in range(1, len(M)+1) if posicion(j) is not None), reverse=hacia_atras)
        
            r = 0
            intercambios = []
            for p in posiciones:
                # entre los elementos aún no colocados, el que tiene su pivote en la posición p
                libres = range(len(M)-r, 0, -1) if hacia_atras else range(r+1, len(M)+1)
                indiceElementoPivote = next(j for j in libres if posicion(j) == p)
                r += 1
                destino      = len(M)-r+1 if hacia_atras else r
                intercambio  = T( {destino, indiceElementoPivote} )
                M & intercambio
                intercambios.append(intercambio)
        
            return filtradopasos(T(intercambios))
        def transformacionYPasos(sistema, operacion, pasosPrevios):
            pasoDado = operacion(sistema)
            if 4 in analisis_opcion_elegida(variante):    # reducción de las componentes en arreglos rectangulares
                pasosAcumulados = [~pasoDado] + pasosPrevios if pasoDado else pasosPrevios
            else:
                pasosAcumulados = pasosPrevios  + [pasoDado] if pasoDado else pasosPrevios
            sistema.__and__(T(pasoDado), factor_por_la_izquierda=por_filas)
            return factor(sistema.subs(sust)), pasosAcumulados
        def sistemaFinalYPasosDchaIzda(sistema,transformaciones):
            if 4 in analisis_opcion_elegida(variante):    # reducción de las componentes en arreglos rectangulares
                TransformacionesPorLaIzquierda = filtradopasos(transformaciones)
                TransformacionesPorLaDerecha   = []
                if self.es_arreglo_rectangular():
                    sistema = ~sistema
            else: 
                TransformacionesPorLaDerecha   = filtradopasos(transformaciones)
                TransformacionesPorLaIzquierda = []
        
            SistemaFinal =  sistema.subs(sust)
            pasos        = [TransformacionesPorLaIzquierda, TransformacionesPorLaDerecha]
            SistemaFinal.tex, SistemaFinal.pasos = texYpasos(self, pasos, rep, sust, repsust)
            SistemaFinal.TrF = T(SistemaFinal.pasos[0])
            SistemaFinal.TrC = T(SistemaFinal.pasos[1])
            return factor(SistemaFinal)
        
        def analisis_opcion_elegida(tipo):
            'Análisis de las opciones de eliminación elegidas'
            lista = [100,20,10,4,2,1]
            opcion = set()
            for t in lista:
                if (tipo - (tipo % t)) in lista:
                    opcion.add(tipo - (tipo % t))
                    tipo = tipo % t
            if tipo:
                raise ValueError('Variante de eliminación no válida: debe ser una suma de números distintos de la lista [100, 20, 10, 4, 2, 1]')
            return opcion
            
        
        if not self:
            return sistemaFinalYPasosDchaIzda(Sistema([]), [T([])] )
        
        if not self.es_de_composicion_y_longitud_uniforme():
            raise ValueError('Los elementos del sistema deben ser del mismo tipo y longitud')
        
        ValorAEliminar = lambda indiceVAE: sistema.extractor([indiceVAE]+posicionXPivote(sistema|indiceXP))
        sistema, recorrido, XPivote, posicionXPivote, componentesAmodificar = metodos_auxiliares_de_la(variante)
        por_filas   = 4 in analisis_opcion_elegida(variante)
        con_bloques = no_conmuta(sistema)            # matriz por bloques: símbolos que no conmutan
        
        pasosAcumulados = []
        for indiceXP,_ in recorrido(sistema):
            pivote = XPivote(sistema|indiceXP)        
            if pivote:                               # reducción
                if any(not es_cero(ValorAEliminar(indiceVAE)) for indiceVAE in componentesAmodificar(sistema)):
                    exige_inversa(pivote)
                sistema, pasosAcumulados = transformacionYPasos(sistema,  Reduccion,  pasosAcumulados)
                
        if 10 in analisis_opcion_elegida(variante):  # normalización de pivotes
            sistema, pasosAcumulados = transformacionYPasos(sistema,  Normalizacion,  pasosAcumulados)
    
        if 20 in analisis_opcion_elegida(variante):  # escalonamiento
            sistema, pasosAcumulados = transformacionYPasos(sistema, Escalonamiento,  pasosAcumulados)
    
        return sistemaFinalYPasosDchaIzda(sistema, pasosAcumulados)
            
    
    def K(self,rep=0, sust=[], repsust=0):
        """Una forma pre-escalonada por columnas (K) de una Matrix
    
        Con cada pivote se anulan las componentes que tiene a su derecha, sin
        cambiar las columnas de sitio. A.K() es lo mismo que A.elim(0) y que
        Elim(A).
    
        Parámetros:
            rep (bool): si es cierto se muestran en Jupyter los pasos dados
            sust (list): reglas de sustitución de variables simbólicas
            repsust (bool): si es cierto los pasos se muestran tras la
                sustitución
    
        Atributos del resultado:
            TrC (T): transformaciones aplicadas a las columnas
            TrF (T): transformaciones aplicadas a las filas (ninguna)
            pasos (list): [pasos sobre las filas, pasos sobre las columnas]
            tex (str): código LaTeX con los pasos dados
    
        Ejemplos:
        >>> A = Matrix([[0,2,2],[1,-2,-8],[1,1,1]])
        >>> K = A.K()
        >>> K
        Matrix([Vector([0, 1, 1]), Vector([2, 0, 3]), Vector([0, 0, 6])])
        >>> K.TrC
        T([(2, 1, 2), (8, 1, 3), (-1, 2, 3)])
        >>> Matrix(A) & K.TrC == K
        True
        """
        return self.elim(0, rep, sust, repsust)
        
    def L(self,rep=0, sust=[], repsust=0): 
        """Una forma escalonada por columnas (L) de una Matrix
    
        Es una forma pre-escalonada con las columnas reordenadas para que los
        pivotes formen una escalera. A.L() es lo mismo que A.elim(20) y que
        ElimG(A). Los parámetros y los atributos del resultado son los de K.
    
        Ejemplos:
        >>> A = Matrix([[0,2,2],[1,-2,-8],[1,1,1]])
        >>> A.L()
        Matrix([Vector([2, 0, 3]), Vector([0, 1, 1]), Vector([0, 0, 6])])
        """
        return self.elim(20, rep, sust, repsust)
        
    def R(self,rep=0, sust=[], repsust=0):
        """La forma escalonada reducida por columnas (R) de una Matrix
    
        Es la forma escalonada en la que cada pivote es 1 y es el único
        elemento no nulo de su fila. A.R() es lo mismo que A.elim(32) y que
        ElimGJ(A). Los parámetros y los atributos del resultado son los de K.
    
        Ejemplos:
        >>> A = Matrix([[1,2,3],[2,4,7]])
        >>> A.R()
        Matrix([Vector([1, 0]), Vector([0, 1]), Vector([0, 0])])
        """
        return self.elim(32, rep, sust, repsust)
    
    def U(self,rep=0, sust=[], repsust=0): 
        """Una forma escalonada por filas (U) de una Matrix
    
        Se obtiene con transformaciones elementales de las filas. A.U() es lo
        mismo que A.elim(24) y que ElimGF(A). Los parámetros y los atributos
        del resultado son los de K (las transformaciones quedan en TrF).
    
        Ejemplos:
        >>> A = Matrix([[1,2,3],[2,4,7]])
        >>> A.U()
        Matrix([Vector([1, 0]), Vector([2, 0]), Vector([3, 1])])
        """
        return self.elim(24, rep, sust, repsust)
    
    def UR(self,rep=0, sust=[], repsust=0): 
        """La forma escalonada reducida por filas (UR) de una Matrix
    
        Se obtiene con transformaciones elementales de las filas. A.UR() es lo
        mismo que A.elim(36) y que ElimGJF(A). Los parámetros y los atributos
        del resultado son los de K (las transformaciones quedan en TrF).
    
        Ejemplos:
        >>> A = Matrix([[1,2,3],[2,4,7]])
        >>> A.UR()
        Matrix([Vector([1, 0]), Vector([2, 0]), Vector([0, 1])])
        """
        return self.elim(36, rep, sust, repsust)
    
    
    def __str__(self):
        """ Muestra un Sistema en su representación python """
        pc = ';' if len(self.lista) else ''
        return '[' + \
                 ';|'.join(['; '.join([str(c) for c in s]) \
                           for s in [ self|i for i in particion(self.corteSistema, self.n)] ]) + pc + ']'
    
    
    def __repr__(self):
        """ Muestra un Sistema en su representación python """
        pc = ';' if len(self.lista) else ''
        return 'Sistema([' + '; '.join( repr (e) for e in self ) + pc + '])'
    
    
    def latex(self):
        """ Construye el comando LaTeX para representar un Sistema """
        if not self:
            return r'\left[\ \right]'
        else:
            pc = ';' if len(self) else r'\ '
            ln = [len(i) for i in particion(self.corteSistema, len(self))]
            return \
                r'\left[ \begin{array}{' + '|'.join([n*'c' for n in ln])  + '}' + \
                r';& '.join([latex(e) for e in self]) + pc + \
                r'\end{array} \right]'
    
    def _repr_html_(self):
        """ Construye la representación para el entorno jupyter notebook """
        return html(self.latex())
    
    def _repr_latex_(self):
        """ Representación LaTeX para el entorno jupyter """
        return '$'+self.latex()+'$'
    
    
    def csis(self, conjuntoIndices={}):
        """Modifica el atributo corteSistema para insertar líneas entre
        determinados elementos del sistema
    
        Cada índice k del conjunto pone una línea tras el elemento k. Sin
        argumentos (o con un conjunto vacío) quita las marcas. Las líneas
        solo afectan a cómo se escribe el sistema (con print y en LaTeX).
    
        >>> A = Matrix([[1,2,3],[4,5,6]])
        >>> print(A.csis({1}))
        |1|2 3|
        |4|5 6|
        >>> print(Vector([1,2,3]).csis({2}))
        (1, 2,|3,)
        >>> print(A.csis())                        # sin argumentos, quita las líneas
        |1 2 3|
        |4 5 6|
        """
        self.corteSistema = set(conjuntoIndices) if conjuntoIndices else {0}
        return self
    
    
class BlockV(Sistema):
    """BlockV es un Sistema que se puede representar verticalmente.
    
    Se puede instanciar con una lista, tupla u otro Sistema. Si al
    instanciar un BlockV la lista, tupla o sistema solo contiene números
    el objeto obtenido es un Vector (subclase de BlockV).
    
    El atributo 'rpr' indica si la representación latex debe mostrar el
    sistema en disposición vertical (por defecto) u horizontal.
    
    Parámetros:
        arg   (list, tuple, Sistema): Lista, tupla o Sistema de objetos.
        rpr   (str): Para su representación latex (en vertical por defecto).
                      Si rpr='h' se representa en forma horizontal. 
    
    Atributos de la subclase:
        rpr   (str): modo de representación en Jupyter.
    
    Atributos heredados de la clase Sistema:
        lista              (list): list con los elementos.
        n                  (int) : número de elementos de la lista.
        corteSistema (set) : Conjunto de índices donde pintar
                                    separaciones visuales
    
    Ejemplos:
    >>> # Instanciación a partir de una lista, tupla o Sistema de números
    >>> BlockV( [1,'abc',(2,)] )            # con una lista
    BlockV([1, 'abc', (2,)])
    >>> BlockV( (1,'abc',(2,)) )            # con una tupla
    BlockV([1, 'abc', (2,)])
    >>> BlockV( Sistema( [1,'abc',(2,)] ) ) # con un Sistema
    BlockV([1, 'abc', (2,)])
    >>> BlockV( BlockV ( [1,'abc',(2,)] ) ) # a partir de otro BlockV
    BlockV([1, 'abc', (2,)])
    
    >>> BlockV( [1,2,3] )                   # con una lista de números
    Vector([1, 2, 3])
    """
    
    def __init__(self, arg, rpr='columna'):
        """Inicializa un BlockV con una lista, tupla o Sistema"""
        super().__init__(arg)
        self.rpr  =  rpr
        self.n  = len(self)
        
        if all([es_numero(e) for e in arg]):
            self.__class__ = Vector
    
    def repre(self, rpr='h'):
        r"""Devuelve el BlockV con la representación indicada
    
        Con rpr='h' se escribe en horizontal, y con cualquier otro valor, en
        vertical. Solo cambia el código LaTeX; el vector es el mismo.
    
        >>> v = Vector([1,2])
        >>> print(latex(v))
        \begin{pmatrix}1\\ 2\end{pmatrix}
        >>> print(latex(v.repre('h')))
        \begin{pmatrix}1,& 2,\end{pmatrix}
        >>> v.repre('h') == v
        True
        """
        v = self.fullcopy()
        v.rpr = rpr
        return v
    
    
    def __repr__(self):
        """ Muestra el BlockV en su representación Python """
        return 'BlockV(' + repr(self.lista) + ')'
                               
    def __str__(self):
        """ Muestra el BlockV en su representación Python """
        pc = ',' if len(self.lista) else ''
        return '(' + \
            ',|'.join([', '.join([str(c) for c in s]) \
                       for s in [ self|i for i in particion(self.corteSistema, self.n)]]) + \
            pc + ')'
    
    def latex(self):
        """ Construye el comando LaTeX para representar un BlockV """
        if bool(self.corteSistema):
            pc = ',' if len(self) else r'\ '
            ln = [len(n) for n in particion(self.corteSistema,self.n)]
            if self.rpr == 'h' or self.n==1:    
                return \
                    r'\left( \begin{array}{' + '|'.join([n*'c' for n in ln])  + '}' + \
                    r',& '.join([latex(e) for e in self]) + pc + \
                    r'\\ \end{array} \right)'
            else:
                salto = salto_de_fila(self)
                return \
                    r'\left( \begin{array}{c}' + \
                    (salto + r' \hline ').join([salto.join([latex(c) for c in e]) \
                        for e in [ self|i for i in particion(self.corteSistema, self.n)]]) + \
                    r'\\ \end{array} \right)'
        else:
            if not self:
                return r'\left(\ \right)'
    
            if self.rpr == 'h' or self.n==1:
                return r'\begin{pmatrix}' + \
                    ',& '.join([latex(e) for e in self]) + \
                    r',\end{pmatrix}'
            else:
                return r'\begin{pmatrix}' + \
                    (salto_de_fila(self) + ' ').join([latex(e) for e in self]) + \
                    r'\end{pmatrix}'
    
class Vector(BlockV):
    """Clase para los Sistemas de números.
    
    Sólo se puede instanciar con una lista, tupla o Sistema de objetos
    int, float o sympy.Basic. Si se instancia con un Vector se crea una
    copia del mismo.
    
    El atributo 'rpr' indica si, en la representación latex, el vector
    debe ser escrito en vertical (por defecto) o en horizontal.
    
    Parámetros:
        arg (list, tuple, Sistema): Lista, tupla o Sistema de objetos
            de tipo int, float o sympy.Basic.
        rpr (str): Para su representación latex (en vertical por defecto).
            Si rpr='h' el vector se representa en horizontal. 
    
    Atributos heredados de la subclase BlockV:
        rpr   (str)    : modo de representación en Jupyter.
    
    Atributos heredados de la clase Sistema:
        lista              (list): list con los elementos.
        n                  (int) : número de elementos de la lista.
        corteSistema (set) : Conjunto de índices donde pintar
                                    separaciones visuales
    
    Ejemplos:
    >>> # Instanciación a partir de una lista, tupla o Sistema de números
    >>> Vector( [1,2,3] )           # con lista
    Vector([1, 2, 3])
    >>> Vector( (1,2,3) )           # con tupla
    Vector([1, 2, 3])
    >>> Vector( Sistema( [1,2,3] ) )# con Sistema
    Vector([1, 2, 3])
    >>> Vector( Vector ( [1,2,3] ) )# a partir de otro Vector
    Vector([1, 2, 3])
    """
    
    def __init__(self, arg, rpr='columna'):
        """Inicializa Vector con una lista, tupla o Sistema de números"""                       
        if not es_ristra(arg):
            raise ValueError(texto_de_salida('vector_no_ristra').format(type(arg).__name__))
        for i, elemento in enumerate(arg, 1):
            if not es_numero(elemento):
                raise ValueError(texto_de_salida('componente_no_numero').format(i, type(elemento).__name__))
    
        super().__init__(arg, rpr)
    
    
    def norma(self):
        """Norma del Vector: la raíz cuadrada del producto punto del vector por sí mismo
    
        Ejemplos:
        >>> Vector([1,2,2]).norma()
        3
        >>> Vector([1,1]).norma()
        sqrt(2)
        >>> # Distancia entre dos vectores: la norma de su diferencia
        >>> (Vector([1,2,2]) - Vector([2,0,1])).norma()
        sqrt(6)
        """
        return sympy.sqrt(self*self)
                                                                   
    def normalizado(self):
        """Múltiplo de norma uno del Vector (da un error si el vector es nulo)
    
        Ejemplos:
        >>> Vector([1,2,2]).normalizado()
        Vector([1/3, 2/3, 2/3])
        >>> Vector([1,2,2]).normalizado().norma()
        1
        """
        if self.es_nulo(): raise ValueError('Un vector nulo no se puede normalizar')
        return self * fracc(1,self.norma())
    
    
    def diag(self):
        """Crea una Matrix diagonal cuya diagonal es self
    
        >>> Vector([1,2,3]).diag()
        Matrix([Vector([1, 0, 0]), Vector([0, 2, 0]), Vector([0, 0, 3])])
        """
        return Matrix([a*(I(self.n)|j) for j,a in enumerate(self, 1)])
    
    
    def __repr__(self):
        """ Muestra el vector en su representación Python repr """
        return 'Vector(' + repr(self.lista) + ')'
    

class V0(Vector):
    """Vector nulo de n componentes: V0(3)"""
    def __init__(self, n, rpr = 'columna'):
        """Inicializa un vector nulo de n componentes

        Parámetros:
            n (int): número de componentes
            rpr (str): con rpr='h' la representación es horizontal (en otro
                caso es vertical)

        Ejemplo:
        >>> V0(3)
        Vector([0, 0, 0])
        """
        super().__init__([0]*n, rpr)
        self.__class__ = Vector

class V1(Vector):
    """Vector de n componentes iguales a 1: V1(3)"""
    def __init__(self, n, rpr = 'columna'):
        """Inicializa un vector de n componentes iguales a 1

        Parámetros:
            n (int): número de componentes
            rpr (str): con rpr='h' la representación es horizontal (en otro
                caso es vertical)

        Ejemplo:
        >>> V1(3)
        Vector([1, 1, 1])
        >>> V1(3) * Matrix([[1,2],[3,4],[5,6]])   # suma de las filas
        Vector([9, 12])
        """
        super().__init__([1]*n, rpr)
        self.__class__ = Vector

class Polinomio(Vector):
    """Clase para los polinomios de una variable
    
    Un Polinomio es un Vector cuyas componentes son los coeficientes del
    polinomio ordenados de menor a mayor grado.
    
    Parámetros:
        arg: expresión de sympy (o número) polinómica en una variable, o
            lista, tupla o Sistema con los coeficientes (de menor a mayor
            grado)
        rpr (str): modo de representación como elemento de un sistema
        variable (sympy.Symbol): variable del polinomio. Por defecto es el
            único símbolo de la expresión; o x si no hay ninguno. Un número
            (un polinomio constante) al que no se indica la variable toma
            la del polinomio con el que se opera
    
    Atributos:
        variable (sympy.Symbol): la variable del polinomio
        lista, n: los coeficientes y su número (heredados de Sistema)
    
    Ejemplos:
    >>> x = sympy.symbols('x')
    >>> Polinomio( (1+x)**2 )
    Polinomio(1 + 2*x + x**2)
    >>> Polinomio( [1,2,1] )
    Polinomio(1 + 2*x + x**2)
    >>> Polinomio( (1+x)**2 ).lista
    [1, 2, 1]
    >>> 2*Polinomio(1 + x) + Polinomio(x**2)
    Polinomio(2 + 2*x + x**2)
    >>> a = sympy.symbols('a')
    >>> Polinomio( a + x, variable=x )
    Polinomio(a + x)
    >>> t = sympy.symbols('t')
    >>> Polinomio(1) + Polinomio(t)     # la constante toma la variable t
    Polinomio(1 + t)
    """
    def __init__(self, arg, rpr='columna', variable=None):
        """Inicializa un Polinomio con una expresión o con sus coeficientes"""
        # la variable es implícita si es un número al que no se indica la variable
        variable_implicita = False
        if isinstance(arg, Polinomio) and variable is None:
            variable = arg.variable
            variable_implicita = arg.variable_implicita
    
        if es_ristra(arg):
            coeficientes = list(arg)
        elif es_numero(arg):
            expresion = sympy.sympify(racional(arg))
            if variable is None:
                simbolos = sorted(expresion.free_symbols, key=str)
                if len(simbolos) > 1:
                    raise ValueError('Hay más de un símbolo: indique cuál es la variable')
                variable = simbolos[0] if simbolos else sympy.Symbol('x')
                variable_implicita = not simbolos
            if not expresion.is_polynomial(variable):
                raise ValueError('La expresión no es un polinomio en ' + str(variable))
            coeficientes = sympy.Poly(expresion, variable).all_coeffs()[::-1]
        else:
            raise ValueError('El argumento debe ser una expresión o una lista de coeficientes')
    
        super().__init__(coeficientes, rpr)
        self.__class__ = Polinomio
        self.variable  = variable if variable is not None else sympy.Symbol('x')
        self.variable_implicita = variable_implicita
    
    def copy(self):
        """Genera un Polinomio copiando los coeficientes y la variable de otro"""
        copia = Polinomio(self.lista, self.rpr, self.variable)
        copia.variable_implicita = self.variable_implicita
        return copia
    
    def expresion(self):
        """Expresión de sympy correspondiente al Polinomio"""
        return sympy.expand(sum(c*self.variable**i for i, c in enumerate(self.lista)))
    
    def grado(self):
        """Grado del polinomio (el del polinomio nulo es menos infinito)"""
        no_nulos = [i for i, c in enumerate(self.lista) if not es_cero(c)]
        return no_nulos[-1] if no_nulos else -sympy.oo
    
    def completado(self, n):
        """Polinomio con n coeficientes (se añaden ceros en los grados altos)"""
        completo       = self.fullcopy()
        completo.lista = self.lista + [sympy.S.Zero]*(n - len(self))
        completo.n     = len(completo.lista)
        return completo
    
    def __or__(self, j):
        """Coeficiente del monomio de grado j-1 (o Polinomio con los coeficientes
        indicados en una lista, tupla o slice)
    
        Es el selector de la clase Sistema, salvo que el coeficiente de un
        grado mayor que el del último coeficiente guardado es cero (y no un
        error), pues 1 + x y 1 + x + 0*x**2 son el mismo polinomio.
    
        >>> x = sympy.symbols('x')
        >>> Polinomio(1 + 2*x) | 2
        2
        >>> Polinomio(1 + 2*x) | 5
        0
        >>> t = sympy.symbols('t')
        >>> Polinomio(1 + 2*t + 3*t**2) | (1,3)
        Polinomio(1 + 3*t)
        """
        j = enteros_de_python(j)
        if isinstance(j, int) and j > len(self):
            return sympy.S.Zero
        seleccion = Sistema.__or__(self, j)
        if isinstance(seleccion, Polinomio):       # con lista, tupla o slice: misma variable
            seleccion = Polinomio(seleccion.lista, self.rpr, self.variable)
        return seleccion
    
    def igualados(self, other):
        """Los dos polinomios con el mismo número de coeficientes"""
        if not isinstance(other, Polinomio):
            raise ValueError('Un Polinomio solo se opera con otro Polinomio')
        p, q = self.con_la_variable_de(other)
        n = max(len(p), len(q))
        return p.completado(n), q.completado(n)
    
    def con_la_variable_de(self, other):
        """Los dos polinomios con la misma variable
    
        Si las variables son distintas, el que tiene una variable implícita
        (un número al que no se indicó la variable) toma la del otro. Si
        ninguno la tiene implícita no se pueden operar.
        """
        if self.variable == other.variable:
            return self, other
        if not (self.variable_implicita or other.variable_implicita):
            raise ValueError(('Solo se operan Polinomios de la misma variable, y uno tiene la variable {} '
                              'y el otro la variable {}. La variable se indica al crear el Polinomio; '
                              'por ejemplo, Polinomio([1, 2], variable={})').format(
                                  self.variable, other.variable, self.variable))
        if self.variable_implicita:
            p = self.fullcopy()
            p.variable, p.variable_implicita = other.variable, other.variable_implicita
            return p, other
        q = other.fullcopy()
        q.variable, q.variable_implicita = self.variable, False
        return self, q
    
    def __add__(self, other):
        """Suma de dos polinomios"""
        p, q = self.igualados(other)
        return Sistema.__add__(p, q)
    
    def __sub__(self, other):
        """Resta de dos polinomios"""
        p, q = self.igualados(other)
        return Sistema.__sub__(p, q)
    
    def __eq__(self, other):
        """Indica si dos polinomios son iguales"""
        if not isinstance(other, Polinomio):
            return False
        if self.variable != other.variable and not (self.variable_implicita or other.variable_implicita):
            return False
        p, q = self.con_la_variable_de(other)
        return es_cero(p.expresion() - q.expresion())
    
    def __mul__(self, x):
        """Producto por un número o por otro Polinomio"""
        if isinstance(x, Polinomio):
            p, q = self.con_la_variable_de(x)
            producto = Polinomio(sympy.expand(p.expresion()*q.expresion()), self.rpr, p.variable)
            producto.variable_implicita = p.variable_implicita
            return producto
        if es_numero(x):
            return x*self
        raise ValueError('Un Polinomio solo se multiplica por números o por Polinomios')
    
    def monomios(self, escribe, por, parentesis):
        """Cadena con la suma de los monomios no nulos, de menor a mayor grado
    
        escribe es la función que escribe una expresión; por es el signo del
        producto y parentesis los que rodean a un coeficiente que es una suma"""
        cadena = ''
        for i, c in enumerate(self.lista):
            if es_cero(c):
                continue
            c = sympy.sympify(c)
            if c.is_number or i == 0:
                texto = escribe(c*self.variable**i)
            else:
                coeficiente = parentesis[0] + escribe(c) + parentesis[1] if c.is_Add else escribe(c)
                texto       = coeficiente + por + escribe(self.variable**i)
            if not cadena:
                cadena = texto
            elif texto.startswith('-'):
                cadena += ' - ' + texto[1:].lstrip()
            else:
                cadena += ' + ' + texto
        return cadena if cadena else '0'
    
    def __str__(self):
        """Muestra el Polinomio como texto"""
        return self.monomios(str, '*', '()')
    
    def __repr__(self):
        """Muestra el Polinomio en su representación Python"""
        return 'Polinomio(' + str(self) + ')'
    
    def latex(self):
        """Construye el comando LaTeX para representar un Polinomio"""
        return self.monomios(sympy.latex, ' ', ('\\left(', '\\right)'))
    

class BlockM(Sistema):
    """Clase para arreglos rectangulares de objetos.
    
    Sistema formado por BlockVs con el mismo número de componentes. Se
    instancia con: 1) una lista, tupla o Sistema de BlockVs (serán sus
    columnas); 2) una lista, tupla o Sistema de listas, tuplas o Sistemas
    con la misma longitud (serán sus filas); 3) otro BlockM (se obtendrá
    una copia).
    
    Parámetros:
        arg (list, tuple, Sistema): Lista, tupla o Sistema de BlockVs
            (con idéntica longitud); o de listas, tuplas o Sistemas (con
            idéntica longitud).
    
    Atributos:
        m              (int) : número de filas
        corteElementos (set) : Conjunto de índices donde pintar
                                separaciones visuales entre filas
    
    Atributos heredados de la clase Sistema:
        lista              (list): list con los elementos.
        n                  (int) : número de elementos de la lista.
        corteSistema (set) : Conjunto de índices donde pintar
                                    separaciones visuales
    
    Ejemplos:
    >>> # Crear un BlockM a partir de una lista de Vectores o BlockVs:
    >>> a = BlockV( ['Hola',2,3] ); b = Vector( [1,2,5] ); c = Vector( [1,2,7] )
    >>> BlockM( [a,b,c] )
    BlockM([BlockV(['Hola', 2, 3]), Vector([1, 2, 5]), Vector([1, 2, 7])])
    >>> # Crear una BlockM a partir de una lista de listas, tuplas o Sistemas (sus filas)
    >>> A = BlockM([('Hola',1,1),[2,2,2],Vector([3,5,7])])
    >>> A
    BlockM([BlockV(['Hola', 2, 3]), Vector([1, 2, 5]), Vector([1, 2, 7])])
    
    """
    
    def __init__(self, arg):
        """Inicializa un BlockM con una
    
        1) lista, tupla o Sistema de BlockVs con el mismo número de
        elementos,
        
        2) tupla, lista o Sistema de tuplas, listas o Sistemas con el
        mismo número de elementos,
        
        3) con otra BlockM.
    
        """    
        listaInicial = Sistema(arg).lista.copy()
    
        if isinstance(arg, BlockM):
            lista = arg.copy().lista
            
        elif all([(isinstance(elemento, BlockV) and len(elemento)==len(listaInicial[0])) for elemento in listaInicial]):
            lista = listaInicial.copy()
    
        elif listaInicial and all(es_numero(elemento) for elemento in listaInicial):
            raise ValueError(texto_de_salida('matriz_de_numeros').format(list(listaInicial)))
    
        elif listaInicial and not es_numero(listaInicial[0]) and not listaInicial[0]:
            lista = [BlockV([])]
    
        elif all([(es_ristra(elemento) and len(elemento)==len(listaInicial[0])) for elemento in listaInicial]):
            lista = (~BlockM([BlockV(i) for i in arg])).lista
            
        else: 
            raise ValueError('El argumento debe ser una lista de BlockVs o una lista, tupla o Sistema '
                             'de listas, tuplas o sistemas con el mismo número de elementos')
    
        listaFinal = [BlockV( elemento, rpr = 'columna' )  for elemento in lista]
    
        super().__init__(listaFinal)
    
        try: 
            self.m  = (self|1).n
        except (TypeError, ValueError, AttributeError, IndexError):
            self.m  = 0
                
        self.corteElementos = set()
               
        if all( [isinstance(e, Vector) for e in self] ): self.__class__ = Matrix
        
    
    def __invert__(self):
        """
        Devuelve la transpuesta de un BlockM.
        
        Ejemplo:
        >>> ~BlockM([ [1,2,3], [2,4,6] ])
        Matrix([Vector([1, 2, 3]), Vector([2, 4, 6])])
        """
        M = BlockM([ BlockV([v|f for v in self]) for f in range(1,self.m+1)])
        M.corteElementos, M.corteSistema = self.corteSistema, self.corteElementos
        return M
    
    
    def apila(self, lista, marcas = False):
        """BlockM con cada columna de este alargada con la columna correspondiente de otro
    
        A.apila(B) concatena la j-ésima columna de A con la j-ésima columna
        de B, para cada j: en una Matrix, las filas de B quedan bajo las de
        A. Por tanto solo está definido si A y B tienen el mismo número de
        elementos (de columnas); si no, se obtiene un ValueError que lo
        dice. Con una lista de BlockMs se apilan todos, en orden. No
        modifica ninguno.
    
        Parámetros:
            lista (BlockM, o lista o tupla de BlockMs): lo que se apila
                debajo, con el mismo número de elementos que este
            marcas (bool): si es cierto, en la representación se
                separan con una raya los BlockMs apilados (así se escribe
                una matriz sobre la identidad)
    
        Ejemplos:
        >>> A = Matrix([[1,2],[3,4]])
        >>> A.apila(I(2))
        Matrix([Vector([1, 3, 1, 0]), Vector([2, 4, 0, 1])])
        >>> A.apila([I(2), I(2)]).m
        6
        """
        for bloque in CreaLista(lista):
            if not isinstance(bloque, BlockM):
                raise ValueError(texto_de_salida('apila_no_blockm').format(type(bloque).__name__))
            if bloque.n != self.n:
                raise ValueError(texto_de_salida('apila_distinto_n').format(self.n, bloque.n))
        apila_dos = lambda x, other, marcas=False: ~((~x).concatena(~other, marcas))
        apila = lambda x: x[0] if len(x)==1 else apila_dos( apila(x[0:-1]), x[-1], marcas)
        BlockM_apilado = apila([self] + [s for s in CreaLista(lista)])
        return BlockM_apilado.cele(BlockM_apilado.corteElementos)
    
    
    def __ror__(self,i):
        """Extrae la j-ésima fila de un BlockM en forma de BlockV; o crea un
        BlockM cuyas filas corresponden a las filas indicadas en una tupla o
        lista de índices (los índices comienzan por el número 1)
        
        Como en el selector por la derecha, el índice 0 selecciona la última
        fila y los índices negativos cuentan desde la última hacia atrás: -1
        es la penúltima. ¡No coincide con las listas de Python, donde
        lista[-1] es el último elemento! Si la fila indicada no existe se
        obtiene un IndexError cuyo mensaje dice cuántas filas hay. Si j no es
        un número entero ni una lista, tupla o slice se obtiene un TypeError.
        
        Parámetros:
            j (int, list, tuple, slice): Índice (o lista de índices) del
                  elemento (o de los elementos) a seleccionar
        
        Resultado:
                  ?: Si j es int, devuelve la j-ésima fila del BlockM.
            Sistema: Si j es list, tuple o slice devuelve el BlockM cuyas
                  filas son las filas indicadas en la lista, tupla o slice de
                  índices.
        
        Ejemplos:
        >>> # Extrae la j-ésima fila del BlockM 
        >>> 1 | BlockM([['Hola', 2, 3], [1, 2, 5], [1, 2, 7]])
        BlockV(['Hola', 2, 3])
        >>> # Sistema formado por los elementos indicados en la lista (o tupla)
        >>> [2,1] | BlockM([['Hola', 2, 3], [1, 2, 5], [1, 2, 7]])
        BlockM([BlockV([1, 'Hola']), Vector([2, 2]), Vector([5, 3])])
        >>> (2,1) | BlockM([['Hola', 2, 3], [1, 2, 5], [1, 2, 7]])
        BlockM([BlockV([1, 'Hola']), Vector([2, 2]), Vector([5, 3])])
        
        >>> # Sistema formado por los elementos indicados en el slice
        >>> slice(1,3,2) | BlockM([['Hola', 2, 3], [1, 2, 5], [1, 2, 7]])
        BlockM([BlockV(['Hola', 1]), Vector([2, 2]), Vector([3, 7])])
        
        >>> # El índice 0 selecciona la última fila, y el -1 la penúltima
        >>> 0 | Matrix([[1,2],[3,4],[5,6]])
        Vector([5, 6])
        >>> -1 | Matrix([[1,2],[3,4],[5,6]])
        Vector([3, 4])
        
        """
        i = enteros_de_python(i)
        if not isinstance(i, slice):
            for indice in (i if isinstance(i, (list,tuple)) else [i]):
                if isinstance(indice, int) and not isinstance(indice, bool):
                    if not -self.m < indice <= self.m:
                        raise IndexError(error_de_indice(self, indice, filas=True))
                elif not isinstance(indice, (list,tuple,slice)):
                    raise TypeError(error_de_dato_del_selector(indice, izquierda=True))
    
        if isinstance(i,int) and not isinstance(i,bool):
            return  BlockV( (~self)|i , rpr='h' )
    
        elif isinstance(i, (list,tuple,slice)):        
            return ~BlockM( (~self)|i ) 
            
    
    def __rand__(self, operaciones):
        """Transforma las filas de un BlockM
        
        Parámetros:
            operaciones (T): transformaciones a aplicar sobre las filas
                             de un BlockM A
        Ejemplos:
        >>> # Intercambia las filas 1 y 3
        >>> T({1,3}) & Matrix([[1,2],[3,4],[5,6]])
        Matrix([Vector([5, 3, 1]), Vector([6, 4, 2])])
        
        >>> # Multiplica por 5 la fila 1
        >>> T((5,1)) & Matrix([[1,2],[3,4],[5,6]])
        Matrix([Vector([5, 3, 5]), Vector([10, 4, 6])])
        
        >>> # Suma 5 veces la fila 2 a la fila 1
        >>> T((5,2,1)) & Matrix([[1,2],[3,4],[5,6]])
        Matrix([Vector([16, 3, 5]), Vector([22, 4, 6])])
        
        >>> # Aplica la secuencia de transformaciones en el orden inverso al de la lista
        >>> T([(5,2,1),(5,1),{1,3}]) & Matrix([[1,2],[3,4],[5,6]])
        Matrix([Vector([40, 3, 1]), Vector([50, 4, 2])])
        
        """
        if not isinstance(operaciones, T):
            raise ValueError(texto_de_salida('falta_la_T').format(operaciones))
        for item in reversed(operaciones.abreviaturas):
            if isinstance(item, (set, tuple) ):
                comprueba_indices_de_la_transformacion(self, item, filas=True)
                self.lista = (~((~self).__and__(T(item), factor_por_la_izquierda=True))).lista.copy()
        
            elif isinstance(item, list):
                for k in item:          
                    ~T(k) & self
        
        return self 
    
    
    def cele(self, conjuntoIndices={}):
        """Modifica el atributo .corteElementos para insertar líneas
        horizontales entre las filas del BlockM
    
        Cada índice k del conjunto pone una línea tras la fila k. Sin
        argumentos (o con un conjunto vacío) quita las marcas.
    
        >>> A = Matrix([[1,2,3],[4,5,6]])
        >>> print(A.cele({1}))
        |1 2 3|
        -------
        |4 5 6|
        >>> print(A.csis({2}).cele({1}))           # líneas entre columnas y entre filas
        |1 2|3|
        -------
        |4 5|6|
        """
        self.corteElementos = set(conjuntoIndices) if conjuntoIndices else {0}
        self.lista = [v.csis(self.corteElementos) for v in self.lista]
        return self
    
       
    def extDiag(self, lista, c=False):
        "Extiende una BlockM a lo largo de la diagonal con una lista de BlockMs"
        lista = CreaLista(lista)
        if not all(isinstance(elemento, BlockM) for elemento in lista): 
            raise ValueError('No es una lista de BlockMs')
        Ext_dos = lambda x, y: x.apila(M0(y.m,x.n),c).concatena(M0(x.m,y.n).apila(y,c),c)
        ExtDiag = lambda x: x[0] if len(x)==1 else Ext_dos( ExtDiag(x[0:-1]), x[-1] )
        return ExtDiag([self]+lista)
    
    
    def __repr__(self):
        """ Muestra un BlockM en su representación Python repr """
        return 'BlockM(' + repr(self.lista) + ')'
                               
    
    def __str__(self):
        """ Muestra un BlockM en su representación Python str """
        if any('\n' in str(e) for c in self for e in c):
            # bloques de varias líneas (matrices): cada fila de bloques, con sus bloques uno al lado de otro
            textos = [[str(e).split('\n') for e in fila] for fila in ~self]
            anchos = [max(len(linea) for fila in textos for linea in fila[j]) for j in range(self.n)]
            filas_de_bloques = []
            for fila in textos:
                alto  = max(len(t) for t in fila)
                fila  = [[linea.ljust(ancho) for linea in t + ['']*(alto - len(t))] for t, ancho in zip(fila, anchos)]
                filas_de_bloques.append('\n'.join(' '.join(lineas).rstrip() for lineas in zip(*fila)))
            return '\n\n'.join(filas_de_bloques)
        car = max([len(str(e)) for c in self for e in c])
    
        def escribeFila(f,d=0):
            parte = lambda f,d=0: str(' '.join([str(e).rjust(d) for e in f])) 
            s = '|'+'|'.join([parte([e for e in c],d) for c in [p|f for p in particion(self.corteSistema, self.n)] ])+'|'
            return s
        
        num_guiones = len(escribeFila(1|self, car))
        s = ('\n'+ '-'*(num_guiones) + '\n').join(['\n'.join([escribeFila(f,car) for f in ~s]) \
                                                   for s in [i|self for i in particion(self.corteElementos, self.m)]])
        return s
    
    def latex(self):
        """ Construye el comando LaTeX para representar una BlockM """
        if not self.m:
                return self.sis().latex()
    
        ln = [len(n) for n in particion(self.corteSistema, self.n)]                                                           
        salto = salto_de_fila(e for f in (~self).lista for e in f.lista)
        escribe = escritura_de_los_bloques(self)
        return \
            '\\left[ \\begin{array}{' + '|'.join([n*'c' for n in ln])  + '}' + \
            (salto + ' \\hline ').join([salto.join(['&'.join([escribe(e, j) for j, e in enumerate(f.lista)]) \
                                               for f in (~M).lista]) \
               for M in [ i|self for i in particion(self.corteElementos,self.m)]]) + \
             '\\\\ \\end{array} \\right]'
            
class Matrix(BlockM):
    """Matrix es un Sistema de Vectores con el mismo número de componentes.
    
    Una Matrix se puede instanciar con:
    
     1. una lista, tupla o Sistema de Vectores con el mismo número de
        componentes o longitud (serán las columnas).
     2. una lista, tupla o Sistema de listas, tuplas o Sistemas de números
        con la misma longitud (serán las filas de la matriz).
    
    Parámetros:
        data (list, tuple, Sistema): Lista, tupla o Sistema de Vectores con
            mismo núm. de componentes (sus columnas); o de listas, tuplas
            o Sistemas de números de misma longitud (sus filas).
    
    Atributos heredados de la clase Sistema:
        lista              (list): list con los elementos.
        n                  (int) : número de elementos de la lista.
        corteSistema (set) : Conjunto de índices donde pintar
                                    separaciones visuales
    
    Atributos heredados de la subclase BlockM:
        m              (int) : número de filas
        corteElementos (set) : Conjunto de índices donde pintar
                                separaciones visuales entre filas
    
    Ejemplos:
    >>> # Crear una Matrix a partir de una lista de Vectores:
    >>> a = Vector( [1,2] ); b = Vector( [1,0] ); c = Vector( [9,2] )
    >>> Matrix( [a,b,c] )
    Matrix([Vector([1, 2]), Vector([1, 0]), Vector([9, 2])])
    >>> # Crear una Matrix a partir de una lista de listas de números (sus filas)
    >>> A = Matrix( [ [1,1,9], [2,0,2] ] )
    >>> A
    Matrix([Vector([1, 2]), Vector([1, 0]), Vector([9, 2])])
    >>> # Crea una Matrix a partir de otra Matrix
    >>> Matrix( A )
    Matrix([Vector([1, 2]), Vector([1, 0]), Vector([9, 2])])
    
    """
    
    def __init__(self, data):
        """Inicializa una Matrix con una
    
        1) lista, tupla o Sistema de Vectores con el mismo número de
        elementos,
        
        2) tupla, lista o Sistema de tuplas, listas o Sistemas de números
        con el mismo número de elementos,
        
        3) con otra Matrix.
    
        """
    
        super().__init__(data)   # BlockM construye la lista de columnas
    
        # Lo que sigue solo comprueba que el argumento es válido para una Matrix
        lista = Sistema(data).lista
    
        if all([(isinstance(elemento, Vector) and len(elemento)==len(lista[0])) for elemento in lista]):
            pass
    
        elif lista and not lista[0]:
            pass
    
        elif Sistema(lista).es_de_composicion_y_longitud_uniforme() and es_ristra(lista[0]) and es_numero(lista[0][0]):
            # las columnas deben poder ser Vectores (si no, Vector da un error)
            [ Vector([elemento[i] for elemento in lista]) for i in range(len(lista[0])) ]
    
        elif isinstance(data,Matrix):
            pass
    
        else: 
            raise ValueError('El argumento debe ser una lista de Vectores o una lista de listas o '
                             'tuplas con el mismo número de elementos')
    
        for v in self.lista:
            v.rpr='columna'
            
    
    def es_cuadrada(self):
        """Indica si es cierto que la Matrix es cuadrada
    
        >>> Matrix([[1,2],[3,4]]).es_cuadrada(), Matrix([[1,2,3],[4,5,6]]).es_cuadrada()
        (True, False)
        """
        return self.m==self.n
        
    def es_simetrica(self):
        """Indica si es cierto que la Matrix es simétrica (igual a su transpuesta)
    
        Comprueba que la diferencia con la transpuesta es nula; así, con
        letras, no depende de cómo esté escrita cada expresión.
    
        >>> a = sympy.symbols('a')
        >>> Matrix([[1, (a+1)**2], [a**2+2*a+1, 1]]).es_simetrica()
        True
        """
        return self.es_cuadrada() and (self - ~self).es_nulo()
        
    def es_antisimetrica(self):
        """Indica si es cierto que la Matrix es antisimétrica (igual a la
        opuesta de su transpuesta)
    
        Comprueba que la suma con la transpuesta es nula.
    
        >>> Matrix([[0, 2], [-2, 0]]).es_antisimetrica()
        True
        """
        return self.es_cuadrada() and (self + ~self).es_nulo()
        
    def es_triangularSup(self):
        """Indica si es cierto que la Matrix es triangular superior
    
        >>> Matrix([[1,2],[0,3]]).es_triangularSup(), Matrix([[1,2],[3,4]]).es_triangularSup()
        (True, False)
        >>> Matrix([[1,2,3],[0,4,5]]).es_triangularSup()          # no hace falta que sea cuadrada
        True
        """
        return all(es_cero(i|self|j) for j in range(1,self.n+1) for i in range(j+1,self.m+1))
        
    def es_triangularInf(self):
        """Indica si es cierto que la Matrix es triangular inferior
    
        >>> Matrix([[1,0],[2,3]]).es_triangularInf(), Matrix([[1,2],[3,4]]).es_triangularInf()
        (True, False)
        """
        return (~self).es_triangularSup()
        
    def es_triangular(self):
        """Indica si es cierto que la Matrix es triangular (superior o inferior)
    
        Ejemplos:
        >>> Matrix([[1,2],[0,3]]).es_triangular(), Matrix([[1,0],[2,3]]).es_triangular()
        (True, True)
        >>> Matrix([[1,2],[2,3]]).es_triangular()
        False
        """
        return self.es_triangularSup() | self.es_triangularInf()
        
    def es_diagonal(self):
        """Indica si es cierto que la Matrix es diagonal
    
        >>> Matrix([[1,0],[0,4]]).es_diagonal(), Matrix([[1,2],[3,4]]).es_diagonal()
        (True, False)
        >>> Matrix([[1,0,0],[0,4,0]]).es_diagonal()         # no hace falta que sea cuadrada
        True
        """
        return self.es_triangularSup() & self.es_triangularInf()
    
    
    def diag(self):
        """Crea un Vector a partir de la diagonal de la Matriz
    
        >>> A = Matrix([[1,2],[3,4]])
        >>> A.diag()
        Vector([1, 4])
        >>> # La matriz diagonal con la misma diagonal que A
        >>> A.diag().diag()
        Matrix([Vector([1, 0]), Vector([0, 4])])
        >>> Matrix([[1,2,3],[4,5,6]]).diag()
        Vector([1, 5])
        """
        return Vector([ (j|self|j) for j in range(1,min(self.m,self.n)+1)])
    
    
    def traza(self):
        """Devuelve la traza de la Matrix (la suma de su diagonal)
    
        >>> Matrix([[1,2],[3,4]]).traza()
        5
        """
        return sum(self.diag())
    
    
    def normalizada(self, opcion='Columnas'):
        """Matriz con las columnas (o, con opcion='Filas', las filas) divididas por su norma
    
        La opción se puede escribir con mayúsculas o con minúsculas.
    
        >>> A = Matrix([[3,0],[4,2]])
        >>> A.normalizada()
        Matrix([Vector([3/5, 4/5]), Vector([0, 1])])
        >>> A.normalizada('filas')
        Matrix([Vector([1, 2*sqrt(5)/5]), Vector([0, sqrt(5)/5])])
        """
        if str(opcion).lower() not in ('columnas', 'filas'):
            raise ValueError(texto_de_salida('opcion_de_normalizada').format(opcion))
        if str(opcion).lower() == 'columnas':
            if any( vector.es_nulo() for vector in self):
                raise ValueError('algún vector es nulo')
            return Matrix([ vector.normalizado() for vector in self])
        else:
            return ~((~self).normalizada())
            
    
    def __pow__(self,n):
        """Calcula la n-ésima potencia de una Matrix"""
        n = enteros_de_python(n)
        if not isinstance(n,int) or isinstance(n,bool): raise ValueError('La potencia no es un entero')
        if not self.es_cuadrada():  raise ValueError(error_no_cuadrada(self))
    
        M = self if n else I(self.n)
        for i in range(1,abs(n)):
            M = M * self
    
        return M.inversa() if n < 0 else M
    
    
    def det(self, sust=[]):
        """Determinante de una Matrix cuadrada, calculado con la expansión de Laplace
    
        Desarrolla por los cofactores de la primera columna. Da el mismo
        valor que A.determinante(), que lo calcula por eliminación.
    
        Parámetros:
            sust (list): reglas de sustitución de variables simbólicas
    
        Ejemplos:
        >>> A = Matrix([[1,-1,0],[1,1,1],[2,0,3]])
        >>> A.det()
        4
        >>> k = sympy.symbols('k')
        >>> Matrix([[1,k],[k,4]]).det()
        4 - k**2
        """
        if not self.es_cuadrada(): raise ValueError(error_no_cuadrada(self))
        if no_conmuta(self):       raise ValueError(texto_de_salida('determinante_por_bloques'))
                                                                   
        def cof(self,f,c):
            """Cofactor de la fila f y columna c"""
            excl = lambda k: tuple(i for i in range(1,self.m+1) if i!=k)
            return (-1)**(f+c)*(excl(f)|self|excl(c)).det()
                                                                   
        A = Matrix(self.subs(sust))
        if A.m == 0:
            return sympy.Integer(1)      # la matriz vacía: un producto sin factores
        if A.m == 1:
            return 1|A|1
    
        # expansión por la 1ª columna 
        return sympy.simplify(sum([((f|A|1)*cof(A,f,1)).subs(sust) for f in range(1,A.m+1)])) 
                                                                                                                                  
    
    def GS(self, rep=False):
        """Matrix con el mismo espacio columna y con las columnas perpendiculares entre sí
    
        Emplea el método de Gram-Schmidt: resta a cada columna sus
        proyecciones sobre las anteriores. Para que las columnas tengan además
        norma uno: A.GS().normalizada().
    
        Parámetros:
            rep:  si es True se muestra el desarrollo en Jupyter
    
        Atributos de la Matrix devuelta:
            pasos: [[], pasos por la derecha]: una transformación T por cada
                   columna (desde la segunda)
            TrF, TrC: transformaciones aplicadas por la izquierda (ninguna) y
                   por la derecha
            tex:   código LaTeX del desarrollo. Las columnas de la matriz son
                   y_1, y_2,... y las del resultado z_1, z_2,... Para cada
                   columna n se escriben los coeficientes
                   a_j = (y_n . z_j)/(z_j . z_j) de las columnas anteriores
                   no nulas y, debajo, el paso que resta a y_n cada a_j z_j
                   (las transformaciones (-a_j)j+n)
    
        Ejemplos:
        >>> A = Matrix([[1,0],[1,1],[1,2]])
        >>> A.GS()
        Matrix([Vector([1, 1, 1]), Vector([-1, 0, 1])])
        >>> (A.GS()|1) * (A.GS()|2), A.GS().span() == A.span()
        (0, True)
        >>> Q = A.GS().normalizada()
        >>> ~Q * Q == I(2)
        True
        >>> A.GS().TrC
        T([(-1, 1, 2)])
        >>> Matrix(A) & A.GS().TrC == A.GS()
        True
        """
        A = Matrix(self)
        if any(es_numero(e) and sympy.S(e).is_real is False for columna in A for e in columna):
            raise ValueError(texto_de_salida('GS_solo_reales'))
        letra   = lambda l, i: '\\boldsymbol{%s}_{%d}' % (l, i)
        sistema = lambda k: '\\big[' + ''.join(letra('z' if i <= k else 'y', i) + ';\\,'
                                               for i in range(1, A.n+1)) + '\\big]'
        pasos, lineas = [], []
        for n in range(2,A.n+1):
            antes, operaciones, coeficientes = Matrix(A), [], []
            for j in range(1,n):
                if (A|j).no_es_nulo():
                    numerador, denominador = (A|n)*(A|j), (A|j)*(A|j)
                    a        = fracc(numerador, denominador)
                    cociente = '\\frac{%s}{%s}' % (latex(numerador), latex(denominador))
                    coeficientes.append('a_{%d}=\\frac{%s\\cdot%s}{%s\\cdot%s}=%s%s'
                                        % (j, letra('y',n), letra('z',j), letra('z',j), letra('z',j),
                                           cociente, '' if latex(a) == cociente else '=' + latex(a)))
                    operaciones.append((-a, j, n))
                else:
                    coeficientes.append(letra('z',j) + '=\\boldsymbol{0}')
            paso = T(operaciones)
            A & paso
            pasos.append(paso)
            cadena = rprElim(antes, [[], [paso]]) if operaciones else latex(antes) + '=' + latex(A)
            lineas.append(',\\qquad '.join(coeficientes))
            lineas.append(sistema(n-1) + '=' + cadena + '=' + sistema(n))
        if not lineas:
            lineas = [sistema(0) + '=' + latex(A) + '=' + sistema(A.n)] if A.n else [latex(A)]
        A.pasos = [[], pasos]
        A.TrF   = T([])
        A.TrC   = T(pasos)
        A.tex   = ('\\begin{aligned}{}&'
                   + ''.join(linea + ('\\\\[1ex]&' if k % 2 == 0 else '\\\\[3ex]&') for k, linea in enumerate(lineas[:-1]))
                   + lineas[-1] + '\\end{aligned}') if len(lineas) > 1 else lineas[0]
        if rep:
            muestra_tex(A.tex)
        return A
    
    
    def rango(self, sust=[]):
        """Rango de la Matrix: número de columnas no nulas de su forma pre-escalonada
    
        Es el número de pivotes, y es la dimensión del espacio columna y la
        del espacio fila. Si la matriz contiene símbolos, las expresiones con
        símbolos que no son idénticamente nulas se tratan como no nulas:
        para los valores de los símbolos que anulan alguna de ellas, el
        rango puede ser otro. Con sust (lista de reglas de sustitución) se
        calcula el rango para esos valores de los símbolos.
    
        Ejemplos:
        >>> A = Matrix([[1,2,0],[2,4,1],[3,6,1]])
        >>> A.rango(), (~A).rango(), A.span().dim
        (2, 2, 2)
        >>> I(3).rango(), M0(2,3).rango()
        (3, 0)
        """
        return [v.no_es_nulo() for v in sin_pasos(self).K(0, sust)].count(True)
    
    
    def es_singular(self, sust=[]):
        """Indica si la Matrix cuadrada es singular (su rango es menor que su orden)
    
        Da un error si la matriz no es cuadrada. Con sust (lista de reglas
        de sustitución) se decide para esos valores de los símbolos.
    
        Ejemplos:
        >>> Matrix([[1,2],[2,4]]).es_singular(), I(2).es_singular()
        (True, False)
        """
        if not self.es_cuadrada():
            raise ValueError(error_no_cuadrada(self))
        return self.rango(sust)<self.n
      
    def es_invertible(self, sust=[]):
        """Indica si la Matrix cuadrada es invertible (su rango es igual a su orden)
    
        Da un error si la matriz no es cuadrada. Con sust (lista de reglas
        de sustitución) se decide para esos valores de los símbolos.
    
        Ejemplos:
        >>> Matrix([[1,2],[2,4]]).es_invertible(), I(2).es_invertible()
        (False, True)
        """
        if not self.es_cuadrada():
            raise ValueError(error_no_cuadrada(self))
        return self.rango(sust)==self.n
      
    
    def inversa(self, rep=0, sust=[], repsust=0):
        """Inversa de Matrix
    
        Con una lista de sustituciones (sust) hace lo mismo que
        InvMat(self, rep, sust, repsust). Si la matriz no es cuadrada o es
        singular se obtiene un ValueError que lo dice.
    
        >>> B = Matrix([[1,2],[3,4]])
        >>> B.inversa()
        Matrix([Vector([-2, 3/2]), Vector([1, -1/2])])
        >>> B * B.inversa()
        Matrix([Vector([1, 0]), Vector([0, 1])])
        >>> B.inversa() == B**-1
        True
        """
        if sust:
            return InvMat(self, rep, sust, repsust)
        if not self.es_cuadrada():
            raise ValueError(error_no_cuadrada(self))
        
        pasos = sin_pasos(self).elim(2).elim(20).elim(10).pasos
        TrF = pasos[0]
        TrC = pasos[1]
        tex   = rprElim(self.apila(I(self.n),1),pasos)
        
        if rep:
            muestra_tex(tex)
    
        if self.es_singular():
            raise ValueError(error_singular(self))
    
        Inversa = I(self.n) & T(TrC)
        Inversa.pasos = pasos
        Inversa.TrF   = T(TrF)
        Inversa.TrC   = T(TrC)
        Inversa.tex   = tex
        return Inversa
    
    
    def determinante(self, rep = False, sust = [], repsust = False):
        """Determinante de una Matrix cuadrada, calculado por eliminación
    
        Da el mismo valor que Determinante(A).valor (la clase Determinante
        guarda además los pasos) y que A.det().
    
        Parámetros:
            rep (bool): si es cierto se muestran en Jupyter los pasos dados
            sust (list): reglas de sustitución de variables simbólicas
            repsust (bool): si es cierto, el desarrollo se escribe con los valores
                de sust ya puestos; si no, con los símbolos
    
        Ejemplos:
        >>> A = Matrix([[1,-1,0],[1,1,1],[2,0,3]])
        >>> A.determinante()
        4
        >>> k = sympy.symbols('k')
        >>> B = Matrix([[1,k],[k,4]])
        >>> B.determinante(), B.determinante(sust=[(k,2)])
        (4 - k**2, 0)
        """
        if not self.es_cuadrada(): raise ValueError(error_no_cuadrada(self))
        
        return Determinante(self, rep, sust, repsust=repsust).valor
                           
    def diagonalizaS(self, espectro, rep=False):
        """Diagonaliza por semejanza (véase el texto de ayuda de la clase DiagonalizaS)"""
        # El método parte de los autovalores, así que no admite reglas de sustitución (hasta la
        # versión 0.5.62 tenía los argumentos sust y repsust): si la matriz tiene un parámetro,
        # o se sustituye antes (A.subs) o se indican los autovalores en función de él.
        sust = sustd = []
        D            = Matrix(self).copy().subs(sust)
        # Dd es la matriz que se muestra en el desarrollo. El cálculo se hace con D.
        Dd           = Matrix(self).copy().subs(sustd)
        if isinstance(espectro, list):   # si no lo es, lo dicen las comprobaciones
            espectrod = [sympy.S(l).subs(sustd) for l in espectro]
            espectro  = [sympy.S(l).subs(sust) for l in espectro]
        
        def no_son_autovalores(A, L):
            return [l for l in L if (A-l*I(A.n)).es_invertible()]
        
        def espectro_correcto(A, L):
            x = sympy.Dummy('x')      # una variable que no puede coincidir con ningún símbolo de la matriz
            monomio = lambda l,x: l-x
            p = (A-x*I(A.n)).det()
            for l in L:
                p, r = sympy.div(p, monomio(l,x), domain ='QQ')    
            return False if p!=1 or r!=0 else True
        
        if not D.es_cuadrada():
            raise ValueError(error_no_cuadrada(D))
        
        if not isinstance(espectro, list):
            raise ValueError(texto_de_salida('espectro_no_es_lista'))
        
        no_son = no_son_autovalores(D, espectro)
        if no_son:
            raise ValueError(texto_de_salida('no_autovalores').format(no_son))
            
        if not len(espectro)==D.n:
            raise ValueError(texto_de_salida('espectro_mal_tamano'))
        
        if not espectro_correcto(D, espectro):
            raise ValueError(texto_de_salida('espectro_incorrecto'))
        
        S            = I(D.n)
        Tex          = latex( Dd.apila(S,1) )
        pasosPrevios = [[],[]]
        selecc       = list(range(1, D.n+1))
    
        for landa, landad in zip(espectro, espectrod):
            m = selecc.pop()
            
            D  = (D-(landa*I(D.n))).subs(sust)
            Dd = (Dd-(landad*I(D.n))).subs(sustd)
            Tex += r'\xrightarrow[\boxed{' + latex(landad) + r'\mathbf{I}}]{(-)}' + latex((Dd.apila(S,1)).subs(sustd))
            
            # eliminamos elementos superiores de la columna con elim de izda a dcha
            TrCol = filtradopasos((slice(None,m)|D|slice(None,m)).elim(20).pasos[1])
            
            if T(TrCol):
                Tex             = rprElim( Dd.apila(S,1),  [[], TrCol], Tex, sustd) if TrCol else Tex
                D               = (D & T(TrCol)).subs(sust)
                Dd              = (Dd & T(TrCol)).subs(sustd)
                S               = (S & T(TrCol)).subs(sust)
                pasosPrevios[1] = pasosPrevios[1] + TrCol
                
                TrFilas         = [ T( [op.Tinversa().espejo() for op in TrCol[::-1]] ) ]
                
                Tex             = rprElim( Dd.apila(S,1), [TrFilas, []], Tex, sustd) if TrCol else Tex
                D               = (T(TrFilas) & D).subs(sust)
                Dd              = (T(TrFilas) & Dd).subs(sustd)
                pasosPrevios[0] = TrFilas + pasosPrevios[0]
            
            
            if m < D.n: # eliminamos elementos inferiores de la columna con los pivotes de la diagonal
                for i,_ in enumerate(slice(m+1,None)|D|m, m+1):
                    TrCol = filtradopasos([ T([(-fracc(i|D|m, i|D|i), i, m)]) ]) if i|D|i else [T([])]
                    
                    if T(TrCol):
                        Tex             = rprElim( Dd.apila(S,1),  [[], TrCol], Tex, sustd) if TrCol else Tex
                        D               = (D & T(TrCol)).subs(sust)
                        Dd              = (Dd & T(TrCol)).subs(sustd)
                        S               = (S & T(TrCol)).subs(sust)
                        pasosPrevios[1] = pasosPrevios[1] + TrCol
                        
                        TrFilas         = [ T( [op.Tinversa().espejo() for op in TrCol[::-1]] ) ]
                        
                        Tex             = rprElim( Dd.apila(S,1), [TrFilas, []], Tex, sustd) if TrCol else Tex
                        D               = (T(TrFilas) & D).subs(sust)
                        Dd              = (T(TrFilas) & Dd).subs(sustd)
                        pasosPrevios[0] = TrFilas + pasosPrevios[0]
                         
            
            D  = (D+(landa*I(D.n))).subs(sust)
            Dd = (Dd+(landad*I(D.n))).subs(sustd)
            Tex += r'\xrightarrow[\boxed{' + latex(landad) + r'\mathbf{I}}]{(+)}' + latex((Dd.apila(S,1)).subs(sustd))
            
                        
        if rep: muestra_tex(Tex)
        D.espectro = espectro[::-1]
        D.tex = Tex
        D.S   = S
        D.pasos = [[op.Tinversa().espejo() for op in pasosPrevios[1][::-1]], pasosPrevios[1]]
        D.TrF = T(D.pasos[0])
        D.TrC = T(D.pasos[1])
        return D
        
    def diagonalizaC(self, rep=False, sust=[], variante=0, repsust=False, flechas='juntas'):
        """Diagonaliza por congruencia (véase el texto de ayuda de la clase DiagonalizaC)"""
        
        def BuscaPrimerNoNuloEnLaDiagonal(self, i=1):
            """Indica el índice de la primera componente no nula de la diagonal
            desde la posición i en adelante. Si son todas nulas devuelve 0
        
            """
            
            d = (slice(i,None)|self|slice(i,None)).diag().sis()
            return next((pos for pos, x in enumerate(d) if not es_cero(x)), -i) + i
        
        if variante not in {0,1}:
            raise ValueError('La variante debe ser 0 o 1')
        if flechas not in ('juntas', 'separadas', 'con_identidad'):
            raise ValueError(texto_de_salida('flechas_no_validas').format("'juntas', 'separadas' o 'con_identidad'"))
        
        D            = Matrix(self).copy().subs(sust)
        
        if not D.es_simetrica():
            raise ValueError('La matriz no es simétrica')
         
        pasosPrevios = [ [], [] ]
        
        for i in range(1, D.n):
            p = BuscaPrimerNoNuloEnLaDiagonal(D, i)
            j = [k for k,col in enumerate(D|slice(i,None),i) if (not es_cero(i|col) and es_cero(k|col))]
            
            if es_cero(i|D|i):
                if p:
                    Tr = T( {i, p} )
                    p = i
                    
                    pasos = [ filtradopasos([~Tr]), filtradopasos([Tr]) ]
                    pasosPrevios[0] = pasos[0] + pasosPrevios[0]
                    pasosPrevios[1] = pasosPrevios[1] + pasos[1]
                    D = (T(pasos[0]) & D & T(pasos[1])).subs(sust)
                    
                elif j:
                    Tr = T( (1, j[0], i) )
                    p = i
                    
                    pasos = [ filtradopasos([~Tr]), filtradopasos([Tr]) ]
                    pasosPrevios[0] = pasos[0] + pasosPrevios[0]
                    pasosPrevios[1] = pasosPrevios[1] + pasos[1]
                    D = (T(pasos[0]) & D & T(pasos[1])).subs(sust)
                    
            if p:
                Tr = T(((i,)|D).elim(variante).pasos[1]) 
                
                pasos = [ filtradopasos([~Tr]), filtradopasos([Tr]) ]
                pasosPrevios[0] = pasos[0] + pasosPrevios[0]
                pasosPrevios[1] = pasosPrevios[1] + pasos[1]
                D = (T(pasos[0]) & D & T(pasos[1])).subs(sust)
                
               
        D.pasos     = pasosPrevios
        # el desarrollo se escribe con los símbolos, salvo que se pida repsust
        con_valores = repsust or not sust
        inicial     = Matrix(self).subs(sust) if con_valores else Matrix(self)
        if flechas == 'con_identidad':
            inicial = inicial.apila(I(self.n), 1)
        escribe     = rprElimCF if flechas == 'separadas' else rprElimFyC
        D.tex       = escribe(inicial, D.pasos, [], sust if con_valores else [])
        D.TrF       = filtradopasos(T(D.pasos[0]))
        D.TrC       = filtradopasos(T(D.pasos[1]))
        D.B         = I(self.n) & D.TrC
        
        if rep: 
            muestra_tex(D.tex)
    
        return D   
        
    
    def diagonalizaO(self, espectro):
        """Diagonaliza ortogonalmente (véase el texto de ayuda de la clase DiagonalizaO)"""
        sust = []      # como diagonalizaS, parte de los autovalores y no admite reglas de sustitución
        D            = Matrix(self).copy().subs(sust)
        
        if not D.es_simetrica():
            raise ValueError('La matriz no es simétrica')
        
        
        def no_son_autovalores(A, L):
            return [l for l in L if (A-l*I(A.n)).es_invertible()]
        
        def espectro_correcto(A, L):
            x = sympy.Dummy('x')      # una variable que no puede coincidir con ningún símbolo de la matriz
            monomio = lambda l,x: l-x
            p = (A-x*I(A.n)).det()
            for l in L:
                p, r = sympy.div(p, monomio(l,x), domain ='QQ')    
            return False if p!=1 or r!=0 else True
        
        if not D.es_cuadrada():
            raise ValueError(error_no_cuadrada(D))
        
        if not isinstance(espectro, list):
            raise ValueError(texto_de_salida('espectro_no_es_lista'))
        
        no_son = no_son_autovalores(D, espectro)
        if no_son:
            raise ValueError(texto_de_salida('no_autovalores').format(no_son))
            
        if not len(espectro)==D.n:
            raise ValueError(texto_de_salida('espectro_mal_tamano'))
        
        if not espectro_correcto(D, espectro):
            raise ValueError(texto_de_salida('espectro_incorrecto'))
        
        
        def BaseOrtNor(q):
            "Crea una base ortonormal cuyo último vector es 'q'"
            if not isinstance(q,Vector): raise ValueError('El argumento debe ser un Vector')
            M = Matrix([q]).concatena(I(q.n)).GS()
            l = M.indices_no_nulos()
            l = l[1:len(l)]+[l[0]]
            return (M|l).normalizada()
        
        
        espectro     = [sympy.S(l).subs(sust) for l in espectro]    
        S            = I(D.n)
        selecc       = list(range(1,D.n+1))
    
        for l in espectro:
            D       = (D - l*I(D.n)).subs(sust)
            k       = len(selecc)
            nmenosk = (D.n)-k
            m       = selecc.pop()
            TrCol   = filtradopasos((slice(None,m)|D|slice(None,m)).elim(20, False, sust).pasos[1])
            D       = (D + l*I(D.n)).subs(sust)
            
            
            q = ( (I(k) & T(TrCol)).subs(sust) )|0
            q = q.normalizado()
            
            Q = BaseOrtNor(q).concatena(M0(k,nmenosk)).apila( \
                    M0(nmenosk,k).concatena(I(nmenosk)))  if nmenosk else BaseOrtNor(q)
                
            S = (S*Q).subs(sust)
            D = (~Q*D*Q).subs(sust)
    
        D.Q = S
        D.espectro = espectro[::-1]
        return D
    
    
    def __repr__(self):
        """ Muestra una Matrix en su representación Python repr """
        return 'Matrix(' + repr(self.lista) + ')'
                               

class M0(Matrix):
    """Matriz nula de orden m por n (cuadrada de orden m si no se da n): M0(2, 3)

    Ejemplos:
    >>> M0(2, 3)
    Matrix([Vector([0, 0]), Vector([0, 0]), Vector([0, 0])])
    >>> M0(2) == M0(2, 2)
    True
    """
    def __init__(self, m, n=None):
        """ Inicializa una matriz nula de orden m por n """
        n = m if n is None else n

        super().__init__( [V0(m)]*n )
        self.__class__ = Matrix

class M1(Matrix):
    """Matriz de unos de orden m por n (cuadrada de orden m si no se da n): M1(2, 3)

    Ejemplos:
    >>> M1(2, 3)
    Matrix([Vector([1, 1]), Vector([1, 1]), Vector([1, 1])])
    >>> M1(2) == M1(2, 2)
    True
    """
    def __init__(self, m, n=None):
        """ Inicializa una matriz de unos de orden m por n """
        n = m if n is None else n

        super().__init__( [V1(m)]*n )
        self.__class__ = Matrix

class I(Matrix):
    """Matriz identidad de orden n: I(3)

    Ejemplos:
    >>> I(2)
    Matrix([Vector([1, 0]), Vector([0, 1])])
    >>> I(3)|2      # la segunda columna de la identidad de orden 3
    Vector([0, 1, 0])
    """
    def __init__(self, n):
        """ Inicializa la matriz identidad de tamaño n """
        super().__init__([[(i==j)*1 for i in range(n)] for j in range(n)])
        self.__class__ = Matrix

class SistemaSimbol(BlockV):
    """Sistema que se escribe con un símbolo (uso interno de VectorSimbol y MatrixSimbol)"""
    def __init__(self, arg, char=' ', rpr='columna'):
        """Inicializa un Sistema Simbólico con una lista, tupla o Sistema"""
        self.sistema = arg if isinstance(arg, Sistema) else Sistema(CreaLista(arg))
        letra, simbolo = self._simbolos(char)        
        self.lista   = [self.sistema, simbolo, letra]
        
        self.n = len(self.sistema)
        self.corteSistema = set()
        self.rpr = rpr
                            
    def _simbolos(self, char):
        """Uso interno: el símbolo con que se escribe (y su versión LaTeX); el 0 si el sistema es nulo"""
        letra = sympy.Symbol('0', zero=True) if self.es_nulo() else sympy.Symbol(char.upper())
        simbolo_latex = sympy.Symbol(r'\mathsf{0}', zero=True) if self.es_nulo() else  sympy.Symbol(r'\mathsf{'+str(letra)+'}')
        self._registra(letra, simbolo_latex)
        return letra, simbolo_latex
    
    def es_nulo(self, sust=[]):
        """Indica si es cierto que el sistema simbólico es nulo"""
        return CreaSistema(self.sistema).es_nulo(sust)
    
    def copy(self):
        """ Genera una copia de un SistemaSimbol """
        copia = type(self).__new__(type(self))
        copia.__dict__.update(self.__dict__)
        copia.lista        = list(self.lista)
        copia.corteSistema = set(self.corteSistema)
        return copia

    _orden = {}     # nombre de cada símbolo -> orden en que se creó (el más reciente, al final)

    @property
    def sistema(self):
        """El sistema al que representa el símbolo (tras operar, el resultado de la operación)"""
        return self.lista[0] if 'lista' in self.__dict__ else self._sistema

    @sistema.setter
    def sistema(self, valor):
        self._sistema = valor

    @staticmethod
    def _registra(*simbolos):
        """Uso interno: anota el orden de creación de los símbolos con nombre (no el del nulo)"""
        for simbolo in simbolos:
            if not simbolo.is_zero:
                SistemaSimbol._orden[simbolo.name] = max(SistemaSimbol._orden.values(), default=0) + 1

    @staticmethod
    def _combinacion(expresion):
        """Uso interno: (coeficientes, símbolos con nombre) de la combinación lineal, en el
        orden en que se crearon los símbolos; None si la expresión no es una combinación
        lineal de ellos (entonces se escribe como la escribe SymPy)"""
        expresion = sympy.expand(expresion)
        orden     = SistemaSimbol._orden
        simbolos  = sorted((x for x in expresion.free_symbols if x.name in orden), key=lambda x: orden[x.name])
        coefs     = [sympy.factor(expresion.coeff(x)) for x in simbolos]
        if not simbolos or sympy.expand(expresion - sum(c*x for c, x in zip(coefs, simbolos))) != 0:
            return None
        return coefs, [x.name for x in simbolos]

    def _nombre(self):
        """Uso interno: el nombre como texto, con los sumandos en el orden de la base y el coeficiente delante"""
        combinacion = self._combinacion(self.lista[2])
        return combinacion_texto(*combinacion) if combinacion else str(self.lista[2])

    def __str__(self):
        """ Muestra un SistemaSimbol en su representación python """
        return self._nombre()

    def __repr__(self):
        """ Muestra un SistemaSimbol en su representación python """
        return type(self).__name__ + '(' + repr(self.lista[0]) + ', "' + self._nombre() + '")'

    def latex(self):
        """Código LaTeX del nombre: la combinación lineal de los símbolos, en
        el orden en que se crearon y con el coeficiente delante"""
        combinacion = self._combinacion(self.lista[1])
        return combinacion_tex(*combinacion) if combinacion else latex(self.lista[1])

    def _repr_latex_(self):
        """ Representación para el entorno jupyter en Emacs """
        return '$'+self.latex()+'$'
    
    def _repr_html_(self):
        """ Construye la representación para el entorno jupyter notebook """
        return html(self.latex())

    def elim(self, variante=0, rep=False, sust=[], repsust=False):
        """Eliminación del sistema al que representa el símbolo (véase help(Sistema.elim))"""
        return self.sistema.elim(variante, rep, sust, repsust)
    
class MatrixSimbol(SistemaSimbol):
    """Matrix que se escribe con una letra: lleva la matriz y su nombre

    Al sumar, restar o multiplicar por un número se opera a la vez con la
    matriz y con el nombre (no está definido el producto de dos
    MatrixSimbol). Sirve para escribir con letras una matriz por bloques.

    >>> A = MatrixSimbol(Matrix([[1,1],[1,1]]), 'A');  D = MatrixSimbol(I(2), 'D')
    >>> A + 2*D
    MatrixSimbol(Matrix([Vector([3, 1]), Vector([1, 3])]), "A + 2*D")
    >>> A - A
    MatrixSimbol(Matrix([Vector([0, 0]), Vector([0, 0])]), "0")
    """
    def __init__(self, arg, char=' ', rpr='columna'):
        self.sistema = arg if isinstance(arg, Matrix) else BlockM(CreaLista(arg))
        letra, simbolo = self._simbolos(char)        
        self.lista   = [self.sistema, simbolo, letra]
        
        self.n = len(self.sistema)
        self.corteSistema = set()
        self.rpr = rpr
                            
    def _simbolos(self, char):
        """Uso interno: el símbolo con que se escribe (y su versión LaTeX); el 0 si el sistema es nulo"""
        letra = sympy.Symbol('0', zero=True) if self.es_nulo() else sympy.Symbol(char.upper())
        simbolo_latex = sympy.Symbol(r'\boldsymbol{\mathsf{0}}', zero=True) if self.es_nulo() else  sympy.Symbol(r'\boldsymbol{\mathsf{'+str(letra)+'}}')
        self._registra(letra, simbolo_latex)
        return letra, simbolo_latex
    
    
class VectorSimbol(SistemaSimbol):
    r"""Vector que se escribe con una letra: lleva sus coordenadas y su nombre

    VectorSimbol(coordenadas, 'u') es un vector u del que se conocen las
    coordenadas respecto de una base; los de la propia base son
    VectorSimbol(I(3)|1, 'u'), VectorSimbol(I(3)|2, 'v'), etc. Al sumar,
    restar o multiplicar por un número se opera a la vez con las
    coordenadas y con el nombre, de modo que un Sistema de estos vectores
    se escalona como uno de números y el desarrollo se escribe con letras.

    >>> u = VectorSimbol(I(3)|1, 'u');  v = VectorSimbol(I(3)|2, 'v')
    >>> 2*v + u                    # se escribe en el orden en que se crearon u y v
    VectorSimbol(Vector([1, 2, 0]), "u + 2*v")
    >>> print(latex(2*v + u))
    \boldsymbol{u} + 2 \boldsymbol{v}
    >>> # ¿Son u+v, u-v y 2u linealmente independientes? Uno se anula
    >>> Sistema([u + v, u - v, 2*u]).K()
    Sistema([VectorSimbol(Vector([1, 1, 0]), "u + v"); VectorSimbol(Vector([0, -2, 0]), "-2*v"); VectorSimbol(Vector([0, 0, 0]), "0");])
    """
    def __init__(self, arg, char=' ', rpr='columna'):
        self.sistema = arg if isinstance(arg, Vector) else BlockV(CreaLista(arg))
        letra, simbolo = self._simbolos(char)
        self.lista   = [self.sistema, simbolo, letra]
        
        self.n = len(self.sistema)
        self.corteSistema = set()
        self.rpr = rpr
                            
    def _simbolos(self, char):
        """Uso interno: el símbolo con que se escribe (y su versión LaTeX); el 0 si el sistema es nulo"""
        letra = sympy.Symbol('0', zero=True) if self.es_nulo() else sympy.Symbol(char.lower())
        simbolo_latex = sympy.Symbol(r'\boldsymbol{0}', zero=True) if self.es_nulo() else  sympy.Symbol(r'\boldsymbol{'+str(letra)+'}')
        self._registra(letra, simbolo_latex)
        return letra, simbolo_latex

    

RistraTypes = (tuple, list, Sistema)
es_ristra  = lambda x: isinstance(x, RistraTypes) 

def es_ristra_de_numeros(arg):
    """Uso interno: indica si arg es una ristra y todos sus elementos son números"""
    return all( [es_numero(elemento) for elemento in arg] ) if es_ristra(arg) else None



class T:
    """Transformación elemental, o secuencia de transformaciones elementales
    
    Se escribe con la abreviatura de cada transformación:
    
        T( (8,2,3) )  suma 8 veces el elemento 2 al elemento 3 (Tipo I)
        T( (5,1) )    multiplica por 5 el elemento 1 (Tipo II)
        T( {1,3} )    intercambia los elementos 1 y 3
    
    y, para una secuencia, con la lista de las abreviaturas. La
    transformación se aplica con &: a la derecha de una matriz, A & T(...),
    actúa sobre sus columnas; a la izquierda, T(...) & A, sobre sus filas
    (en los dos casos se modifica la propia matriz: para conservarla se
    transforma una copia, Matrix(A) & T(...)). Entre dos T, & las compone.
    Con el exponente -1 se obtiene la secuencia que deshace los cambios, y
    con el método espejo(), la transformación espejo.
    
    T guarda en su atributo 'abreviaturas' la lista de las abreviaturas.
    
    Una T (transformación elemental) se puede instanciar indicando las
    operaciones mediante un número arbitrario de
    
     1. abreviaturas(set): {índice, índice}. Abrev. de un intercambio
                           entre los elementos correspondientes a dichos
                           índices
    
                  (tuple): (escalar, índice). Abrev. transf. Tipo II que
                           multiplica el elemento correspondiente al
                           índice por el escalar
    
                           (escalar, índice1, índice2). Abrev.
                           transformación Tipo I que suma al elemento
                           correspondiente al índice2 el elemento
                           correspondiente al índice1 multiplicado por
                           el escalar
    
     2. transf. Elems.(T): Genera otra T cuyo atributo .abreviaturas es
                           una copia del atributo .abreviaturas de la
                           transformación dada
    
     3.      listas(list): Con cualesquiera de los anteriores objetos o
                           con sublistas formadas con los anteriores
                           objetos. Genera una T cuyo atributo
                           .abreviaturas es una concatenación de todas las
                           abreviaturas
    
    
    Atributos:
    
       abreviaturas (list): lista con las abreviaturas de todas las
                           transformaciones
    
                rpr (str): Si rpr='v' (valor por defecto) se muestra la
                           lista de abreviaturas en vertical. Con cualquier
                           otro valor se muestran en horizontal.
    
    Ejemplos:
    >>> # Intercambio entre elementos
    >>> T( {1,2} )
    T([{1, 2}])
    
    >>> # Transformación Tipo II (multiplica por 5 el segundo elemento)
    >>> T( (5,2) )
    T([(5, 2)])
    
    >>> # Transformación Tipo I (resta el tercer elemento al primero)
    >>> T( (-1,3,1) )
    T([(-1, 3, 1)])
    
    >>> # Secuencia de las tres transformaciones anteriores
    >>> T( [{1,2}, (5,2), (-1,3,1)] )
    T([{1, 2}, (5, 2), (-1, 3, 1)])
    
    >>> # T de una T
    >>> T( T( (5,2) ) )
    T([(5, 2)])
    
    >>> # T de una lista de T's
    >>> T( [T([(-8, 2), (2, 1, 2)]), T([(-8, 3), (3, 1, 3)]) ] )
    T([(-8, 2), (2, 1, 2), (-8, 3), (3, 1, 3)])
    
    """
    
    def __init__(self, *args, rpr='v'):
        """Inicializa una transformación elemental"""
        
        def verificacion(abrv):
            if isinstance(abrv,tuple) and (len(abrv) == 2) and abrv[0]==0:
                raise ValueError(texto_de_salida('no_es_transformacion').format('(0, i)'))
            if isinstance(abrv,tuple) and (len(abrv) == 3) and (abrv[1] == abrv[2]):
                raise ValueError(texto_de_salida('no_es_transformacion').format('(a, i, i)'))
            if isinstance(abrv,set) and len(abrv)>2:
                raise ValueError(texto_de_salida('no_es_intercambio'))
            if isinstance(abrv,tuple) and len(abrv) not in (2, 3):
                raise ValueError(texto_de_salida('abreviatura_no_valida').format(abrv))
            
        
        def simplificacionSimbolica(arg):
            if isinstance(arg,tuple) and (len(arg) == 2):
                return (sympy.factor(racional(arg[0])), arg[1],)
            elif isinstance(arg,tuple) and (len(arg) == 3):
                return (sympy.factor(racional(arg[0])), arg[1], arg[2],)
            else:
                return arg
        
        def CreaListaAbreviaturas(arg):
            if isinstance(arg, (tuple, set)):
                verificacion(arg)
                arg = simplificacionSimbolica(arg)
                return [arg]
            if isinstance(arg, list):
                return [abrv for item in arg for abrv in CreaListaAbreviaturas(item)]
            if isinstance(arg, T):
                return CreaListaAbreviaturas(arg.abreviaturas) 
            raise ValueError(texto_de_salida('abreviatura_no_valida').format(arg))
        
        def concatenaTodasLasAbreviaturasDeLos(args):
            if len(args) in (2, 3) and all(es_numero(a) or isinstance(a, sympy.Basic) for a in args):
                # T(2,1,3) en lugar de T((2,1,3)): falta el paréntesis de la tupla
                raise ValueError(texto_de_salida('tupla_sin_parentesis').format(', '.join(str(a) for a in args)))
            return [abrv for item in args for abrv in CreaListaAbreviaturas(item)]
        
        self.abreviaturas = concatenaTodasLasAbreviaturasDeLos(args)
        self.rpr          = rpr
    
    
    def __and__(self, other):
        """Composición de transformaciones elementales (o transformación de las filas)
        
        Crea una T con una lista de abreviaturas de transformaciones elementales
        (o llama al método que modifica las filas de una Matrix)
        
        Parámetros:
            (T): Crea la abreviatura de la composición de transformaciones, es
                 decir, una lista de abreviaturas
            (Matrix): Llama al método de la clase Matrix que modifica sus filas
        
        Ejemplos:
        >>> # Composición de dos Transformaciones elementales
        >>> T( {1, 2} ) & T( (2, 4) )
        T([{1, 2}, (2, 4)])
        
        >>> # Composición de dos Transformaciones elementales
        >>> T( {1, 2} ) & T( [(2, 4), (2, 1), {3, 1}] )
        T([{1, 2}, (2, 4), (2, 1), {1, 3}])
        
        >>> # Transformación de las filas de una Matrix
        >>> # Multiplica por 4 la segunda fila y luego intercambia las dos primeras filas
        >>> T( [{1,2}, (4,2)] ) & Matrix([[1,2],[3,4]])
        Matrix([Vector([12, 1]), Vector([16, 2])])
        
        """        
        
        if isinstance(other, T):
            return T(self.abreviaturas+other.abreviaturas, rpr=self.rpr)
    
        if isinstance(other, Sistema):
            return other.__rand__(self)
    
        if isinstance(other, (set, tuple, list)):
            raise TypeError(texto_de_salida('falta_la_T').format(other))
        raise TypeError(texto_de_salida('T_con_otro_objeto').format(type(other).__name__))
    
    
    def __invert__(self):
        """Transpone la lista de abreviaturas (invierte su orden)"""
        return T( list(reversed(self.abreviaturas)), rpr=self.rpr) if isinstance(self.abreviaturas, list) else self
        
    
    def Tinversa(self):
        """Inversa de la transformación elemental (o de la sucesión de transformaciones)
    
        Es la sucesión de las inversas de cada transformación, en orden
        contrario. t.Tinversa() es lo mismo que t**-1.
    
        Ejemplos:
        >>> t = T([(3,2), (5,2,3), {1,2}])
        >>> t.Tinversa()
        T([{1, 2}, (-5, 2, 3), (1/3, 2)])
        >>> A = Matrix([[1,2,3],[4,5,6]])
        >>> Matrix(A) & t & t.Tinversa() == A
        True
        """
        operaciones = [                      abrv     if isinstance(abrv,set) else \
                        ( -abrv[0], abrv[1], abrv[2]) if len(abrv)==3         else \
                        (fracc(1,abrv[0]),   abrv[1])   for abrv in CreaLista(self.abreviaturas) ]
    
        return ~T( operaciones, rpr=self.rpr)
    
    
    def __pow__(self,n):
        """Calcula potencias de una T (incluida la inversa)"""
        
        def Tinversa(self):
            """Inversa de la transformación elemental (o de la sucesión de transformaciones)
        
            Es la sucesión de las inversas de cada transformación, en orden
            contrario. t.Tinversa() es lo mismo que t**-1.
        
            Ejemplos:
            >>> t = T([(3,2), (5,2,3), {1,2}])
            >>> t.Tinversa()
            T([{1, 2}, (-5, 2, 3), (1/3, 2)])
            >>> A = Matrix([[1,2,3],[4,5,6]])
            >>> Matrix(A) & t & t.Tinversa() == A
            True
            """
            operaciones = [                      abrv     if isinstance(abrv,set) else \
                            ( -abrv[0], abrv[1], abrv[2]) if len(abrv)==3         else \
                            (fracc(1,abrv[0]),   abrv[1])   for abrv in CreaLista(self.abreviaturas) ]
        
            return ~T( operaciones, rpr=self.rpr)
            
        n = enteros_de_python(n)
        if not isinstance(n,int) or isinstance(n,bool):
            raise ValueError('La potencia no es un entero')
    
        potencia = lambda T, n: T if n==1 else T & potencia(T, n-1)
        TransformacionElemental = potencia(self,abs(n)) if n!=0  else  T({1})
        
        return TransformacionElemental if n>0 else Tinversa(TransformacionElemental)
            
    def espejo(self):
        """Transformación espejo: la misma secuencia con los dos índices de cada transformación Tipo I intercambiados
    
        Las transformaciones Tipo II y los intercambios quedan igual, y el
        orden no cambia. Aplicar a las filas de la identidad la espejo de t
        da lo mismo que aplicar t a sus columnas (lección 4 del libro).
    
        >>> T([(2,1,3),(5,2)]).espejo()
        T([(2, 3, 1), (5, 2)])
        >>> t = T([(2,1,3),(5,2)])
        >>> t.espejo() & I(3) == I(3) & t
        True
        """
        return T([ (abrv[0], abrv[2], abrv[1]) if len(abrv)==3 else abrv for abrv in CreaLista(self.abreviaturas)], rpr=self.rpr)
        
    
    def subs(self, sust=[]):
        '''Sustitución simbólica en transformaciones elementales
    
        Solo se sustituye en los coeficientes; los índices no cambian.
    
        >>> a = sympy.symbols('a')
        >>> T([(a,1), (2*a,1,2), {1,2}]).subs([(a,3)])
        T([(3, 1), (6, 1, 2), {1, 2}])
        '''
        
        def sustitucion(operacion, regla_de_sustitucion):
            if isinstance(operacion, tuple):
                # solo se sustituye en el coeficiente: los índices son números enteros
                return (sympy.S(operacion[0]).subs(lista_de_reglas(regla_de_sustitucion)),) + tuple(operacion[1:])
            elif isinstance(operacion, set):
                return set(operacion)
            elif isinstance(operacion, list):
                return [sustitucion(item, regla_de_sustitucion) for item in operacion] 
            elif isinstance(operacion, T):
                return operacion.subs(lista_de_reglas(regla_de_sustitucion)) 
            
        return T([sustitucion(operacion, sust) for operacion in self.abreviaturas], rpr=self.rpr)
    
    def con_coeficientes(self, funcion):
        """Aplica la función al coeficiente de cada transformación elemental
    
        Solo cambia el número que multiplica (el primer elemento de las
        abreviaturas de Tipo I y de Tipo II); los índices y los
        intercambios quedan como están. Modifica la T y la devuelve.
        """
        def nueva(abrv):
            if isinstance(abrv, tuple) and len(abrv) in (2, 3):
                return (funcion(abrv[0]),) + tuple(abrv[1:])
            elif isinstance(abrv, list):
                return [nueva(item) for item in abrv]
            elif isinstance(abrv, T):
                return abrv.con_coeficientes(funcion)
            else:
                return abrv
    
        self.abreviaturas = [nueva(abrv) for abrv in self.abreviaturas]
        return self
    
    def simplify(self):
        """Simplifica los coeficientes de la transformación elemental
    
        >>> a = sympy.symbols('a')
        >>> T([{1, 2}, (a*(a + 1) - a, 2)]).simplify()
        T([{1, 2}, (a**2, 2)])
        """
        return self.con_coeficientes(simplify)
    
    def factor(self):
        """Factoriza los coeficientes de la transformación elemental
    
        >>> a = sympy.symbols('a')
        >>> T([{1, 2}, (a**2 - 1, 2)]).factor()
        T([{1, 2}, ((a - 1)*(a + 1), 2)])
        """
        return self.con_coeficientes(factor)
    
    def expand(self):
        """Desarrolla los coeficientes de la transformación elemental
    
        >>> a = sympy.symbols('a')
        >>> T([{1, 2}, ((a - 1)*(a + 1), 2, 1)]).expand()
        T([{1, 2}, (a**2 - 1, 2, 1)])
        """
        return self.con_coeficientes(expand)
    
    
    def __getitem__(self,i):
        """ Devuelve la transformación de índice i (contando desde 0) """
        return T(self.abreviaturas[i])
    
    def __setitem__(self,i,value):
        """ Modifica la transformación de índice i (contando desde 0) """
        self.abreviaturas[i]=value
            
    def __len__(self):
        """Número de transformaciones (de abreviaturas) de T """
        return len(self.abreviaturas)
    
    
    def __eq__(self, other):
        """Indica si es cierto que dos Transformaciones elementales son iguales"""
        return isinstance(other, T) and self.abreviaturas == other.abreviaturas
    
    
    def __repr__(self):
        """ Muestra T en su representación Python """
        return 'T(' + repr(self.abreviaturas) + ')'
    
    def _repr_html_(self):
        """ Construye la representación para el entorno Jupyter Notebook """
        return html(self.latex())
    
    def latex(self):
        """ Construye el comando LaTeX para representar una Trans. Elem. """
        def simbolo(t):
            """Escribe el símbolo que denota una transformación elemental particular"""
            if isinstance(t,(set,sympy.sets.sets.FiniteSet)):
                return '\\left[\\mathbf{' + latex(list(t)[0]) + \
                  '}\\rightleftharpoons\\mathbf{' + latex(list(t)[-1]) + '}\\right]'
            if isinstance(t,(tuple, sympy.core.containers.Tuple)) and len(t) == 2:
                return '\\left[\\left(' + \
                  latex(t[0]) + '\\right)\\mathbf{'+ latex(t[1]) + '}\\right]'
            if isinstance(t,(tuple, sympy.core.containers.Tuple)) and len(t) == 3:
                return '\\left[\\left(' + latex(t[0]) + '\\right)\\mathbf{' + \
                  latex(t[1]) + '}' + '+\\mathbf{' + latex(t[2]) + '} \\right]'    
    
        if isinstance(self.abreviaturas, (set, tuple) ):
            return '\\underset{' + simbolo(self.abreviaturas) + '}{\\pmb{\\tau}}'
    
        elif self.abreviaturas == []:
            return ' '
    
        elif isinstance(self.abreviaturas, list) and self.rpr=='v':
            return '\\underset{\\begin{subarray}{c} ' + \
                  '\\\\'.join([simbolo(i) for i in self.abreviaturas])  + \
                  '\\end{subarray}}{\\pmb{\\tau}}'
    
        elif isinstance(self.abreviaturas, list):
            return '\\underset{' + \
                   '}{\\pmb{\\tau}}\\underset{'.join([simbolo(i) for i in self.abreviaturas]) + \
                   '}{\\pmb{\\tau}}'
                  



class SubEspacio:
    """Subespacio de Rn: el generado por un Sistema de vectores, o el espacio nulo de una Matrix

    SubEspacio(S), con un Sistema S de vectores, es el conjunto de las
    combinaciones lineales de los vectores de S. SubEspacio(M), con una
    Matrix M, es el conjunto de las soluciones de M x = 0 (el espacio nulo
    de M), y no el espacio generado por sus columnas: para este, use
    SubEspacio(M.sis()) o M.span().

    Parámetros:
        data (Sistema o Matrix): sistema generador; o matriz de coeficientes
            de unas ecuaciones cartesianas
        sust (list): reglas de sustitución de variables simbólicas
        Rn (int o par): número de componentes de los vectores; solo hace
            falta si data es un Sistema vacío. Con matrices es el par
            (filas, columnas); indicado junto con una Matrix de
            coeficientes, las soluciones se leen como matrices de ese orden

    El Sistema puede ser también de matrices del mismo orden (subespacio
    de matrices) o de polinomios; los polinomios pueden ser de distinto
    grado: se trabaja en el espacio de los de grado menor o igual que el
    mayor de ellos.

    Atributos:
        dim (int): dimensión
        Rn (int o par): número de componentes de sus vectores; en un
            subespacio de matrices, el par (filas, columnas); en uno de
            polinomios, el número de coeficientes
        base (Sistema): una base. Si se creó con un Sistema, son los
            vectores de ese sistema que ocupan las posiciones de las
            columnas no nulas de la forma pre-escalonada que da la
            eliminación de izquierda a derecha. Es un Sistema
            vacío si la dimensión es cero
        sgen (Sistema): sistema generador (la base; o el vector nulo si la
            dimensión es cero)
        cart (Matrix): matriz de coeficientes de unas ecuaciones cartesianas

    Operaciones (S y R son subespacios):
        v in S             indica si el vector v pertenece a S
        S == R, S != R     indica si son (o no son) el mismo subespacio
        S.contenido_en(R)  indica si S es un subconjunto de R
        S + R              suma
        S & R              intersección
        ~S                 complemento ortogonal
        S.EcParametricas(), S.EcCartesianas(), S.EcDespejadas()
                           código LaTeX de las ecuaciones

    Ejemplos:
    >>> # Subespacio generado por tres vectores (el tercero es la suma de los otros)
    >>> S = SubEspacio( Sistema([Vector([1,0,1]), Vector([1,1,0]), Vector([2,1,1])]) )
    >>> S.dim, S.base
    (2, Sistema([Vector([1, 0, 1]); Vector([1, 1, 0]);]))
    >>> S.cart
    Matrix([Vector([-1]), Vector([1]), Vector([1])])
    >>> Vector([3,1,2]) in S, Vector([1,1,1]) in S
    (True, False)

    >>> # Con una Matrix: el conjunto de soluciones de M x = 0
    >>> M = Matrix([[1,1,1]])
    >>> SubEspacio(M).base
    Sistema([Vector([-1, 1, 0]); Vector([-1, 0, 1]);])
    >>> SubEspacio(M) == M.espacio_nulo(), SubEspacio(M.sis()) == M.span()
    (True, True)

    >>> # Suma, intersección y complemento ortogonal
    >>> (S + SubEspacio(M)).dim, (S & SubEspacio(M)).dim, (~S).base
    (3, 1, Sistema([Vector([-1, 1, 1]);]))

    >>> # Polinomios de distinto grado
    >>> t = sympy.symbols('t')
    >>> P = SubEspacio( Sistema([Polinomio(1+t), Polinomio(t+t**2)]) )
    >>> Polinomio(1-t**2) in P, Polinomio(t) in P, Polinomio(t**3) in P
    (True, False, False)
    """
    def __init__(self, data, sust=[], Rn=[]):
        """Inicializa un SubEspacio de Rn"""
        
        def sistema_generador_del_espacio_nulo_de(A, sust=[], Rn=[]):
            """Encuentra un sistema generador del Espacio Nulo de A"""
            K = sin_pasos(A).K(0, sust)
            E = I(A.n) & T(K.pasos[1])
            lista = [ (E|j).reshape(Rn) for j in K.indices_nulos(sust) ]
            return Sistema(lista) if lista else Sistema([self._vector_nulo()])
        
        if not isinstance(data, Sistema):
            raise ValueError('El argumento debe ser un Sistema o una Matrix')
        if data and all(es_numero(e) for e in data):
            # un Vector (o un Sistema de números) no dice qué subespacio se quiere
            raise ValueError(texto_de_salida('subespacio_de_numeros'))
        
        if not data:
            if not Rn:
                raise ValueError('Si el sistema es vacío, es necesario indicar el espacio Rn')
            else:
                self.Rn = Rn
                self.__dict__ = SubEspacio(Sistema([self._vector_nulo()])).__dict__.copy()
            
        elif isinstance(data, Matrix):
            A         = data
            self.Rn   = Rn if Rn else A.n
            self.sgen = sistema_generador_del_espacio_nulo_de(A, sust, Rn)
            self.dim  = 0 if self.sgen.es_nulo() else len(self.sgen)
            self.base = self.sgen if self.dim else Sistema([])
            self.cart = SubEspacio(self.sgen, sust, self.Rn).cart
    
        else:
            if any(isinstance(p, Polinomio) for p in data):
                if not all(isinstance(p, Polinomio) for p in data):
                    raise ValueError(texto_de_salida('polinomios_y_otros'))
                variables = {p.variable for p in data if not p.variable_implicita}
                if len(variables) > 1:
                    raise ValueError(texto_de_salida('polinomios_de_distinta_variable').format(*list(variables)[:2]))
                if len(set(p.n for p in data)) > 1:
                    # polinomios de distinto grado: se completan con ceros hasta la longitud del más largo
                    data = Sistema(SubEspacio._polinomios_completados(data))
                self._variable           = next(iter(variables), (data|1).variable)   # para el polinomio nulo
                self._variable_implicita = not variables
    
            if isinstance(data|1, BlockM):
                self.Rn = ((data|1).m, (data|1).n)
            elif isinstance(data|1, Sistema):
                self.Rn =  (data|1).n
                
            try:
                A = Matrix(data).subs(sust)
            except (TypeError, ValueError, AttributeError, IndexError):
                A = BlockM([data]).subs(sust)
            datos     = data.subs(sust) if sust else data    # la base, con los valores indicados en sust
            self.base = Sistema([datos|j for j in A.elim(0).indices_no_nulos()])
            self.dim  = len(self.base)
            self.sgen = self.base if self.base else Sistema([ self._vector_nulo() ])
            
            if isinstance(self.Rn, int):
                self.cart = ~Matrix(sistema_generador_del_espacio_nulo_de(~A, sust))
            elif isinstance(self.Rn, tuple):
                self.cart = SubEspacio(Sistema([m.vec() for m in self.sgen]), Rn=self.Rn).cart
        
    
    def _vector_nulo(self):
        """Uso interno: el vector nulo (o la matriz nula) del espacio al que pertenece el subespacio"""
        if getattr(self, '_variable', None) is not None:
            return Polinomio([0]*self.Rn, variable=self._variable)
        return M0(self.Rn[0],self.Rn[1]) if isinstance(self.Rn, tuple) else V0(self.Rn)
    
    
    def contenido_en(self, other):
        """Indica si este SubEspacio está contenido en other (un SubEspacio o un EAfin)
    
        >>> recta = SubEspacio(Sistema([Vector([1,1,0])]))
        >>> plano = SubEspacio(Sistema([Vector([1,1,0]), Vector([0,1,1])]))
        >>> recta.contenido_en(plano), plano.contenido_en(recta)
        (True, False)
        """
        self, other = self._en_el_mismo_espacio(other)
        self._verificacion(other)
        if isinstance(other, SubEspacio):
            return all ([ (other.cart*v.vec()).es_nulo() for v in self.sgen ])
            
        elif isinstance(other, EAfin):
            return self._vector_nulo() in other and self.contenido_en(other.S)   # el vector nulo tiene que estar en other
    
    
    def __eq__(self, other):
        """Indica si un subespacio de Rn es igual a otro
    
        Con un objeto que no es un SubEspacio ni un EAfin es False; con un
        subconjunto de otro espacio da un error.
        """
        if not isinstance(other, (SubEspacio, EAfin)):
            return False
        self, other = self._en_el_mismo_espacio(other)
        self._verificacion(other)
        return self.contenido_en(other) and other.contenido_en(self)
    
    def __ne__(self, other):
        """Indica si un subespacio de Rn es distinto de otro"""
        return not (self == other)
    
    
    def _verificacion(self,other):
        """Uso interno: da un error si other no es un SubEspacio o un EAfin del mismo espacio"""
        if not isinstance(other, (SubEspacio, EAfin)) or  not self.Rn == other.Rn: 
            raise \
             ValueError('Ambos argumentos deben ser subconjuntos de un mismo espacio')
    
    
    @staticmethod
    def _polinomios_completados(polinomios, n=0, variable=None):
        """Uso interno: lista de esos polinomios con los coeficientes completados con
        ceros hasta tener todos n coeficientes (o los del más largo, si son más)
    
        Si todos son constantes (no dicen su variable) se escriben con la
        variable indicada."""
        polinomios = list(polinomios)
        n          = max([p.n for p in polinomios] + [n])
        variable   = next((p.variable for p in polinomios if not p.variable_implicita), variable)
        return [Polinomio(p.lista + [0]*(n - p.n), variable=variable or p.variable) for p in polinomios]
    
    def _es_de_polinomios(self):
        """Uso interno: indica si los elementos del subespacio son polinomios"""
        return getattr(self, '_variable', None) is not None
    
    def _comprueba_variable(self, variable, implicita=False):
        """Uso interno: da un error si esa variable no es la de los polinomios del subespacio"""
        if variable != self._variable and not (implicita or getattr(self, '_variable_implicita', False)):
            raise ValueError(texto_de_salida('polinomios_de_distinta_variable').format(self._variable, variable))
    
    def _con_polinomios_de_longitud(self, n, variable=None):
        """Uso interno: el mismo subespacio de polinomios, escritos con n coeficientes
        (y con esa variable, si eran constantes y no decían la suya)"""
        return SubEspacio(Sistema(SubEspacio._polinomios_completados(self.sgen, n, variable)))
    
    def _elemento_adaptado(self, elemento):
        """Uso interno: el elemento, comprobado que es de la clase de los del subespacio
    
        Da un error si se mezclan polinomios con vectores o matrices, o
        polinomios de distinta variable. Un polinomio de otro grado se
        completa con ceros, o se le quitan los coeficientes de más si son
        nulos (si no lo son devuelve None: no cabe en el espacio).
        """
        if isinstance(elemento, Polinomio) != self._es_de_polinomios():
            raise ValueError(texto_de_salida('polinomios_y_otros'))
        if not isinstance(elemento, Polinomio) or elemento.n == self.Rn:
            if isinstance(elemento, Polinomio):
                self._comprueba_variable(elemento.variable, elemento.variable_implicita)
            return elemento
        self._comprueba_variable(elemento.variable, elemento.variable_implicita)
        if Vector(elemento.lista[self.Rn:] + [0]).no_es_nulo():
            return None
        return Polinomio((elemento.lista + [0]*self.Rn)[:self.Rn], variable=elemento.variable)
    
    def _elemento_de_coordenadas(self, v):
        """Uso interno: el elemento del espacio (vector, matriz o polinomio) cuyas coordenadas son las del Vector v"""
        if self._es_de_polinomios():
            return Polinomio(v.lista, variable=self._variable)
        return v.reshape(self.Rn) if isinstance(self.Rn, tuple) else v
    
    def _en_el_mismo_espacio(self, other):
        """Uso interno: los dos conjuntos (SubEspacio o EAfin), comprobado que son de la misma clase
    
        Da un error si uno es de polinomios y el otro no, o si son de
        polinomios de distinta variable. Si son de polinomios de distinta
        longitud, los devuelve con los polinomios completados con ceros
        hasta la mayor.
        """
        if not isinstance(other, (SubEspacio, EAfin)):
            return self, other
        S, O = (X.S if isinstance(X, EAfin) else X for X in (self, other))
        if S._es_de_polinomios() != O._es_de_polinomios():
            raise ValueError(texto_de_salida('polinomios_y_otros'))
        if S._es_de_polinomios():
            S._comprueba_variable(O._variable, getattr(O, '_variable_implicita', False))
            if S.Rn != O.Rn:
                n = max(S.Rn, O.Rn)
                # si los de uno son constantes, se escriben con la variable del otro
                variable = O._variable if getattr(S, '_variable_implicita', False) else S._variable
                return self._con_polinomios_de_longitud(n, variable), other._con_polinomios_de_longitud(n, variable)
        return self, other
    
    
    def __add__(self, other):
        """Devuelve la suma de subespacios de Rn"""
        self, other = self._en_el_mismo_espacio(other)
        self._verificacion(other)
        return SubEspacio(self.sgen.concatena(other.sgen))
    
    
    def __and__(self, other):
        """Devuelve la intersección de subespacios"""
        self, other = self._en_el_mismo_espacio(other)
        self._verificacion(other)
        
        if isinstance(other, SubEspacio):
            if self.dim == 0 or other.dim == 0:    # la intersección con {0} es {0}
                return SubEspacio(Sistema([ self._vector_nulo() ]))
            A  = self.base
            B  = other.base
            AB = A.concatena(B)
            X  = slice(1,self.dim)|Matrix(AB.espacio_nulo().sgen)
            return SubEspacio(A*X)
        
        elif  isinstance(other, EAfin):
            return other & self
    
    
    def __invert__(self):
        """Devuelve el complemento ortogonal
    
        Con matrices, respecto del producto que suma los productos de sus
        componentes. Con polinomios da un error: entre polinomios no hay
        un producto escalar que el libro fije.
        """
        if self._es_de_polinomios():
            raise ValueError(texto_de_salida('ortogonal_de_polinomios'))
        if isinstance(self.sgen|1, Vector):
            return SubEspacio( Sistema( ~(self.cart) ) )
        
        elif isinstance(self.sgen|1, Matrix):
            return SubEspacio(Sistema([v.reshape(self.Rn) for v in ~(self.cart)]))
        
    
    def __contains__(self, other):
        """Indica si un Vector pertenece a un SubEspacio"""    
        other = self._elemento_adaptado(other)   # un polinomio de otro grado, completado o recortado
        if other is None:
            return False                        # le sobran coeficientes no nulos: no pertenece
        if not isinstance(other, type(self.sgen|1)):
            raise ValueError('Objeto de tipo distinto a los del SubEspacio')
    
        if not estructura(other)==estructura(self.sgen|1):
            raise ValueError('Objeto tiene estructura o longitud distinta a la de los vectores del SubEspacio')
    
        return self.cart*other.vec() == V0(self.cart.m)
            
    
    def __repr__(self):
        """Muestra el subespacio en su representación Python: la expresión
        que lo crea a partir de un sistema generador"""
        return 'SubEspacio(Sistema([' + ', '.join(repr(v) for v in self.sgen) + ']))'
    
    def __str__(self):
        """Texto que escribe print: las ecuaciones paramétricas y las cartesianas
    
        Con un subespacio de matrices o de polinomios es el de repr.
    
        >>> print(SubEspacio(Sistema([Vector([1,1,0]), Vector([0,1,1])])))
        { v en R^3 | v = a*(1, 1, 0,) + b*(0, 1, 1,) }  =  { v en R^3 | v1 - v2 + v3 = 0 }
        """
        if not (isinstance(self.Rn, int) and all(type(v) is Vector for v in self.sgen)):
            return repr(self)
        return str(EAfin(self.sgen, self._vector_nulo()))
    
    def _repr_html_(self):
        """Construye la representación para el entorno Jupyter Notebook"""
        return html(self.latex())
    
    def EcParametricas(self, d=0, parametros=None, palabras=True, vector=None, vector_parametros=None):
        """Representación paramétrica del SubEspacio
    
        Devuelve el código LaTeX (con d=1 lo muestra además en Jupyter). Los
        argumentos son los de EcParametricas de EAfin.
        """
        return EAfin(self.sgen, self._vector_nulo()).EcParametricas(d, parametros, palabras, vector or getattr(self, '_vector', None), vector_parametros)
    
    def EcCartesianas(self, d=0, vector=None, desarrolladas=False, incognitas=None):
        """Representación cartesiana del SubEspacio
    
        Devuelve el código LaTeX (con d=1 lo muestra además en Jupyter). Los
        argumentos son los de EcCartesianas de EAfin.
        """
        return EAfin(self.sgen, self._vector_nulo()).EcCartesianas(d, vector or getattr(self, '_vector', None), desarrolladas, incognitas)
    
    def EcDespejadas(self, d=0, libres=None, incognitas=None, con_libres=False):
        """Ecuaciones del SubEspacio con las demás variables despejadas
        en función de las libres
    
        Devuelve el código LaTeX (con d=1 lo muestra además en Jupyter). Los
        argumentos son los de EcDespejadas de EAfin; aquí hay que indicar
        las variables libres.
    
        >>> S = SubEspacio(Sistema([Vector([1,1,0]), Vector([0,1,1])]))
        >>> print(S.EcDespejadas(libres=(1,2)))
        v_{3}=- v_{1} + v_{2}
        >>> print(S.EcDespejadas(libres=(2,3)))
        v_{1}=v_{2} - v_{3}
        """
        return EAfin(self.sgen, self._vector_nulo()).repre(getattr(self, '_vector', None)).EcDespejadas(d, libres, incognitas, con_libres)
    
    def latex(self, vector=None):
        """ Construye el comando LaTeX para un SubEspacio de Rn
    
        Con vector se elige la letra del elemento del conjunto, en lugar
        de v (también se puede fijar con el método repre).
        """
        if vector is None: vector = getattr(self, '_vector', None)
        return EAfin(self.sgen, self._vector_nulo()).latex(vector)
    
    def repre(self, vector=None):
        """Devuelve el SubEspacio con la letra indicada para el elemento del
        conjunto en su representación (en lugar de v)
    
        Ejemplos:
        >>> S = SubEspacio(Sistema([Vector([1,0,1])]))
        >>> 'boldsymbol{x}' in latex(S.repre('x')), 'boldsymbol{x}' in latex(S)
        (True, False)
        >>> S.repre('x') == S
        True
        """
        from copy import copy
        S = copy(self)
        S._vector = vector
        return S
    


def letra_en_negrita(nombre, por_defecto, matriz=False):
    r"""Código LaTeX de la letra de un vector en las ecuaciones de un conjunto

    Si nombre es None es el código por_defecto. Un nombre sin barra
    invertida, como 'x', se escribe en negrita (como una matriz si
    matriz es cierto); si contiene una barra invertida, como
    r'\Vect{x}', se deja tal cual.

    >>> letra_en_negrita('x', '')
    '\\boldsymbol{x}'
    """
    if nombre is None:
        return por_defecto
    if not isinstance(nombre, str):
        nombre = latex(nombre)
    if '\\' in nombre:
        return nombre
    return (r'\pmb{\mathsf{' if matriz else r'\boldsymbol{') + nombre + ('}}' if matriz else '}')

def nombres_indicados(nombres):
    r"""Lista de nombres (código LaTeX) y si hay que añadirles subíndices

    nombres es una cadena con uno o varios nombres separados por
    espacios o comas, una lista de nombres (cadenas con código LaTeX o
    símbolos) o un símbolo. Los subíndices hacen falta cuando se indica
    un solo nombre que no está en una lista.

    >>> nombres_indicados('a, b c')
    (['a', 'b', 'c'], False)
    >>> nombres_indicados(r'\lambda'), nombres_indicados(['a'])
    ((['\\lambda'], True), (['a'], False))
    """
    if isinstance(nombres, str):
        lista = nombres.replace(',', ' ').split()
    elif isinstance(nombres, (list, tuple)):
        lista = [n if isinstance(n, str) else latex(n) for n in nombres]
    else:
        lista = [latex(nombres)]
    return lista, (len(lista) == 1 and not isinstance(nombres, (list, tuple)))

class EAfin:
    """Espacio afín: un vector más los vectores de un subespacio, EAfin(S, v)

    Parámetros:
        data (Sistema, SubEspacio o Matrix): con un Sistema, el subespacio
            que generan sus elementos; con una Matrix M, el de
            SubEspacio(M), que es el espacio nulo de M (no el generado
            por sus columnas: para este, use M.sis())
        v (Vector, Matrix o Polinomio): un elemento del espacio afín
        vi (bool): si es cierto, v se guarda tal cual; si no, se
            sustituye por el elemento del espacio afín que deja la
            eliminación (el que se ve en las ecuaciones paramétricas)

    Atributos:
        S (SubEspacio): el subespacio cuyos vectores se suman a v
        v (Vector, Matrix o Polinomio): un elemento del espacio afín
        Rn (int o par): como en SubEspacio

    Operaciones y métodos:
        x in E, E == F, E != F, E.contenido_en(F)
        E & F: la intersección (un EAfin, o set() si es vacía)
        ~E: el SubEspacio de los vectores perpendiculares a todos los de E
        EcParametricas(), EcCartesianas(), EcDespejadas(): código LaTeX
            de las ecuaciones del espacio afín
        en_funcion_de(lista, rep=0): el mismo EAfin, expresado en función
            de las variables indicadas
        repre(vector): el mismo EAfin, escrito con otra letra
        latex(): código LaTeX de la representación

    Ejemplo:
    >>> EAfin( Sistema([Vector([1, 0])]), Vector([3, 2]), 1 )
    EAfin(Sistema([Vector([1, 0])]), Vector([3, 2]), 1)
    """
    
    def __init__(self, data, v, vi=0):
        """Inicializa el espacio afín (véase el texto de ayuda de la clase)"""
        self.S  = data if isinstance(data, SubEspacio) else SubEspacio(data)
        if self.S._es_de_polinomios() != isinstance(v, Polinomio):
            raise ValueError(texto_de_salida('polinomios_y_otros'))
        if self.S._es_de_polinomios():
            self.S._comprueba_variable(v.variable, v.variable_implicita)
            # polinomios de distinto grado: se completan con ceros, como en SubEspacio;
            # un polinomio constante sin variable indicada toma la del subespacio
            n = max(v.n, self.S.Rn)
            if self.S.Rn < n:
                self.S = self.S._con_polinomios_de_longitud(n, None if v.variable_implicita else v.variable)
            if v.n < n or v.variable_implicita:
                v = Polinomio(v.lista + [0]*(n - v.n), variable=self.S._variable if v.variable_implicita else v.variable)
        self.Rn = self.S.Rn
        
        if isinstance(self.Rn, int):
            if not isinstance(v, Vector) or v.n != self.Rn:
                raise ValueError('v y SubEspacio deben estar en el mismo espacio vectorial')
            
        elif isinstance(self.Rn, tuple):
            if not isinstance(v, Matrix) or (v.m,v.n) != self.Rn:
                raise ValueError('v y SubEspacio deben estar en el mismo espacio vectorial')
            
        self.v  = v if vi else (self.S.sgen.concatena(Sistema([v]))).elim(1)|0
        
    
    def __contains__(self, other):
        """Indica si un Vector pertenece a un EAfin"""
        other = self.S._elemento_adaptado(other)   # un polinomio de otro grado, completado o recortado
        if other is None:
            return False                          # le sobran coeficientes no nulos: no pertenece
        if isinstance(self.S.sgen|1, Vector):
            if not isinstance(other, Vector) or other.n != self.Rn:
                raise ValueError\
                    ('El Vector no tiene el número adecuado de componentes')
            return (self.S.cart*(other - self.v)).es_nulo()
        
        elif isinstance(self.S.sgen|1, Matrix):
            if not isinstance(other, Matrix) or (other.m,other.n) != self.Rn:
                raise ValueError\
                    ('La matriz no tiene el orden adecuado')        
            return (self.S.cart*(other - self.v).vec()).es_nulo()
    
    
    def contenido_en(self, other):
        """Indica si este EAfin está contenido en other (un EAfin o un SubEspacio)
    
        >>> plano = EAfin(Sistema([Vector([1,1,0]), Vector([0,1,1])]), Vector([1,0,0]))
        >>> recta = EAfin(Sistema([Vector([1,1,0])]), Vector([1,0,0]))
        >>> recta.contenido_en(plano), plano.contenido_en(recta)
        (True, False)
        >>> # La recta paralela que pasa por el origen no está en ese plano
        >>> SubEspacio(Sistema([Vector([1,1,0])])).contenido_en(plano)
        False
        """
        self, other = self._en_el_mismo_espacio(other)
        self._verificacion(other)
        
        if isinstance(other, SubEspacio):
            return self.v in other and self.S.contenido_en(other)
        
        elif isinstance(other, EAfin):
             return self.v in other and self.S.contenido_en(other.S)
    
    
    def __eq__(self, other):
        """Indica si un EAfin de Rn es igual a other
    
        Con un objeto que no es un SubEspacio ni un EAfin es False (también
        con set(), el conjunto vacío que da un sistema sin solución); con
        un subconjunto de otro espacio da un error.
        """
        if not isinstance(other, (SubEspacio, EAfin)):
            return False
        self, other = self._en_el_mismo_espacio(other)
        self._verificacion(other)
        return self.contenido_en(other) and other.contenido_en(self)
    
    def __ne__(self, other):
        """Indica si un EAfin de Rn es distinto de other"""
        return not (self == other)
    
    
    def _en_el_mismo_espacio(self, other):
        """Uso interno: como en SubEspacio (comprueba la clase de los elementos y completa los polinomios)"""
        return SubEspacio._en_el_mismo_espacio(self, other)
    
    def _con_polinomios_de_longitud(self, n, variable=None):
        """Uso interno: el mismo espacio afín de polinomios, escritos con n coeficientes"""
        S = self.S._con_polinomios_de_longitud(n, variable)
        return EAfin(S, Polinomio(self.v.lista + [0]*(n - self.v.n), variable=S._variable), 1)
    
    def _verificacion(self,other):
        """Uso interno: da un error si other no es un SubEspacio o un EAfin del mismo espacio"""
        if not isinstance(other, (SubEspacio, EAfin)) or  not self.Rn == other.Rn: 
            raise ValueError('Ambos argumentos deben ser subconjuntos de un mismo espacio')
    
    
    def __and__(self, other):
        """Devuelve la intersección de este EAfin con other
    
        El resultado es de la misma clase de elementos (vectores, matrices
        o polinomios); si la intersección es vacía, set().
        """
        self, other = self._en_el_mismo_espacio(other)
        self._verificacion(other)
        if isinstance(other, EAfin):
            M = self.S.cart.apila( other.S.cart )
            if isinstance(self.S.sgen|1, Vector):
                w = (self.S.cart*self.v).concatena( other.S.cart*other.v )
            elif isinstance(self.S.sgen|1, Matrix):
                w = (self.S.cart*self.v.vec()).concatena( other.S.cart*other.v.vec() )
        elif isinstance(other, SubEspacio):
            M = self.S.cart.apila( other.cart )
            if isinstance(self.S.sgen|1, Vector):
                w = (self.S.cart*self.v).concatena( V0(other.cart.m) )
            elif isinstance(self.S.sgen|1, Matrix):
                w = (self.S.cart*self.v.vec()).concatena( V0(other.cart.m) )
                
        R = SEL(M,w).eafin
        if not isinstance(R, EAfin) or not (isinstance(self.Rn, tuple) or self.S._es_de_polinomios()):
            return R
        # con matrices o polinomios, SEL da las coordenadas: se vuelve a la clase de partida
        return EAfin(Sistema([self.S._elemento_de_coordenadas(g) for g in R.S.sgen]), self.S._elemento_de_coordenadas(R.v), 1)
    
    
    def __invert__(self):
        """Devuelve el conjunto ortogonal: el SubEspacio de los vectores perpendiculares a todos los de este EAfin
    
        Es el complemento ortogonal del subespacio generado por el vector v
        y los generadores de S. El complemento ortogonal del subespacio
        paralelo es ~E.S.
    
        Ejemplos:
        >>> E = EAfin(Sistema([Vector([1,0,1])]), Vector([1,1,1]))
        >>> (~E).base, (~E.S).dim
        (Sistema([Vector([-1, 0, 1]);]), 2)
        """
        return ~SubEspacio(self.S.sgen.concatena(Sistema([self.v])))
    
    
    def _coordenadas(self, elemento):
        """Uso interno: Vector de las coordenadas de un elemento (los coeficientes de un polinomio, vec de una matriz)"""
        return Vector(elemento.vec().lista) if isinstance(self.Rn, tuple) else Vector(elemento.lista)
    
    def _numero_de_coordenadas(self):
        """Uso interno: número de coordenadas de los elementos"""
        return self.Rn[0]*self.Rn[1] if isinstance(self.Rn, tuple) else self.Rn
    
    def en_funcion_de(self, lista, rep=0):
        """Devuelve este EAfin expresado en función de las variables indicadas
    
        El resultado es el mismo espacio afín, con la base N' y el vector
        s' tales que las filas de N' indicadas en la lista son las de la
        matriz identidad y los correspondientes componentes de s' son
        nulos. Así los parámetros de sus ecuaciones paramétricas son las
        variables de la lista (las variables libres de esas ecuaciones).
    
        Parámetros:
            lista (tuple, list, int): índices de las variables; tantos como
                la dimensión del subespacio (el número de parámetros)
            rep (bool): si es cierto se muestran en Jupyter los pasos dados
    
        Atributos añadidos al resultado:
            tex    (str): código LaTeX con los pasos dados
            pasos (list): transformaciones aplicadas a las columnas de la
                          matriz [N | s] apilada sobre la fila (0,...,0 | 1)
            libres (tuple): índices de las variables libres (los de la
                          lista), que usa EcDespejadas
    
        Si no es posible expresarlo en función de esas variables, da un
        ValueError que lleva los atributos tex y pasos de la eliminación
        hasta donde se pudo llegar (con ella se ve por qué no es posible).
    
        En un espacio afín de polinomios las variables son los
        coeficientes (la variable i es el coeficiente de grado i-1), y en
        uno de matrices, las componentes en el orden de vec (por columnas).
    
        Ejemplo:
        >>> E = EAfin( Sistema([Vector([-4, 3, -1, 1])]), Vector([320, 0, 80, 0]), 1 )
        >>> E.en_funcion_de( (1,) )
        EAfin(Sistema([Vector([1, -3/4, 1/4, -1/4])]), Vector([0, 240, 0, 80]), 1)
        """
        lista = list(lista) if isinstance(lista, (tuple, list)) else [lista]
        k     = self.S.dim
        n     = self._numero_de_coordenadas()
        if not all(isinstance(i, int) and 0 < i <= n for i in lista) or len(set(lista)) < len(lista):
            raise ValueError(texto_de_salida('indices_de_variables').format(n))
        if len(lista) != k:
            raise ValueError(texto_de_salida('numero_de_variables').format(cuantos(k, 'variables'), len(lista)))
    
        # se trabaja con las coordenadas (los coeficientes de un polinomio, vec de una matriz)
        base = [self._coordenadas(b) for b in self.S.base]
        M  = Matrix(base).amplia(self._coordenadas(self.v)).csis({k}) if k else Matrix([self._coordenadas(self.v)])
        M  = M.apila(Matrix([[0]*k + [1]]), 1)
        W  = M.fullcopy()
        pasos, imposible = [], False
        for j, fila in enumerate(lista, 1):
            c = next((c for c in range(j, k+1) if not es_cero(fila|W|c)), None)
            if c is None:
                imposible = True
                break
            p  = fila|W|c
            # tras el intercambio, la columna c es la que antes era la j
            tr = filtradopasos( [{j, c}, (fracc(1, p), j)]
                                + [ (-(fila|W|(j if i == c else i)), j, i)
                                    for i in range(1, k+2) if i != j ] )
            if tr:
                W = W & T(tr)
                pasos.append(T(tr))
        pasos = [[], pasos]
        tex   = rprElim(M, pasos)
        if rep:
            muestra_tex(tex)
        if imposible:
            error = ValueError(texto_de_salida('no_en_funcion_de').format(tuple(lista)))
            error.tex, error.pasos = tex, pasos   # la eliminación hasta donde se pudo llegar
            raise error
    
        elemento = self.S._elemento_de_coordenadas     # el vector, el polinomio o la matriz de esas coordenadas
        E = EAfin( Sistema([ elemento(tuple(range(1, n+1))|W|c) for c in range(1, k+1) ]) if k else self.S,
                   elemento(tuple(range(1, n+1))|W|(k+1)), 1 )
        E.tex, E.pasos, E.libres = tex, pasos, tuple(lista)
        if hasattr(self, '_vector'):
            E._vector = self._vector      # la letra indicada con repre
        return E
    
    
    def __repr__(self):
        """Muestra el espacio afín en su representación Python: la expresión
        que lo crea a partir de un sistema generador del subespacio y un vector"""
        return 'EAfin(Sistema([' + ', '.join(repr(v) for v in self.S.sgen) + ']), ' + repr(self.v) + ', 1)'
    
    def __str__(self):
        """Texto que escribe print: las ecuaciones paramétricas y las cartesianas
    
        Con un espacio afín de matrices o de polinomios es el de repr.
    
        >>> E = EAfin(Sistema([Vector([1,1,0]), Vector([0,1,1])]), Vector([1,0,0]))
        >>> print(E)
        { v en R^3 | v = (0, 0, 1,) + a*(1, 1, 0,) + b*(0, 1, 1,) }  =  { v en R^3 | v1 - v2 + v3 = 1 }
        """
        if not (isinstance(self.S.Rn, int) and type(self.v) is Vector):
            return repr(self)
        n        = self.S.Rn
        conjunto = '{ v ' + texto_de_salida('en_el_espacio') + ' R^' + str(n) + ' | '
        base     = list(self.S.base)
        letras   = 'abcdefgh' if len(base) <= 8 else ['p' + str(i) for i in range(1, len(base)+1)]
        sumandos = ([str(self.v)] if not (self.v.es_nulo() and base) else []) \
                   + [letra + '*' + str(b) for letra, b in zip(letras, base)]
        parametricas = conjunto + 'v = ' + ' + '.join(sumandos) + ' }'
        if not self.S.cart.m or self.S.cart.es_nulo():
            return parametricas + '  =  R^' + str(n)
        nombres = ['v' + str(i) for i in range(1, n+1)]
        lado    = self.S.cart*self.v
        cartesianas = ',  '.join(combinacion_texto((i|self.S.cart).lista, nombres) + ' = ' + str(c)
                                for i, c in zip(range(1, self.S.cart.m+1), lado.lista))
        return parametricas + '  =  ' + conjunto + cartesianas + ' }'
    
    def _repr_html_(self):
        """Construye la representación para el entorno Jupyter Notebook"""
        return html(self.latex())
    
    def EcParametricas(self, d=0, parametros=None, palabras=True, vector=None, vector_parametros=None):
        r"""Representación paramétrica de EAfin
    
        Parámetros:
            d (bool): si es cierto se muestra además en Jupyter
            parametros: nombres de los parámetros. Con None (por defecto)
                las combinaciones lineales se escriben como el producto de
                la matriz de los vectores generadores por un vector de
                parámetros p. Con otro valor se escriben como una suma de
                múltiplos de los vectores generadores, con un parámetro
                (un número real) por vector:
                - True: los parámetros son p_1, p_2,... (solo p si hay uno)
                - una cadena con un nombre, como 'a' o r'\lambda': son
                  a_1, a_2,... (solo a si hay uno)
                - una cadena con varios nombres separados por espacios o
                  comas, como 'a b c', o una lista de nombres (cadenas con
                  código LaTeX o símbolos): tantos como vectores generadores
            palabras (bool): si es cierto (por defecto) se escribe
                «existe ... tal que» (o «existen ... tales que») en el
                idioma en uso; si es falso, el cuantificador \exists
            vector: letra del elemento del conjunto, en lugar de v (o de M
                si son matrices). Un nombre como 'x' se escribe en negrita;
                si contiene una barra invertida, como r'\Vect{x}', se
                escribe tal cual
            vector_parametros: letra del vector de parámetros, en lugar de
                p, con el mismo criterio (solo se usa si no se indica
                parametros)
    
        Ejemplo:
        >>> E = EAfin( Sistema([Vector([1, 0]), ]), Vector([0, 2]) )
        >>> print(E.EcParametricas(parametros='a', palabras=False))
        \left\{ \boldsymbol{v}\in\mathbb{R}^2\ \left|\ \exists a\in\mathbb{R},\; \boldsymbol{v}= \begin{pmatrix}0\\ 2\end{pmatrix}+a\begin{pmatrix}1\\ 0\end{pmatrix}\right. \right\}
        """
        def existe(quienes, plural):
            """Código LaTeX que indica que existen los parámetros"""
            if not palabras:
                # tras \exists solo hace falta un espacio si sigue una letra
                return r'\exists' + ('' if quienes.startswith('\\') else ' ') + quienes + r',\; '
            i = 1 if plural else 0
            return r'\text{' + texto_de_salida('existe')[i] + r'}\ ' + quienes \
                + r'\ \text{' + texto_de_salida('tal_que')[i] + r'}\ '
    
        # (las dos maneras de escribir la M son las de las versiones
        # anteriores; se conservan para no cambiar el código LaTeX generado)
        if isinstance(self.S.Rn,int):
            elemento = igualado = letra_en_negrita(vector or getattr(self, '_vector', None), r'\boldsymbol{v}')
            espacio  = r'\mathbb{R}^' + exponente_tex(self.S.Rn)
        else:
            elemento = letra_en_negrita(vector or getattr(self, '_vector', None), r'\pmb{\mathsf{M}}', True)
            igualado = letra_en_negrita(vector or getattr(self, '_vector', None), r'\mathsf{\pmb{M}}', True)
            espacio  = r'\mathbb{R}^{' + latex(self.S.Rn[0]) + r'\times' + latex(self.S.Rn[1]) + '}'
    
        punto = [latex(self.v)] if (self.v != 0*self.v) else []
    
        if parametros is None or parametros is False:
            generadores = Matrix(self.S.sgen) if isinstance(self.S.Rn,int) else self.S.sgen
            p = letra_en_negrita(vector_parametros, r'\boldsymbol{p}')
            cuantificador = existe(p + r'\in\mathbb{R}^' + exponente_tex(max(self.S.dim,1)), False)
            if punto and self.S._es_de_polinomios():
                # los generadores se escriben con sus coordenadas: el punto, también
                coordenadas = list(Vector(self.v))
                punto = [latex(Vector(coordenadas + [0]*(self.S.Rn - len(coordenadas))))]
            sumandos = punto + [latex(generadores) + p]
        else:
            k = self.S.dim
            nombres, con_subindices = nombres_indicados('p' if parametros is True else parametros)
            if con_subindices and k != 1:
                nombres = [nombres[0] + '_{' + str(i) + '}' for i in range(1, k+1)]
            if len(nombres) != k:
                raise ValueError(texto_de_salida('numero_de_parametros').format(cuantos(k, 'nombres'), len(nombres)))
            cuantificador = existe(','.join(nombres) + r'\in\mathbb{R}', k > 1) if k else ''
            factor   = lambda v: r'\left(' + latex(v) + r'\right)' if isinstance(v, Polinomio) else latex(v)
            sumandos = punto + [n + factor(v) for n, v in zip(nombres, self.S.sgen)]
            if not sumandos:
                sumandos = [latex(self.v)]
    
        tex = r'\left\{ ' + elemento + r'\in' + espacio + r'\ \left|\ ' + cuantificador \
            + igualado + '= ' + '+'.join(sumandos) + r'\right. \right\}'
        if d: muestra_tex(tex)
        return tex
    
    def EcCartesianas(self, d=0, vector=None, desarrolladas=False, incognitas=None):
        r"""Representación cartesiana de EAfin
    
        Parámetros:
            d (bool): si es cierto se muestra además en Jupyter
            vector: letra del elemento del conjunto, en lugar de v (o de M
                si son matrices), como en EcParametricas
            desarrolladas: False (por defecto) para escribir las ecuaciones
                en forma matricial (A v = b); True para escribirlas
                desarrolladas, con las incógnitas, en una línea y separadas
                por comas; 'apiladas' para escribirlas desarrolladas, una
                debajo de otra y alineadas por incógnitas
            incognitas: nombres de las incógnitas en las ecuaciones
                desarrolladas, como en la función ecuaciones. Por defecto son
                las componentes del elemento del conjunto: v_1, v_2,... (con
                la letra de vector si es un nombre como 'x'); si son
                matrices, m_{11}, m_{21},... (en el orden de vec) y, si se
                dan varios nombres, se dan por filas
    
        Ejemplo:
        >>> E = EAfin( Sistema([Vector([1, 0, 1])]), Vector([0, 2, 0]) )
        >>> print(E.EcCartesianas(desarrolladas=True))
        \left\{ \boldsymbol{v}\in\mathbb{R}^3\ \left|\ v_{2}=2,\quad - v_{1} + v_{3}=0\right.\right\}
        """
        if desarrolladas not in (False, True, 'apiladas'):
            raise ValueError(texto_de_salida('desarrolladas_no_valido'))
        if isinstance(self.S.Rn,int):
            x       = letra_en_negrita(vector or getattr(self, '_vector', None), r'\boldsymbol{v}')
            espacio = r'\mathbb{R}^' + exponente_tex(self.S.Rn)
            izda    = latex(self.S.cart) + x
            lado    = self.S.cart*self.v
        else:
            x       = letra_en_negrita(vector or getattr(self, '_vector', None), r'\mathsf{\pmb{M}}', True)
            espacio = r'\mathbb{R}^{' + latex(self.S.Rn[0]) + r'\times' + latex(self.S.Rn[1]) + '}'
            izda    = latex(self.S.cart) + 'vec(' + x + ')'
            lado    = self.S.cart*self.v.vec()
        if not desarrolladas:
            condicion = izda + '=' + latex(lado)
        else:
            # nombres de las incógnitas: las componentes del elemento del conjunto
            if vector is None: vector = getattr(self, '_vector', None)    # la letra indicada con repre
            letra = vector if isinstance(vector, str) and '\\' not in vector else \
                    (latex(vector) if vector is not None and not isinstance(vector, str) else None)
            if isinstance(self.S.Rn, int):
                nombres = nombres_de_incognitas(incognitas if incognitas is not None else (letra or 'v'), self.S.Rn)
            else:
                p, q    = self.S.Rn
                coma    = ',' if max(p, q) > 9 else ''
                indices = [str(i) + coma + str(j) for j in range(1, q+1) for i in range(1, p+1)]
                nombres = nombres_de_incognitas(incognitas if incognitas is not None else (letra or 'M').lower(),
                                                p*q, indices)
                if incognitas is not None and not nombres_indicados(incognitas)[1]:
                    nombres = [nombres[(i-1)*q + (j-1)] for j in range(1, q+1) for i in range(1, p+1)]
            filas = [ list((i|self.S.cart).lista) for i in range(1, self.S.cart.m+1) ]
            if desarrolladas == 'apiladas' and len(filas) > 1:
                condicion = ecuaciones_alineadas(filas, lado.lista, nombres)
            else:
                condicion = r',\quad '.join(combinacion_tex(f, nombres) + '=' + latex(c) for f, c in zip(filas, lado.lista))
        tex = r'\left\{ ' + x + r'\in' + espacio + r'\ \left|\ ' + condicion + r'\right.\right\}'
        if d: muestra_tex(tex)
        return tex
    
    def EcDespejadas(self, d=0, libres=None, incognitas=None, con_libres=False):
        r"""Ecuaciones con las demás variables despejadas en función de las libres
    
        Escribe una línea por cada variable que no es libre: la variable, igual al
        término independiente más una combinación de las variables libres
        (Sección 12.3 del libro). Las líneas se alinean por columnas, como
        en la función ecuaciones, y si hay más de una van dentro de una
        llave.
    
        Parámetros:
            d (bool): si es cierto se muestra además en Jupyter
            libres: índices de las variables libres, como en en_funcion_de.
                Se puede omitir si este EAfin es el resultado de en_funcion_de
                (se usan las de su atributo libres)
            incognitas: nombres de las variables, como en la función
                ecuaciones; por defecto, v_1, v_2,...
            con_libres (bool): si es cierto se escriben también las
                variables libres (v_1 = v_1), todas en el orden de sus índices
    
        Ejemplo:
        >>> A = Matrix([[1,2,4],[0,1,3],[1,3,7],[2,2,2]])
        >>> print(SubEspacio(A.sis()).EcDespejadas(libres=(1,2), incognitas='b'))
        \left\{\begin{alignedat}{4}b_{3}&={}&&&b_{1}&{}+{}&b_{2}\\b_{4}&={}&&&2 b_{1}&{}-{}&2 b_{2}\end{alignedat}\right.
        """
        if libres is not None:
            E = self.en_funcion_de(libres)
        elif hasattr(self, 'libres'):
            E = self
        else:
            raise ValueError(texto_de_salida('faltan_variables_libres'))
        n, lista = E._numero_de_coordenadas(), list(E.libres)
        vector   = getattr(self, '_vector', None)                # la letra indicada con repre
        letra    = vector if isinstance(vector, str) and '\\' not in vector else \
                   (latex(vector) if vector is not None and not isinstance(vector, str) else None)
        if isinstance(E.Rn, tuple):
            # componentes de una matriz, en el orden de vec: m_{11}, m_{21},...
            coma    = ',' if max(E.Rn) > 9 else ''
            indices = [str(i) + coma + str(j) for j in range(1, E.Rn[1]+1) for i in range(1, E.Rn[0]+1)]
            nombres = nombres_de_incognitas(incognitas if incognitas is not None else (letra or 'm'), n, indices)
        else:
            nombres = nombres_de_incognitas(incognitas if incognitas is not None else (letra or 'v'), n)
        punto, generadores = E._coordenadas(E.v), [E._coordenadas(g) for g in E.S.sgen]
        # columnas de la base en el orden de los índices de sus variables libres
        orden    = sorted(range(len(lista)), key=lambda j: lista[j])
        libres_  = [lista[j] for j in orden]
        filas    = [ i for i in range(1, n+1) if con_libres or i not in lista ]
        if not filas:
            raise ValueError(texto_de_salida('sin_variables_dependientes'))
        lineas = []
        for i in filas:
            coeficientes = [i|punto] + [ i|generadores[j] for j in orden ]
            lineas.append( (nombres[i-1], coeficientes) )
        if len(lineas) == 1:
            nombre, coeficientes = lineas[0]
            tex = nombre + '=' + combinacion_tex(coeficientes, [None] + [nombres[j-1] for j in libres_])
        else:
            filas_tex = []
            for nombre, coeficientes in lineas:
                celdas = celdas_de_sumandos(coeficientes, [None] + [nombres[j-1] for j in libres_])
                if all(c == '' for c in celdas):
                    celdas[0] = '0'
                filas_tex.append(nombre + '&={}&' + '&'.join(celdas))
            tex = r'\left\{\begin{alignedat}{' + str(len(libres_) + 2) + '}' \
                + r'\\'.join(filas_tex) + r'\end{alignedat}\right.'
        if d: muestra_tex(tex)
        return tex
    
    def latex(self, vector=None):
        """ Construye el comando LaTeX para un EAfin de Rn
    
        Con vector se elige la letra del elemento del conjunto, en lugar
        de v (también se puede fijar con el método repre).
        """
        if vector is None: vector = getattr(self, '_vector', None)
        if self.S.sgen.es_nulo():
            return r'\left\{\ ' + latex(self.v) + r'\ \right\}'
        else:
            return self.EcParametricas(vector=vector) + '\\; = \\;' + self.EcCartesianas(vector=vector)
    
    def repre(self, vector=None):
        """Devuelve el EAfin con la letra indicada para el elemento del
        conjunto en su representación (en lugar de v)
    
        Ejemplos:
        >>> E = EAfin(Sistema([Vector([1,0,1])]), Vector([1,2,3]))
        >>> 'boldsymbol{x}' in latex(E.repre('x')), 'boldsymbol{x}' in latex(E)
        (True, False)
        >>> E.repre('x') == E
        True
        """
        from copy import copy
        E = copy(self)
        E._vector = vector
        return E
    
    


class Homogenea:
    """Conjunto de soluciones de un sistema homogéneo A x = 0 (rep=1 muestra la eliminación)

    Resuelve un Sistema de Ecuaciones Lineales Homogéneo mediante
    eliminación por columnas (pre-escalonando la matriz de
    coeficientes) y guarda los pasos dados (con rep=1 los muestra). Las soluciones son las
    combinaciones lineales de las soluciones especiales.

    Parámetros:
        sistema (Matrix): matriz de coeficientes A (se resuelve Ax=0);
            o, en general, Sistema de objetos del mismo tipo y tamaño
            (por ejemplo de matrices). Un Vector es el Sistema de sus
            números: una sola ecuación
        rep (bool): si es cierto se muestran en Jupyter los pasos dados.
            Homogenea(A, 1) muestra los pasos; Homogenea(A) no
        sust (list): reglas de sustitución de variables simbólicas
        repsust (bool): si es cierto los pasos se muestran tras la
            sustitución

    Atributos:
        sgen (Sistema): las soluciones especiales (sistema generador
            del espacio nulo). Si no hay soluciones especiales
            contiene solo el vector nulo
        base (Sistema): las soluciones especiales; vacío si no las hay
        enulo (SubEspacio): el espacio nulo (conjunto de soluciones)
        determinado (bool): indica si la única solución es la nula
        TrC (T): secuencia de transformaciones aplicadas a las
            columnas; I & TrC da las soluciones especiales en las
            columnas que corresponden a columnas nulas de A & TrC
        TrF (T): transformaciones de las filas (ninguna)
        pasos (list): transformaciones elementales aplicadas
            (pasos[0], por filas; pasos[1], por columnas)
        tex (str): código LaTeX con los pasos dados

    El resultado conviene guardarlo con un nombre (H = Homogenea(A, 1)):
    si no, Jupyter muestra además el conjunto de soluciones.

    Ejemplos:
    >>> A = Matrix([[1,2,0],[2,4,1]])
    >>> H = Homogenea(A)
    >>> H.sgen
    Sistema([Vector([-2, 1, 0]);])
    >>> H.determinado, Vector([-2,1,0]) in H.enulo
    (False, True)
    >>> H
    Combinaciones lineales de (Sistema([Vector([-2, 1, 0]);]))

    >>> # Sin soluciones especiales: la única solución es la nula
    >>> H = Homogenea(I(2))
    >>> H.sgen, H.base, H.determinado
    (Sistema([Vector([0, 0]);]), Sistema([]), True)
    """
    def __init__(self, sistema, rep=0, sust=[], repsust=0):
        """Inicializa el conjunto de soluciones (véase el texto de ayuda de la clase)"""
        if isinstance(sistema, BlockV):
            # un Vector es el Sistema de sus componentes (como en K y en espacio_nulo), no una matriz columna
            sistema = Sistema(sistema.lista)
        try:
            if any(isinstance(e, Polinomio) for e in sistema):
                raise TypeError('los polinomios no se sustituyen por sus coeficientes')
            if any(es_numero(e) for e in sistema):
                raise TypeError('un sistema de números es una matriz de una fila')   # Matrix([0, 5]) no lo es
            A0 = Matrix(sistema)
        except (TypeError, ValueError, AttributeError, IndexError):
            A0 = BlockM([sistema])
        A = A0.subs(sust)       # se elimina con las sustituciones hechas; A0 es lo que se muestra

        
        cortesC = {j for j in getattr(sistema, 'corteSistema',   set()) if 0 < j < A.n}
        cortesF = {i for i in getattr(sistema, 'corteElementos', set()) if 0 < i < A.m}
        if A.n != sistema.n:    # el sistema no se ha podido escribir como Matrix
            cortesC, cortesF = set(), set()
        
        MA = A0.fullcopy().csis(cortesC).cele(cortesF).apila(I(A.n),1) if (cortesC or cortesF) else A0.apila(I(A.n),1)
        MA.cele( MA.corteElementos.union({A.m + j for j in cortesC}) )

        K    = A.K(0, sust)  
        E    = I(A.n) & T(K.pasos[1])
        
        self.base        = Sistema([ v for j, v in enumerate(E,1) if (K|j).es_nulo(sust) ])
        self.sgen        = self.base if self.base else Sistema([ V0(sistema.n) ])
        self.determinado = (len(self.base) == 0)
        self.pasos       = K.pasos; 
        self.TrF         = K.TrF 
        self.TrC         = K.TrC

        self.enulo       = SubEspacio(self.sgen)
        
        if repsust:
            self.tex         = rprElim( MA, self.pasos, [], sust)
        else:
            self.tex         = rprElim( MA, self.pasos)
            
        if rep:
            muestra_tex(self.tex)
            
    
    def __repr__(self):
        """Muestra el Espacio Nulo de una matriz en su representación Python"""
        return texto_de_salida('combinaciones') + ' (' + repr(self.sgen) + ')'
    
    def __str__(self):
        """Texto que escribe print: el del espacio nulo (un SubEspacio)"""
        return str(self.enulo) if isinstance(getattr(self, 'enulo', None), SubEspacio) else repr(self)
    
    def _repr_html_(self):
        """Construye la representación para el entorno Jupyter Notebook"""
        return html(self.latex())
    
    def latex(self):
        """ Construye el comando LaTeX para la solución de un Sistema Homogéneo"""
        if self.determinado:
            return '\\left\\{\\ ' + latex(self.sgen|1) + '\\ \\right\\}'
        else:
            return '\\mathcal{L}\\left(\\ ' + latex(self.sgen) + '\\ \\right)' 
       
    

class Interseccion:
    """Intersección de los subespacios generados por dos sistemas A y B (rep=1 muestra la eliminación)

    Sistema generador de la intersección de los subespacios
    generados por los sistemas (o las columnas de las matrices) A y B

    Aplica la eliminación a la concatenación de A y B escrita sobre
    la matriz identidad. Con las soluciones especiales forma las
    matrices X (sus p primeras componentes, donde p es el número de
    vectores de A) e Y (las restantes), de modo que AX = -BY. Las
    columnas de AX generan la intersección. Si rep es no nulo, se
    muestran en Jupyter los pasos dados.

    Parámetros:
        A, B (Sistema): dos matrices con el mismo número de filas o dos
            sistemas de vectores con el mismo número de componentes
        rep (bool): si es cierto se muestran en Jupyter los pasos dados
        sust (list): reglas de sustitución de variables simbólicas
        repsust (bool): si es cierto los pasos se muestran tras la
            sustitución; si no, con los símbolos

    Atributos: X, Y, sgen (las columnas de AX), base, dim,
    determinado (si la intersección solo contiene el vector nulo),
    subespacio, homogenea, pasos, TrF, TrC, tex.

    Ejemplo:
    >>> A = Matrix([ Vector([0,1,1]), Vector([0,-1,1]) ])
    >>> B = Matrix([ Vector([1,0,2]), Vector([-1,0,2]) ])
    >>> S = Interseccion(A, B)
    >>> S.X, S.Y
    (Matrix([Vector([-2, -2])]), Matrix([Vector([1, 1])]))
    >>> S.sgen
    Sistema([Vector([0, 0, -4]);])
    """
    def __init__(self, A, B, rep=0, sust=[], repsust=0):
        """Inicializa la intersección (véase el texto de ayuda de la clase)"""
        if not (isinstance(A, Sistema) and isinstance(B, Sistema)) or not A or not B:
            raise ValueError('Los dos argumentos deben ser sistemas de vectores (o matrices) no vacíos')
        if not all(isinstance(v, Vector) for v in A.lista + B.lista) or len({v.n for v in A.lista + B.lista}) != 1:
            raise ValueError('Los vectores de los dos sistemas deben tener el mismo número de componentes')

        p, q = len(A), len(B)
        self.homogenea = Homogenea(Sistema(A.lista).concatena(Sistema(B.lista), 1), 0, sust, repsust)
        N              = Matrix(self.homogenea.base)

        self.X    = tuple(range(1, p+1))   | N  if self.homogenea.base else Matrix([])
        self.Y    = tuple(range(p+1, p+q+1)) | N  if self.homogenea.base else Matrix([])
        MA        = Matrix(A).subs(sust)
        self.sgen = Sistema([ MA*x for x in self.X ]) if self.homogenea.base else Sistema([ V0(MA.m) ])
        
        self.subespacio  = SubEspacio(self.sgen, sust)
        self.base        = self.subespacio.base
        self.dim         = self.subespacio.dim
        self.determinado = (self.dim == 0)
        self.pasos       = self.homogenea.pasos
        self.TrF         = self.homogenea.TrF
        self.TrC         = self.homogenea.TrC
        self.tex         = self.homogenea.tex

        if rep:
            muestra_tex(self.tex)

    
    def __repr__(self):
        """Muestra el Espacio Nulo de una matriz en su representación Python"""
        return texto_de_salida('combinaciones') + ' (' + repr(self.sgen) + ')'
    
    def __str__(self):
        """Texto que escribe print: el del espacio nulo (un SubEspacio)"""
        return str(self.enulo) if isinstance(getattr(self, 'enulo', None), SubEspacio) else repr(self)
    
    def _repr_html_(self):
        """Construye la representación para el entorno Jupyter Notebook"""
        return html(self.latex())
    
    def latex(self):
        """ Construye el comando LaTeX para la solución de un Sistema Homogéneo"""
        if self.determinado:
            return '\\left\\{\\ ' + latex(self.sgen|1) + '\\ \\right\\}'
        else:
            return '\\mathcal{L}\\left(\\ ' + latex(self.sgen) + '\\ \\right)' 
    

class SEL:
    """Conjunto de soluciones de un sistema de ecuaciones lineales A x = b (rep=1 muestra la eliminación)

    Resuelve un Sistema de Ecuaciones Lineales mediante eliminación con
    la matriz ampliada (o el sistema ampliado, si no es una matriz) y
    guarda los pasos dados (con rep=1 los muestra)

    Parámetros:
        sistema (Sistema): Matrix de coeficientes; o, en general, Sistema 
            de objetos del mismo tipo y tamaño (por ejemplo de matrices),
            o Sistema de polinomios (clase Polinomio). Un Vector es el
            Sistema de sus números (una sola ecuación), y entonces b es
            un número
        b (Vector, Matrix,...): lado derecho de la ecuación. Del mismo tipo
            y tamaño que los elementos del sistema. Si es un Sistema (por
            ejemplo una Matrix) cuyos elementos son del mismo tipo y tamaño
            que los elementos del sistema, cada uno de ellos es el lado
            derecho de un sistema de ecuaciones: se resuelve cada uno y
            los pasos de todos se reúnen en un solo desarrollo
        rep (bool): si es cierto se muestran en Jupyter los pasos dados
        sust (list): reglas de sustitución de variables simbólicas
        repsust (bool): si es cierto los pasos se muestran tras la
            sustitución; si no, se muestran con los símbolos (la
            eliminación se hace siempre con la sustitución hecha)

    Atributos:
        solP  (Vector): una solución particular (set() si no hay solución)
        sgen (Sistema): sistema generador de las soluciones de A x = 0
        base (Sistema): base de las soluciones de A x = 0 (vacío si solo
            está la nula)
        eafin  (EAfin): conjunto de soluciones (set() si no hay solución)
        sistema, b    : el sistema y el lado derecho de la ecuación
        determinado (bool): indica si hay una única solución
        soluciones (Sistema): conjunto de soluciones de cada lado derecho
        tex      (str): código LaTeX con los pasos dados
        pasos   (list): transformaciones elementales aplicadas
        TrF, TrC   (T): las aplicadas a las filas y a las columnas

    Con varios lados derechos solP es la Matrix cuyas columnas son una
    solución particular de cada sistema (set() si alguno no tiene
    solución) y no existe el atributo eafin.

    Métodos:
        en_funcion_de(lista): el conjunto de soluciones (un EAfin) expresado
                        en función de las variables indicadas en la lista
        EcDespejadas(libres=...): código LaTeX de las soluciones, con las
                        demás variables despejadas en función de las libres
        EcCombinacion(): código LaTeX del conjunto de soluciones descrito
                        con la ecuación que se resuelve
        ecuaciones(): código LaTeX del sistema, escrito con las incógnitas

    Ejemplos:
    >>> # Combinaciones lineales de las columnas de A (vectores) iguales a b
    >>> A = Matrix([[1,2],[2,4]]);  b = Vector([1,2])
    >>> SEL(A, b)
    Vector([1, 0]) + Combinaciones lineales de (Sistema([Vector([-2, 1]);]))

    >>> # Combinaciones lineales de las matrices de S iguales a la matriz B
    >>> S = Sistema([ Matrix([[1,0],[0,0]]), Matrix([[0,1],[1,0]]), 
    ...               Matrix([[1,1],[1,0]]), Matrix([[0,0],[0,1]]) ])
    >>> B = Matrix([[2,3],[3,5]])
    >>> SEL(S, B)
    Vector([2, 3, 0, 5]) + Combinaciones lineales de (Sistema([Vector([-1, -1, 1, 0]);]))

    >>> # Varios sistemas con la misma matriz de coeficientes (AX = B)
    >>> A = Matrix([[1,2],[3,4]]);  B = Matrix([[5,1],[6,0]])
    >>> SEL(A, B).solP
    Matrix([Vector([-4, 9/2]), Vector([-2, 3/2])])
    """
    def __init__(self, sistema, b, rep=0, sust=[], repsust=0):
        """Inicializa el conjunto de soluciones (véase el texto de ayuda de la clase)"""
        if isinstance(sistema, BlockV):
            # un Vector es el Sistema de sus componentes, como en Homogenea
            sistema = Sistema(sistema.lista)
        numeros = None
        if es_numero(b) and len(sistema) and all(es_numero(e) for e in sistema):
            # un sistema de números y un número: una sola ecuación
            numeros    = (sistema, b)
            sistema, b = Matrix([sistema.lista]), Vector([b])
        if isinstance(sistema, Matrix) and isinstance(b, (Vector, Matrix)):
            componentes = b.m if isinstance(b, Matrix) else b.n
            if componentes != sistema.m:
                raise ValueError(texto_de_salida('lado_derecho_de_otro_orden').format(componentes, sistema.m))
        if SEL._son_varios_lados_derechos(sistema, b):
            n, k   = sistema.n, len(b)
            casos  = [SEL(sistema, c, 0, sust) for c in b.lista]
            
            # pasos de reducción de cada caso, según el índice de la columna del pivote
            tipoI       = lambda paso: [op for op in paso.abreviaturas if isinstance(op, tuple) and len(op) == 3]
            reducciones = [{tipoI(paso)[0][1]: paso.abreviaturas for paso in caso.pasos[1] if tipoI(paso)}
                           for caso in casos]
            operaciones = []
            for pivote in sorted(set().union(*reducciones)):
                ops = [op for op in reducciones[0].get(pivote, []) if op[-1] <= n]
                for j, reduccion in enumerate(reducciones, 1):
                    ops += [op[:-1] + (n+j,) for op in reduccion.get(pivote, []) if op[-1] == n+1]
                operaciones.append(T(ops))
            
            lados = [-c for c in b.lista]
            try:
                if any(isinstance(e, Polinomio) for e in sistema.amplia(lados)):
                    raise TypeError('los polinomios no se sustituyen por sus coeficientes')
                A0 = Matrix(sistema.amplia(lados))
            except (TypeError, ValueError, AttributeError, IndexError):
                A0 = BlockM([sistema.amplia(lados)])
            A0.csis(set(range(n, n+k)))
            A = A0.subs(sust)       # se elimina con las sustituciones hechas; A0 es lo que se muestra
            
            MA = A0.apila(I(A.n),1)
            MA.corteElementos.update({A.m+i for i in range(n, n+k)})
            
            testigos  = I(A.n) & T(operaciones)
            Normaliza = filtradopasos(T([ (fracc(1, (n+j)|testigos|(n+j)), n+j) for j in range(1, k+1) ]))
            pasos     = [[], operaciones+[Normaliza] ] if Normaliza else [[], operaciones]
            
            self.sistema     = sistema.subs(sust)
            self.b           = b.subs(sust)
            self.base        = casos[0].base
            self.sgen        = casos[0].sgen
            self.determinado = all(caso.determinado for caso in casos)
            self.pasos       = pasos
            self.TrF         = T(self.pasos[0])
            self.TrC         = T(self.pasos[1])
            self.soluciones  = Sistema([caso.eafin for caso in casos])
            self._casos      = casos
            
            if any(isinstance(caso.solP, set) for caso in casos):
                self.solP = set()
            else:
                X = I(n).amplia([V0(n) for _ in range(k)]) & T(pasos[1])
                self.solP = Matrix([ X|(n+j) for j in range(1, k+1) ])
            
            if repsust:
                self.tex     = rprElim( MA, self.pasos, [], sust )
            else:
                self.tex     = rprElim( MA, self.pasos)
            
            if rep:
                muestra_tex(self.tex)
            return
            
        try:
            if any(isinstance(e, Polinomio) for e in sistema.amplia(-b)):
                raise TypeError('los polinomios no se sustituyen por sus coeficientes')
            A0 = Matrix(sistema.amplia(-b)).csis({sistema.n})
        except (TypeError, ValueError, AttributeError, IndexError):
            A0 = BlockM([sistema.amplia(-b)]).csis({sistema.n})
        A = A0.subs(sust)       # se elimina con las sustituciones hechas; A0 es lo que se muestra
            
        MA = A0.apila(I(A.n),1)
        MA.corteElementos.update({sistema.n+A.m})
        operaciones = A.elim(0,False,sust).pasos[1]
        
        
        E         = I(sistema.n) & transformaciones_hasta(operaciones, sistema.n)
        
        testigo   = 0| (I(A.n) & T(operaciones)) |0
        Normaliza = T([]) if testigo==1 else T([( fracc(1,testigo), A.n )])
        pasos     = [[], operaciones+[Normaliza] ] if Normaliza else [[], operaciones]
        
        K         = A & T(operaciones)
        
        self.sistema     = sistema.subs(sust)
        self.b           = b.subs(sust)
        self.base        = Sistema([ v for j, v in enumerate(E,1) if (K|j).es_nulo(sust) ])
        self.sgen        = self.base if self.base else Sistema([ V0(sistema.n) ])
        self.determinado = (len(self.base) == 0)
        self.pasos       = pasos 
        self.TrF         = T(self.pasos[0]) 
        self.TrC         = T(self.pasos[1])
        
        if (K|0).no_es_nulo():
            self.solP  = set()
            self.eafin = set()
            self.determinado = False     # sin solución no es determinado
        else:
            self.solP  = (I(sistema.n).amplia(V0(sistema.n)) & T(pasos[1]))|0 
            self.eafin = EAfin(self.sgen, self.solP, 1)
        
        if numeros:
            self.sistema = numeros[0].subs(sust)
            self.b       = Sistema([numeros[1]]).subs(sust)|1
        
        self.soluciones  = Sistema([self.eafin])
        
        if repsust:
            self.tex     = rprElim( MA, self.pasos, [], sust )
        else:
            self.tex     = rprElim( MA, self.pasos)
        
        if rep:
            muestra_tex(self.tex)           
        

    @staticmethod
    def _son_varios_lados_derechos(sistema, b):
        """Indica si b es un Sistema de lados derechos (y no un lado derecho)"""
        if not (isinstance(sistema, Sistema) and isinstance(b, Sistema) and sistema.lista and b.lista):
            return False
        elemento = sistema.lista[0]
        if not isinstance(elemento, Sistema):
            return False
        es_como_el_elemento = lambda c: type(c) is type(elemento) \
            and (isinstance(c, Polinomio) or len(c) == len(elemento))
        return all(es_como_el_elemento(c) for c in b.lista) and not es_como_el_elemento(b)
    def __eq__(self, other):
        """Indica si dos sistemas de ecuaciones tienen las mismas soluciones"""
        if not isinstance(other, SEL):
            return False
        
        return self.soluciones == other.soluciones
    def en_funcion_de(self, lista, rep=0):
        """Devuelve el conjunto de soluciones (un EAfin) expresado en función
        de las variables indicadas en la lista de índices
    
        Véase EAfin.en_funcion_de. Los números de las transformaciones se
        refieren a las columnas de la matriz que se muestra: las soluciones
        especiales, la solución particular y, debajo, la fila (0,...,0 | 1).
    
        >>> A = Matrix([[1,0,-4,0],[0,1,0,-3],[0,0,1,1]]);  b = Vector([0,0,80])
        >>> SEL(A, b).en_funcion_de( (1,) )
        EAfin(Sistema([Vector([1, -3/4, 1/4, -1/4])]), Vector([0, 240, 0, 80]), 1)
        """
        if hasattr(self, '_casos'):
            raise ValueError(texto_de_salida('varios_lados_derechos'))
        if not self.solP:
            raise ValueError(texto_de_salida('sin_solucion'))
        return self.eafin.en_funcion_de(lista, rep)
    
    def EcDespejadas(self, d=0, libres=None, incognitas=None, con_libres=False):
        """Conjunto de soluciones escrito con las demás variables
        despejadas en función de las libres
    
        Devuelve el código LaTeX (con d=1 lo muestra además en Jupyter). Los
        argumentos son los de EcDespejadas de EAfin; aquí hay que indicar
        las variables libres.
    
        >>> R = SEL(Matrix([[1,1,-1]]), Vector([2]))       # x + y - z = 2
        >>> print(R.EcDespejadas(libres=(2,3)))
        v_{1}=2 - v_{2} + v_{3}
        >>> print(R.EcDespejadas(libres=(1,2)))
        v_{3}=- 2 + v_{1} + v_{2}
        """
        if hasattr(self, '_casos'):
            raise ValueError(texto_de_salida('varios_lados_derechos'))
        if not self.solP:
            raise ValueError(texto_de_salida('sin_solucion'))
        return self.eafin.EcDespejadas(d, libres, incognitas, con_libres)
    
    def __repr__(self):
        """Muestra el conjunto de soluciones en su representación Python"""
        if hasattr(self, '_casos'):  # varios lados derechos: las soluciones de cada sistema
            return '(' + ', '.join(repr(caso) for caso in self._casos) + ')'
        if not self.solP:
            return repr(set())       # sin solución: el conjunto vacío
        return repr(self.solP) + ' + ' + texto_de_salida('combinaciones') + ' (' + repr(self.sgen) + ')'
    
    def __str__(self):
        """Texto que escribe print: el del conjunto de soluciones (un EAfin)"""
        return str(self.eafin) if isinstance(getattr(self, 'eafin', None), EAfin) else repr(self)
    
    def _repr_html_(self):
        """Construye la representación para el entorno Jupyter Notebook"""
        return html(self.latex())
    
    def EcCombinacion(self, vector=None):
        """Conjunto de soluciones descrito mediante la ecuación que se resuelve
    
        Devuelve el código LaTeX. Con vector se elige la letra del elemento
        del conjunto, en lugar de v, como en EcParametricas de EAfin.
        """
        x = letra_en_negrita(vector, r'\boldsymbol{v}')
        return r'\left\{ ' + x + r'\in\mathbb{R}^' + exponente_tex(self.sistema.n) \
            + r'\ \left|\ ' + latex(self.sistema) + x + '=' + latex(self.b) \
            + r'\right.\right\}'
    
    def ecuaciones(self, incognitas=None):
        """Código LaTeX del sistema, escrito con las incógnitas
    
        Es lo que escribe la función ecuaciones con la matriz de
        coeficientes y el lado derecho del sistema (incognitas es el mismo
        argumento). Con varios lados derechos es una tupla con el código de
        cada sistema.
        """
        if hasattr(self, '_casos'):
            return tuple(caso.ecuaciones(incognitas) for caso in self._casos)
        if len(self.sistema) and all(es_numero(e) for e in self.sistema) and es_numero(self.b):
            # un sistema de números y un número: una sola ecuación
            return ecuaciones(Matrix([self.sistema.lista]), Vector([self.b]), incognitas)
        if not all(isinstance(e, Vector) and not isinstance(e, Polinomio) for e in self.sistema):
            raise ValueError(texto_de_salida('coeficientes_del_sistema'))
        return ecuaciones(Matrix(self.sistema), self.b, incognitas)
    
    def latex(self):
        """ Construye el comando LaTeX para la solución de un Sistema de Ecuaciones"""
        if hasattr(self, '_casos'):  # varios lados derechos: las soluciones de cada sistema
            return '\\begin{array}{l}' + '\\\\[1ex] '.join(caso.latex() for caso in self._casos) + '\\end{array}'
        if not self.solP:
            return '\\emptyset'
        
        if self.determinado:
            solucion = '\\left\\{\\ ' + latex(self.solP) + '\\ \\right\\}'
        else:
            solucion = self.eafin.EcParametricas()
    
        # si los elementos del sistema no son vectores de Rn (p.e. son matrices
        # o polinomios) se recuerda la ecuación de la que los vectores v son solución
        if any(isinstance(e, Sistema) and (isinstance(e, Polinomio) or not isinstance(e, Vector)) for e in self.sistema):
            return self.EcCombinacion() + '\\; = \\;' + solucion
        else:
            return solucion
    
    

class CodigoLatex(sympy.Symbol):
    """Símbolo que se escribe en LaTeX con su nombre tal cual (el nombre
    es código LaTeX). Sirve para poner en una componente de una matriz
    un código ya escrito"""
    def _latex(self, printer):
        return self.name

def combinacion_texto(coeficientes, nombres):
    """Uso interno: combinación lineal escrita como texto, para print

    >>> combinacion_texto([2, 0, -3, 1], ['x', 'y', 'z', 'w'])
    '2*x - 3*z + w'
    >>> combinacion_texto([-1, fracc(1,2)], ['v1', 'v2'])
    '-v1 + 1/2*v2'
    """
    texto = ''
    for c, nombre in zip(coeficientes, nombres):
        c = sympy.sympify(c)
        if es_cero(c):
            continue
        if isinstance(c, sympy.Add):
            negativo, cuerpo = False, '(' + str(c) + ')'
        elif c.could_extract_minus_sign():
            negativo, cuerpo = True, str(-c)
        else:
            negativo, cuerpo = False, str(c)
        sumando = nombre if cuerpo == '1' else cuerpo + '*' + nombre
        texto  += ((' - ' if negativo else ' + ') if texto else ('-' if negativo else '')) + sumando
    return texto or '0'

def combinacion_tex(coeficientes, nombres, ceros=False):
    r"""Código LaTeX de la combinación lineal de unos vectores o incógnitas

    Los sumandos se escriben en el orden dado, con los signos ya
    resueltos, sin el coeficiente 1 y con paréntesis cuando el
    coeficiente es una suma.

    Parámetros:
        coeficientes (list, Vector): los coeficientes (números o
            expresiones simbólicas)
        nombres (list): lo que multiplica cada coeficiente; un nombre
            puede ser código LaTeX (una cadena) o cualquier objeto que
            escriba la función latex. El nombre None indica un término
            independiente (un número sin vector ni incógnita)
        ceros (bool): si es True se escriben también los sumandos de
            coeficiente nulo (0 x); por defecto se omiten

    Si todos los sumandos se omiten, devuelve '0'.

    >>> combinacion_tex([2, 0, -3, 1], ['x', 'y', 'z', 'w'])
    '2 x - 3 z + w'
    >>> combinacion_tex([-1, fracc(1,2)], ['x_{1}', 'x_{2}'])
    '- x_{1} + \\frac{1}{2} x_{2}'
    >>> combinacion_tex([3, -2, 0], [r'\Vect{a}', r'\Vect{b}', r'\Vect{c}'], ceros=True)
    '3 \\Vect{a} - 2 \\Vect{b} + 0 \\Vect{c}'
    """
    tex = ''
    for c, nombre in zip(coeficientes, nombres):
        c = sympy.sympify(c)
        if es_cero(c) and not (ceros and nombre is not None):
            continue
        if nombre is not None and not isinstance(nombre, str):
            nombre = latex(nombre)
        negativo = (not c.is_Add) and c.could_extract_minus_sign()
        c        = -c if negativo else c
        if nombre is None:       # término independiente
            numero, nombre = (r'\left(' + latex(c) + r'\right)' if c.is_Add and tex else latex(c)), ''
        else:
            # con paréntesis si es una suma o si, con barra inclinada, se podría
            # leer el nombre dentro del denominador (3 / 4 x)
            entre_parentesis = c.is_Add or (fracciones_en_uso[0] == 'inclinadas' and '/' in latex(c))
            numero = '' if c == 1 else (r'\left(' + latex(c) + r'\right) ' if entre_parentesis else latex(c) + ' ')
        signo    = ('- ' if negativo else '') if not tex else (' - ' if negativo else ' + ')
        tex     += signo + numero + nombre
    return tex if tex else '0'

class Cartesianas:
    r"""Ecuaciones cartesianas de un subespacio o espacio afín dado por generadores (rep=1 muestra el proceso)

    Encuentra unas ecuaciones cartesianas de un conjunto dado por
    unas ecuaciones paramétricas, y guarda los pasos dados (con rep=1
    los muestra)

    Se pre-escalona por columnas la matriz cuyas filas son los
    vectores generadores, y se aplican las mismas transformaciones a
    la fila de las incógnitas y a la fila del punto, escritas debajo.
    Bajo cada columna que se anula se lee una ecuación: lo que queda
    en la fila de las incógnitas es igual a lo que queda en la del
    punto.

    Parámetros:
        data: Sistema de vectores generadores (o Matrix cuyas columnas
            lo son), o bien un EAfin o un SubEspacio. Los generadores
            pueden ser también matrices o polinomios
        v: un vector del conjunto (el punto). Sin él, el conjunto es
            el subespacio que generan los vectores de data, y no se
            escribe la fila del punto. No se indica si data es un
            EAfin o un SubEspacio
        rep (bool): si es cierto se muestran en Jupyter los pasos y
            las ecuaciones
        sust (list): reglas de sustitución de variables simbólicas
        repsust (bool): si es cierto los pasos se muestran tras la
            sustitución
        variables: nombres de las incógnitas. Con None son x, y, z, w
            si los vectores tienen cuatro componentes o menos, y
            x_1, x_2,... si tienen más. Con otro valor:
            - una cadena con un nombre, como 'x' o r'\alpha': son
              x_1, x_2,... (solo x si hay una)
            - una cadena con varios nombres separados por espacios o
              comas, como 'a b c', o una lista de nombres (cadenas con
              código LaTeX o símbolos): tantos como componentes
        resalta: True (por defecto) para escribir en rojo las columnas
            nulas de la matriz de los generadores y en azul lo que
            queda bajo ellas (las ecuaciones); False para no resaltar
            nada; o un par (nulas, ecuaciones) con la macro o el color
            de cada cosa (o None), como en el argumento resalta de
            latex

    Si los generadores son matrices, las columnas de la tabla son los
    elementos de la matriz leídos por columnas (como en vec), las
    incógnitas llevan dos subíndices (x_{11}, x_{21},...) y, si se dan
    varios nombres, se dan por filas (como se lee la matriz). Si son
    polinomios, las columnas son los coeficientes de menor a mayor
    grado, y las incógnitas son a_0, a_1,...

    Atributos:
        tex (str): código LaTeX con los pasos dados
        pasos, TrF, TrC: las transformaciones aplicadas
        cart (Matrix): matriz de coeficientes A de las ecuaciones
        b (Vector): vector del lado derecho, b = As
        ecuaciones (str): código LaTeX de las ecuaciones, escritas
            con las incógnitas
        columnas_nulas (list): índices de las columnas que se anulan
        incognitas (list): código LaTeX de cada incógnita
        eafin (EAfin): el conjunto (el de los vectores de
            coeficientes, si son polinomios), con las ecuaciones
            encontradas
        subespacio (SubEspacio): el subespacio que generan los vectores

    Ejemplo:
    >>> C = Cartesianas( Sistema([Vector([3, -2])]), Vector([2, 2]) )
    >>> C.cart, C.b
    (Matrix([Vector([2]), Vector([3])]), Vector([10]))
    >>> print(C.ecuaciones)
    2 x + 3 y=10
    >>> C.pasos
    [[], [T([(3, 2), (2, 1, 2)])]]
    """
    def __init__(self, data, v=None, rep=0, sust=[], repsust=0, variables=None, resalta=True):
        """Inicializa las ecuaciones cartesianas (véase el texto de ayuda de la clase)"""
        if isinstance(data, (EAfin, SubEspacio)):
            if v is not None:
                raise ValueError(texto_de_salida('punto_de_mas'))
            if isinstance(data, EAfin):
                v = data.v
            data = data.S.sgen if isinstance(data, EAfin) else data.sgen

        elementos = list(data.lista) if isinstance(data, Sistema) else []
        if not elementos:
            raise ValueError(texto_de_salida('generadores_no_validos'))
        todos = elementos + ([v] if v is not None else [])

        if all(isinstance(e, Polinomio) for e in todos):
            tipo, n     = 'polinomios', max(len(e.lista) for e in todos)
            coordenadas = lambda e: list(e.lista) + [0]*(n - len(e.lista))
            indices     = [str(i) for i in range(n)]
        elif (all(isinstance(e, Vector) and not isinstance(e, Polinomio) for e in todos)
              and len({e.n for e in todos}) == 1):
            tipo, n     = 'vectores', todos[0].n
            coordenadas = lambda e: list(e.lista)
            indices     = [str(i) for i in range(1, n+1)]
        elif all(isinstance(e, Matrix) for e in todos) and len({(e.m, e.n) for e in todos}) == 1:
            p, q        = todos[0].m, todos[0].n
            tipo, n     = 'matrices', p*q
            coordenadas = lambda e: list(e.vec().lista)
            coma        = ',' if max(p, q) > 9 else ''
            indices     = [str(i) + coma + str(j) for j in range(1, q+1) for i in range(1, p+1)]
        else:
            raise ValueError(texto_de_salida('generadores_no_validos'))

        if variables is None or variables is True:
            variables = {'vectores': 'x y z w'.split()[:n] if n <= 4 else 'x', 'matrices': 'x', 'polinomios': 'a'}[tipo]
        nombres, con_subindices = nombres_indicados(variables)
        if con_subindices and n != 1:
            nombres = [nombres[0] + '_{' + i + '}' for i in indices]
        if len(nombres) != n:
            raise ValueError(texto_de_salida('numero_de_incognitas').format(cuantos(n, 'nombres'), len(nombres)))
        if tipo == 'matrices' and not con_subindices:
            nombres = [nombres[(i-1)*q + (j-1)] for j in range(1, q+1) for i in range(1, p+1)]
        
        if resalta is True:
            resalta = ('red', 'blue')
        elif resalta is False or resalta is None:
            resalta = (None, None)
        elif not (isinstance(resalta, (tuple, list)) and len(resalta) == 2
                  and all(r is None or (isinstance(r, str) and r) for r in resalta)):
            raise ValueError(texto_de_salida('resalta_de_cartesianas'))

        k  = len(elementos)
        Z0 = Matrix([coordenadas(e) for e in elementos])
        Z  = Z0.subs(sust)      # se elimina con las sustituciones hechas; Z0 es lo que se muestra
        K  = Z.K(0, sust)
        E  = I(n) & T(K.pasos[1])

        self.columnas_nulas = [ j for j, columna in enumerate(K, 1) if columna.es_nulo(sust) ]
        self.incognitas     = nombres
        self.pasos          = K.pasos
        self.TrF            = K.TrF
        self.TrC            = K.TrC
        self.cart           = ~Matrix([ E|j for j in self.columnas_nulas ]) if self.columnas_nulas else M0(1, n)
        punto               = v.subs(sust) if v is not None else None     # el punto, con las sustituciones hechas
        self.b              = self.cart*Vector(coordenadas(punto)) if v is not None else V0(self.cart.m)

        # el conjunto, con las ecuaciones encontradas
        en_Rn           = lambda e: Vector(coordenadas(e)) if tipo == 'polinomios' else e
        self.subespacio = SubEspacio(Sistema([ en_Rn(e) for e in elementos ]), sust)
        self.subespacio.cart = self.cart
        self.eafin      = EAfin(self.subespacio, self.subespacio._vector_nulo() if v is None else en_Rn(punto), 1)

        filas    = k + 1 + (v is not None)
        de_color = [ (resalta[0], range(1, k+1)), (resalta[1], range(k+1, filas+1)) ]
        
        def sistema_tex(W, E):
            "Código LaTeX de un sistema, y lo que queda bajo sus columnas nulas"
            nulas  = [ j for j in range(1, n+1) if (tuple(range(1, k+1))|W|j).es_nulo(sust) ]
            abajo  = [ combinacion_tex(columna, nombres) for columna in E ]
            M      = Matrix( [ list((i|W).lista) for i in range(1, k+1) ]
                             + [[ CodigoLatex(c) for c in abajo ]]
                             + [ list((i|W).lista) for i in range(k+1, W.m+1) ] ).cele( set(range(k, filas)) )
            marcas = {}
            for clave, indices_de_fila in de_color:
                if clave:
                    marcas.setdefault(clave, []).extend((i, j) for j in nulas for i in indices_de_fila)
            cabecera, lineas, cierre = componentes_del_tex( retoca_tex(latex(M), True, marcas) )
            lineas[k][0] = lineas[k][0].replace('\\hline', '\\hline\\hline')      # marca de corte doble
            tex = cabecera + ''.join(prefijo + '&'.join(linea) + salto for prefijo, linea, salto in lineas) + cierre
            return tex, [ (abajo[j-1], latex((k+1)|W|j) if v is not None else '0') for j in nulas ]
        
        sust_rep = sust if repsust else []
        W        = (Z0.apila(Matrix([coordenadas(v)])) if v is not None else Z0.fullcopy()).subs(sust_rep)
        E        = I(n)
        inicial, pares = sistema_tex(W, E)
        eslabones      = []
        for paso in self.pasos[1]:
            W = factor( (W & paso).subs(sust_rep) )
            E = factor( (E & paso).subs(sust_rep) )
            sistema, pares = sistema_tex(W, E)
            eslabones += ['\\xrightarrow{' + latex( paso.subs(sust_rep) ) + '}', sistema]
        self.tex = TexDesarrollo(inicial, eslabones)
        if sust and not repsust:
            # el desarrollo se muestra con las letras, pero las ecuaciones son las de los valores de sust
            _, pares = sistema_tex(factor(W.subs(sust)), factor(E.subs(sust)))

        # las ecuaciones, leídas bajo las columnas nulas del último sistema
        if len(pares) > 1:
            self.ecuaciones = r'\left\{\begin{aligned}' + r'\\'.join(izda + '&=' + dcha for izda, dcha in pares) \
                + r'\end{aligned}\right.'
        else:
            self.ecuaciones = '='.join(pares[0]) if pares else '0=0'

        if rep:
            muestra_tex(self.tex)
            muestra_tex(self.ecuaciones)

    def EcCartesianas(self, d=0, vector=None, desarrolladas=False, incognitas=None):
        """Representación cartesiana del conjunto, con las ecuaciones encontradas

        Los argumentos son los de EcCartesianas de EAfin.
        """
        return self.eafin.EcCartesianas(d, vector, desarrolladas, incognitas)

    def __repr__(self):
        """Muestra las ecuaciones en su representación Python: la matriz de
        coeficientes y el vector del lado derecho"""
        return '{ v | ' + repr(self.cart) + '*v == ' + repr(self.b) + ' }'

    def _repr_html_(self):
        """Construye la representación para el entorno Jupyter Notebook"""
        return html(self.latex())

    def latex(self):
        """ Construye el comando LaTeX de las ecuaciones cartesianas"""
        return self.EcCartesianas()

def nombres_de_incognitas(incognitas, n, indices=None):
    r"""Lista con el código LaTeX de los nombres de n incógnitas

    incognitas se indica como en nombres_indicados. Un solo nombre que no
    está en una lista lleva los subíndices indicados (por defecto 1,...,n),
    salvo que haya una sola incógnita.

    >>> nombres_de_incognitas('x', 3), nombres_de_incognitas('a b', 2)
    (['x_{1}', 'x_{2}', 'x_{3}'], ['a', 'b'])
    """
    if indices is None:
        indices = [str(i) for i in range(1, n+1)]
    nombres, con_subindices = nombres_indicados(incognitas)
    if con_subindices and n != 1:
        nombres = [nombres[0] + '_{' + i + '}' for i in indices]
    if len(nombres) != n:
        raise ValueError(texto_de_salida('incognitas_del_sistema').format(cuantos(n, 'nombres'), len(nombres)))
    return nombres

def ecuaciones_alineadas(filas, lados, nombres):
    r"""Código LaTeX de unas ecuaciones alineadas por incógnitas (sin llave)

    filas son los coeficientes de cada ecuación, lados los lados
    derechos y nombres el código de las incógnitas. Cada incógnita
    queda en su columna, y donde falta un sumando queda un hueco (como
    en el paquete systeme). Se usa el entorno alignedat, que admiten
    LaTeX (amsmath) y MathJax.
    """
    n      = len(nombres)
    lineas = []
    for coeficientes, lado in zip(filas, lados):
        celdas = celdas_de_sumandos(coeficientes, nombres)
        if all(c == '' for c in celdas):
            celdas[-1] = '0'
        lineas.append('&'.join(celdas) + '&=' + latex(lado))
    return r'\begin{alignedat}{' + str(n) + '}' + r'\\'.join(lineas) + r'\end{alignedat}'

def celdas_de_sumandos(coeficientes, nombres):
    r"""Celdas de alignedat de una combinación lineal: un sumando y un signo por incógnita

    Los sumandos (en columnas alineadas a la derecha) y los signos que
    los unen (en columnas alineadas a la izquierda) se alternan; un
    sumando nulo deja vacías su celda y la de su signo, y el primer
    sumando no nulo lleva su signo delante. El nombre None indica un
    término independiente (sin incógnita). Si todos los sumandos son
    nulos, todas las celdas quedan vacías.

    >>> celdas_de_sumandos([0, 2, -1], ['x', 'y', 'z'])
    ['', '', '2 y', '{}-{}', 'z']
    """
    celdas   = []
    empezada = False
    for j, (c, nombre) in enumerate(zip(coeficientes, nombres)):
        sumando = combinacion_tex([c], [nombre])
        if sumando == '0':
            sumando, signo = '', ''
        elif not empezada:
            signo, empezada = '', True
        elif sumando.startswith('- '):
            sumando, signo = sumando[2:], '{}-{}'
        else:
            signo = '{}+{}'
        if j > 0:
            celdas.append(signo)
        celdas.append(sumando)
    return celdas

def ecuaciones(A, b=None, incognitas=None):
    r"""Código LaTeX del sistema de ecuaciones A x = b, escrito con las incógnitas

    Las ecuaciones se alinean por incógnitas, como con el paquete
    systeme (sin necesitarlo): se omiten los sumandos nulos, dejando su
    hueco, y los coeficientes 1 y -1. Si hay más de una ecuación van
    dentro de una llave.

    Parámetros:
        A (Matrix): matriz de coeficientes (o algo con lo que se pueda
            crear una Matrix); sus elementos son números o símbolos
        b (Vector): lado derecho (o una lista); por defecto, nulo
        incognitas: nombres de las incógnitas. Con None son x, y, z, w
            si hay cuatro incógnitas o menos, y x_1, x_2,... si hay más.
            Con otro valor:
            - una cadena con un nombre, como 'x' o r'\alpha': son
              x_1, x_2,... (solo x si hay una)
            - una cadena con varios nombres separados por espacios o
              comas, como 'a b c', o una lista de nombres (cadenas con
              código LaTeX o símbolos): tantos como columnas tiene A

    Ejemplo:
    >>> print(ecuaciones(Matrix([[1, 0, -1], [2, 1, 0]]), Vector([0, 3])))
    \left\{\begin{alignedat}{3}x&&&{}-{}&z&=0\\2 x&{}+{}&y&&&=3\end{alignedat}\right.
    """
    A = A if isinstance(A, Matrix) else Matrix(A)
    b = V0(A.m) if b is None else (b if isinstance(b, Vector) else Vector(b))
    if b.n != A.m:
        raise ValueError(texto_de_salida('lado_derecho_del_sistema').format(cuantos(A.m, 'filas'), cuantos(b.n, 'componentes')))
    if incognitas is None or incognitas is True:
        incognitas = 'x y z w'.split()[:A.n] if A.n <= 4 else 'x'
    nombres = nombres_de_incognitas(incognitas, A.n)
    filas   = [ list((i|A).lista) for i in range(1, A.m+1) ]
    if A.m == 1:
        return combinacion_tex(filas[0], nombres) + '=' + latex(b|1)
    return r'\left\{' + ecuaciones_alineadas(filas, b.lista, nombres) + r'\right.'

class Determinante:
    """Determinante de una Matrix cuadrada, calculado por eliminación por columnas

    Guarda el valor y el proceso. Su representación es el valor; los
    pasos están en el atributo tex, y con rep=1 se muestran en Jupyter.

    Parámetros:
        data (Matrix): matriz cuadrada
        rep (bool): si es cierto se muestran en Jupyter los pasos dados
        sust (list): reglas de sustitución de variables simbólicas
        repsust (bool): si es cierto, el desarrollo se escribe con los valores
             de sust ya puestos; si no, con los símbolos

    Atributos:
        valor: valor del determinante
        tex (str): código LaTeX del proceso sobre la matriz extendida
        pasos (list): transformaciones aplicadas [a las filas, a las columnas]

    Ejemplos:
    >>> A = Matrix([[1,-1,0],[1,1,1],[2,0,3]])
    >>> D = Determinante(A)
    >>> D.valor
    4
    >>> D
    Valor del determinante: 4
    >>> D.valor == A.determinante() == A.det()
    True
    """
    def __init__(self, data, rep=0, sust=[], repsust=0):
        
        def calculoDet(A, sust=[], desarrollo=None):
            
            producto  = lambda x: 1 if not x else x[0] * producto(x[1:])
            
            def productos_realizados(operaciones):
                P = [ producto([-1 if isinstance(abv,set) else abv[0] \
                                for op in paso for abv in filter( lambda x: len(x)==2, op.abreviaturas)]) for paso in operaciones]
                return P
            
            operacionesEnColumnas = (A.L(0,sust).pasos[1])
            operacionesEnFilas    = [T((fracc(1,d),A.n+1)) for d in productos_realizados(operacionesEnColumnas)]
            pasos                 = [operacionesEnFilas[::-1], operacionesEnColumnas]
            
            matrixExtendida       = T(operacionesEnFilas) & A.extDiag(I(1),1) & T(operacionesEnColumnas)
            
            determinante          = sympy.sympify( producto( matrixExtendida.diag() ) ).simplify()
            
            tex                   = rprElimFyC( (A if desarrollo is None else desarrollo).extDiag(I(1),1), pasos)
            
            return [tex, determinante, pasos]
            
      
        A  = Matrix(data.subs(sust))
      
        if not A.es_cuadrada():  raise ValueError(error_no_cuadrada(A))
      
        if no_conmuta(A):        raise ValueError(texto_de_salida('determinante_por_bloques'))
      
        # el cálculo se hace con los valores de sust; el desarrollo, con los
        # símbolos salvo que se pida repsust (como en la eliminación)
        A0 = A if (repsust or not sust) else Matrix(data)
        self.tex, self.valor, self.pasos = calculoDet( A, desarrollo=A0 )
      
        if rep:
            muestra_tex(self.tex)

    
    def __repr__(self):
        """Muestra el valor del determinante en su representación Python"""
        return texto_de_salida('determinante') + ' ' + repr (self.valor)
    
    def _repr_html_(self):
        """Construye la representación para el entorno Jupyter Notebook"""
        return html(self.latex())
    
    def latex(self):
        """Código LaTeX del valor del determinante"""
        return latex(self.valor)
    
         


class Elim(Sistema):
    """Forma pre-escalonada por columnas de una Matrix, con los pasos dados (rep=1 los muestra)

    Elim(A) es lo mismo que A.K(). El resultado es un objeto de la misma
    clase que A (una Matrix, si A lo es).

    Parámetros:
        sistema (Matrix): la matriz (o, en general, un Sistema)
        rep (bool): si es cierto se muestran en Jupyter los pasos dados
        sust (list): reglas de sustitución de variables simbólicas
        repsust (bool): si es cierto los pasos se muestran tras la
            sustitución

    Atributos:
        TrC (T): transformaciones aplicadas a las columnas
        TrF (T): transformaciones aplicadas a las filas
        pasos (list): [pasos sobre las filas, pasos sobre las columnas]
        tex (str): código LaTeX con los pasos dados

    Ejemplos:
    >>> A = Matrix([[1,2],[3,4]])
    >>> Elim(A)
    Matrix([Vector([1, 3]), Vector([0, -2])])
    >>> Elim(A) == A.K()
    True
    """
    def __init__(self, sistema, rep=0, sust=[], repsust=0):
        """Devuelve una forma pre-escalonada de un sistema

           operando con sus elementos (y evitando operar con
           fracciones).  Si rep es no nulo, se muestran en Jupyter los
           pasos dados

        """
        self.__dict__.update(sistema.K(rep, sust, repsust).__dict__)
        self.__class__ = type(sistema)


class ElimG(Sistema):
    """Forma escalonada por columnas de una Matrix, con los pasos dados (rep=1 los muestra)

    ElimG(A) es lo mismo que A.L(). El resultado es un objeto de
    la misma clase que A (una Matrix, si A lo es).

    Parámetros:
        sistema (Matrix): la matriz (o un Sistema de vectores)
        rep (bool): si es cierto se muestran en Jupyter los pasos dados
        sust (list): reglas de sustitución de variables simbólicas
        repsust (bool): si es cierto los pasos se muestran tras la
            sustitución

    Atributos:
        TrC (T): transformaciones aplicadas a las columnas
        TrF (T): transformaciones aplicadas a las filas
        pasos (list): [pasos sobre las filas, pasos sobre las columnas]
        tex (str): código LaTeX con los pasos dados

    Ejemplos:
    >>> A = Matrix([[1,2],[3,4]])
    >>> ElimG(A)
    Matrix([Vector([1, 3]), Vector([0, -2])])
    >>> ElimG(A) == A.L()
    True
    """
    def __init__(self, sistema, rep=0, sust=[], repsust=0):
        """Devuelve una forma escalonada de un sistema

           operando con sus elementos (y evitando operar con
           fracciones).  Si rep es no nulo, se muestran en Jupyter los
           pasos dados

        """
        self.__dict__.update(sistema.L(rep, sust, repsust).__dict__)
        self.__class__ = type(sistema)


class ElimGJ(Sistema):
    """Forma escalonada reducida por columnas de una Matrix, con los pasos dados (rep=1 los muestra)

    ElimGJ(A) es lo mismo que A.R(). El resultado es un objeto de
    la misma clase que A (una Matrix, si A lo es).

    Parámetros:
        sistema (Matrix): la matriz (o un Sistema de vectores)
        rep (bool): si es cierto se muestran en Jupyter los pasos dados
        sust (list): reglas de sustitución de variables simbólicas
        repsust (bool): si es cierto los pasos se muestran tras la
            sustitución

    Atributos:
        TrC (T): transformaciones aplicadas a las columnas
        TrF (T): transformaciones aplicadas a las filas
        pasos (list): [pasos sobre las filas, pasos sobre las columnas]
        tex (str): código LaTeX con los pasos dados

    Ejemplos:
    >>> A = Matrix([[1,2],[3,4]])
    >>> ElimGJ(A)
    Matrix([Vector([1, 0]), Vector([0, 1])])
    >>> ElimGJ(A) == A.R()
    True
    """
    def __init__(self, sistema, rep=0, sust=[], repsust=0):
        """Devuelve la forma escalonada reducida de un sistema

           operando con sus elementos (y evitando operar con
           fracciones).  Si rep es no nulo, se muestran en Jupyter los
           pasos dados

        """
        self.__dict__.update(sistema.R(rep, sust, repsust).__dict__)
        self.__class__ = type(sistema)


class ElimF(Sistema):
    """Forma pre-escalonada por filas de una Matrix, con los pasos dados (rep=1 los muestra)

    ElimF(A) es lo mismo que A.elim(4). El resultado es un objeto de
    la misma clase que A (una Matrix, si A lo es).

    Parámetros:
        sistema (Matrix): la matriz
        rep (bool): si es cierto se muestran en Jupyter los pasos dados
        sust (list): reglas de sustitución de variables simbólicas
        repsust (bool): si es cierto los pasos se muestran tras la
            sustitución

    Atributos:
        TrC (T): transformaciones aplicadas a las columnas
        TrF (T): transformaciones aplicadas a las filas
        pasos (list): [pasos sobre las filas, pasos sobre las columnas]
        tex (str): código LaTeX con los pasos dados

    Ejemplos:
    >>> A = Matrix([[1,2],[3,4]])
    >>> ElimF(A)
    Matrix([Vector([1, 0]), Vector([2, -2])])
    >>> ElimF(A) == A.elim(4)
    True
    """
    def __init__(self, sistema, rep=0, sust=[], repsust=0):
        """Devuelve una forma pre-escalonada por filas (si es posible)

           y evitando operar con fracciones.  Si rep es no nulo, se
           muestran en Jupyter los pasos dados

        """        
        self.__dict__.update(sistema.elim(4, rep, sust, repsust).__dict__)
        self.__class__ = type(sistema)


class ElimGF(Sistema):
    """Forma escalonada por filas de una Matrix, con los pasos dados (rep=1 los muestra)

    ElimGF(A) es lo mismo que A.U(). El resultado es un objeto de
    la misma clase que A (una Matrix, si A lo es).

    Parámetros:
        sistema (Matrix): la matriz
        rep (bool): si es cierto se muestran en Jupyter los pasos dados
        sust (list): reglas de sustitución de variables simbólicas
        repsust (bool): si es cierto los pasos se muestran tras la
            sustitución

    Atributos:
        TrC (T): transformaciones aplicadas a las columnas
        TrF (T): transformaciones aplicadas a las filas
        pasos (list): [pasos sobre las filas, pasos sobre las columnas]
        tex (str): código LaTeX con los pasos dados

    Ejemplos:
    >>> A = Matrix([[1,2],[3,4]])
    >>> ElimGF(A)
    Matrix([Vector([1, 0]), Vector([2, -2])])
    >>> ElimGF(A) == A.U()
    True
    """
    def __init__(self, sistema, rep=0, sust=[], repsust=0):
        """Devuelve la forma escalonada por filas (si es posible)

           y evitando operar con fracciones.  Si rep es no nulo, se
           muestran en Jupyter los pasos dados

        """        
        self.__dict__.update(sistema.U(rep, sust, repsust).__dict__)
        self.__class__ = type(sistema)


class ElimGJF(Sistema):
    """Forma escalonada reducida por filas de una Matrix, con los pasos dados (rep=1 los muestra)

    ElimGJF(A) es lo mismo que A.UR(). El resultado es un objeto de
    la misma clase que A (una Matrix, si A lo es).

    Parámetros:
        sistema (Matrix): la matriz
        rep (bool): si es cierto se muestran en Jupyter los pasos dados
        sust (list): reglas de sustitución de variables simbólicas
        repsust (bool): si es cierto los pasos se muestran tras la
            sustitución

    Atributos:
        TrC (T): transformaciones aplicadas a las columnas
        TrF (T): transformaciones aplicadas a las filas
        pasos (list): [pasos sobre las filas, pasos sobre las columnas]
        tex (str): código LaTeX con los pasos dados

    Ejemplos:
    >>> A = Matrix([[1,2],[3,4]])
    >>> ElimGJF(A)
    Matrix([Vector([1, 0]), Vector([0, 1])])
    >>> ElimGJF(A) == A.UR()
    True
    """
    def __init__(self, sistema, rep=0, sust=[], repsust=0):
        """Devuelve la forma escalonada reducida por filas (si es posible)

           y evitando operar con fracciones.  Si rep es no nulo, se
           muestran en Jupyter los pasos dados

        """        
        self.__dict__.update(sistema.UR(rep, sust, repsust).__dict__)
        self.__class__ = type(sistema)


class InvMat(Sistema):
    """Inversa de una Matrix cuadrada, calculada por eliminación por columnas (rep=1 muestra los pasos)

    Aplica la eliminación a la matriz apilada sobre la identidad: cuando
    arriba queda la identidad, abajo queda la inversa. InvMat(A) da la
    misma matriz que A**-1 y que A.inversa(). Si la matriz es singular (o
    no es cuadrada) da un error.

    Parámetros:
        sistema (Matrix): matriz cuadrada
        rep (bool): si es cierto se muestran en Jupyter los pasos dados
        sust (list): reglas de sustitución de variables simbólicas
        repsust (bool): si es cierto los pasos se muestran tras la
            sustitución

    Atributos:
        TrC, TrF: transformaciones aplicadas a las columnas y a las filas
        pasos (list): [pasos sobre las filas, pasos sobre las columnas]
        tex (str): código LaTeX con los pasos dados

    Ejemplos:
    >>> A = Matrix([[1,1],[1,2]])
    >>> InvMat(A)
    Matrix([Vector([2, -1]), Vector([-1, 1])])
    >>> A * InvMat(A) == I(2), InvMat(A) == A**-1
    (True, True)
    """
    def __init__(self, sistema, rep=0, sust=[], repsust=0):
        """Devuelve la matriz inversa y los pasos dados sobre las columnas
           (evitando operar con fracciones).  Si rep es no nulo, se
           muestran en Jupyter los pasos dados

        """
        S = sin_pasos(sistema).subs(sust)
        if not S.es_cuadrada():
            raise ValueError(error_no_cuadrada(S))

        pasos = S.elim(2).elim(20).elim(10).pasos
        A = I(S.n) & T(pasos[1])
        A.tex, A.pasos = texYpasos(sistema.apila(I(sistema.n),1), pasos, rep, sust, repsust)
        if S.es_singular():
            raise ValueError(error_singular(S))
        A.TrF = T(A.pasos[0])
        A.TrC = T(A.pasos[1])
        self.__dict__.update(A.__dict__)
        self.__class__ = type(sistema)


class InvMatF(Sistema):
    """Inversa de una Matrix cuadrada, calculada por eliminación por filas (rep=1 muestra los pasos)

    Aplica la eliminación por filas a la matriz con la identidad a su
    derecha: cuando a la izquierda queda la identidad, a la derecha queda
    la inversa. InvMatF(A) da la misma matriz que A**-1 y que
    A.inversa(). Si la matriz es singular (o no es cuadrada) da un error.

    Parámetros:
        sistema (Matrix): matriz cuadrada
        rep (bool): si es cierto se muestran en Jupyter los pasos dados
        sust (list): reglas de sustitución de variables simbólicas
        repsust (bool): si es cierto los pasos se muestran tras la
            sustitución

    Atributos:
        TrC, TrF: transformaciones aplicadas a las columnas y a las filas
        pasos (list): [pasos sobre las filas, pasos sobre las columnas]
        tex (str): código LaTeX con los pasos dados

    Ejemplos:
    >>> A = Matrix([[1,1],[1,2]])
    >>> InvMatF(A)
    Matrix([Vector([2, -1]), Vector([-1, 1])])
    >>> A * InvMatF(A) == I(2), InvMatF(A) == A**-1
    (True, True)
    """
    def __init__(self, sistema, rep=0, sust=[], repsust=0):
        """Devuelve la matriz inversa y los pasos dados sobre las filas
           (evitando operar con fracciones).  Si rep es no nulo, se
           muestran en Jupyter los pasos dados

        """

        S = sin_pasos(sistema).subs(sust)
        if not S.es_cuadrada():
            raise ValueError(error_no_cuadrada(S))
    
        pasos = S.elim(26).elim(26).elim(14).pasos
        A = T(pasos[0]) & I(sistema.n)
        A.tex, A.pasos = texYpasos(sin_pasos(sistema).concatena(I(sistema.n),1), pasos, rep, sust, repsust)
        if sistema.subs(sust).es_singular():
            raise ValueError(error_singular(sistema.subs(sust)))
        A.TrF = T(A.pasos[0])
        A.TrC = T(A.pasos[1])
        self.__dict__.update(A.__dict__)
        self.__class__ = type(sistema)


class InvMatFC(Sistema):
    """Inversa de una Matrix cuadrada, calculada por eliminación por filas y columnas (rep=1 muestra los pasos)

    Primero transforma las filas y después las columnas. El resultado
    es una Matrix: la inversa. Si la matriz es singular (o no es
    cuadrada) da un error.

    Parámetros:
        sistema (Matrix): matriz cuadrada
        rep (bool): si es cierto se muestran en Jupyter los pasos dados
            y, debajo, el producto C*F
        sust (list): reglas de sustitución de variables simbólicas
        repsust (bool): si es cierto los pasos se muestran tras la
            sustitución

    Atributos:
        F (Matrix): la identidad tras aplicar a sus filas las
            transformaciones de las filas
        C (Matrix): la identidad tras aplicar a sus columnas las
            transformaciones de las columnas. La inversa es C*F
        texProducto (str): código LaTeX del producto C*F
        TrC, TrF: transformaciones aplicadas a las columnas y a las filas
        pasos (list): [pasos sobre las filas, pasos sobre las columnas]
        tex (str): código LaTeX con los pasos dados

    Ejemplos:
    >>> A = Matrix([[1,1],[1,2]])
    >>> InvMatFC(A)
    Matrix([Vector([2, -1]), Vector([-1, 1])])
    >>> InvMatFC(A).C * InvMatFC(A).F == A**-1
    True
    """
    def __init__(self, sistema, rep=0, sust=[], repsust=0):
        """Devuelve la matriz inversa y los pasos dados sobre las filas y columnas
           (evitando operar con fracciones).  Si rep es no nulo, se
           muestran en Jupyter los pasos dados y, debajo, el producto
           de la matriz de debajo por la de la derecha, que es la
           inversa (su código LaTeX se guarda en el atributo
           texProducto)

        """

        S = sin_pasos(sistema).subs(sust)
        if not S.es_cuadrada():
            raise ValueError(error_no_cuadrada(S))

        pasos = S.elim(24).elim(10).pasos
        A = sistema.copy()
        nan = sympy.symbols(r'\ ')
        dummyMatrix = M1(A.n)*nan
        A.tex, A.pasos = texYpasos(A.concatena(I(A.n),1).apila(I(A.n).concatena(dummyMatrix,1),1), pasos, rep, sust, repsust)
        if sistema.subs(sust).es_singular():
            raise ValueError(error_singular(sistema.subs(sust)))
        A.TrF = T(A.pasos[0])
        A.TrC = T(A.pasos[1])
        A.F   = A.TrF & I(A.n)
        A.C   = I(A.n) & A.TrC
        A.lista = (A.C*A.F).lista
        vista = (lambda M: M.subs(sust)) if repsust else (lambda M: M)
        A.texProducto = latex(vista(A.C)) + latex(vista(A.F)) + '=' + latex(vista(A.C*A.F))
        if rep:
            muestra_tex(A.texProducto)
        self.__dict__.update(A.__dict__)
        self.__class__ = type(sistema)


class DiagonalizaS(Matrix):
    """Diagonalización por semejanza de una Matrix cuadrada, dados sus autovalores (rep=1 muestra los pasos)

    DiagonalizaS(A, espectro) es lo mismo que A.diagonalizaS(espectro). El
    resultado D es una Matrix diagonal semejante a A; si A no es
    diagonalizable, D es diagonal por bloques triangulares (un bloque
    triangular inferior por cada autovalor) siempre que en la lista
    los autovalores iguales vayan seguidos.

    Parámetros:
        sistema (Matrix): matriz cuadrada
        espectro (list): los autovalores (las raíces del polinomio
            característico), cada uno repetido tantas veces como indica
            su multiplicidad algebraica
        rep (bool): si es cierto se muestran en Jupyter los pasos dados
        repType (int): elige entre varias maneras de escribir el desarrollo
            (0, la habitual). Solo cambia lo que se muestra con rep (y el
            atributo tex): sin rep no se muestra nada, tampoco con repType

    El método parte de los autovalores, así que no hay argumento sust:
    si la matriz tiene un parámetro, o se sustituye antes (A.subs) o
    se indican los autovalores en función de él.

    Atributos:
        S (Matrix): matriz invertible tal que S**-1 * A * S == D. Son
            autovectores sus columnas que están bajo columnas de D que
            son múltiplos de columnas de la identidad (todas, si D es
            diagonal)
        espectro (list): los autovalores en el orden en que quedan en la
            diagonal (el inverso al de la lista indicada)
        TrC, TrF, pasos, tex: como en la eliminación

    Ejemplos:
    >>> A = Matrix([[2,4],[1,5]])
    >>> D = DiagonalizaS(A, [6,1])
    >>> D
    Matrix([Vector([1, 0]), Vector([0, 6])])
    >>> D.espectro, D.es_diagonal()
    ([1, 6], True)
    >>> D.S**-1 * A * D.S == D
    True
    """
    def __init__(self, sistema, espectro, rep=0, repType=0):
        """Inicializa la diagonalización (véase el texto de ayuda de la clase)"""
        A = Matrix(sistema)
        D = A.diagonalizaS(espectro)
        
        if rep:
            nan   = sympy.symbols(r'\ ')
            dummyMatrix = M1(A.n)*nan
            if repType==1:
                nan   = sympy.symbols(r'\ ')
                D.tex = rprElimCF(A.apila(I(A.n),1), D.pasos)
            elif repType==2:
                nan   = sympy.symbols(r'\ ')
                D.tex = rprElimCF(A.apila(I(A.n),1).concatena(I(A.m).apila(dummyMatrix,1),1), D.pasos)
            elif repType==3:
                nan   = sympy.symbols(r'\ ')
                D.tex = rprElimFyC(A.apila(I(A.n),1), D.pasos)
            elif repType==4:
                nan   = sympy.symbols(r'\ ')
                D.tex = rprElimFyC(A.apila(I(A.n),1).concatena(I(A.m).apila(dummyMatrix,1),1), D.pasos)
                
            muestra_tex(D.tex)
            
        self.__dict__.update(D.__dict__)
        self.__class__ = type(sistema)


class DiagonalizaO(Matrix):
    """Diagonalización ortogonal de una Matrix simétrica, dados sus autovalores

    DiagonalizaO(A, espectro) es lo mismo que A.diagonalizaO(espectro). El
    resultado D es una Matrix diagonal semejante a A.

    Parámetros:
        sistema (Matrix): matriz simétrica
        espectro (list): los autovalores, cada uno repetido tantas veces
            como indica su multiplicidad algebraica

    Atributos:
        Q (Matrix): matriz ortogonal (~Q * Q == I) tal que ~Q * A * Q == D
        espectro (list): los autovalores en el orden en que quedan en la
            diagonal

    Ejemplos:
    >>> A = Matrix([[1,2],[2,1]])
    >>> D = DiagonalizaO(A, [3,-1])
    >>> D
    Matrix([Vector([-1, 0]), Vector([0, 3])])
    >>> D.Q
    Matrix([Vector([sqrt(2)/2, -sqrt(2)/2]), Vector([sqrt(2)/2, sqrt(2)/2])])
    >>> ~D.Q * D.Q == I(2), ~D.Q * A * D.Q == D
    (True, True)
    """
    def __init__(self, sistema, espectro):
        """Inicializa la diagonalización (véase el texto de ayuda de la clase)"""
        A = Matrix(sistema)
        D = A.diagonalizaO(espectro)
            
        self.__dict__.update(D.__dict__)
        self.__class__ = type(sistema)


class DiagonalizaC(Matrix):
    """Diagonalización por congruencia de una Matrix simétrica (rep=1 muestra los pasos)

    DiagonalizaC(A) es lo mismo que A.diagonalizaC(). No necesita los
    autovalores. El resultado D es una Matrix diagonal congruente con A:
    tiene tantos números positivos, negativos y nulos en la diagonal como
    autovalores positivos, negativos y nulos tiene A.

    Cuando un número de la diagonal es cero y más adelante en la diagonal
    hay alguno que no lo es, se intercambian las dos columnas (y las dos
    filas), aunque la fila ya sea nula: así los ceros de la diagonal se
    van quedando al final.

    Parámetros:
        sistema (Matrix): matriz simétrica
        rep (bool): si es cierto se muestran en Jupyter los pasos dados
        sust (list): reglas de sustitución de variables simbólicas
        variante (int): 0 (por defecto), multiplica antes la columna para
            no usar fracciones; 1, solo transformaciones Tipo I
        repsust (bool): si es cierto, el desarrollo se escribe con los valores
            de sust ya puestos; si no, con los símbolos
        flechas (str): cómo se escribe el desarrollo. 'juntas' (por
            defecto), una flecha por paso, con la transformación de las
            columnas encima y la de las filas debajo: todas las matrices
            del desarrollo son simétricas; 'separadas', una flecha para
            las columnas y otra para las filas; 'con_identidad', como
            'juntas' pero con la matriz identidad debajo, que al final
            del desarrollo es B

    Atributos:
        B (Matrix): matriz invertible tal que ~B * A * B == D
        TrC, TrF, pasos, tex: como en la eliminación

    Ejemplos:
    >>> A = Matrix([[1,2],[2,1]])
    >>> D = DiagonalizaC(A)
    >>> D
    Matrix([Vector([1, 0]), Vector([0, -3])])
    >>> D.B
    Matrix([Vector([1, 0]), Vector([-2, 1])])
    >>> ~D.B * A * D.B == D
    True
    >>> D.tex.count('xrightarrow'), DiagonalizaC(A, flechas='separadas').tex.count('xrightarrow')
    (1, 2)
    """
    def __init__(self, sistema, rep=False, sust=[], variante=0, repsust=False, flechas='juntas'):
        """Inicializa la diagonalización (véase el texto de ayuda de la clase)"""
        A = Matrix(sistema)
        D = A.diagonalizaC(rep, sust, variante, repsust, flechas)
            
        self.__dict__.update(D.__dict__)
        self.__class__ = type(sistema)



class FuncionLineal:
    """Función lineal dada por unos vectores del dominio y sus imágenes: FuncionLineal(dominio, imagenes)

    Parámetros:
        elementos_del_Dominio: lista, tupla o Sistema de vectores (o de
            números, para funciones de R en R)
        elementos_de_la_Imagen: sus imágenes, en el mismo orden (y tantas
            como vectores)
    Si los pares no corresponden a una función lineal (por ejemplo, dos
    imágenes distintas para vectores proporcionales), se muestra la
    eliminación que lo prueba y se produce un error.

    Atributos:
        pares (BlockM): los pares (vector, imagen) tras la eliminación
            (no los indicados)
        dominio, imagen, nucleo (SubEspacio): el subespacio que generan
            los vectores dados, el que generan sus imágenes y el núcleo

    Métodos:
        imagen_de(v, rep=False): la imagen del vector v (un Vector), que
            tiene que estar en el dominio
        preimagen_de(w, rep=False): los vectores cuya imagen es w (un
            EAfin); w tiene que estar en la imagen
        es_invertible(): si la función es inyectiva (entonces es
            invertible sobre su imagen)
        inversa(): la función inversa, definida sobre la imagen

    Ejemplos:
    >>> F = FuncionLineal(Sistema([Vector([1,0]), Vector([0,1])]),
    ...                   Sistema([Vector([1,1]), Vector([0,2])]))
    >>> F.imagen_de(Vector([1,1]))
    Vector([1, 3])
    >>> F.preimagen_de(Vector([1,3]))
    EAfin(Sistema([Vector([0, 0])]), Vector([1, 1]), 1)
    """
    def __init__(self, elementos_del_Dominio, elementos_de_la_Imagen):
        """Inicializa la función lineal (véase el texto de ayuda de la clase)"""
        def conversion_de_R_a_R1(sis):
            return Sistema([Vector([e]) for e in sis])
        
        if isinstance(BlockV(elementos_del_Dominio), Vector):
            elementos_del_Dominio  = conversion_de_R_a_R1(elementos_del_Dominio)
        if isinstance(BlockV(elementos_de_la_Imagen), Vector):
            elementos_de_la_Imagen = conversion_de_R_a_R1(elementos_de_la_Imagen)
    
        
        if (not es_ristra(elementos_del_Dominio)) or (not es_ristra(elementos_de_la_Imagen)):
            raise ValueError('El argumento debe ser una lista, tupla, o Sistema.')
                
        if not len(elementos_del_Dominio) == len(elementos_de_la_Imagen):
            raise ValueError('Los dos sistemas o lista deben ser igual de largas')
        
        nuevos_pares = BlockM([elementos_del_Dominio, elementos_de_la_Imagen]).elim(1)
        if [e for j,e in enumerate(2|nuevos_pares,1) if e.no_es_nulo() and (1|nuevos_pares|j).es_nulo()]:
            dispElim(BlockM([elementos_del_Dominio, elementos_de_la_Imagen]).cele({1}), nuevos_pares.pasos)
            raise ValueError('La lista de pares no corresponde a una función lineal')
            
        
        def kernel(self):
            """Núcleo de la función
        
            Se pre-escalona la matriz que tiene en cada columna la imagen de un
            vector y, debajo, el vector (como [A; I] para el espacio nulo de A),
            tomando los pivotes en las imágenes. Bajo cada columna cuya imagen
            queda nula hay un vector del núcleo.
            """
            dominio = self.pares|1
            imagen  = self.pares|2
            D, F    = Matrix(Sistema(list(dominio))), Matrix(Sistema(list(imagen)))
            K       = F.apila(D).K()
            arriba, abajo = tuple(range(1, F.m+1)), tuple(range(F.m+1, F.m+D.m+1))
            s_generador = [abajo|K|j for j in range(1, K.n+1) if (arriba|K|j).es_nulo()]
            return Sistema(s_generador).span(Rn=(dominio).span().Rn)
        
                
        self.pares   = BlockM([BlockV(elementos_del_Dominio), BlockV(elementos_de_la_Imagen)]).elim(16)
        self.dominio = (self.pares|1).span()
        self.imagen  = (self.pares|2).span()
        self.nucleo  = kernel(self)
        
    
    def es_invertible(self):
        """Indica si la función tiene inversa (definida sobre su imagen): si su núcleo solo contiene el cero
    
        Ejemplo:
        >>> f = FuncionLineal( Sistema([Vector([1,0]), Vector([0,1])]), Sistema([Vector([1,1]), Vector([2,2])]) )
        >>> f.es_invertible()
        False
        """
        return self.nucleo.dim==0 and self._es_lineal(reversed(self.pares))
    
    def _es_lineal(self,pares):
        """Uso interno (lo usa es_invertible): indica si unos pares (vector, imagen) son compatibles con una función lineal"""
        nuevos_pares = BlockM([(pares|1).sis(), (pares|2).sis()]).elim(1)
        if [e for j,e in enumerate(2|nuevos_pares,1) if e.no_es_nulo() and (1|nuevos_pares|j).es_nulo()]:
            return False
        else:
            return True
        
    def inversa(self):
        """Devuelve la inversa de la FuncionLineal si existe"""
        if not self.es_invertible():
            raise ValueError('Esta FuncionLineal no es invertible')
    
        return FuncionLineal((self.pares|2).sis(), (self.pares|1).sis())
    
    
    def imagen_de(self, punto, rep=False):
        """Imagen de un elemento del dominio
    
        Parámetros:
            punto (Vector, o número si el dominio es R): elemento del dominio
            rep (bool): si es cierto se muestra en Jupyter la eliminación
    
        Da un error si el elemento no pertenece al dominio.
    
        Ejemplo:
        >>> f = FuncionLineal( Sistema([Vector([1,0]), Vector([0,1])]), Sistema([Vector([1,1,0]), Vector([0,1,1])]) )
        >>> f.imagen_de( Vector([2,3]) )
        Vector([2, 5, 3])
        """
        
        if isinstance(BlockV([punto]), Vector):
            punto =  Vector([punto])
    
        try:
            pertenece = punto in self.dominio
        except ValueError:
            pertenece = False
        if not pertenece:
            raise ValueError('El elemento indicado no pertenece al dominio de la función')
    
        cero  = self.imagen._vector_nulo()
        X     = BlockV([punto, cero])
    
        lista_pares_ampliada = (~(BlockM(self.pares).apila(~BlockM([-X]),1))).cele({1})
        nuevos_pares = lista_pares_ampliada.elim(1,rep)
    
        return 2|nuevos_pares|0
        
    
    def preimagen_de(self, punto, rep=False):
        """Conjunto (EAfin) de los elementos del dominio cuya imagen es el elemento dado
    
        Parámetros:
            punto (Vector, o número si la imagen es R): elemento de la imagen
            rep (bool): si es cierto se muestra en Jupyter la eliminación
    
        Da un error si el elemento no pertenece a la imagen de la función.
    
        Ejemplo:
        >>> f = FuncionLineal( Sistema([Vector([1,0]), Vector([0,1])]), Sistema([Vector([1,1,0]), Vector([0,1,1])]) )
        >>> f.preimagen_de( Vector([2,5,3]) )
        EAfin(Sistema([Vector([0, 0])]), Vector([2, 3]), 1)
        >>> # Una función no inyectiva: la preimagen es un espacio afín de dimensión uno
        >>> g = FuncionLineal( Sistema([Vector([1,0]), Vector([0,1])]), Sistema([Vector([1,1]), Vector([2,2])]) )
        >>> g.preimagen_de( Vector([3,3]) )
        EAfin(Sistema([Vector([-2, 1])]), Vector([3, 0]), 1)
        """
        
        if isinstance(BlockV([punto]), Vector):
            punto =  Vector([punto])
            
        try:
            pertenece = punto in self.imagen
        except ValueError:
            pertenece = False
        if not pertenece:
            raise ValueError('El elemento indicado no pertenece a la imagen de la función')
    
        cero  = self.dominio._vector_nulo()
        X     = BlockV([punto, cero])
    
        pasos_evaluacion = (1|(~reversed(self.pares)).amplia(-X,1)).elim(1).pasos
    
        representante = 2|((~reversed(self.pares)).amplia(-X,1) & T(pasos_evaluacion[1]))|0
    
        if rep:
            dispElim((~reversed(self.pares)).amplia(-X,1).cele({1}), pasos_evaluacion)
                
        return EAfin(self.nucleo.sgen, representante, 1) 
       
    
    def __repr__(self):
        """Muestra los pares (dominio, imagen) que quedan tras la eliminación"""
        return texto_de_salida('pares') + ' ' + repr(self.pares)
    
    def latex(self):
        """ Construye el comando LaTeX para la clase FuncionLineal"""
        return latex((~self.pares).sis())
    
    def _repr_html_(self):
        """ Construye la representación para el entorno jupyter notebook """
        return html(self.latex())
    
    

__all__ = [
    # clases de sistemas
    'Sistema', 'BlockV', 'Vector', 'V0', 'V1', 'Polinomio',
    'BlockM', 'Matrix', 'M0', 'M1', 'I',
    'VectorSimbol', 'MatrixSimbol',
    # transformaciones elementales y procedimientos de eliminación
    'T', 'Elim', 'ElimG', 'ElimGJ', 'ElimF', 'ElimGF', 'ElimGJF',
    'InvMat', 'InvMatF', 'InvMatFC',
    'DiagonalizaS', 'DiagonalizaO', 'DiagonalizaC',
    # subespacios, sistemas de ecuaciones, determinantes y funciones lineales
    'SubEspacio', 'EAfin', 'Homogenea', 'Interseccion', 'SEL', 'Cartesianas', 'ecuaciones', 'combinacion_tex', 'Determinante', 'FuncionLineal',
    # representación
    'latex', 'html', 'pinta', 'desarrollo', 'idioma', 'fracciones',
    'rprElim', 'rprElimFyC', 'rprElimCF', 'dispElim', 'dispElimFyC', 'dispElimCF', 'aplicaPasos', 'agrupaPasos',
    'simbolosMatriz', 'simbolosVector', 'invertibles',
    # números y expresiones simbólicas
    'es_numero', 'es_cero', 'racional', 'fracc', 'numer', 'denom',
    'simplify', 'factor', 'expand',
    # funciones auxiliares que usa el material del curso
    'CreaSistema', 'primer_no_nulo', 'ultimo_no_nulo', 'filtradopasos',
    'particion',
    # nombres ajenos que se mantienen por compatibilidad
    'sympy', 'display', 'Math', 'display_png', 'join',
]
