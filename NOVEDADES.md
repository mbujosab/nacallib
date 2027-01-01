# Novedades de NAcAL

## Versión 0.6.0 (enero de 2027), respecto de la 0.5.19 de PyPI

La versión anterior publicada en PyPI era la 0.5.19 (diciembre de 2026).
Entre una y otra hay 54 versiones intermedias que solo estuvieron en
GitHub. Este resumen dice qué hay de nuevo y, sobre todo, qué puede
hacer que un código escrito para la 0.5.19 dé otro resultado o un error.

Se actualiza con `pip install --upgrade nacal`. La versión instalada se
ve con `import nacal; nacal.__version__`.

### Lo que puede cambiar el resultado de un código antiguo

- **Requisitos.** Python 3.9 o posterior y SymPy 1.7.1 o posterior
  (antes se declaraba 3.6 y 1.1.0, sin haberlo probado).
- **`EcParametricas` escribe por defecto «existe… tal que»**
  (`palabras=True`), como el libro. Con `palabras=False` usa el símbolo ∃.
- **`~E`, con `E` un `EAfin`, es el conjunto ortogonal del libro:** los
  vectores perpendiculares a todos los de `E`. Antes daba el complemento
  ortogonal del subespacio paralelo, que sigue siendo `~E.S`. Solo cambia
  si `E` no pasa por el origen.
- **La suma, la resta y el producto por un número no conservan `pasos`
  ni `tex`** de una eliminación anterior. La inversa, `espacio_nulo`,
  `sel`, `SubEspacio` e `InvMatF` tampoco cuentan como propios los pasos
  que la matriz traía de otra orden.
- **El atributo `soluciones` de `SEL`** (varios lados derechos) es un
  `Sistema`; era una tupla.
- **`SEL` y `Homogenea` tratan un `Vector` como el sistema de sus
  números:** `Homogenea(v)` resuelve la ecuación cuyos coeficientes son
  las componentes de `v`, y `SEL(v, 6)`, esa ecuación con lado derecho 6.
- **`normalizada('columnas')`** normaliza las columnas aunque se escriba
  en minúscula (antes normalizaba las filas sin avisar).
- **`Matrix([]).det()`** da 1, como `Determinante` (antes 0).
- **`v|slice(1,0)`** da el vector entero y `v|slice(1,-1)` llega hasta el
  penúltimo, como dice la ayuda (el 0 es el último); antes se quedaban un
  elemento cortos.
- **`print` de un `SubEspacio`, un `EAfin`, un `SEL` o un `Homogenea`**
  escribe sus ecuaciones paramétricas y cartesianas como texto. `repr` no
  cambia.
- **`VectorSimbol` y `MatrixSimbol`** se escriben con los sumandos en el
  orden en que se crearon los símbolos y con el coeficiente delante
  (`u + 2h` en lugar de `2h + u`).
- **En Jupyter ya no se genera una imagen PNG de cada resultado**
  (`_repr_png_`): obligaba a compilar LaTeX cada vez. Quedan las
  representaciones HTML y LaTeX. Al volver a ejecutar un Notebook, su
  fichero deja de llevar esas imágenes.

### Lo que ahora da un error (y antes, un resultado sin sentido)

- `Matrix([0, 1])` (faltan los corchetes de la fila).
- `T((1,2,3,4))` y `T((5,))` (no son transformaciones), y `T({1,2}) & {1,3}`
  (falta la `T`).
- `SubEspacio(v)` con `v` un `Vector`: hay que decir si se quiere
  `SubEspacio(Sistema([v]))` o `v.espacio_nulo()`.
- `True` y `False` como índice o como exponente (`A|True`, `A**True`).
- Mezclar polinomios con vectores o matrices, o polinomios de distinta
  variable, en un subespacio o una comparación; `~S` con `S` un
  subespacio de polinomios.
- `v/2` con `v` un `Vector`: se escribe `v*fracc(1, 2)`.
- `GS` con números complejos.
- `SEL(A, b)` con un lado derecho de otro tamaño: el error dice ahora
  cuántas componentes tiene `b` y cuántas filas `A`.
- Aplicar a una matriz una transformación que nombra una columna (o una
  fila) que la matriz no tiene: `A & T((1, 1, 5))` con `A` de cuatro
  columnas. Antes esa operación se ignoraba sin avisar. Pasa, por
  ejemplo, al aplicar a `A` las transformaciones de `SEL(A, b).TrC`, que
  son las de la matriz ampliada y llegan hasta la columna siguiente.

### Nombres que han cambiado o desaparecido

- El argumento de sustitución se llama `sust` en todas partes. Como
  palabra clave ya no valen `reglasDeSustitucion` ni
  `regla_de_sustitucion` (por posición, `A.subs([(a, 1)])`, todo sigue
  igual).
- `concatena` y `apila` llaman `marcas` a su argumento (antes
  `marcasVisuales`).
- `Determinante` solo tiene `rep` (antes admitía también `disp`).
- La diagonalización por semejanza (`DiagonalizaS`, `DiagonalizaO`) no
  admite `sust`: se sustituye antes, o se dan los autovalores con la
  letra.
- Quitados, porque nadie los usaba: `no_es_arreglo_rectangular`,
  `columnas_homogeneas` y `filas_homogeneas`.
- Los métodos auxiliares de `SubEspacio`, `EAfin`, `FuncionLineal` y las
  clases de símbolos llevan guion bajo (`_verificacion`, `_vector_nulo`…),
  y `estructura` y `SistemaSimbol` no se exportan con
  `from nacal import *`.

### Órdenes y argumentos nuevos

- **Eliminación y desarrollos:** `agrupaPasos`;
  `desarrollo` con `antes`, `despues`, `ceros` y `resalta`; `latex` con
  `ceros=False` y `resalta`; el método `posiciones_pivotes()`, que da
  pares (columna, fila); el escalonamiento (`L`, `R`, `ElimG`, `ElimGJ`)
  de cualquier `Sistema`, no solo de una `Matrix`; `GS(1)` guarda y
  muestra el desarrollo; `fracciones('pequeñas')`.
- **Subespacios y espacios afines:** la clase `Cartesianas` (de
  paramétricas a cartesianas, Sección 12.1 del libro); la función
  `ecuaciones`; el método `EcDespejadas`, y `en_funcion_de` también con
  polinomios y matrices; en `EcParametricas` y `EcCartesianas`, los
  argumentos `parametros`, `palabras`, `vector`, `vector_parametros`,
  `desarrolladas` e `incognitas`; `repre` para elegir la letra;
  subespacios de polinomios de distinto grado.
- **Parámetros:** `sust` se admite en `rango`, `es_invertible`,
  `es_singular`, `det`, `span`, `espacio_nulo`, `sel`, `SubEspacio` y
  `Cartesianas`, y puede ser una lista de pares, una tupla de pares, un
  par o un diccionario; `repsust` hace lo mismo en `Homogenea`, `SEL`,
  `Interseccion`, `Cartesianas`, `Determinante` y `DiagonalizaC` que en
  `K`.
- **Matrices por bloques:** `simbolosMatriz`, `simbolosVector` e
  `invertibles`; la eliminación usa un bloque como pivote cuando se sabe
  que tiene inversa.
- **Diagonalización:** `DiagonalizaC` con las flechas juntas o separadas;
  `DiagonalizaS` y `DiagonalizaO` funcionan con una matriz que tenga el
  símbolo `x`.
- **Otros:** los enteros de SymPy valen como índices y exponentes;
  comparaciones `==` de `SubEspacio`, `EAfin` y `SEL` entre sí y con
  otros objetos.

### Documentación

- **Guía de uso** nueva (`guia_de_uso.pdf`): cómo plantear un ejercicio
  con NAcAL y qué orden hace cada tarea, lección a lección, con enlaces
  al libro.
- Texto de ayuda en todos los nombres que exporta el módulo, y ejemplos
  `>>>` en las órdenes más usadas.
- Mensajes de error que dicen qué falla y cómo se escribe, en español y
  en inglés (`idioma('en')`).
