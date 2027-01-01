"""Nombres que exporta `from nacal import *`."""
import types

import nacal
import nacal.nacal as modulo

# nombres públicos del módulo que deliberadamente NO se exportan
INTERNOS = {
    'warnings', 'NumberTypes', 'RistraTypes', 'CreaLista', 'es_ristra',
    'es_ristra_de_numeros', 'es_funcion_racional', 'elementoPivote',
    'elementoAntiPivote', 'fin_del_argumento', 'trozos_del_desarrollo',
    'flecha_resumen', 'TEXTOS_DE_SALIDA', 'idioma_en_uso', 'texto_de_salida', 'error_de_producto', 'error_de_indice', 'comprueba_indices_de_la_transformacion', 'transformaciones_hasta', 'error_de_dato_del_selector', 'error_no_cuadrada', 'error_singular', 'cuantos',
    'TexDesarrollo', 'texYpasos', 'sin_pasos', 'estructura', 'SistemaSimbol', 'lista_de_reglas', 'exponente_tex', 'enteros_de_python', 'combinacion_texto',
    'fracciones_en_uso', 'salto_de_fila', 'en_un_notebook', 'muestra_tex',
    'no_conmuta', 'SimboloMatriz', 'SimboloMatrizInvertible', 'SimboloVector', 'bloques_invertibles',
    'tiene_inversa', 'TEX_DE_BLOQUES', 'es_bloque_vector', 'letra_en_negrita', 'nombres_indicados',
    'CodigoLatex', 'nombres_de_incognitas', 'ecuaciones_alineadas', 'celdas_de_sumandos',
    'escritura_de_los_bloques',
    'componentes_del_tex', 'bloques_sin_ceros', 'ceros_por_sistema', 'posiciones_resaltadas', 'resalta_por_sistema', 'retoca_tex',
}


def test_todo_lo_exportado_existe():
    assert len(set(modulo.__all__)) == len(modulo.__all__)
    for nombre in modulo.__all__:
        assert hasattr(modulo, nombre), nombre
        assert hasattr(nacal, nombre), nombre

def test_cada_nombre_publico_esta_clasificado():
    """Al añadir algo al módulo hay que decidir si se exporta o es interno"""
    publicos = {n for n in dir(modulo) if not n.startswith('_')}
    assert publicos == set(modulo.__all__) | INTERNOS
    assert not set(modulo.__all__) & INTERNOS

def test_import_estrella():
    entorno = {}
    exec('from nacal import *', entorno)
    assert set(entorno) - {'__builtins__'} == set(modulo.__all__)
    assert isinstance(entorno['sympy'], types.ModuleType)
    assert 'warnings' not in entorno and 'trozos_del_desarrollo' not in entorno


def test_la_lista_de_la_documentacion_coincide_con_INTERNOS():
    """La lista de nombres internos de nacal_src.org es la de INTERNOS"""
    import pathlib, re
    org = (pathlib.Path(__file__).parent.parent / 'nacal_src.org').read_text(encoding='utf-8')
    parrafo = org.split('No se exportan (aunque siguen disponibles', 1)[1].split('Una prueba (=tests/', 1)[0]
    en_la_documentacion = set(re.findall(r'=([A-Za-z_][A-Za-z_0-9]*)=', parrafo))
    assert en_la_documentacion == INTERNOS, (sorted(INTERNOS - en_la_documentacion),
                                             sorted(en_la_documentacion - INTERNOS))


def test_lo_de_uso_interno_no_esta_a_la_vista():
    """Ningún nombre exportado, ni método sin guion bajo de una clase exportada, dice «uso interno» en su ayuda"""
    import inspect
    a_la_vista = []
    for nombre in modulo.__all__:
        objeto = getattr(modulo, nombre)
        if 'so interno' in (inspect.getdoc(objeto) or '')[:60]:
            a_la_vista.append(nombre)
        if inspect.isclass(objeto):
            for metodo, funcion in vars(objeto).items():
                if not metodo.startswith('_') and 'so interno' in (inspect.getdoc(funcion) or '')[:60]:
                    a_la_vista.append(nombre + '.' + metodo)
    assert not a_la_vista, a_la_vista
