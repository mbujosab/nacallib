#!/bin/sh
# Exporta nacal_src.org a nacal_src.pdf sin abrir Emacs, con la configuración
# de Emacs del usuario (~/.emacs.d).
#
# Ejecuta antes el bloque NombreEnChunksDeCodigo, que pone el nombre de cada
# trozo de código sobre su recuadro y parte las líneas largas. Al acabar dice
# si ha habido errores, referencias sin definir o líneas que se salen del
# margen más de 5pt, y borra los ficheros auxiliares.
#
# Uso, desde cualquier carpeta:   sh herramientas/exporta_pdf.sh [documento]
# El documento es nacal_src (por defecto) o guia_de_uso.
#
# Los resultados de los ejemplos no se vuelven a calcular al exportar: para
# eso está herramientas/actualiza_resultados.py.

cd "$(dirname "$0")/.." || exit 1
doc=${1:-nacal_src}
doc=${doc%.org}
[ -f "$doc.org" ] || { echo "No existe $doc.org"; exit 1; }

if [ -L ".#$doc.org" ]; then
    echo "AVISO: $doc.org tiene cambios sin guardar en Emacs; se exporta lo que hay en disco"
fi

# Emacs abre un núcleo de Jupyter para los bloques jupyter-python y acaba sin cerrarlo:
# se anotan los que hay antes y se cierran después los nuevos que trabajan en esta carpeta.
nucleos_antes=$(pgrep -u "$(id -u)" -f ipykernel_launcher | sort)

emacs --batch --init-directory ~/.emacs.d \
      -l ~/.emacs.d/early-init.el -l ~/.emacs.d/init.el \
      --eval '(setq enable-local-variables :all enable-local-eval t org-latex-remove-logfiles nil)' \
      "$doc.org" \
      --eval '(let ((org-confirm-babel-evaluate nil)) (when (org-babel-find-named-block "NombreEnChunksDeCodigo") (org-babel-goto-named-src-block "NombreEnChunksDeCodigo") (org-babel-execute-src-block)))' \
      -f org-latex-export-to-pdf 2>&1 | tail -2

for pid in $(pgrep -u "$(id -u)" -f ipykernel_launcher | sort); do
    echo "$nucleos_antes" | grep -qx "$pid" && continue
    [ "$(readlink /proc/"$pid"/cwd 2>/dev/null)" = "$(pwd -P)" ] && kill "$pid" 2>/dev/null
done

# Desde la 0.5.41 (capítulo «NAcAL por tareas» al principio, con muchas referencias hacia
# delante) las pasadas de la exportación no bastan: se repite LuaLaTeX mientras lo pida.
for pasada in 1 2 3; do
    [ -f "$doc".tex ] && [ -f "$doc".log ] || break
    grep -q 'Rerun to get\|undefined' "$doc".log || break
    lualatex -shell-escape -interaction nonstopmode "$doc".tex > /dev/null 2>&1
done

estado=0
if [ ! -f "$doc".log ]; then
    echo "No se ha generado $doc.log: la exportación ha fallado"
    exit 1
fi
grep 'Output written' "$doc".log || { echo "No se ha escrito el PDF"; estado=1; }
if grep -q '^!' "$doc".log; then
    echo "ERRORES de LaTeX:"; grep -n -A2 '^!' "$doc".log | head -20; estado=1
fi
if grep -q 'undefined' "$doc".log; then
    echo "Referencias sin definir:"; grep -n 'undefined' "$doc".log | head; estado=1
fi
if [ "$doc" = nacal_src ] && ! grep -q 'label={' nacal_src.tex; then
    echo "Los trozos de código han salido sin su nombre"; estado=1
fi
desbordes=$(grep 'Overfull \\hbox' "$doc".log |
            sed 's/.*(\([0-9.]*\)pt too wide).*/\1/' | awk '$1 > 5' | wc -l)
if [ "$desbordes" -gt 0 ]; then
    echo "Líneas que se salen del margen más de 5pt: $desbordes"
    grep 'Overfull \\hbox' "$doc".log | awk -F'[(p]' '$2+0 > 5' | head
    estado=1
fi
[ "$estado" -eq 0 ] && echo "Sin errores, sin referencias rotas y nada se sale del margen"

rm -f "$doc".log "$doc".fdb_latexmk "$doc".fls "$doc".tex
exit $estado
