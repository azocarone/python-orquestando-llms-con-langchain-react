# Se importa la clase desde el archivo modelo: detalles_imagen.py

from detalles_imagen import DetallesImagen

# --- 1. INSTANCIACIÓN ---

# Pasar los datos requeridos por la clase
nueva_imagen = DetallesImagen(
    titulo = "Atardecer en la playa",
    descripcion = "Una foto de larga exposición que muestra el sol ocultándose en el horizonte con tonos rojizos y morados.",
    etiqueta = ["playa", "atardecer", "naturaleza"]
)

# --- 2. CÓMO USARLA ---

# Acceder a los atributos directamente:
print(f"Título: {nueva_imagen.titulo}")
print(f"Etiquetas: {nueva_imagen.etiqueta}")

# Convertir el objeto a un diccionario estándar de Python:
datos_dict = nueva_imagen.model_dump()
print(datos_dict)

# Convertir el objeto a una cadena de texto en formato JSON:
datos_json = nueva_imagen.model_dump_json()
print(datos_json)