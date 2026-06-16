from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_cohere import ChatCohere
from my_models import NVIDIA_LLAMA_VISION
from my_keys import NVIDIA_API_KEY, COHERE_API_KEY
from my_helper import encode_image
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.globals import set_debug

set_debug(False)

llm = ChatNVIDIA(
    model = NVIDIA_LLAMA_VISION,
    api_key = NVIDIA_API_KEY
)

imagen = encode_image('datos/ejemplo_grafico.jpg')

template_analisis = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            Asume que eres analista de imagen. Tu principal tarea consiste en: analizar una imagen
            para extraer las informaciones mas relevantes de manera objetiva.

            # FORMATO DE SALIDA
            Descripción de la imagen: Tú  descripción de la imagen aquí.
            Etiquetas: Una lista con 3 palabras-clave separadas con coma. 
            """
        ),
        (   
            "user",
            [
                {
                    "type": "text",
                    "text": "Describe la imagen: "

                },
                {
                    "type": "image_url",
                    "image_url": "data:image/jpeg;base64,{imagen_informada}"
                }
            ]
        )
    ]
)

cadena_analisis = template_analisis | llm | StrOutputParser() # LCEL

respuesta_analisis = cadena_analisis.invoke({"imagen_informada":imagen})

print("\nRespuesta de Análisis:\n", respuesta_analisis)

template_respuesta = PromptTemplate(
    template =  """
                Genera un resumen, utilizando un lenguaje claro y objetivo, enfocado en el público colombiano.
                La idea es que la comunicación del resultado sea lo ás sencilla  posible, priorizando los registros
                para consultas posteriores

                # RESULTADO DE LA IMAGEN
                {respuesta_analisis_imagen}
                """,
                input_variables = ["respuesta_analisis_imagen"]
)

llm_cohere = ChatCohere(cohere_api_key = COHERE_API_KEY)

cadena_resumen = template_respuesta | llm_cohere | StrOutputParser() # LCEL

cadena_compuesta = (cadena_analisis | cadena_resumen)

respuesta = cadena_compuesta.invoke({"imagen_informada":imagen})

print("\nRespuesta de Encadenamiento:\n", respuesta)