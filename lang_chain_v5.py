from langchain_nvidia_ai_endpoints import ChatNVIDIA
from my_models import NVIDIA_LLAMA_VISION
from my_keys import NVIDIA_API_KEY
from my_helper import encode_image
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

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

print(respuesta_analisis)