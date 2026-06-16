from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_core.messages import HumanMessage
from my_models import NVIDIA_LLAMA_VISION
from my_keys import NVIDIA_API_KEY
from my_helper import encode_image

llm = ChatNVIDIA(
    model = NVIDIA_LLAMA_VISION,
    api_key = NVIDIA_API_KEY
)

imagen = encode_image('datos/ejemplo_grafico.jpg')

pregunta = "Describe la imagen: "

mensaje = HumanMessage(
    content = [
        {
            "type": "text",
            "text": pregunta
        },
        {
            "type": "image_url",
            "image_url": {
                "url": f'data:image/jpeg;base64,{imagen}'
            }
        }
    ]
)

respuesta = llm.invoke([mensaje])

print(respuesta.content)