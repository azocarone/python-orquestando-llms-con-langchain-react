from langchain_classic.agents import AgentExecutor
from orquestador import AgenteOrquestador

def main():
    agente = AgenteOrquestador()

    ejecutor = AgentExecutor(
        agent = agente.agente,
        tools = agente.tools,
        verbose = True
    )

    #pregunta = "Realiza el análisis de la imagen ejemplo_grafico.jpg"
    pregunta = "Quiero que me expliques cómo funcionan los desvíos condicionales"

    respuesta = ejecutor.invoke({"input" : pregunta})

    print("\nRespuesta Final:\n", respuesta)

if __name__ == "__main__":
    main()