# Prompt con Problemas

**Hipótesis**

El LLM (NVIDIA_LLAMA_VISION) no entiende claramente el formato esperado para `Action Input`, ya que se esta trabajando en una zona típica de ReAct clásico: **prompt engineering para herramientas**

**Original**:

```python
description: str = """
Utiliza esta herramienta siempre que te sea solicitada la explicación de un contenido a las personas.

# ENTRADA REQUERIDA
- 'tema' (str) : Tema principal informado en la pregunta del usuario.
"""
```

**Modificado**:

```python
description: str = """
Utiliza esta herramienta cuando el usuario solicite una explicación.

La entrada DEBE ser un diccionario Python serializado con la estructura:

{'tema': '<tema_a_explicar>'}

Ejemplo:

{'tema': 'Python'}

IMPORTANTE:
Nunca envíes únicamente el texto del tema.
Siempre envía el diccionario completo.
"""
```

En el código se mantendrá la solución basada en prompt para entender cómo funciona ReAct, porque permite comprender, el siguiente flujo:

```text
Prompt
 ↓
LLM
 ↓
Action Input
 ↓
Tool
```

Sin embargo, en sistemas reales, normalmente se termina migrando a `args_schema` o `Tool Calling` para que el formato ya no dependa del prompt sino del contrato de la herramienta.

Lo interesante del hallazgo es que demuestra que el modelo sí era capaz de generar el diccionario; simplemente no se le había pedido de forma suficientemente explícita. Esa es una lección muy importante cuando se trabaja con agentes **ReAct**.