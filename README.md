# 🎵 Spotify Analytics & Multi-LLM Chatbot Dashboard

Este es un panel de control interactivo desarrollado en **Python** con **Shiny**, diseñado para analizar datos de la plataforma de Spotify y proveer un asistente conversacional avanzado integrado con los principales proveedores de modelos de lenguaje (LLMs): **Gemini**, **OpenAI** y **Grok (xAI)**.

---

## aracterísticas Clave

* **🤖 ChatBot Multi-LLM**: Conversa con el asistente eligiendo en tiempo real tu proveedor de IA favorito:
  * **Gemini** (a través de `google-genai`).
  * **OpenAI** (a través de `openai`).
  * **Grok** (a través de `openai` apuntando a xAI).
* **Asistente Especializado**: El chatbot está programado con un *System Prompt* robusto para actuar como un experto exclusivo de Spotify y su ecosistema de datos.
* **Visualización de Power BI**: Pestaña dedicada con un reporte interactivo de Power BI embebido directamente en la aplicación.
* **Panel de Filtros Reactivo**: Barra lateral con controles y filtros dinámicos listos para procesar análisis de sentimientos (Positivo, Neutro, Negativo).

---

## Requisitos de Instalación

Sigue estos sencillos pasos para instalar las dependencias necesarias y ejecutar el proyecto en tu máquina local:

### 1. Clonar o Copiar los Archivos del Proyecto
Asegúrate de tener en tu carpeta de trabajo local los siguientes archivos esenciales:
* `app.py`: El código fuente principal de la aplicación.
* `requirements.txt`: El archivo con la lista de librerías requeridas.

### 2. Instalar las Dependencias
Abre tu terminal en la ruta del proyecto y ejecuta el siguiente comando para instalar automáticamente todas las librerías necesarias:

```bash
pip install -r requirements.txt
```

> **Nota**: Esto instalará `shiny` (el framework interactivo), `google-genai` (cliente para Gemini) y `openai` (cliente para OpenAI y Grok de xAI).

---

## 🔑 Configuración de las APIs

Antes de ejecutar la aplicación, abre el archivo `app.py` y localiza el bloque de **Configuración de APIs** al inicio del archivo para pegar tus claves (API Keys):

```python
# =====================================================================
# CONFIGURACIÓN DE APIS
# =====================================================================
GEMINI_API_KEY = "TU_API_KEY_DE_GEMINI"
OPENAI_API_KEY = "TU_API_KEY_DE_OPENAI"
XAI_API_KEY = "TU_API_KEY_DE_XAI_GROK"
# =====================================================================
```

> 💡 **Diseño Seguro**: Si seleccionas un proveedor en la aplicación cuya API Key no ha sido configurada o cuya librería no está instalada, el chat te mostrará instrucciones amigables en pantalla en lugar de detener la aplicación.

---

## 🏎️ Cómo Ejecutar la Aplicación

Para iniciar el servidor de desarrollo local de Shiny, ejecuta el siguiente comando en tu terminal:

```bash
shiny run app.py
```

Una vez ejecutado, abre tu navegador web en la dirección local indicada por la terminal (normalmente `http://127.0.0.1:8000`) para ver e interactuar con el dashboard.
