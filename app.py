from shiny import App, ui, render, reactive
import asyncio
from google import genai
import pandas as pd
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from wordcloud import WordCloud

# =====================================================================
# CONFIGURACIÓN DE APIS
# =====================================================================
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "TU_API_KEY_DE_GEMINI")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "TU_API_KEY_DE_OPENAI")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "TU_API_KEY_DE_GROQ")
# =====================================================================
# CARGA Y PREPARACIÓN DE DATOS 
# =====================================================================
csv_path = "spotify_analisis.csv"
if os.path.exists(csv_path):
    try:
        # Cargamos únicamente columnas relevantes para acelerar lectura y ahorrar RAM
        df_raw = pd.read_csv(
            csv_path,
            usecols=["review_rating", "sentiment_pred", "author_app_version", "review_text", "review_likes"],
            dtype={
                "review_rating": "float32",
                "sentiment_pred": "category",
                "author_app_version": "category",
                "review_text": "string",
                "review_likes": "float32"
            }
        ).dropna(subset=["sentiment_pred", "review_rating"])
        df_raw["review_likes"] = df_raw["review_likes"].fillna(0)
        
        # Muestra aleatoria de 100,000 registros para alta velocidad interactiva en el servidor
        if len(df_raw) > 100000:
            df_raw = df_raw.sample(n=100000, random_state=42)
    except Exception as e:
        print(f"Error al cargar el CSV de Spotify: {e}")
        df_raw = pd.DataFrame(columns=["review_rating", "sentiment_pred", "author_app_version", "review_text", "review_likes"])
else:
    df_raw = pd.DataFrame(columns=["review_rating", "sentiment_pred", "author_app_version", "review_text", "review_likes"])
# =====================================================================

app_ui = ui.page_sidebar(
    
    # Columna izquierda con checkboxes
    ui.sidebar(
        ui.input_checkbox("chk_1", "Positivo", value=True),
        ui.input_checkbox("chk_2", "Neutro", value=True),
        ui.input_checkbox("chk_3", "Negativo", value=True),
        title="Filtros"
    ),
    
    # Panel principal con las pestañas
    ui.navset_card_tab(
        ui.nav_panel(
            "Analisis de sentimiento",
            ui.div(
                ui.tags.style("""
                    body, .container-fluid, .page-sidebar, .sidebar-content {
                        background-color: #121212 !important;
                        color: #FFFFFF !important;
                    }
                    .card {
                        background-color: #181818 !important;
                        border: 1px solid #282828 !important;
                        color: #FFFFFF !important;
                        border-radius: 8px !important;
                    }
                    .card-header {
                        background-color: #212121 !important;
                        color: #1DB954 !important;
                        font-weight: bold !important;
                        border-bottom: 1px solid #282828 !important;
                    }
                    .sidebar {
                        background-color: #121212 !important;
                        border-right: 1px solid #282828 !important;
                        color: #FFFFFF !important;
                    }
                    .form-check-label {
                        color: #B3B3B3 !important;
                    }
                    .form-check-input:checked {
                        background-color: #1DB954 !important;
                        border-color: #1DB954 !important;
                    }
                    .nav-tabs .nav-link.active {
                        background-color: #181818 !important;
                        color: #1DB954 !important;
                        border-color: #282828 #282828 #181818 !important;
                    }
                    .nav-tabs .nav-link {
                        color: #B3B3B3 !important;
                    }
                """),
                ui.h2("Spotify Reviews Analytics", style="margin-top: 10px; margin-bottom: 20px; color: #1DB954; font-weight: bold; font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;"),
                ui.layout_column_wrap(
                    ui.card(
                        ui.card_header("Promedio de Likes por Calificación (Estrellas)"),
                        ui.output_plot("plot_likes_by_rating"),
                        full_screen=True
                    ),
                    ui.card(
                        ui.card_header("Longitud Promedio de Reseña por Sentimiento"),
                        ui.output_plot("plot_text_length_by_sentiment"),
                        full_screen=True
                    ),
                    width=1/2,
                    style="margin-bottom: 20px;"
                ),
                ui.layout_column_wrap(
                    ui.card(
                        ui.card_header("Top 10 Versiones de App con Peores Calificaciones"),
                        ui.output_plot("plot_worst_versions"),
                        full_screen=True
                    ),
                    ui.card(
                        ui.card_header("Nube de Palabras de las Reseñas"),
                        ui.output_plot("plot_wordcloud"),
                        full_screen=True
                    ),
                    width=1/2
                ),
                style="padding: 15px;"
            )
        ),
        ui.nav_panel(
            "ChatBot", 
            ui.div(
                ui.div(
                    ui.input_select(
                        "api_choice", 
                        "API:", 
                        choices={
                            "gemini": "Gemini", 
                            "openai": "OpenAI", 
                            "groq": "Groq"
                        }, 
                        selected="gemini",
                        width="100%"
                    ),
                    style="width: 200px; padding-right: 15px; display: flex; flex-direction: column; justify-content: flex-end; position: relative; top: 10px;"
                ),
                ui.div(
                    ui.chat_ui("chat", messages=["¡Hola! ¿En qué puedo ayudarte?"], height="700px", width="100%"),
                    style="flex-grow: 1; max-width: calc(100% - 250px);"
                ),
                style="display: flex; flex-direction: row; width: 100%;"
            )
        ),
        ui.nav_panel(
            "Dashboard Power BI", 
            ui.tags.iframe(
                title="Power BI Report",
                src="https://app.powerbi.com/reportEmbed?reportId=d4d9a603-2c3f-42b6-9652-029a20f28b3c&autoAuth=true&ctid=3d3b5645-eaaa-42ba-ac52-c931910a7f2f",
                width="100%",
                height="800px",
                allowFullScreen=True,
                style="border: none;"
            )
        ),
    )
)

def server(input, output, session):
    client = None
    if GEMINI_API_KEY and GEMINI_API_KEY != "TU_API_KEY_DE_GEMINI" and GEMINI_API_KEY != "":
        try:
            client = genai.Client(api_key=GEMINI_API_KEY)
        except Exception:
            pass

    chat = ui.Chat(id="chat")

    # =====================================================================
    # LÓGICA DE GRÁFICOS Y FILTRADO REACTIVO
    # =====================================================================
    @reactive.calc
    def filtered_df():
        sentiments = []
        if input.chk_1():
            sentiments.append("Positive")
        if input.chk_2():
            sentiments.append("Neutral")
        if input.chk_3():
            sentiments.append("Negative")
            
        if not sentiments:
            return pd.DataFrame(columns=["review_rating", "sentiment_pred", "author_app_version", "review_text"])
            
        return df_raw[df_raw["sentiment_pred"].isin(sentiments)]

    @render.plot
    def plot_likes_by_rating():
        df = filtered_df()
        fig, ax = plt.subplots(figsize=(6, 4))
        
        fig.patch.set_facecolor('#181818')
        ax.set_facecolor('#181818')
        
        if df.empty:
            ax.text(0.5, 0.5, "Seleccione al menos un filtro de sentimiento", 
                    ha="center", va="center", fontsize=12, color="#b3b3b3")
            ax.axis("off")
            return fig
            
        likes_by_rating = df.groupby("review_rating", observed=True)["review_likes"].mean()
        likes_by_rating = likes_by_rating.reindex([1.0, 2.0, 3.0, 4.0, 5.0], fill_value=0)
        
        bars = ax.bar(likes_by_rating.index.astype(str), likes_by_rating.values, color="#1DB954", edgecolor="none", width=0.6)
        
        for bar in bars:
            yval = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2.0, yval + 0.05 * (yval if yval > 0 else 1), f"{yval:.2f}", 
                    ha="center", va="bottom", fontsize=8, fontweight="bold", color="white")
                    
        ax.set_title("Apoyo de la Comunidad: Promedio de Likes por Calificación", fontsize=11, fontweight="bold", pad=12, color="#1DB954")
        ax.set_xlabel("Calificación (Estrellas)", fontsize=9, color="#b3b3b3")
        ax.set_ylabel("Promedio de Likes", fontsize=9, color="#b3b3b3")
        ax.tick_params(colors='#b3b3b3')
        for spine in ax.spines.values():
            spine.set_color('#282828')
        ax.grid(axis="y", linestyle="--", alpha=0.3, color="#282828")
        plt.tight_layout()
        return fig

    @render.plot
    def plot_text_length_by_sentiment():
        df = filtered_df()
        fig, ax = plt.subplots(figsize=(6, 4))
        
        fig.patch.set_facecolor('#181818')
        ax.set_facecolor('#181818')
        
        if df.empty:
            ax.text(0.5, 0.5, "Seleccione al menos un filtro de sentimiento", 
                    ha="center", va="center", fontsize=12, color="#b3b3b3")
            ax.axis("off")
            return fig
            
        lengths = df["review_text"].dropna().str.split().str.len()
        
        if lengths.empty:
            ax.text(0.5, 0.5, "Sin reseñas suficientes con texto", 
                    ha="center", va="center", fontsize=12, color="#b3b3b3")
            ax.axis("off")
            return fig
            
        temp_df = pd.DataFrame({
            "length": lengths,
            "sentiment": df.loc[lengths.index, "sentiment_pred"]
        })
        
        avg_len = temp_df.groupby("sentiment", observed=True)["length"].mean()
        avg_len = avg_len[avg_len > 0]
        
        if avg_len.empty:
            ax.text(0.5, 0.5, "Sin datos de texto suficientes", 
                    ha="center", va="center", fontsize=12, color="#b3b3b3")
            ax.axis("off")
            return fig
            
        colors = {"Positive": "#1DB954", "Neutral": "#B3B3B3", "Negative": "#CD1A2B"}
        bar_colors = [colors.get(c, "#000") for c in avg_len.index]
        
        bars = ax.bar(avg_len.index.astype(str), avg_len.values, color=bar_colors, width=0.5)
        
        for bar in bars:
            yval = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2.0, yval + 0.5, f"{yval:.1f} pal.", 
                    ha="center", va="bottom", fontsize=8, fontweight="bold", color="white")
                    
        ax.set_title("Longitud Promedio de Reseñas por Sentimiento", fontsize=11, fontweight="bold", pad=12, color="#1DB954")
        ax.set_xlabel("Sentimiento", fontsize=9, color="#b3b3b3")
        ax.set_ylabel("Promedio de palabras", fontsize=9, color="#b3b3b3")
        ax.tick_params(colors='#b3b3b3')
        for spine in ax.spines.values():
            spine.set_color('#282828')
        ax.grid(axis="y", linestyle="--", alpha=0.3, color="#282828")
        plt.tight_layout()
        return fig

    @render.plot
    def plot_worst_versions():
        df = filtered_df()
        fig, ax = plt.subplots(figsize=(6, 4))
        
        fig.patch.set_facecolor('#181818')
        ax.set_facecolor('#181818')
        
        if df.empty:
            ax.text(0.5, 0.5, "Seleccione al menos un filtro de sentimiento", 
                    ha="center", va="center", fontsize=12, color="#b3b3b3")
            ax.axis("off")
            return fig
            
        version_stats = df.groupby("author_app_version", observed=True).agg(
            avg_rating=("review_rating", "mean"),
            count=("review_rating", "count")
        )
        
        robust_versions = version_stats[version_stats["count"] >= 30]
        
        if robust_versions.empty:
            robust_versions = version_stats[version_stats["count"] >= 5]
            
        if robust_versions.empty:
            ax.text(0.5, 0.5, "Sin datos de versiones suficientes", 
                    ha="center", va="center", fontsize=12, color="#b3b3b3")
            ax.axis("off")
            return fig
            
        bottom_10 = robust_versions.sort_values(by="avg_rating").head(10)
        
        bars = ax.barh(bottom_10.index.astype(str), bottom_10["avg_rating"], color="#CD1A2B", height=0.6)
        
        for bar in bars:
            width = bar.get_width()
            ax.text(width + 0.1, bar.get_y() + bar.get_height()/2, f"{width:.2f}", 
                    ha="left", va="center", fontsize=8, fontweight="bold", color="white")
                    
        ax.set_title("Top 10 Versiones con Peores Calificaciones", fontsize=12, fontweight="bold", pad=10, color="#1DB954")
        ax.set_xlabel("Calificación Promedio", fontsize=9, color="#b3b3b3")
        ax.set_ylabel("Versión de App", fontsize=9, color="#b3b3b3")
        ax.set_xlim(0, 5.5)
        ax.tick_params(colors='#b3b3b3')
        for spine in ax.spines.values():
            spine.set_color('#282828')
        ax.grid(axis="x", linestyle="--", alpha=0.3, color="#282828")
        plt.tight_layout()
        return fig

    @render.plot
    def plot_wordcloud():
        df = filtered_df()
        fig, ax = plt.subplots(figsize=(6, 4))
        
        fig.patch.set_facecolor('#181818')
        ax.set_facecolor('#181818')
        
        if df.empty:
            ax.text(0.5, 0.5, "Seleccione al menos un filtro de sentimiento", 
                    ha="center", va="center", fontsize=12, color="#b3b3b3")
            ax.axis("off")
            return fig
            
        text_data = df["review_text"].dropna().sample(n=min(2000, len(df)), random_state=42).tolist()
        text = " ".join(text_data)
        
        if not text.strip():
            ax.text(0.5, 0.5, "Texto insuficiente para nube de palabras", 
                    ha="center", va="center", fontsize=12, color="#b3b3b3")
            ax.axis("off")
            return fig
            
        try:
            custom_stopwords = {
                "spotify", "app", "music", "song", "songs", "que", "y", "en", "el", "la", "los", "las", "un", "una",
                "de", "con", "por", "para", "es", "al", "del", "se", "lo", "como", "mas", "pero", "mi", "su", "sus",
                "me", "te", "le", "lo", "yo", "no", "si", "o", "u", "y", "a", "e", "the", "to", "and", "i", "it", "a", 
                "is", "in", "of", "for", "on", "this", "my", "with", "have", "you", "that"
            }
            
            wordcloud = WordCloud(
                width=800, 
                height=500, 
                background_color="#181818",
                colormap="Greens",
                max_words=100,
                stopwords=custom_stopwords
            ).generate(text)
            
            ax.imshow(wordcloud, interpolation="bilinear")
            ax.axis("off")
            ax.set_title("Palabras más comunes en Reseñas", fontsize=12, fontweight="bold", pad=10, color="#1DB954")
        except Exception as e:
            ax.text(0.5, 0.5, f"Error al generar nube: {str(e)}", 
                    ha="center", va="center", fontsize=12, color="#b3b3b3")
            ax.axis("off")
            
        plt.tight_layout()
        return fig


    @chat.on_user_submit
    async def handle_user_input(user_input: str):
        # Obtenemos el valor reactivo antes de entrar al generador asíncrono
        api_seleccionada = input.api_choice()
        
        # Generador de respuestas dependiendo de la API seleccionada
        async def stream_from_model():
            nonlocal client
            system_prompt = (
                "Eres un asistente experto enfocado únicamente en la plataforma de Spotify y análisis de sus datos. "
                "Si el usuario te pregunta o te pide hablar de CUALQUIER otro tema fuera de Spotify, "
                "debes responder amablemente que tu función se limita a esta plataforma musical y que solo "
                "puedes ayudar con temas, métricas, artistas y consultas relacionadas directamente con Spotify."
            )
            
            if api_seleccionada == "gemini":
                if not GEMINI_API_KEY or GEMINI_API_KEY == "TU_API_KEY_DE_GEMINI" or GEMINI_API_KEY == "":
                    yield "**Error**: No se ha configurado la API Key de Gemini.\n\nPor favor, edita la variable `GEMINI_API_KEY` al inicio de `app.py` con tu clave de API."
                    return
                
                if client is None:
                    try:
                        client = genai.Client(api_key=GEMINI_API_KEY)
                    except Exception as e:
                        yield f"**Error al inicializar el cliente de Gemini**:\n\n{str(e)}"
                        return

                try:
                    response = client.models.generate_content_stream(
                        model='gemini-3.5-flash',
                        contents=user_input,
                        config=genai.types.GenerateContentConfig(
                            system_instruction=system_prompt,
                        )
                    )
                    for chunk in response:
                        yield chunk.text
                except Exception as e:
                    yield f"**Error al conectar con Gemini**:\n\n{str(e)}"

            elif api_seleccionada == "openai":
                if not OPENAI_API_KEY or OPENAI_API_KEY == "TU_API_KEY_DE_OPENAI" or OPENAI_API_KEY == "":
                    yield "**Error**: No se ha configurado la API Key de OpenAI.\n\nPor favor, edita la variable `OPENAI_API_KEY` al inicio de `app.py` con tu clave de API."
                    return
                
                try:
                    import openai
                except ImportError:
                    yield " **Error**: La librería `openai` no está instalada.\n\nPara usar esta API, instálala ejecutando en tu terminal:\n```bash\npip install openai\n```"
                    return
                
                try:
                    from openai import AsyncOpenAI
                    client_oa = AsyncOpenAI(api_key=OPENAI_API_KEY)
                    
                    response = await client_oa.chat.completions.create(
                        model="gpt-4o-mini",
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_input}
                        ],
                        stream=True
                    )
                    async for chunk in response:
                        content = chunk.choices[0].delta.content
                        if content:
                            yield content
                except Exception as e:
                    yield f"**Error al conectar con OpenAI**:\n\n{str(e)}"

            elif api_seleccionada == "groq":
                if not GROQ_API_KEY or GROQ_API_KEY == "TU_API_KEY_DE_GROQ" or GROQ_API_KEY == "":
                    yield "**Error**: No se ha configurado la API Key de Groq.\n\nPor favor, edita la variable `GROQ_API_KEY` al inicio de `app.py` con tu clave de API."
                    return
                
                try:
                    import openai
                except ImportError:
                    yield "**Error**: La librería `openai` no está instalada.\n\nPara usar esta API, instálala ejecutando en tu terminal:\n```bash\npip install openai\n```"
                    return
                
                try:
                    from openai import AsyncOpenAI
                    client_groq = AsyncOpenAI(
                        api_key=GROQ_API_KEY,
                        base_url="https://api.groq.com/openai/v1"
                    )
                    
                    response = await client_groq.chat.completions.create(
                        model="llama-3.3-70b-versatile",
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_input}
                        ],
                        stream=True
                    )
                    async for chunk in response:
                        content = chunk.choices[0].delta.content
                        if content:
                            yield content
                except Exception as e:
                    yield f" **Error al conectar con Groq**:\n\n{str(e)}"

        # Enviamos las partes de la respuesta directo a la interfaz del chat
        await chat.append_message_stream(stream_from_model())

app = App(app_ui, server)
# comando para correr app.py: shiny run --reload app.py