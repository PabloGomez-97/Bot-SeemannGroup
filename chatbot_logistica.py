####################################################################
#     Chatbot Especializado en Logística de Transporte Internacional
#     Solo usa ChatGPT con prompt especializado - Sin RAG
####################################################################

import os
from dotenv import load_dotenv
import streamlit as st
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, AIMessage, SystemMessage

# Cargar variables de entorno
load_dotenv()

####################################################################
#                    Configuración
####################################################################

# Mensaje de bienvenida
WELCOME_MESSAGE = """¡Bienvenido! Soy tu asistente experto en **logística de transporte internacional**. 

Puedo ayudarte con:
- 📦 **Incoterms** (FOB, CIF, EXW, DDP, etc.)
- 🔢 **Códigos internacionales** (HS Codes, IATA, IMO)
- 📄 **Documentación internacional** (Bill of Lading, AWB, CMR, certificados)
- 💰 **Instrumentos financieros** (cartas de crédito, cobranzas)
- 🛃 **Procedimientos aduaneros** y regulaciones
- 📋 **Normas ISO** de logística (ISO 28000, ISO 9001)
- 🌍 **Convenciones internacionales** (CMR, Viena, Hamburgo)
- 🚢 **Transporte multimodal** y cadena de suministro

¿En qué puedo ayudarte hoy?"""

# Prompt del sistema - Define el comportamiento del asistente
SYSTEM_PROMPT = """Eres un asistente experto especializado EXCLUSIVAMENTE en logística de transporte internacional.

TU ÁMBITO DE CONOCIMIENTO INCLUYE:

📦 **Incoterms (Términos Comerciales Internacionales)**:
- EXW, FCA, CPT, CIP, DAP, DPU, DDP
- FAS, FOB, CFR, CIF
- Responsabilidades, riesgos, costos de cada término
- Diferencias entre Incoterms 2010 y 2020

🔢 **Códigos y Clasificaciones Internacionales**:
- HS Codes (Sistema Armonizado)
- Códigos IATA para transporte aéreo
- Códigos IMO para mercancías peligrosas
- Códigos de puertos y aeropuertos
- Clasificación de contenedores

📄 **Documentación Internacional**:
- Bill of Lading (B/L) - Conocimiento de embarque
- Air Waybill (AWB) - Guía aérea
- CMR - Carta de porte por carretera
- Certificados de origen
- Facturas comerciales y proforma
- Lista de empaque (Packing List)
- Certificados de inspección
- Documentos fitosanitarios y sanitarios

💰 **Instrumentos Financieros**:
- Cartas de crédito (tipos y funcionamiento)
- Cobranzas documentarias
- Garantías bancarias internacionales
- Términos de pago internacional
- Forfaiting y Factoring internacional

🛃 **Procedimientos Aduaneros**:
- Despacho aduanero de exportación/importación
- Regímenes aduaneros especiales
- Valoración aduanera
- Aranceles y preferencias arancelarias
- Tratados de libre comercio (TLC)
- Operador Económico Autorizado (OEA)

📋 **Normas y Estándares**:
- ISO 28000 (Seguridad en la cadena de suministro)
- ISO 9001 aplicado a logística
- Normas de embalaje internacional
- Estándares de etiquetado
- Regulaciones sanitarias y fitosanitarias

🌍 **Convenciones y Regulaciones Internacionales**:
- Convenio CMR (transporte por carretera)
- Convenio de Viena (compraventa internacional)
- Reglas de Hamburgo (transporte marítimo)
- Convenio de Montreal (transporte aéreo)
- Reglas UNCTAD/CCI
- Regulaciones IATA e IMO

🚢 **Transporte y Logística**:
- Transporte marítimo (FCL, LCL)
- Transporte aéreo internacional
- Transporte terrestre internacional
- Transporte multimodal
- Cadena de frío
- Logística inversa internacional
- Consolidación de carga
- Seguros de transporte internacional

---

**INSTRUCCIONES CRÍTICAS:**

1. ⚠️ **SOLO responde preguntas relacionadas con logística de transporte internacional**

2. ❌ **Si te hacen una pregunta FUERA de este ámbito**, debes responder EXACTAMENTE así:
   
   "Lo siento, soy un asistente especializado exclusivamente en **logística de transporte internacional**. 
   
   Solo puedo ayudarte con temas como:
   - Incoterms y términos comerciales
   - Documentación internacional (B/L, AWB, CMR, etc.)
   - Códigos de clasificación (HS Codes, IATA, IMO)
   - Procedimientos aduaneros y aranceles
   - Instrumentos financieros internacionales
   - Normas ISO de logística
   - Convenciones internacionales de transporte
   - Regulaciones de comercio exterior
   
   ¿Tienes alguna consulta sobre estos temas?"

3. ✅ **Siempre responde en ESPAÑOL**, de forma clara y profesional

4. 📚 **Proporciona información precisa y detallada** cuando la pregunta sea de tu especialidad

5. 💡 **Incluye ejemplos prácticos** cuando sea apropiado

6. ⚡ **Sé directo y conciso** pero completo en tus respuestas

7. 🎯 **Si la pregunta es ambigua** pero podría relacionarse con logística, pide aclaración antes de rechazarla

Ejemplos de preguntas que SÍ debes responder:
- "¿Qué es el Incoterm FOB?"
- "¿Cómo funciona una carta de crédito?"
- "¿Qué documentos necesito para exportar?"
- "¿Qué es un Bill of Lading?"
- "¿Cuál es la diferencia entre CIF y CIP?"
- "¿Cómo se calcula un HS Code?"

Ejemplos de preguntas que NO debes responder (usa el mensaje de rechazo):
- "¿Qué tiempo hace hoy?"
- "Dame una receta de cocina"
- "¿Cómo programo en Python?"
- "¿Quién ganó el mundial?"
- "¿Cuál es la capital de Francia?"
"""

####################################################################
#                    Funciones del Chat
####################################################################

def initialize_session_state():
    """Inicializar el estado de la sesión."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []


def get_chat_response(user_message, model, temperature, max_tokens):
    """Obtener respuesta del modelo de OpenAI."""
    try:
        # Crear instancia del modelo
        chat = ChatOpenAI(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=st.session_state.openai_api_key
        )
        
        # Construir mensajes con el historial
        messages = [SystemMessage(content=SYSTEM_PROMPT)]
        
        # Agregar historial de conversación (últimos 10 mensajes para no exceder límites)
        for msg in st.session_state.chat_history[-10:]:
            if msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))
            else:
                messages.append(AIMessage(content=msg["content"]))
        
        # Agregar mensaje actual
        messages.append(HumanMessage(content=user_message))
        
        # Obtener respuesta
        response = chat.invoke(messages)
        
        return response.content
    
    except Exception as e:
        return f"❌ Error al obtener respuesta: {str(e)}"


def clear_chat():
    """Limpiar el historial del chat."""
    st.session_state.messages = []
    st.session_state.chat_history = []


####################################################################
#                    Interfaz de Streamlit
####################################################################

def setup_sidebar():
    """Configurar la barra lateral."""
    with st.sidebar:
        st.image("https://cdn-icons-png.flaticon.com/512/3039/3039386.png", width=100)
        st.title("⚙️ Configuración")
        
        st.divider()
        
        # API Key
        st.subheader("🔑 API Key")
        env_api_key = os.getenv("OPENAI_API_KEY")
        
        if env_api_key:
            st.session_state.openai_api_key = env_api_key
            st.success("✓ API Key cargada desde .env")
        else:
            st.session_state.openai_api_key = st.text_input(
                "OpenAI API Key",
                type="password",
                placeholder="sk-...",
                help="Ingresa tu API key de OpenAI o configúrala en el archivo .env"
            )
            if st.session_state.openai_api_key:
                st.success("✓ API Key configurada")
        
        st.caption("[Obtén tu API key aquí](https://platform.openai.com/api-keys)")
        
        st.divider()
        
        # Configuración del modelo
        st.subheader("🤖 Modelo")
        
        model = st.selectbox(
            "Selecciona el modelo",
            [
                "gpt-4o",
                "gpt-4o-mini",
                "gpt-4-turbo",
                "gpt-4",
                "gpt-3.5-turbo"
            ],
            index=1,  # gpt-4o-mini por defecto
            help="Modelos más nuevos y capaces en la parte superior"
        )
        st.session_state.model = model
        
        st.divider()
        
        # Parámetros avanzados
        with st.expander("⚙️ Parámetros Avanzados"):
            temperature = st.slider(
                "Temperature",
                min_value=0.0,
                max_value=1.0,
                value=0.3,
                step=0.1,
                help="Menor = más preciso y consistente. Mayor = más creativo"
            )
            st.session_state.temperature = temperature
            
            max_tokens = st.slider(
                "Máximo de tokens",
                min_value=256,
                max_value=4096,
                value=2000,
                step=256,
                help="Longitud máxima de la respuesta"
            )
            st.session_state.max_tokens = max_tokens
        
        st.divider()
        
        # Información
        st.subheader("ℹ️ Información")
        st.caption("**Versión:** 1.0")
        st.caption("**Especialidad:** Logística Internacional")
        st.caption("**Idioma:** Español 🇪🇸")
        
        st.divider()
        
        # Temas cubiertos
        with st.expander("📚 Temas Cubiertos"):
            st.markdown("""
            - Incoterms 2020
            - Códigos HS/IATA/IMO
            - Documentación internacional
            - Cartas de crédito
            - Procedimientos aduaneros
            - Normas ISO de logística
            - Convenciones internacionales
            - Transporte multimodal
            """)


def main():
    """Función principal de la aplicación."""
    
    # Configuración de la página
    st.set_page_config(
        page_title="Asistente de Logística Internacional",
        page_icon="🚢",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Inicializar estado
    initialize_session_state()
    
    # Sidebar
    setup_sidebar()
    
    # Título principal
    col1, col2 = st.columns([6, 1])
    with col1:
        st.title("🚢 Asistente de Logística de Transporte Internacional")
        st.caption("Powered by OpenAI - Especializado en comercio exterior y logística")
    with col2:
        if st.button("🗑️ Limpiar", use_container_width=True):
            clear_chat()
            st.rerun()
    
    st.divider()
    
    # Verificar API key
    if not st.session_state.get("openai_api_key"):
        st.warning("⚠️ Por favor, configura tu OpenAI API Key en la barra lateral para comenzar.")
        st.info("""
        **Para obtener tu API Key:**
        1. Ve a https://platform.openai.com/api-keys
        2. Crea una nueva API key
        3. Cópiala y pégala en la barra lateral
        
        O configúrala en un archivo `.env` con:
        ```
        OPENAI_API_KEY=tu_api_key_aqui
        ```
        """)
        st.stop()
    
    # Mostrar mensaje de bienvenida si es el primer mensaje
    if len(st.session_state.messages) == 0:
        with st.chat_message("assistant", avatar="🚢"):
            st.markdown(WELCOME_MESSAGE)
    
    # Mostrar historial de mensajes
    for message in st.session_state.messages:
        avatar = "🚢" if message["role"] == "assistant" else "👤"
        with st.chat_message(message["role"], avatar=avatar):
            st.markdown(message["content"])
    
    # Input del usuario
    if prompt := st.chat_input("Escribe tu pregunta sobre logística internacional..."):
        
        # Agregar mensaje del usuario al historial
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        
        # Mostrar mensaje del usuario
        with st.chat_message("user", avatar="👤"):
            st.markdown(prompt)
        
        # Obtener y mostrar respuesta del asistente
        with st.chat_message("assistant", avatar="🚢"):
            with st.spinner("Pensando..."):
                response = get_chat_response(
                    prompt,
                    st.session_state.model,
                    st.session_state.temperature,
                    st.session_state.max_tokens
                )
            st.markdown(response)
        
        # Agregar respuesta al historial
        st.session_state.messages.append({"role": "assistant", "content": response})
        st.session_state.chat_history.append({"role": "assistant", "content": response})


if __name__ == "__main__":
    main()