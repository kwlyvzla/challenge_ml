import streamlit as st
import pandas as pd
import joblib
import random
from groq import Groq

# --- 1. Configuración de la Página ---
st.set_page_config(page_title="Mantenimiento Predictivo Industrial", page_icon="🏭", layout="wide")

# --- 2. Configuración Segura de API Key ---
try:
    api_key = st.secrets["GROQ_API_KEY"]
except Exception:
    api_key = "gsk_TU_API_KEY_LOCAL_AQUI"  # Reemplaza localmente para probar; borra antes de subir a GitHub

# --- 3. Carga del Modelo Entrenado (.pkl) ---
@st.cache_resource
def cargar_modelo():
    return joblib.load('modelo_mantenimiento.pkl')

modelo = cargar_modelo()

# --- 4. Interfaz y Controles de Sensores ---
st.title("🏭 Sistema Predictivo de Mantenimiento Industrial")
st.write("Monitoreo de telemetría en tiempo real con **Machine Learning** y generación automática de Órdenes de Trabajo con **Groq API**.")

st.sidebar.header("🎛️ Telemetría de Sensores")
temperatura = st.sidebar.slider("Temperatura (°C)", 40.0, 120.0, 62.0, step=0.5)
vibracion = st.sidebar.slider("Vibración (mm/s)", 0.5, 12.0, 1.8, step=0.1)
horas = st.sidebar.slider("Horas de Operación", 0, 5000, 450, step=50)
presion = st.sidebar.slider("Presión (PSI)", 70.0, 160.0, 95.0, step=0.5)

# Tarjetas visuales de métricas
st.subheader("📡 Lecturas Actuales de Maquinaria")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Temperatura", f"{temperatura} °C")
col2.metric("Vibración", f"{vibracion} mm/s")
col3.metric("Operación", f"{horas} hrs")
col4.metric("Presión", f"{presion} PSI")

st.divider()

# --- 5. Evaluación Predictiva y Groq API ---
if st.button("🔍 Analizar Estado Operativo", type="primary"):
    datos_entrada = pd.DataFrame([{
        'temperatura_c': temperatura,
        'vibracion_mms': vibracion,
        'horas_operacion': horas,
        'presion_psi': presion
    }])

    prediccion = int(modelo.predict(datos_entrada)[0])
    probabilidades = modelo.predict_proba(datos_entrada)[0]
    prob_clase = probabilidades[prediccion] * 100

    st.subheader("📊 Diagnóstico del Modelo Predictivo")

    if prediccion == 0:
        st.success(f"✅ **Operación Normal** (Confianza del modelo: {prob_clase:.1f}%)")
        estado_desc = "0 - Operación Normal"
    elif prediccion == 1:
        st.warning(f"⚠️ **Mantenimiento Preventivo Requerido** (Confianza del modelo: {prob_clase:.1f}%)")
        estado_desc = "1 - Mantenimiento Preventivo"
    else:
        st.error(f"🚨 **FALLO CRÍTICO DETECTADO** (Confianza del modelo: {prob_clase:.1f}%)")
        estado_desc = "2 - Fallo Crítico (Paro Inmediato)"

    # --- 6. Generación de Dictamen u Orden de Trabajo con Groq ---
    st.subheader("📋 Documentación Técnica Automatizada (Groq API)")

    with st.spinner("Consultando modelo de IA industrial..."):
        try:
            client = Groq(api_key=api_key)
            modelos_activos = [
                m.id for m in client.models.list().data
                if not any(x in m.id.lower() for x in ["whisper", "guard", "tts", "playai", "embed"])
            ]

            if not modelos_activos:
                st.warning("⚠️ No se detectaron modelos de texto activos en Groq, pero el diagnóstico ML es válido.")
                st.stop()

            modelo_groq = next((m for m in modelos_activos if "llama" in m.lower()), modelos_activos[0])
            folio = f"OT-{random.randint(10000, 99999)}"

            system_prompt = (
                "Eres un Jefe de Mantenimiento Industrial experto en maquinaria automatizada, "
                "confiabilidad operacional y normas de seguridad industrial."
            )

            if prediccion == 0:
                user_prompt = f"""Analiza las siguientes lecturas estables de maquinaria:
- Temperatura: {temperatura} °C
- Vibración: {vibracion} mm/s
- Horas de operación: {horas} hrs
- Presión: {presion} PSI
- Diagnóstico: {estado_desc}

Redacta un **Dictamen Breve de Monitoreo Preventivo** en Markdown (máximo 2 párrafos cortos) confirmando la estabilidad operativa y la próxima ventana de inspección recomendada."""
            else:
                user_prompt = f"""Se ha detectado una anomalía en línea de producción:
- Temperatura: {temperatura} °C
- Vibración: {vibracion} mm/s
- Horas de operación: {horas} hrs
- Presión: {presion} PSI
- Nivel de Severidad: {estado_desc}

Genera una **Orden de Trabajo Técnico** formal en Markdown con exactamente estas secciones:
1. **Folio de Orden:** {folio} (Prioridad: {'URGENTE - PARO INMEDIATO' if prediccion == 2 else 'PROGRAMADA'})
2. **Diagnóstico Técnico:** Causa raíz probable según las variables alteradas.
3. **3 Acciones Técnicas:** Pasos concretos de intervención mecánica/eléctrica.
4. **Equipo de Protección Personal (EPP):** EPP obligatorio para ejecutar la intervención."""

            completion = client.chat.completions.create(
                model=modelo_groq,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.5,
                max_tokens=1024
            )

            st.caption(f"⚡ Generado con modelo: `{modelo_groq}`")
            st.markdown(completion.choices[0].message.content)

        except Exception as e:
            st.warning(f"⚠️ No se pudo generar la Orden de Trabajo con Groq (Error de API/Conexión): {e}")
            st.info("El diagnóstico de Machine Learning sigue operando de forma independiente.")