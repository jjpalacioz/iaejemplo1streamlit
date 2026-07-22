import streamlit as st
import pandas as pd
import numpy as np

# Configuración de la página
st.set_page_config(
    page_title="IA Ejemplo 1",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Título principal
st.title("🤖 Aplicación de IA - Ejemplo 1")

# Barra lateral
st.sidebar.header("Configuración")
usuario_nombre = st.sidebar.text_input("¿Cuál es tu nombre?", placeholder="Juan")

# Contenido principal
st.markdown("---")
st.header("Bienvenido a nuestra aplicación de IA")

# Crear dos columnas
col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Datos de Ejemplo")
    # Generar datos de ejemplo
    datos = {
        'Mes': ['Enero', 'Febrero', 'Marzo', 'Abril', 'Mayo', 'Junio'],
        'Ventas': [100, 150, 200, 180, 220, 250],
        'Gastos': [80, 100, 120, 110, 130, 140]
    }
    df = pd.DataFrame(datos)
    st.dataframe(df, use_container_width=True)

with col2:
    st.subheader("📈 Gráfico de Ventas")
    st.line_chart(df[['Ventas', 'Gastos']])

st.markdown("---")

# Sección interactiva
st.header("🎯 Interacción")

if usuario_nombre:
    st.success(f"¡Hola {usuario_nombre}! 👋")
else:
    st.info("Por favor, ingresa tu nombre en la barra lateral")

# Selector de opciones
opcion = st.selectbox(
    "Elige una opción:",
    ["Opción 1", "Opción 2", "Opción 3"]
)

st.write(f"Seleccionaste: {opcion}")

# Slider
valor = st.slider("Ajusta el valor:", min_value=0, max_value=100, value=50)
st.write(f"Valor actual: {valor}")

st.markdown("---")

# Pie de página
st.markdown("""
    <div style='text-align: center; color: gray; padding: 20px;'>
        <p>Desarrollado con ❤️ usando Streamlit</p>
        <p>© 2026 - IA Ejemplo 1</p>
    </div>
""", unsafe_allow_html=True)
