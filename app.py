import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings('ignore')

# Configuración de la página
st.set_page_config(
    page_title="IA Ejemplo 1 - Análisis Estadístico",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Configurar estilo
sns.set_style("darkgrid")
plt.rcParams['figure.figsize'] = (12, 6)

# Título principal
st.title("🤖 Análisis Estadístico Tradicional - Simulación de Ventas")

# Barra lateral
st.sidebar.header("⚙️ Configuración")
usuario_nombre = st.sidebar.text_input("¿Cuál es tu nombre?", placeholder="Juan")
periodo_meses = st.sidebar.slider("Período de análisis (meses):", 6, 60, 24)
semilla = st.sidebar.checkbox("Usar semilla fija (reproducible)", value=True)

# Generar datos simulados
if semilla:
    np.random.seed(42)
else:
    np.random.seed(None)

# Crear datos simulados
meses = pd.date_range(start='2024-01-01', periods=periodo_meses, freq='M')
mes_num = np.arange(1, periodo_meses + 1)

# Simulación de ventas con tendencia y ruido
ventas_base = 5000 + mes_num * 150
ventas = ventas_base + np.random.normal(0, 800, periodo_meses)
ventas = np.maximum(ventas, 1000)  # Asegurar valores positivos

# Simulación de gastos correlacionados con ventas
gastos = 3000 + ventas * 0.45 + np.random.normal(0, 400, periodo_meses)
gastos = np.maximum(gastos, 500)

# Calcular ganancia
ganancia = ventas - gastos

# Crear DataFrame
df = pd.DataFrame({
    'Fecha': meses,
    'Mes': meses.strftime('%b %Y'),
    'Ventas': ventas.round(2),
    'Gastos': gastos.round(2),
    'Ganancia': ganancia.round(2),
    'Mes_Num': mes_num
})

# Contenido principal
st.markdown("---")
st.header("📊 Datos de Simulación")

# Saludo personalizado
if usuario_nombre:
    st.success(f"¡Hola {usuario_nombre}! 👋 Aquí está tu análisis estadístico")
else:
    st.info("Por favor, ingresa tu nombre en la barra lateral")

# Mostrar datos
st.subheader("Base de Datos Simulada")
st.dataframe(df, use_container_width=True, hide_index=True)

st.markdown("---")

# ANÁLISIS ESTADÍSTICO DESCRIPTIVO
st.header("📈 Análisis Estadístico Descriptivo")

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Ventas")
    st.metric("Promedio", f"${df['Ventas'].mean():,.2f}")
    st.metric("Desv. Estándar", f"${df['Ventas'].std():,.2f}")
    st.metric("Mínimo", f"${df['Ventas'].min():,.2f}")
    st.metric("Máximo", f"${df['Ventas'].max():,.2f}")

with col2:
    st.subheader("Gastos")
    st.metric("Promedio", f"${df['Gastos'].mean():,.2f}")
    st.metric("Desv. Estándar", f"${df['Gastos'].std():,.2f}")
    st.metric("Mínimo", f"${df['Gastos'].min():,.2f}")
    st.metric("Máximo", f"${df['Gastos'].max():,.2f}")

with col3:
    st.subheader("Ganancia")
    st.metric("Promedio", f"${df['Ganancia'].mean():,.2f}")
    st.metric("Desv. Estándar", f"${df['Ganancia'].std():,.2f}")
    st.metric("Mínimo", f"${df['Ganancia'].min():,.2f}")
    st.metric("Máximo", f"${df['Ganancia'].max():,.2f}")

st.markdown("---")

# ESTADÍSTICAS RESUMIDAS
st.subheader("📋 Tabla de Estadísticas")
estadisticas = pd.DataFrame({
    'Métrica': ['Media', 'Mediana', 'Desv. Estándar', 'Varianza', 'Asimetría', 'Curtosis', 'Rango'],
    'Ventas': [
        df['Ventas'].mean(),
        df['Ventas'].median(),
        df['Ventas'].std(),
        df['Ventas'].var(),
        stats.skew(df['Ventas']),
        stats.kurtosis(df['Ventas']),
        df['Ventas'].max() - df['Ventas'].min()
    ],
    'Gastos': [
        df['Gastos'].mean(),
        df['Gastos'].median(),
        df['Gastos'].std(),
        df['Gastos'].var(),
        stats.skew(df['Gastos']),
        stats.kurtosis(df['Gastos']),
        df['Gastos'].max() - df['Gastos'].min()
    ],
    'Ganancia': [
        df['Ganancia'].mean(),
        df['Ganancia'].median(),
        df['Ganancia'].std(),
        df['Ganancia'].var(),
        stats.skew(df['Ganancia']),
        stats.kurtosis(df['Ganancia']),
        df['Ganancia'].max() - df['Ganancia'].min()
    ]
})

st.dataframe(estadisticas.round(2), use_container_width=True, hide_index=True)

st.markdown("---")

# VISUALIZACIONES
st.header("📊 Visualizaciones")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Series Temporales", "Distribuciones", "Correlación", "Regresión", "Box Plot"])

with tab1:
    st.subheader("Series Temporales de Ventas, Gastos y Ganancia")
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(df['Fecha'], df['Ventas'], marker='o', label='Ventas', linewidth=2, markersize=4)
    ax.plot(df['Fecha'], df['Gastos'], marker='s', label='Gastos', linewidth=2, markersize=4)
    ax.plot(df['Fecha'], df['Ganancia'], marker='^', label='Ganancia', linewidth=2, markersize=4)
    ax.set_xlabel('Fecha', fontsize=11)
    ax.set_ylabel('Cantidad ($)', fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig)

with tab2:
    st.subheader("Distribuciones de Probabilidad")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(df['Ventas'], bins=15, color='skyblue', edgecolor='black', alpha=0.7)
        ax.axvline(df['Ventas'].mean(), color='red', linestyle='--', linewidth=2, label=f'Media: ${df["Ventas"].mean():,.0f}')
        ax.set_xlabel('Ventas ($)', fontsize=10)
        ax.set_ylabel('Frecuencia', fontsize=10)
        ax.set_title('Distribución de Ventas', fontsize=11, fontweight='bold')
        ax.legend()
        st.pyplot(fig)
    
    with col2:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(df['Gastos'], bins=15, color='lightcoral', edgecolor='black', alpha=0.7)
        ax.axvline(df['Gastos'].mean(), color='darkred', linestyle='--', linewidth=2, label=f'Media: ${df["Gastos"].mean():,.0f}')
        ax.set_xlabel('Gastos ($)', fontsize=10)
        ax.set_ylabel('Frecuencia', fontsize=10)
        ax.set_title('Distribución de Gastos', fontsize=11, fontweight='bold')
        ax.legend()
        st.pyplot(fig)
    
    with col3:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(df['Ganancia'], bins=15, color='lightgreen', edgecolor='black', alpha=0.7)
        ax.axvline(df['Ganancia'].mean(), color='darkgreen', linestyle='--', linewidth=2, label=f'Media: ${df["Ganancia"].mean():,.0f}')
        ax.set_xlabel('Ganancia ($)', fontsize=10)
        ax.set_ylabel('Frecuencia', fontsize=10)
        ax.set_title('Distribución de Ganancia', fontsize=11, fontweight='bold')
        ax.legend()
        st.pyplot(fig)

with tab3:
    st.subheader("Matriz de Correlación")
    fig, ax = plt.subplots(figsize=(10, 8))
    corr_matrix = df[['Ventas', 'Gastos', 'Ganancia']].corr()
    sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='coolwarm', center=0, 
                square=True, ax=ax, cbar_kws={'label': 'Correlación'}, vmin=-1, vmax=1)
    ax.set_title('Matriz de Correlación de Pearson', fontsize=12, fontweight='bold', pad=20)
    plt.tight_layout()
    st.pyplot(fig)
    
    st.subheader("Análisis de Correlación Detallado")
    corr_ventas_gastos = df['Ventas'].corr(df['Gastos'])
    corr_ventas_ganancia = df['Ventas'].corr(df['Ganancia'])
    corr_gastos_ganancia = df['Gastos'].corr(df['Ganancia'])
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Ventas ↔ Gastos", f"{corr_ventas_gastos:.4f}")
    with col2:
        st.metric("Ventas ↔ Ganancia", f"{corr_ventas_ganancia:.4f}")
    with col3:
        st.metric("Gastos ↔ Ganancia", f"{corr_gastos_ganancia:.4f}")

with tab4:
    st.subheader("Análisis de Regresión Lineal: Ventas vs Tiempo")
    
    # Regresión lineal
    X = df[['Mes_Num']].values
    y = df['Ventas'].values
    
    modelo = LinearRegression()
    modelo.fit(X, y)
    y_pred = modelo.predict(X)
    
    # Calcular R²
    r2 = modelo.score(X, y)
    pendiente = modelo.coef_[0]
    intercepto = modelo.intercept_
    
    # Graficar
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.scatter(df['Mes_Num'], df['Ventas'], color='blue', s=50, alpha=0.6, label='Datos observados')
    ax.plot(df['Mes_Num'], y_pred, color='red', linewidth=2, label=f'Línea de regresión (R² = {r2:.4f})')
    ax.set_xlabel('Mes', fontsize=11)
    ax.set_ylabel('Ventas ($)', fontsize=11)
    ax.set_title('Regresión Lineal: Ventas vs Tiempo', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    
    st.subheader("Parámetros del Modelo de Regresión")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Pendiente", f"${pendiente:,.2f}/mes")
    with col2:
        st.metric("Intercepto", f"${intercepto:,.2f}")
    with col3:
        st.metric("R² (Bondad de Ajuste)", f"{r2:.4f}")
    
    st.info(f"📊 Ecuación: Ventas = ${intercepto:,.2f} + ${pendiente:,.2f} × Mes")
    st.info(f"💡 Interpretación: En promedio, las ventas aumentan ${pendiente:,.2f} cada mes")

with tab5:
    st.subheader("Gráficos de Caja (Box Plot)")
    col1, col2 = st.columns(2)
    
    with col1:
        fig, ax = plt.subplots(figsize=(8, 6))
        box_data = [df['Ventas'], df['Gastos'], df['Ganancia']]
        bp = ax.boxplot(box_data, labels=['Ventas', 'Gastos', 'Ganancia'], patch_artist=True)
        for patch, color in zip(bp['boxes'], ['skyblue', 'lightcoral', 'lightgreen']):
            patch.set_facecolor(color)
        ax.set_ylabel('Cantidad ($)', fontsize=11)
        ax.set_title('Distribución por Cuartiles', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        st.pyplot(fig)
    
    with col2:
        st.subheader("Resumen de Cuartiles")
        cuartiles = pd.DataFrame({
            'Métrica': ['Mínimo (Q0)', 'Q1 (25%)', 'Mediana (Q2)', 'Q3 (75%)', 'Máximo (Q4)', 'RIC'],
            'Ventas': [
                df['Ventas'].min(),
                df['Ventas'].quantile(0.25),
                df['Ventas'].quantile(0.50),
                df['Ventas'].quantile(0.75),
                df['Ventas'].max(),
                df['Ventas'].quantile(0.75) - df['Ventas'].quantile(0.25)
            ],
            'Gastos': [
                df['Gastos'].min(),
                df['Gastos'].quantile(0.25),
                df['Gastos'].quantile(0.50),
                df['Gastos'].quantile(0.75),
                df['Gastos'].max(),
                df['Gastos'].quantile(0.75) - df['Gastos'].quantile(0.25)
            ],
            'Ganancia': [
                df['Ganancia'].min(),
                df['Ganancia'].quantile(0.25),
                df['Ganancia'].quantile(0.50),
                df['Ganancia'].quantile(0.75),
                df['Ganancia'].max(),
                df['Ganancia'].quantile(0.75) - df['Ganancia'].quantile(0.25)
            ]
        })
        st.dataframe(cuartiles.round(2), use_container_width=True, hide_index=True)

st.markdown("---")

# PRUEBAS ESTADÍSTICAS
st.header("🧪 Pruebas Estadísticas")

tab1, tab2, tab3 = st.tabs(["Normalidad", "T-Test", "ANOVA"])

with tab1:
    st.subheader("Prueba de Normalidad (Shapiro-Wilk)")
    
    # Realizar pruebas
    stat_ventas, p_ventas = stats.shapiro(df['Ventas'])
    stat_gastos, p_gastos = stats.shapiro(df['Gastos'])
    stat_ganancia, p_ganancia = stats.shapiro(df['Ganancia'])
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Ventas - p-value", f"{p_ventas:.6f}")
        if p_ventas > 0.05:
            st.success("✅ Distribución normal (p > 0.05)")
        else:
            st.warning("⚠️ No es normal (p < 0.05)")
    
    with col2:
        st.metric("Gastos - p-value", f"{p_gastos:.6f}")
        if p_gastos > 0.05:
            st.success("✅ Distribución normal (p > 0.05)")
        else:
            st.warning("⚠️ No es normal (p < 0.05)")
    
    with col3:
        st.metric("Ganancia - p-value", f"{p_ganancia:.6f}")
        if p_ganancia > 0.05:
            st.success("✅ Distribución normal (p > 0.05)")
        else:
            st.warning("⚠️ No es normal (p < 0.05)")

with tab2:
    st.subheader("Prueba T de Student: Ventas vs Gastos")
    
    t_stat, p_value = stats.ttest_rel(df['Ventas'], df['Gastos'])
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("T-Statistic", f"{t_stat:.4f}")
    with col2:
        st.metric("P-value", f"{p_value:.6f}")
    
    if p_value < 0.05:
        st.error(f"❌ Existe diferencia significativa entre Ventas y Gastos (p = {p_value:.6f})")
    else:
        st.success(f"✅ No hay diferencia significativa entre Ventas y Gastos (p = {p_value:.6f})")

with tab3:
    st.subheader("ANOVA: Ventas por Trimestre")
    
    # Dividir en trimestres
    df['Trimestre'] = pd.cut(df['Mes_Num'], bins=[-1, 3, 6, 9, 12, 15, 18, 21, 24], 
                              labels=['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8'])
    
    trimestres = df['Trimestre'].unique()
    grupos = [df[df['Trimestre'] == t]['Ventas'].values for t in trimestres if pd.notna(t)]
    
    if len(grupos) > 1:
        f_stat, p_value_anova = stats.f_oneway(*grupos)
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("F-Statistic", f"{f_stat:.4f}")
        with col2:
            st.metric("P-value", f"{p_value_anova:.6f}")
        
        if p_value_anova < 0.05:
            st.error(f"❌ Existen diferencias significativas entre trimestres (p = {p_value_anova:.6f})")
        else:
            st.success(f"✅ No hay diferencias significativas entre trimestres (p = {p_value_anova:.6f})")

st.markdown("---")

# Pie de página
st.markdown("""
    <div style='text-align: center; color: gray; padding: 20px;'>
        <p>Análisis Estadístico Tradicional con Simulación de Datos</p>
        <p>Desarrollado con ❤️ usando Streamlit</p>
        <p>© 2026 - IA Ejemplo 1</p>
    </div>
""", unsafe_allow_html=True)
