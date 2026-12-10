import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

print("📂 1. Cargando dataset 'sensores_planta.csv'...")

try:
    df = pd.read_csv('sensores_planta.csv', sep=',')
    
    # Validación por si el CSV se guardó con comillas en toda la fila
    if len(df.columns) == 1 and ',' in df.columns[0]:
        col_unica = df.columns[0]
        nuevas_cols = [c.strip().lower() for c in col_unica.split(',')]
        df = df[col_unica].str.split(',', expand=True)
        df.columns = nuevas_cols
        df = df.apply(pd.to_numeric, errors='coerce')
    else:
        df.columns = df.columns.str.strip().str.lower()

except FileNotFoundError:
    print("❌ Error: No se encontró 'sensores_planta.csv'.")
    exit()

# Limpieza de valores nulos
df = df.dropna()
print(f"✅ Registros válidos cargados: {len(df)}")

# Verificar columnas requeridas
columnas_req = ['temperatura_c', 'vibracion_mms', 'horas_operacion', 'presion_psi', 'estado']
if not all(col in df.columns for col in columnas_req):
    print(f"❌ Error: Faltan columnas. Se requieren: {columnas_req}")
    exit()

# Separar entradas (X) y salida multiclase (y)
X = df[['temperatura_c', 'vibracion_mms', 'horas_operacion', 'presion_psi']]
y = df['estado']

# División 80% entrenamiento / 20% prueba
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Entrenar modelo Random Forest
print("🧠 2. Entrenando modelo RandomForestClassifier...")
modelo = RandomForestClassifier(n_estimators=100, random_state=42)
modelo.fit(X_train, y_train)

# Evaluar precisión (Accuracy)
y_pred = modelo.predict(X_test)
precision = accuracy_score(y_test, y_pred)
print(f"🎯 Precisión del modelo (Accuracy): {precision * 100:.2f}%")

# Exportar modelo
joblib.dump(modelo, 'modelo_mantenimiento.pkl')
print("✅ 3. Modelo exportado exitosamente como 'modelo_mantenimiento.pkl'.")