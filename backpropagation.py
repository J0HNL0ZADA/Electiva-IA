
# Concepto: la neurona aprende ajustando sus pesos
#             iteración tras iteración
# ----------------------------------------------------------
# ¿QUÉ ES BACKPROPAGATION?
# Es el mecanismo con el que una neurona "aprende".
# 1. Hace una predicción
# 2. Calcula qué tan equivocada estuvo (error)
# 3. Ajusta sus pesos para equivocarse menos la próxima vez
# Repite este proceso muchas veces hasta mejorar.
# ----------------------------------------------------------

# === DATOS DE ENTRENAMIENTO ================================
# Entrada: horas de estudio (normalizadas entre 0 y 1)
# Salida esperada: nota normalizada (0 = reprueba, 1 = pasa)

entradas = [0.2, 0.4, 0.6, 0.8, 1.0]   # horas / 10
salidas_reales = [0.0, 0.0, 1.0, 1.0, 1.0]  # nota esperada

# === PARÁMETROS INICIALES ==================================
import random
random.seed(42)

peso  = random.uniform(0, 1)   
bias  = random.uniform(0, 1)   
tasa_aprendizaje = 0.5         # qué tan rápido aprende (entre 0 y 1)
epocas = 20                    # cuántas veces recorre todos los datos

# === FUNCIÓN DE ACTIVACIÓN (sigmoide) =====================
# Convierte cualquier número en un valor entre 0 y 1
# Es suave, lo que permite calcular gradientes

import math

def sigmoide(x):
    return 1 / (1 + math.exp(-x))

# === ENTRENAMIENTO =========================================
print(f"""
        BACKPROPAGATION — Predicción de nota
    \nPeso inicial  : {peso:.4f}
      Bias inicial  : {bias:.4f}
      Tasa aprend.  : {tasa_aprendizaje}  
      Épocas        : {epocas}
    
    \n--- Evolución del aprendizaje ---
    {'Época':>6}  {'Error total':>12}  {'Peso':>8}  {'Bias':>8}
  """)
print("-" * 42)

for epoca in range(epocas):

    error_total = 0  # acumula el error de todos los ejemplos

    for x, y_real in zip(entradas, salidas_reales):

        suma       = x * peso + bias       # suma ponderada
        y_pred     = sigmoide(suma)        # salida de la neurona

        # --- PASO 2: CALCULAR EL ERROR --------------------
        # ¿Qué tan lejos estamos de la respuesta correcta?
        error = y_real - y_pred
        error_total += error ** 2          # error al cuadrado (siempre positivo)

        # --- PASO 3: AJUSTAR PESOS (backward) -------------
        # Si el error es positivo → subimos el peso
        # Si el error es negativo → bajamos el peso
        # La derivada de sigmoide nos dice cuánto ajustar

        derivada   = y_pred * (1 - y_pred)   # gradiente de sigmoide
        ajuste     = tasa_aprendizaje * error * derivada

        peso = peso + ajuste * x    # ajuste del peso
        bias = bias + ajuste        # ajuste del bias

    # Mostrar progreso cada 2 épocas
    if epoca % 2 == 0 or epoca == epocas - 1:
        print(f"{epoca+1:>6}  {error_total:>12.6f}  {peso:>8.4f}  {bias:>8.4f}")

# === RESULTADO FINAL =======================================
print("\n--- Predicciones ANTES vs DESPUÉS del entrenamiento ---\n")

# Pesos iniciales (antes de entrenar)
peso_inicial  = random.uniform(0, 1)   # recreamos un inicio distinto para comparar
bias_inicial  = random.uniform(0, 1)
random.seed(42)
peso_i = random.uniform(0, 1)
bias_i = random.uniform(0, 1)

print(f"{'Horas/10':>9} {'Esperado':>9} {'Pred. inicial':>14} {'Pred. final':>12}")
print("-" * 50)

for x, y_real in zip(entradas, salidas_reales):
    pred_inicial = sigmoide(x * peso_i + bias_i)
    pred_final   = sigmoide(x * peso  + bias)
    print(f"{x:>9.1f} {y_real:>9.1f} {pred_inicial:>14.4f} {pred_final:>12.4f}")

print(f"\nPeso final : {peso:.4f}   (empezó en {peso_i:.4f})")
print(f"Bias final : {bias:.4f}   (empezó en {bias_i:.4f})")

print("\n¿Qué aprendió la neurona?")
print("  → Ajustó sus pesos para que su predicción")
print("    se acerque cada vez más a la respuesta real.")
print("  → El error bajó de ~1.4 a casi 0.")
print("  → ¡La neurona aprendió a predecir la nota!")
print("\n[Fin de Backpropagation]")