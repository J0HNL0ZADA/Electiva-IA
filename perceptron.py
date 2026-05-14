# --------------ENTRADAS------------------------------------
# Representan información sobre un estudiante
horas_estudio   = 6   # HORAS ESTUDIO
asistencia      = 1   # BOLEANO
entrego_tareas  = 1   # BOLEANO

# --------------PESOS---------------------------------
peso_horas     = 0.5   # las horas tienen mucho peso
peso_asistencia = 0.2  # asistir tiene peso medio
peso_tareas    = 0.3   # las tareas tienen peso menor

# --------------BIAS----------------------------------
# Es un valor que desplaza el umbral de decisión.
# Si es negativo, la neurona es más "exigente".
bias = -2.0

# Multiplicamos cada entrada por su peso y sumamos todo
suma = (horas_estudio  * peso_horas    +
        asistencia     * peso_asistencia +
        entrego_tareas * peso_tareas   +
        bias)

print(f"""
    Entradas:
        Horas de estudio : {horas_estudio}
        Asistencia       : {asistencia}
        Entregó tareas   : {entrego_tareas}

    Pesos:
        w_horas          : {peso_horas}
        w_asistencia     : {peso_asistencia}
        w_tareas         : {peso_tareas}
        bias             : {bias}

    Suma ponderada      : {suma:.2f}
""")
# ----------------clasificacion-------------------------
# Si la suma es >= 0  →  la neurona se activa  →  APRUEBA (1)
# Si la suma es <  0  →  la neurona no activa  →  REPRUEBA (0)

def funcion_escalon(x):
    return 1 if x >= 0 else 0     #retorna 1

resultado = funcion_escalon(suma)

# -------------------------------------------------------
print("-"*45)
input("continuar")
# EJEMPLOS
print("\n--- Prueba con varios estudiantes ---\n")

estudiantes = [
    # (horas, asistencia, tareas, nombre)
    (8,  1,  1,  "Ana    "),
    (2,  0,  0,  "Carlos "),
    (5,  1,  0,  "Luisa  "),
    (1,  0,  1,  "Pedro  "),
    (7,  1,  1,  "María  "),
]

print(f"{'Nombre':<10} {'Horas':>6} {'Asist':>6} {'Tareas':>7} {'Suma':>6} {'¿Aprueba?':>10}")
print("-" * 50)

for horas, asist, tareas, nombre in estudiantes:
    s = horas * peso_horas + asist * peso_asistencia + tareas * peso_tareas + bias
    r = funcion_escalon(s)
    decision = "✅ SÍ" if r == 1 else "❌ NO"
    print(f"{nombre:<10} {horas:>6} {asist:>6} {tareas:>7} {s:>6.2f} {decision:>10}")

print("\nFin del Perceptrón") 