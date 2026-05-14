# --------------ENTRADAS------------------------------------
# Representan información sobre un personaje
vida_personaje = 6   # VIDA
armadura       = 1   # BOOLEANO
espada_epica   = 1   # BOOLEANO

# --------------PESOS---------------------------------
peso_vida      = 0.5   # la vida tiene mucho peso
peso_armadura  = 0.2   # la armadura tiene peso medio
peso_espada    = 0.3   # la espada tiene peso menor

# --------------BIAS----------------------------------
# Es un valor que desplaza el umbral de decisión.
# Si es negativo, la neurona es más "exigente".
bias = -2.0

# Multiplicamos cada entrada por su peso y sumamos todo
suma = (vida_personaje * peso_vida      +
        armadura       * peso_armadura  +
        espada_epica   * peso_espada    +
        bias)

print(f"""
    Entradas:
        Vida del personaje : {vida_personaje}
        Tiene armadura     : {armadura}
        Espada épica       : {espada_epica}

    Pesos:
        w_vida             : {peso_vida}
        w_armadura         : {peso_armadura}
        w_espada           : {peso_espada}
        bias               : {bias}

    Suma ponderada         : {suma:.2f}
""")

# ----------------clasificacion-------------------------
# Si la suma es >= 0  →  la neurona se activa  →  GANA (1)
# Si la suma es <  0  →  la neurona no activa  →  PIERDE (0)

def funcion_escalon(x):
    return 1 if x >= 0 else 0     #retorna 1

resultado = funcion_escalon(suma)

# -------------------------------------------------------
print("-"*45)
input("continuar")

# EJEMPLOS
print("\n--- Prueba con varios personajes ---\n")

personajes = [
    # (vida, armadura, espada, nombre)
    (8,  1,  1,  "Guerrero "),
    (2,  0,  0,  "Arquero  "),
    (5,  1,  0,  "Mago     "),
    (1,  0,  1,  "Ladrón   "),
    (7,  1,  1,  "Paladín  "),
]

print(f"{'Nombre':<10} {'Vida':>6} {'Armor':>6} {'Espada':>7} {'Suma':>6} {'¿Gana?':>10}")
print("-" * 50)

for vida, armor, espada, nombre in personajes:
    s = vida * peso_vida + armor * peso_armadura + espada * peso_espada + bias
    r = funcion_escalon(s)
    decision = "🏆 SÍ" if r == 1 else "💀 NO"
    print(f"{nombre:<10} {vida:>6} {armor:>6} {espada:>7} {s:>6.2f} {decision:>10}")

print("\nFin del Perceptrón")