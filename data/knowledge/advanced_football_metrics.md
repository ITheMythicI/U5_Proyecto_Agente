# Guía Metodológica de Métricas Avanzadas del Fútbol

## 1. Goles Esperados (xG) y Goles Esperados al Arco (xGOT)

### 1.1 Expected Goals (xG)
- **Definición**: El xG mide la probabilidad estadística de que un disparo se convierta en gol, evaluado en el instante previo a la ejecución. Varía en el intervalo $[0.0, 1.0]$.
- **Factores considerados**: Distancia a la portería, ángulo de disparo, tipo de jugada (jugada abierta, tiro de esquina, tiro libre, contraataque), parte del cuerpo (pie dominante, cabeza) y presión defensiva inmediata.
- **Interpretación**:
  - Un xG de 0.75 (penalti típico) indica una ocasión manifiesta de gol donde 3 de cada 4 disparos terminan en las redes.
  - Un disparo de larga distancia (> 25 metros) suele tener un xG bajo, típicamente entre 0.02 y 0.05.
  - La diferencia entre goles reales y xG ($\text{Goles} - \text{xG}$) refleja la eficiencia rematadora o la varianza a corto plazo del equipo o jugador.

### 1.2 Expected Goals on Target (xGOT)
- **Definición**: El xGOT (post-shot xG) mide la probabilidad de gol después de que el balón ha salido del pie o la cabeza del rematador, asignando valor únicamente a los tiros que van con dirección a portería.
- **Utilidad Analítica**: Incorpora la velocidad, trayectoria y ubicación del balón respecto a los palos (por ejemplo, remates colocados a la escuadra tienen un xGOT muy superior a tiros centrados al alcance del arquero). Se utiliza comúnmente para evaluar la calidad del disparo y el rendimiento de los porteros en atajadas que evitan goles seguros.

---

## 2. Índice de Presión Ofensiva y Momentum (Match Momentum)

### 2.1 Definición y Escala
- **Concepto**: El gráfico o índice de momentum representa la fluctuación del control territorial, la posesión progresiva y la presión ofensiva a lo largo de los 90 minutos del encuentro.
- **Convenio de Signos en el Lakehouse**:
  - Valores **positivos** ($> 0$): Denotan presión ofensiva y dominio activo del equipo **Local**.
  - Valores **negativos** ($< 0$): Denotan presión ofensiva y dominio activo del equipo **Visitante**.
  - Valor cero ($0$): Disputa neutral del balón en el tercio medio sin peligro inminente en ninguna de las dos áreas.
- **Análisis de Fases Dominantes**: Permite detectar cambios tácticos, reacciones inmediatas tras un gol o momentos de asedio donde un equipo acorrala al rival antes de una anotación.

---

## 3. Estado de Forma Previo (Pregame Form) y Calificaciones

### 3.1 Racha y Secuencia de Forma
- La secuencia de forma registra los resultados recientes del club en orden cronológico (por ejemplo, `WDWLW`: Victoria, Empate, Derrota, Victoria, Victoria).
- Permite ponderar la inercia psicológica y competitiva del equipo al llegar a un nuevo compromiso.

### 3.2 Calificación de Rendimiento (Player Ratings)
- Escala estándar del 1.0 al 10.0 asignada a cada jugador por su contribución integral durante el partido.
- Un rating mayor o igual a 7.5 indica un desempeño notable; valores superiores a 8.5 se reservan para actuaciones superlativas con goles, asistencias o intervenciones decisivas (Man of the Match / MVP).

---

## 4. Limitaciones de Cobertura y Honestidad Intelectual

### 4.1 Principio de Representatividad Muestral
- En la Fase 2.1 del proyecto, la ingesta avanzada se concentró en una muestra controlada y exhaustivamente auditada de 4 partidos representativos (uno por temporada entre 2022 y 2025: 6590, 8141, 371 y 1932).
- **Regla Estricta para el Agente:**
  1. Las estadísticas acumuladas en la capa GOLD (`gold_player_performance_summary`) corresponden exclusivamente a dicha muestra auditada (1 a 4 partidos por jugador analizado).
  2. NUNCA se deben presentar estas cifras como totales de una temporada regular de 38 jornadas ni proyectar rankings absolutos de goleadores de liga basándose en la muestra.
  3. Toda respuesta referida a estas métricas debe incluir la advertencia de cobertura correspondiente.
