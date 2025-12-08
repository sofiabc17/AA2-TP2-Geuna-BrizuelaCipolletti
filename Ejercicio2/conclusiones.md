# Agentes Inteligentes en Flappy Bird

##  Descripción de la Ingeniería de Características

El entorno del juego de Falppy Bird es continuo, lo que significa que hay infinitas posiciones posibles. Para que Q-Learning funcione, tuvimos que "discretizar" el juego: transformamos esos valores continuos en un conjunto finito de estados que sí entran en una Q-table.

### Selección de Variables
Se seleccionaron tres características que definen la situación del agente en cada instante:

1.  **Posición Y Relativa (`relative_pos_y`)**
    * **Descripción:** Representa la distancia vertical entre el pájaro y el centro del hueco de los tubos
    * **Discretización:** El rango continuo de diferencia de altura se dividió en **20 segmentos (bins)**
    * **Justificación:** Es la variable más crítica. Permite al agente saber si está por encima o por debajo de la altura segura para cruzar

2.  **Velocidad del Jugador (`player_velocity`)**
    * **Descripción:** La velocidad vertical actual del pájaro
    * **Discretización:** Se simplificó a **4 estados**:
        * *Subiendo rápido*
        * *Subiendo lento / flotando*
        * *Cayendo normal*
        * *Cayendo rápido* (en picada)
    * **Justificación:** Permite al modelo entender la inercia y predecir la posición futura inmediata

3.  **Distancia X Relativa (`relative_pos_x`)**
    * **Descripción:** Distancia horizontal desde el pájaro hasta el inicio del siguiente tubo
    * **Discretización:** Se dividió el ancho de la pantalla hasta el tubo en **10 segmentos (bins)**
    * **Justificación:** Informa al agente sobre la urgencia de la maniobra (cuánto tiempo falta para el impacto)

### Espacio de Estados Resultante
La combinación de estas variables discretizadas genera un espacio de estados total de:
$$20 \times 4 \times 10 = 800 \text{ estados posibles}$$


## Análisis 

#### Q-Learning 
El agente de Q-learning basa su aprendizaje en una Q-table para memorizar las mejores políticas de acción. Dado que el entorno original es continuo, se aplicó un proceso de ingeniería de características para discretizar las variables críticas (posición vertical, distancia al tubo y velocidad). Esto permitió transformar el juego en un espacio de estados finito y manejable de 800 combinaciones posibles, facilitando la convergencia del entrenamiento.

#### Red Neuronal 
El `NNAgent` reutiliza la misma lógica de discretización que el agente tabular, asegurando consistencia en cómo ambos "ven" el juego. La diferencia es que, tras discretizar el estado, se aplica una etapa de normalización para escalar los valores antes de ingresarlos a la red neuronal. De este modo, el modelo procesa el estado para aproximar los valores Q y generalizar el aprendizaje a situaciones nuevas.