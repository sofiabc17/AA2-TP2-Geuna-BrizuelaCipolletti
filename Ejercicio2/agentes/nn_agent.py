from agentes.base import Agent
import numpy as np
import tensorflow as tf

class NNAgent(Agent):
    """
    Agente que utiliza una red neuronal entrenada para aproximar la Q-table.
    La red debe estar guardada como TensorFlow SavedModel.
    """
    def __init__(self, actions, game=None, model_path="flappy_q_nn_model"):
        super().__init__(actions, game)
        # Cargar el modelo entrenado
        self.model = tf.keras.models.load_model(model_path)
        
    def discretize_state(self, state): # Simialar QAgent
        """
        Convierte el diccionario de estado a la tupla de índices.
        """
        # Posición Y relativa
        gap_center = (state['next_pipe_top_y'] + state['next_pipe_bottom_y']) / 2
        diff_y = state['player_y'] - gap_center
        rel_y_bin = int((diff_y + 200) / 400 * self.num_bins['relative_pos_y'])
        rel_y_bin = int(np.clip(rel_y_bin, 0, self.num_bins['relative_pos_y'] - 1))

        # Velocidad
        vel = state['player_vel']
        if vel < -8: vel_bin = 0
        elif vel < 0: vel_bin = 1
        elif vel < 8: vel_bin = 2
        else: vel_bin = 3

        # Distancia X
        dist_x = state['next_pipe_dist_to_player']
        dist_x_bin = int(dist_x / self.game.width * self.num_bins['relative_pos_x'])
        dist_x_bin = int(np.clip(dist_x_bin, 0, self.num_bins['relative_pos_x'] - 1))

        return (rel_y_bin, vel_bin, dist_x_bin)

    def act(self, state):
        """
        Usa la red neuronal para elegir la acción con mayor Q-value.
        """
        # Discretizar el estado igual que el QAgent
        discrete_state = self.discretize_state(state)

        # Pasarlo a un array numpy
        state_input = np.array(discrete_state, dtype=np.float32)
        
        # Normalizar (misma normalización que en train_q_nn.py)
        state_input[0] /= 19.0
        state_input[1] /= 3.0
        state_input[2] /= 9.0
        
        state_input = state_input.reshape(1, -1)  # reshape para batch de 1
        
        # Predecir valores Q
        q_values = self.model.predict(state_input, verbose=0)

        # Devolver la acción con mayor valor Q
        action_idx = np.argmax(q_values[0])
        return self.actions[action_idx]