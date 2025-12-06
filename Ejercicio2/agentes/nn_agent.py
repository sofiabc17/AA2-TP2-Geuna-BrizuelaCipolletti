from agentes.dq_agent import QAgent
import numpy as np
import tensorflow as tf

class NNAgent(QAgent):
    """
    Agente que utiliza una red neuronal entrenada para aproximar la Q-table.
    La red debe estar guardada como TensorFlow SavedModel.
    """
    def __init__(self, actions, game=None, model_path="flappy_q_nn_model"):
        super().__init__(actions, game)
        # Cargar el modelo entrenado
        self.model = tf.keras.models.load_model(model_path)

    def act(self, state):
        """
        Usa la red neuronal para elegir la acción con mayor Q-value.
        """
        # Discretizar el estado igual que el QAgent
        discrete_state = self.discretize_state(state)

        # Pasarlo a un array numpy (batch de 1)
        X = np.array(discrete_state, dtype=np.float32).reshape(1, -1)

        # Predecir valores Q
        q_values = self.model.predict(X, verbose=0)[0]

        # Devolver la acción con mayor valor Q
        action_idx = np.argmax(q_values)
        return self.actions[action_idx]