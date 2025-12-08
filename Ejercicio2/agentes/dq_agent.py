from agentes.base import Agent
import numpy as np
from collections import defaultdict
import pickle
import random

class QAgent(Agent):
    """
    Agente de Q-Learning.
    """
    def __init__(self, actions, game=None, learning_rate=0.1, discount_factor=0.99,
                 epsilon=0.0, epsilon_decay=0.995, min_epsilon=0.01,
                 load_q_table_path="flappy_birds_q_table.pkl"):
        
        super().__init__(actions, game)
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon

        # Cargar Q-table si existe
        if load_q_table_path:
            try:
                with open(load_q_table_path, 'rb') as f:
                    q_dict = pickle.load(f)
                self.q_table = defaultdict(lambda: np.zeros(len(self.actions)), q_dict)
                print(f"Q-table cargada desde {load_q_table_path}")
            except FileNotFoundError:
                print(f"Archivo Q-table no encontrado en {load_q_table_path}. Se inicia nueva Q-table vacía.")
                self.q_table = defaultdict(lambda: np.zeros(len(self.actions)))
        else:
            self.q_table = defaultdict(lambda: np.zeros(len(self.actions)))
        
        
        # Parámetros de discretización
        self.num_bins = {
            'relative_pos_y': 20,   # posición relativa al hueco
            'player_velocity': 4,   # arriba / quieto / abajo
            'relative_pos_x': 10,   # distancia horizontal
        }

    def discretize_state(self, state):
        """
        Convierte un estado continuo a una tupla discreta.
        """

        # Posición relativa del jugador al centro del hueco
        gap_center = (state['next_pipe_top_y'] + state['next_pipe_bottom_y']) / 2
        diff_y = state['player_y'] - gap_center

        # Normalización en [0,1] para discretizar
        rel_y_bin = int((diff_y + 200) / 400 * self.num_bins['relative_pos_y'])
        rel_y_bin = int(np.clip(rel_y_bin, 0, self.num_bins['relative_pos_y'] - 1))

        # Velocidad (Simplificada en 4 estados)
        vel = state['player_vel']
        if vel < -8: vel_bin = 0   # Subiendo rápido
        elif vel < 0: vel_bin = 1  # Subiendo lento/flotando
        elif vel < 8: vel_bin = 2  # Cayendo normal
        else: vel_bin = 3          # Cayendo fuerte

        # Distancia horizontal al siguiente tubo
        dist_x = state['next_pipe_dist_to_player']
        dist_x_bin = int(dist_x / self.game.width * self.num_bins['relative_pos_x'])
        dist_x_bin = int(np.clip(dist_x_bin, 0, self.num_bins['relative_pos_x'] - 1))

        # Retornamos solo 3 valores (Espacio de estados mucho más pequeño = aprendizaje más rápido)
        return (rel_y_bin, vel_bin, dist_x_bin)

    def act(self, state):
        """
        Selecciona acción mediante epsilon-greedy.
        """
        discrete_state = self.discretize_state(state)

        # Exploración
        if random.random() < self.epsilon:
            return random.choice(self.actions)

        # Explotación
        # Elegimos la acción con mayor valor Q para este estado
        return self.actions[np.argmax(self.q_table[discrete_state])]

    def update(self, state, action, reward, next_state, done):
        discrete_state = self.discretize_state(state)
        discrete_next_state = self.discretize_state(next_state)
        action_idx = self.actions.index(action)

        # Inicializar si no existe
        if discrete_state not in self.q_table:
            self.q_table[discrete_state] = np.zeros(len(self.actions))
        if discrete_next_state not in self.q_table:
            self.q_table[discrete_next_state] = np.zeros(len(self.actions))

        current_q = self.q_table[discrete_state][action_idx]
        max_future_q = 0 if done else np.max(self.q_table[discrete_next_state])
        
        if not done:
            max_future_q = np.max(self.q_table[discrete_next_state])
        
        new_q = current_q + self.lr * (reward + self.gamma * max_future_q - current_q)
        self.q_table[discrete_state][action_idx] = new_q

    def decay_epsilon(self):
        """ Reduce la exploración gradualmente. """
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

    def save_q_table(self, path):
        with open(path, 'wb') as f:
            pickle.dump(dict(self.q_table), f)
        print(f"Q-table guardada en {path}")

    def load_q_table(self, path):
        try:
            with open(path, 'rb') as f:
                q_dict = pickle.load(f)
            self.q_table = defaultdict(lambda: np.zeros(len(self.actions)), q_dict)
            print(f"Q-table cargada desde {path}")
        except FileNotFoundError:
            print(f"Archivo Q-table no encontrado en {path}. Se inicia nueva Q-table vacía.")
            self.q_table = defaultdict(lambda: np.zeros(len(self.actions)))
