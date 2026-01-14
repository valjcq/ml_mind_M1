from collections import defaultdict
import gymnasium
import flappy_bird_gymnasium
import time
import numpy as np
from collections import defaultdict


class MyFlappyEnv:
    """ Custom Flappy Env :
        * state : [horizontal delta of the next pipe, vertical delta, vertical velocity]
    """
    def __init__(self):
        self.env = gymnasium.make('FlappyBird-v0', render_mode="human")
        self.env.reset()

    def __getattr__(self, attr):
        return self.env.__getattribute__(attr)

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        if done:
            reward -=1000
        player_x = self.env._game.player_x
        player_y = self.env._game.player_y

        return np.hstack([obs,self.env._game.player_vel_y]),reward, done, info

    def reset(self):
        return np.hstack([self.env.reset(),self.env._game.player_vel_y])


def test_gym(fps=30):
    env = gymnasium.make('Taxi-v3', render_mode='human')
    env.reset()
    r = 0
    for i in range(100):
        action = env.action_space.sample()
        obs, reward, _, info, done = env.step(action)
        r += reward
        env.render()
        time.sleep(1/fps)
        print(f"iter {i} : action {action}, reward {reward}, state {type(obs)} ")
        if done:
            break
    print(f"reward cumulatif : {r} ")


def test_flappy(fps=30):
    env = gymnasium.make('FlappyBird-v0', render_mode=None)
    env.reset()
    r = 0
    for i in range(100):
        action = env.action_space.sample()
        obs, reward, _, info, done = env.step(action)
        r += reward

        # env.render()
        time.sleep(1/fps)
        # print(f"iter {i} : action {action}, reward {reward}, state {obs} {info}, {env._game.player_vel_y}")
        if done:
            break
    print(f"reward cumulatif : {r} ")


def play_env(agent,max_ep=500,fps=-1,verbose=False):
    """
        Play an episode :
        * agent : agent with two functions : act(state) -> action, and store(state,action,state,reward)
        * max_ep : maximal length of the episode
        * fps : frame per second,not rendering if <=0
        * verbose : True/False print debug messages
        * return the cumulative reward
    """
    obs = agent.env.reset()
    cumr = 0
    for i in range(max_ep):
        last_obs = obs
        action = agent.act(obs)
        obs, reward, done, _, info = agent.env.step(int(action))
        agent.store(last_obs, action, obs, reward)
        cumr += reward
        if fps > 0:
            agent.env.render()
            if verbose:
                print(f"iter {i} : {action}: {reward} -> {obs} ")
        if done:
            print("Episode finished, resetting environment...")
            obs, _ = agent.env.reset()
    return cumr


class AgentRandom:
    """
         A simple random agent
    """
    def __init__(self,env):
        self.env = env

    def act(self,obs):
        return self.env.action_space.sample()

    def store(self,obs,action,new_obs,reward):
        pass


class AgentPolicy:
    """
        Agent following a policy pi : pi is a dictionary state -> action
    """
    def __init__(self, env, pi):
        self.env = env
        self.pi = pi

    def act(self, obs):
        # we want the best action according to the observation
        print(self.env)
        V = self.eval_pol(self.pi)
        best_policy = self.get_pol(V)
        return best_policy

    def store(self, obs, action, new_obs, reward):
        pass

    def eval_pol(self, pi, gamma=0.99, thresh=1e-6):
        """
        Évalue la valeur d'une politique pi dans un environnement env.

        :param pi: Politique sous forme de dictionnaire { état: action }
        :param env: Environnement Gymnasium avec env.P[s][a] donnant les transitions
        :param gamma: Facteur de réduction (discount factor)
        :param thresh: Seuil de convergence

        :return: Dictionnaire { état: valeur estimée V(s) }
        """
        # Initialisation des valeurs V(s) à 0 pour tous les états
        V = {s: 0 for s in range(self.env.observation_space.n)}

        while True:
            delta = 0  # Pour suivre la différence maximale de mise à jour
            V_new = V.copy()  # Nouvelle estimation des valeurs

            for s in range(self.env.observation_space.n):
                a = pi[s]  # Action choisie par la politique pi dans l'état s
                v_s = 0  # Valeur estimée pour cet état

                for prob, s_next, reward, _ in self.env.P[s][a]:
                    v_s += prob * (reward + gamma * V[s_next])  # Mise à jour Bellman

                V_new[s] = v_s  # Met à jour la valeur de V(s)
                delta = max(delta, abs(V_new[s] - V[s]))  # Vérifie la plus grande variation

            V = V_new  # Mise à jour des valeurs

            if delta < thresh:  # Si la convergence est atteinte, on arrête
                break

        return V

    def get_pol(self, V, gamma=0.99):
        """
        Extrait la politique optimale à partir de la fonction de valeur V.

        :param V: Dictionnaire { état: valeur estimée V(s) }
        :param env: Environnement Gymnasium avec env.P[s][a] donnant les transitions
        :param gamma: Facteur de réduction (discount factor)

        :return: Dictionnaire { état: action optimale π(s) }
        """
        pi = {}  # Politique optimale

        for s in range(self.env.observation_space.n):
            best_action = None
            best_value = float('-inf')

            for a in range(self.env.action_space.n):  # Parcourt toutes les actions possibles
                action_value = sum(
                    prob * (reward + gamma * V[s_next])
                    for prob, s_next, reward, _ in self.env.P[s][a]  # Transitions possibles
                )

                if action_value > best_value:
                    best_value = action_value
                    best_action = a  # On choisit l'action qui maximise la valeur

            pi[s] = best_action  # Stocke l’action optimale pour cet état

        return pi

    def value_iteration(self, env, gamma=0.99, thresh=1e-6):
        """
        Algorithme d'itération de la valeur : mise à jour des valeurs, puis extraction de la politique.

        :param env: Environnement Gymnasium avec env.P[s][a]
        :param gamma: Facteur d'actualisation
        :param thresh: Seuil de convergence

        :return: (pi, V) Politique optimale et fonction de valeur correspondante
        """
        V = {s: 0 for s in range(env.observation_space.n)}  # Initialisation des valeurs

        while True:
            delta = 0  # Suivi de la plus grande mise à jour
            V_new = V.copy()

            for s in range(env.observation_space.n):
                V_new[s] = max(
                    sum(prob * (reward + gamma * V[s_next]) for prob, s_next, reward, _ in env.P[s][a])
                    for a in range(env.action_space.n)
                )
                delta = max(delta, abs(V_new[s] - V[s]))  # Suivi de la variation

            V = V_new  # Mise à jour des valeurs

            if delta < thresh:  # Convergence atteinte
                break

        pi = self.get_pol(V, env, gamma)  # Extraction de la politique après convergence

        return pi, V

    def policy_iteration(self, env, gamma=0.99, thresh=1e-6):
        """
        Algorithme d'itération de la politique : alterne entre évaluation et amélioration.

        :param env: Environnement Gymnasium avec env.P[s][a]
        :param gamma: Facteur d'actualisation
        :param thresh: Seuil de convergence pour l'évaluation de politique

        :return: (pi, V) Politique optimale et fonction de valeur correspondante
        """
        # Initialisation : politique aléatoire
        pi = {s: env.action_space.sample() for s in range(env.observation_space.n)}

        while True:
            V = self.eval_pol(pi, env, gamma, thresh)  # Étape 1 : Évaluation de la politique
            new_pi = self.get_pol(V, env, gamma)  # Étape 2 : Amélioration de la politique

            if new_pi == pi:  # Si la politique ne change plus, on arrête
                break

            pi = new_pi  # Mise à jour de la politique

        return pi, V



if __name__ == "__main__":
    # test_flappy()
    # test_gym()
    envTaxi = gymnasium.make('Taxi-v3', render_mode='human')
    # envFlappy = gymnasium.make('FlappyBird-v0', render_mode='human')
    pi = {}
    for s in range(envTaxi.observation_space.n):
        pi[s] = envTaxi.action_space.sample()
    play_env(AgentPolicy(envTaxi, pi), fps=0, verbose=True)
    # play_env(AgentRandom(envFlappy),fps=60)